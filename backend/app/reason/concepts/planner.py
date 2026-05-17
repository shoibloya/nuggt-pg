"""Consultation Stage 1: the planner.

The planner is a separate Sonnet call that runs BEFORE the reasoner.
It sees:
  * the user's current message + a brief recap of the chat so far;
  * the concept catalogue (id + label + pattern_sentence + importance);
  * the concept-edge graph (situational bridges).

It does NOT see axioms, axiom-edges, or any verbatim quotes. It outputs:
  * a query_type classification (factual / essay / comparison /
    application / synthesis), which controls how many concepts the
    retriever pulls;
  * `selected_concept_ids` — the primary concepts to drill into;
  * `bridge_concept_ids` — concepts reached via a relevant
    concept_edge (lower-priority, used to widen the retrieval).

The planner's output is the ONLY way concepts influence the reasoner —
which axioms end up in the room. The reasoner itself never sees a
concept. This is the binding contract that keeps answers grounded in
axioms (per the four constraints in the user's plan).

Failure modes (and how we handle them):
  * Concept catalogue is empty → planner is skipped; the consult loop
    falls back to flat-cosine retrieval. Returns
    {"selected_concept_ids": [], "bridge_concept_ids": [],
     "query_type": "uncategorized", "fallback": True}.
  * Planner LLM errors / returns garbage → return the same fallback
    sentinel; consult loop uses flat-cosine.
  * Planner picks unknown concept ids → silently dropped.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import anthropic

from ...config import ANTHROPIC_MODEL
from . import db as cdb


PLANNER_MAX_TOKENS = 1800

# How many concepts to drill into based on query type. Tighter for
# factual queries, wider for synthesis. The retriever's per-concept
# axiom budget falls accordingly so the total prompt size stays
# bounded.
CONCEPTS_PER_QUERY_TYPE = {
    "factual":      3,
    "essay":        4,   # explain a concept ('what does PG say about X')
    "comparison":   5,
    "application": 6,   # 'this is my situation, what should I do' (the common case)
    "synthesis":    8,
    "uncategorized": 5,
}

# Bridge cap (concept_edge-reached concepts). Always smaller than the
# primary count; bridges are diversification, not the main drill.
BRIDGE_CAP_PER_QUERY_TYPE = {
    "factual":      0,
    "essay":        1,
    "comparison":   2,
    "application":  3,
    "synthesis":    3,
    "uncategorized": 2,
}


PLANNER_SYS = """You are the CONSULT PLANNER for a Paul-Graham knowledge graph.

Your sole job: given a user question and the catalogue of CONCEPTS in
the graph, decide which concepts are RELEVANT to drill into. The
downstream reasoner will then look at the axioms inside those concepts
and reason in PG-voice using a fixed set of inference rules. You
never see the axioms; the reasoner never sees the concepts.

You see for each concept:
  - id (e.g. C_xxxxxxxxxx — used in your output)
  - label (short title)
  - pattern_sentence (the regularity the concept names — this is your
    primary signal for relevance)
  - importance (pivotal | strong | useful | peripheral — boost by this
    when a concept marginally fits)

You also see the CONCEPT-EDGE GRAPH. Concept edges are SITUATIONAL —
they say "when concept A applies, concept B is often worth
considering". Edge types include enables, constrains, precondition_for,
analogous_to, tradeoff_against, same_situation. Bridge concepts are
RELEVANT-BY-PROXIMITY — they're what gets pulled in via these edges
from your selected primary concepts.

OUTPUT FORMAT
=============

Think aloud briefly (1-3 sentences) about which concepts genuinely
fire on this question. Then emit JSON inside a ```json block:

```json
{
  "query_type": "factual" | "essay" | "comparison" | "application" | "synthesis",
  "selected_concept_ids": ["C_xxx", "C_yyy", ...],
  "bridge_concept_ids":   ["C_zzz", ...],
  "rationale": "1-2 sentences naming the regularity the question is about"
}
```

QUERY TYPES
===========

factual      "what does PG say about X" — single fact lookup.
             Pick 1-3 concepts.
essay        "explain X" — concept exposition. Pick 2-4 concepts.
comparison   "X vs Y" — two distinct patterns side-by-side.
             Pick 2-5 concepts spanning both sides.
application  "I'm doing X, what should I do" — situational advice
             grounded in PG's patterns. THE COMMON CASE. Pick 4-6
             concepts and add 2-3 bridge concepts to widen.
synthesis    "how do X and Y interact / what's the deeper pattern" —
             explicit cross-concept reasoning. Pick 5-8 concepts and
             3+ bridges.

RULES
=====

* Only emit concept ids that appear in the catalogue. Never invent.
* Bridge concepts should be reachable via a concept-edge from at least
  one of your selected concepts. They are SECONDARY — the retriever
  pulls fewer axioms from them than from primary selections.
* Prefer concepts whose pattern_sentence DIRECTLY names the regularity
  in the user's question. A concept whose label sounds related but
  whose pattern_sentence doesn't match → drop it.
* Importance is a TIE-BREAKER, not a primary criterion. A `pivotal`
  concept whose pattern doesn't match is irrelevant; a `useful`
  concept whose pattern matches exactly is the right pick.
* If NO concept is a clear fit, return an empty selected_concept_ids
  list and explain why in `rationale`. The consult loop will then
  fall back to flat-cosine retrieval (the safety net).
"""


_anthropic: anthropic.Anthropic | None = None


def _ac() -> anthropic.Anthropic:
    global _anthropic
    if _anthropic is None:
        _anthropic = anthropic.Anthropic()
    return _anthropic


def _format_concept_catalogue(concepts: list[dict],
                                concept_edges: list[dict]) -> str:
    if not concepts:
        return "(catalogue is empty)"
    by_id = {c["id"]: c for c in concepts}
    out_lines = []
    for c in concepts:
        out_lines.append(
            f"  {c['id']}  importance={c['importance']}\n"
            f"      label: {c['label']}\n"
            f"      pattern: {c['pattern_sentence']}"
        )
    catalogue = "\n".join(out_lines)
    if concept_edges:
        edge_lines = []
        for e in concept_edges[:200]:
            f_label = by_id.get(e["from_concept_id"], {}).get("label", "?")
            t_label = by_id.get(e["to_concept_id"], {}).get("label", "?")
            edge_lines.append(
                f"  {e['from_concept_id']} ({f_label})  --{e['type']}-->  "
                f"{e['to_concept_id']} ({t_label})\n"
                f"      {e['natural']}"
            )
        edges_block = "\n".join(edge_lines)
    else:
        edges_block = "  (no concept-edges yet — bridges will be empty)"
    return f"""CONCEPT CATALOGUE ({len(concepts)} concepts)
══════════════════════════════════════════════════════════════════════
{catalogue}

CONCEPT-EDGE GRAPH ({len(concept_edges)} edges — situational, not deductive)
══════════════════════════════════════════════════════════════════════
{edges_block}"""


def _build_user_prompt(*, user_message: str,
                        history_recap: str,
                        catalogue_block: str) -> str:
    return f"""USER QUESTION
══════════════════════════════════════════════════════════════════════
{user_message.strip()}

CHAT SO FAR (for context — your job is to plan retrieval for the LATEST
question, not to answer)
══════════════════════════════════════════════════════════════════════
{history_recap}

══════════════════════════════════════════════════════════════════════
{catalogue_block}

──────────────────────────────────────────────────────────────────────

Now: think briefly about which concept(s) the question genuinely fires
on. Then emit the JSON plan.
"""


def _format_history_recap(history: list[dict], cap: int = 6) -> str:
    if not history:
        return "(this is the first turn)"
    bits = []
    for h in history[-cap:]:
        role = h.get("role", "?")
        text = (h.get("text") or "").strip()
        if not text:
            continue
        bits.append(f"  [{role}] {text[:300]}{'…' if len(text) > 300 else ''}")
    return "\n".join(bits) if bits else "(no recent text)"


_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_LOOSE_JSON = re.compile(r"\{[\s\S]*\}")


def _extract_json(text: str) -> dict | None:
    m = _JSON_BLOCK.search(text)
    raw = m.group(1) if m else None
    if raw is None:
        m2 = _LOOSE_JSON.search(text)
        raw = m2.group(0) if m2 else None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception:
        try:
            return json.loads(raw.rsplit("}", 1)[0] + "}")
        except Exception:
            return None


def _fallback() -> dict:
    return {
        "selected_concept_ids": [],
        "bridge_concept_ids": [],
        "query_type": "uncategorized",
        "rationale": "(planner skipped — concept catalogue empty or planner failed; "
                      "retriever will fall back to flat cosine over axioms)",
        "fallback": True,
    }


async def plan_retrieval(*, user_message: str,
                          history: list[dict] | None = None,
                          concepts: list[dict] | None = None,
                          concept_edges: list[dict] | None = None,
                          ) -> dict:
    """Run Stage 1.

    Returns a dict with planner output. If the catalogue is empty or
    the LLM call fails, returns the fallback sentinel — caller is
    expected to fall back to flat-cosine retrieval in that case.
    """
    if concepts is None:
        concepts = cdb.list_concepts(limit=2000)
    if concept_edges is None:
        concept_edges = cdb.list_concept_edges(limit=10_000)
    if not concepts:
        return _fallback()

    valid_ids = {c["id"] for c in concepts}
    catalogue_block = _format_concept_catalogue(concepts, concept_edges)
    history_recap = _format_history_recap(history or [])

    user = _build_user_prompt(
        user_message=user_message,
        history_recap=history_recap,
        catalogue_block=catalogue_block,
    )

    try:
        text = await asyncio.to_thread(_call_planner_sync,
                                         PLANNER_SYS, user)
    except Exception:
        return _fallback()

    parsed = _extract_json(text)
    if not parsed:
        return _fallback()

    qt = (parsed.get("query_type") or "uncategorized").strip().lower()
    if qt not in CONCEPTS_PER_QUERY_TYPE:
        qt = "uncategorized"

    sel = [cid for cid in (parsed.get("selected_concept_ids") or [])
           if cid in valid_ids]
    bri = [cid for cid in (parsed.get("bridge_concept_ids") or [])
           if cid in valid_ids and cid not in sel]

    # Hard cap by query type so the retriever can't blow its budget
    # because the planner over-selected. Bridge cap likewise.
    sel = sel[:CONCEPTS_PER_QUERY_TYPE[qt]]
    bri = bri[:BRIDGE_CAP_PER_QUERY_TYPE[qt]]

    return {
        "selected_concept_ids": sel,
        "bridge_concept_ids": bri,
        "query_type": qt,
        "rationale": (parsed.get("rationale") or "").strip(),
        "fallback": False,
    }


def _call_planner_sync(system: str, user: str) -> str:
    """Sync wrapper around the streaming client. We could stream this
    too, but planner output is small (≤ 1.8k tokens) and the user gets
    nothing useful from watching it — the reasoner is what they want
    to see. So we run it as a single call and return the full text."""
    out: list[str] = []
    with _ac().messages.stream(
        model=ANTHROPIC_MODEL,
        max_tokens=PLANNER_MAX_TOKENS,
        temperature=0.1,
        system=system,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        for delta in stream.text_stream:
            out.append(delta)
    return "".join(out)
