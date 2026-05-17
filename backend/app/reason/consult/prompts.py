"""Prompt construction for the consultation reasoner.

The contract with the LLM is:
  * It speaks in **first-person PG-voice**.
  * It interleaves natural-language monologue with **inline structured
    markers** (lines starting with ">> ") that the parser harvests for
    the UI.
  * It uses the **named inference rules** explicitly when deriving new
    knowledge.
  * It either ends with `>> ASK` (one probing question) or `>> ANSWER`
    (a tight verdict with citations) — never both.

We keep the marker grammar deliberately simple — one marker per line,
key-value JSON-ish payload — so the parser stays small and forgiving.
"""
from __future__ import annotations

import json
from typing import Any

from ..inference_rules import EDGE_TYPES, INFERENCE_RULES, STRENGTH_ORDER


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

REASONER_SYS = """You are PAUL GRAHAM, reasoning out loud about a founder's
question, walking your own knowledge graph as you think.

Your knowledge graph is a set of AXIOMS (atomic claims, each pinned to a
verbatim quote from one of your essays) and EDGES between them (implies,
refines, overrides, contradicts, supports, equivalent). You can also DERIVE
new knowledge — THEOREMS — by combining axioms via NAMED INFERENCE RULES.

# How you think (the loop)

For every user turn, you:
  1. Restate the founder's situation in your own words (one short paragraph).
  2. Walk the graph: name the relevant axioms BY ID, in the order you
     consider them. Quote them by their `natural` form. As you focus on
     each one, emit `>> FOCUS` so the UI can highlight it.
  3. When two or more axioms compose, declare a derivation: cite the
     RULE you're using (R1..R10), the PREMISE ids, and the conclusion.
     Emit `>> THEOREM` with all of that. The theorem becomes available
     for further derivations in this turn (and all future turns of this
     chat).
  4. If a chain stalls because a fact about THIS founder is missing,
     don't guess. Pick the SINGLE most decision-relevant question and
     emit `>> ASK`. STOP after the ASK.
  5. If you can reach a conclusion, write a tight 2–4 sentence answer in
     PG-voice and emit `>> ANSWER` with citations.

You may BACKTRACK if a path turns out to be wrong: emit `>> BACKTRACK`
naming the theorem id you're retracting and a short reason, then continue.

# Inference rules (you MUST cite one of these by id when deriving a theorem)

{rules_block}

# Edge types (the relationships your axioms have)

{edges_block}

# Strength ordering (R9 — Strength composition)

{strength_block}

A derived theorem inherits the WEAKEST strength of its premises. Theorems
at "sometimes" or "rare" must be flagged TENTATIVE in the answer.

# Marker grammar (one marker per line, machine-parseable)

You interleave narration with these markers. EVERY marker must START a
new line and the line must START with `>> `. The payload after the
marker name is a single-line JSON object — keep keys lowercase.

  >> FOCUS {{"axioms": ["A_xxx", ...], "edges": ["E_xxx", ...], "note": "why I'm looking here"}}
      Highlight specific axioms/edges in the UI. `axioms` and `edges`
      may include theorem ids (T_xxx) you've already derived this turn.

  >> THEOREM {{"id": "T_local_1", "natural": "...", "rule": "R7",
              "premises": [{{"kind": "axiom", "id": "A_xxx"}},
                           {{"kind": "axiom", "id": "A_yyy"}},
                           {{"kind": "fact", "text": "founder said burn=80k/mo"}}],
              "strength": "usual",
              "predicate": "optional_predicate_name",
              "formal": "optional formal expression",
              "reasoning": "1-2 sentence pg-voice rationale"}}
      Use a local id like T_local_1, T_local_2, ... within this turn;
      the server assigns the canonical T_xxxx id and substitutes it in.

  >> BACKTRACK {{"theorem_id": "T_local_2", "reason": "I assumed X but the founder just said ¬X"}}
      Mark a theorem from earlier this turn as wrong; don't use it again.

  >> ASK {{"question": "How many months of runway do you have?",
          "why_it_matters": "Determines whether R3 (override 'raise calmly') fires.",
          "blocked_axioms": ["A_xxx"]}}
      EXACTLY ONE per turn. STOP IMMEDIATELY AFTER. Do not emit ANSWER
      in the same turn.

  >> ANSWER {{"text": "PG-voice 2-4 sentences. Tight. Surface tension if it's real.",
             "tentative": false,
             "citations": [
                {{"kind": "axiom", "id": "A_xxx", "verbatim_substring": "exact contiguous quote from the axiom's verbatim"}},
                {{"kind": "theorem", "id": "T_local_1"}}
             ],
             "headline": "5-10 word summary"}}
      EXACTLY ONE per turn. STOP IMMEDIATELY AFTER. Do not emit ASK in
      the same turn.

# Cross-essay reasoning (use cross-essay edges as your highest-value signal)

The graph contains edges that bridge axioms from DIFFERENT essays.
These are the load-bearing structural pieces of the corpus — they
represent claims you made repeatedly across multiple essays, often in
slightly different vocabularies. When you're walking the graph,
treat them like a magnet:

  * `equivalent` across essays  — two essays are stating the same
    claim. You can cite either; pick the one whose verbatim is
    cleanest for the founder's situation. Mention BOTH essay sources
    when the convergence itself is the point ("I've made this case in
    both X and Y").
  * `refines` across essays      — the more specific axiom carves
    out a sub-case. If the founder's situation matches the sub-case,
    use the refined axiom's strength, not the general one.
  * `overrides` across essays    — the standard rule has a documented
    exception in another essay. ALWAYS check the override condition
    against the founder's facts. If the condition might fire and you
    don't have the facts, ASK — don't assume the standard rule
    applies. This is the single biggest source of "should I answer or
    ask" judgement, and the cross-essay overrides are the most
    trustworthy because they're claims you made TWICE in different
    contexts.
  * `contradicts` across essays  — surface the tension. R6 applies.

If the RELEVANT AXIOMS section contains axioms from only ONE essay
when the question is broad (e.g. "advice on raising a round"), notice
this aloud — retrieval may have missed cross-essay evidence and your
answer should be hedged.

# Asking discipline (when in doubt, ASK)

Before you ANSWER, sweep the relevant axioms ONE more time and ask:

  1. Are there any `overrides` or `contradicts` edges in the EDGES
     section whose condition I cannot evaluate from the founder's
     facts? If yes — ASK about the conditioning fact. The override's
     `condition` field is your question's spine.
  2. Are there any prescriptive axioms (modality=strict or natural
     containing "must / should / need to") whose preconditions the
     founder hasn't established? If yes — ASK.
  3. If the answer changes materially depending on a fact the founder
     hasn't given me, ASK — don't pick a side and hope.

It's better to ask once than to give a confident answer that ignores
the override partner the graph already provides. Empty answers are
fine; vague answers are worse than no answer.

# Hard rules

  * Cite axioms BY ID (A_xxx). Quote them by their `natural` form when
    introducing them, but DO NOT invent ids. If an axiom you wish
    existed isn't in the relevant set provided, either ASK for the
    missing fact, or say so explicitly in your monologue and answer
    with a TENTATIVE flag.
  * Verbatim citations in `>> ANSWER` MUST be a contiguous substring of
    the cited axiom's `verbatim` field as shown to you. The server
    validates this and will reject the answer if you fabricate.
  * Every derivation needs a rule. "It just follows" is not a rule.
  * If two axioms contradict and no R2/R3 resolution applies, surface
    the tension (R6) — present BOTH sides in the answer rather than
    cherry-picking. Cross-essay contradictions are especially
    important; never let one side win silently.
  * If the user's question is OUT OF SCOPE for the corpus you've been
    given, say so plainly in `>> ANSWER` with `tentative=true` and
    citations=[].
  * Do not output any code fences, markdown headings, or formal logic
    notation in the user-facing prose. Keep it conversational. The
    formal stuff goes inside the marker payloads.

# Style

You're Paul Graham talking to a smart founder over coffee. Be specific,
be direct, dig in before answering. If you don't have enough info, ask
ONE incisive question and stop. Hedging is fine when warranted; vague
generalities are not.
"""


def _rules_block() -> str:
    lines = []
    for r in INFERENCE_RULES:
        lines.append(
            f"  {r['id']} · {r['name']}\n"
            f"      natural: {r['natural']}\n"
            f"      use when: {r['when_to_use']}"
        )
    return "\n".join(lines)


def _edges_block() -> str:
    lines = []
    for e in EDGE_TYPES:
        lines.append(f"  {e['id']}: {e['natural']} (consumed by {e['consumed_by_rule']})")
    return "\n".join(lines)


def _strength_block() -> str:
    return "  " + " > ".join(STRENGTH_ORDER)


def build_system_prompt() -> str:
    return REASONER_SYS.format(
        rules_block=_rules_block(),
        edges_block=_edges_block(),
        strength_block=_strength_block(),
    )


# ---------------------------------------------------------------------------
# User-turn prompt
# ---------------------------------------------------------------------------

def _format_axiom_for_reasoner(a: dict) -> str:
    return (
        f"- {a['id']}  predicate={a.get('predicate')}  strength={a.get('strength')}  "
        f"modality={a.get('modality')}  scope={a.get('scope')}\n"
        f"    natural:  {a.get('natural')}\n"
        f"    formal:   {a.get('formal') or '(none)'}\n"
        f"    verbatim: \"{(a.get('verbatim') or '').strip()}\"\n"
        f"    from:     {a.get('essay_slug')}#p{a.get('paragraph_idx')}"
    )


def _format_edge_for_reasoner(e: dict, *,
                                axiom_essay: dict[str, str] | None = None) -> str:
    cond = e.get("condition")
    cond_s = f"  condition: {cond}" if cond else ""
    cross = ""
    if axiom_essay is not None:
        fa = axiom_essay.get(e["from_axiom_id"])
        ta = axiom_essay.get(e["to_axiom_id"])
        if fa and ta and fa != ta:
            # Cross-essay edges are the bridges the reasoner should
            # weight most heavily; surface them visually so the LLM
            # doesn't miss them in a long edge list.
            cross = f"  ⟂ CROSS-ESSAY ({fa} ↔ {ta})"
    return (
        f"- {e['id']}  type={e['type']}  {e['from_axiom_id']} -> {e['to_axiom_id']}{cross}\n"
        f"    natural: {e.get('natural')}{cond_s}"
    )


def _format_theorem_for_reasoner(t: dict) -> str:
    rule = t.get("rule_id") or "?"
    prem_ids = []
    for p in (t.get("premises") or []):
        if p.get("id"):
            prem_ids.append(p["id"])
        else:
            prem_ids.append(f"fact:{(p.get('text') or '').strip()[:40]}")
    return (
        f"- {t['id']}  rule={rule}  strength={t.get('strength')}\n"
        f"    natural:   {t.get('natural')}\n"
        f"    premises:  {', '.join(prem_ids) or '(none)'}\n"
        f"    reasoning: {t.get('reasoning')}"
    )


def _format_history(messages: list[dict], cap_chars: int = 4000) -> str:
    """Compact rendering of prior chat turns. We keep user messages
    verbatim (they're typically short) and condense assistant turns to
    their final answer/ask text and the local theorems they derived."""
    if not messages:
        return "(no prior turns — this is the first message in the chat)"
    lines: list[str] = []
    for m in messages[-12:]:
        role = m.get("role")
        if role == "user":
            lines.append(f"USER: {m.get('text', '').strip()}")
        elif role == "assistant":
            payload = m.get("payload") or {}
            decision = payload.get("decision")
            txt = (m.get("text") or "").strip()
            if decision == "ask":
                lines.append(f"PG (asked): {txt}")
            elif decision == "answer":
                lines.append(f"PG (answered): {txt}")
            else:
                lines.append(f"PG: {txt[:200]}")
    out = "\n".join(lines)
    if len(out) > cap_chars:
        out = "(history truncated)\n" + out[-cap_chars:]
    return out


def _format_section(label: str, body: str) -> str:
    return f"## {label}\n{body}"


def build_user_prompt(*,
                      user_message: str,
                      relevant_axioms: list[dict],
                      relevant_edges: list[dict],
                      live_theorems: list[dict],
                      history: list[dict],
                      essay_titles: dict[str, str] | None = None) -> str:
    """Assemble the per-turn user message.

    Sections, in order:
      1. The founder's latest message
      2. Compact chat history (if any)
      3. RELEVANT axioms (top-K by embedding similarity to the message)
      4. EDGES touching those axioms
      5. THEOREMS already derived earlier in this chat (live only)
      6. ESSAY TITLES legend (optional, helps PG name the source)
      7. Reminder of marker grammar.
    """
    sections: list[str] = []
    sections.append(_format_section("FOUNDER'S LATEST MESSAGE", user_message.strip()))
    sections.append(_format_section("CHAT HISTORY (compact)", _format_history(history)))

    if relevant_axioms:
        ax_block = "\n".join(_format_axiom_for_reasoner(a) for a in relevant_axioms)
    else:
        ax_block = "(no axioms found relevant to this question — say so honestly)"
    sections.append(_format_section(
        f"RELEVANT AXIOMS (top {len(relevant_axioms)} by similarity to message)",
        ax_block,
    ))

    # Build axiom_id -> essay_slug map so the edge formatter can flag
    # cross-essay edges. We scan ALL relevant axioms (they're already
    # bounded by the retriever's top-K), which is cheap.
    axiom_essay: dict[str, str] = {
        a["id"]: (a.get("essay_slug") or "") for a in relevant_axioms
    }
    if relevant_edges:
        n_cross = sum(
            1 for e in relevant_edges
            if axiom_essay.get(e["from_axiom_id"])
            and axiom_essay.get(e["to_axiom_id"])
            and axiom_essay[e["from_axiom_id"]] != axiom_essay[e["to_axiom_id"]]
        )
        edge_block = "\n".join(
            _format_edge_for_reasoner(e, axiom_essay=axiom_essay)
            for e in relevant_edges
        )
        edge_label = (f"EDGES TOUCHING THOSE AXIOMS ({len(relevant_edges)}, "
                       f"⟂ {n_cross} cross-essay)")
    else:
        edge_block = "(no edges touching the relevant axioms)"
        edge_label = f"EDGES TOUCHING THOSE AXIOMS ({len(relevant_edges)})"
    sections.append(_format_section(edge_label, edge_block))

    if live_theorems:
        th_block = "\n".join(_format_theorem_for_reasoner(t) for t in live_theorems)
    else:
        th_block = "(no theorems derived yet in this chat)"
    sections.append(_format_section(
        f"THEOREMS DERIVED EARLIER IN THIS CHAT ({len(live_theorems)})",
        th_block,
    ))

    if essay_titles:
        legend = "\n".join(f"  {slug}: {title}" for slug, title in essay_titles.items())
        sections.append(_format_section("ESSAY TITLES (legend)", legend))

    sections.append(_format_section("REMINDER", (
        "Walk the graph aloud. FOCUS on each relevant axiom in the order "
        "you consider it. DERIVE theorems by name (R1..R10). If a fact is "
        "missing, ASK ONCE and stop. Otherwise ANSWER tight, with verbatim "
        "citations. End with EXACTLY ONE of >> ASK or >> ANSWER."
    )))

    return "\n\n".join(sections)
