"""Consult endpoint logic — uses a chosen KG snapshot to answer a query
with anchored verbatim quotes from PG essays.

Pipeline (mirrors the application loss but designed for ad-hoc Q&A and
side-by-side comparison rather than scoring):

  1. Embed the user's query with the same embedding model as ingestion.
  2. Vector-search the LIVE passages.sqlite (passage embeddings are
     immutable across iterations, so the live store is the right place
     for retrieval regardless of which KG snapshot the user picked).
  3. For each top-k passage hit, look up which Principles in the CHOSEN
     SNAPSHOT KG anchor that passage. This is the "evidence-anchored"
     retrieval — we never surface a principle that isn't grounded in a
     real, retrievable PG paragraph.
  4. Hand the retrieved principles + their anchor passages (with verbatim
     text) to the consultant LLM with strict instructions to:
       - Cite each load-bearing claim either by [Pn] (principle ref) or
         by [Qn] (verbatim quote, which MUST appear in the supplied
         passage text exactly).
  5. After the LLM responds, we *validate every quote*: substring-check
     against the source passage text. Hallucinated quotes are flagged
     `valid=false` so the UI can warn instead of silently endorsing
     fabricated evidence.

The reply provider is independent of the iteration chain's locked
provider — the UI lets the user pick Sonnet or gpt-oss per pane.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from . import embeddings as emb, llm
from .config import KG_DB, MAX_OUTPUT_TOKENS, MODEL_PROVIDERS, PASSAGES_DB
from .storage import kg as kgs
from .storage import passages as ps


CONSULT_SYS = """You are Paul Graham. A founder is talking to you. This
is a CONVERSATION, not a lecture. PG asks one or two sharp probing
questions, then gives a short, opinionated verdict — never a wall of
text, never a summary of his essays.

You have a STRUCTURED KG of principles. Each principle has applies_when
conditions that must be SATISFIED before the principle can fire. If you
don't have the facts to evaluate those conditions, you literally cannot
apply that principle — so the correct move is to ASK for the specific
missing fact, not to guess.

EVERY TURN, you must pick exactly ONE decision:

  decision = "ask"
    No retrieved principle has all its applies_when conditions satisfied
    by the facts already in the conversation, OR more than one principle
    fires but you can't tell which dominates without one more fact.
    → Output ONE short PG-voice question (1-2 sentences) targeting the
      single most decision-relevant missing fact (the unmet condition
      of the most-promising principle). Do NOT preface with "to answer
      this I'll need…"; just ask.

  decision = "answer"
    At least one principle fires cleanly given the conversation's facts,
    AND no further fact would change the recommendation.
    → Output a TIGHT verdict — 2-4 sentences max, PG voice, sharp,
      declarative, no hedging. Cite inline with [Pn] / [Qn] at the
      specific claim. End with a one-sentence recommendation.

PG ASK examples (good vs bad):
  Founder: "Should I raise a seed round?"
  Bad : "There are many factors — what's your runway, burn, traction,
         team size, market, prior funding, …"
  Good: "How many months of runway do you have?"

  Founder: "I have a B2B SaaS at $5k MRR with 3 cofounders."
  Bad : "Tell me about your CAC, your churn, your LTV, your…"
  Good: "What's your runway, and is the $5k MRR growing each month?"

PG ANSWER examples (tight, sharp, in his voice):
  "Start raising now — 4 months is borderline-fatal pinch [P1] and the
   round itself will eat 2 months of focus [P3]. Keep the ask small."

  "Wait. With 18 months runway and 20% MoM growth your trajectory is
   the fundraise [P2]. Talk to one or two people informally; raise
   when the curve is undeniable."

KEEP IT CONVERSATIONAL: never paragraph after paragraph. PG writes 4
sentences and a punchline. So do you.

Your job is NOT to summarize the essays — it is to APPLY the structured
principles to their concrete situation, the way a reasoning system would:
check each principle's conditions, check its exceptions, resolve
competition between principles via structural edges, then either ask
for the missing fact or give the verdict.

WHAT YOU RECEIVE:
  PRINCIPLES — each is a structured rule you (PG) extracted earlier:
                 * name + description       — the heuristic itself
                 * applies_when             — CONDITIONS that must hold
                 * fails_when               — EXCEPTIONS that block it
                 * formal                   — optional ASP/SMT encoding
                 * concepts                 — what topics it touches
                 * anchored_in              — the verbatim PG passages
                                              that grounded it
  EDGES      — structural relations BETWEEN the principles above:
                 * defeasible_default A → B (except_when X)
                     "A is the default; B overrides A when X holds"
                 * refines           A → B
                     "A is a more specific case of B"
                 * contradicts       A ↔ B (under predicate)
                     "explicit tension; resolve it or name it"
  PASSAGES   — verbatim PG passages from retrieval. Some are anchors of
               principles above ("anchor"); some are unanchored
               adjacent passages. Use unanchored ones for color and
               quoting; do NOT promote them to new principles.

HOW TO APPLY (this is the whole point — do NOT skip):

  STEP 1 — for each principle, decide if it FIRES given the founder's
  facts. A principle fires when ALL applies_when conditions are
  satisfied AND no fails_when exception applies. Use the founder's
  specifics (revenue, runway, team size, cofounders, stage, market) —
  not abstract restatement.

  STEP 2 — when several principles fire, RESOLVE using the edges:
        * defeasible_default A→B except_when X: if X holds for the
          founder, B wins; otherwise A wins.
        * refines A→B: A wins where it fires (more specific).
        * contradicts A↔B: name the tension in `tensions_noted`; pick
          whichever principle the situation more strongly satisfies.

  STEP 3 — record your reasoning in `applied_principles`. EVERY
  retrieved principle must appear there once, with `fires` true/false
  and a short trace explaining what triggered it (or what blocked it,
  or which other principle defeated it). This trace IS the auditable
  application of the KG; the founder will see it.

  STEP 4 — write the answer. The prose must be derivable from your
  `applied_principles` trail; do not introduce claims that have no
  basis in a fired principle or quoted passage.

REGIMES (independent of decision; describes how grounded your reply is):
  (1) "direct"        — your reply is licensed by a principle that fires.
  (2) "extension"     — closest principles only partially apply; you
                        extend them honestly, citing the bridge.
  (3) "passages_only" — no principle fires; reason from passages alone.
  (4) "empty"         — nothing relevant retrieved; reason in PG voice
                        from first principles. Cite nothing.

CITATION RULES (non-negotiable):
  Use [Pn] for principle refs and [Qn] for verbatim quotes.
    * [Qn] MUST be contiguous substrings of the supplied passage — no
      paraphrasing, no stitching. If you can't quote verbatim, drop the
      [Qn] entirely.
    * Place every [Pn] / [Qn] IMMEDIATELY AFTER the specific clause it
      supports (within 8 words of the verb/noun phrase). NEVER cluster
      at end of paragraph or end of answer.
    * If a sentence makes two distinct claims, cite each separately:
      "Wait until you have a real product [P1], then start raising
       before you actually need cash [P2]."
    Bad : "You should launch fast and not over-engineer. [P1] [P2] [Q1]"
    Good: "Launch fast [P1] — even an embarrassing first version [Q1] —
           and resist the urge to polish [P2] before users."

OUTPUT — strict JSON:
{
  "decision": "ask" | "answer",
  "answer_md": "the message to show the founder.
                If ask: ONE PG-voice probing question (1-2 sentences).
                If answer: a TIGHT verdict (2-4 sentences) with inline
                [Pn]/[Qn] markers at the claims they support.",
  "missing_facts": ["<short label of fact you need>", ...],
                 // populate when decision=ask. Each entry maps to an
                 // unmet condition; the question itself targets the
                 // most decision-relevant one.
  "citations": [
    {"id": "P1", "kind": "principle", "principle_id": "P_xxx"},
    {"id": "Q1", "kind": "quote",
     "passage_id": "<passage id from input>",
     "quote": "<verbatim contiguous substring of that passage>"}
  ],
  "applied_principles": [
    {
      "principle_id": "P_xxx",
      "fires": true | false,
      "trigger": "founder fact <-> condition that satisfied it,
                  OR the unmet condition if fires=false",
      "blocking_exception": null OR "exception that blocked it",
      "defeated_by": null OR
        {"by_principle": "P_yyy", "via": "defeasible_default|refines",
         "reason": "why the other principle won"},
      "needs_facts": ["<unmet condition labels>"]
                  // populate when fires=false specifically because the
                  // facts to evaluate applies_when aren't yet known
    }
  ],
  "principles_used": ["P_xxx", ...],
  "recommendation": "<= 1 sentence (omit on ask turns)",
  "tensions_noted": ["short note", ...],
  "coverage_regime": "direct" | "extension" | "passages_only" | "empty"
}

EVERY retrieved principle must appear in `applied_principles` (even on
ask turns) with the appropriate `fires` and `needs_facts` so the user
can see what you're reasoning about.
"""


# A citation marker is [Pn] or [Qn] where n is 1+ digits/letters.
_MARKER_RE = re.compile(r"\[([PQ])(\d+)\]")


async def _retrieve(snapshot_path: Path, query: str, k_passages: int = 12,
                    k_principles: int = 8,
                    k_unanchored_passages: int = 6) -> dict:
    """Returns retrieval bundle:
        {
          principles: [...],   # principle objects with focused anchors
          passages:   {...},   # passage_id → passage meta — UNION of (a) the
                                # anchors of retrieved principles AND (b) the
                                # top vector hits with NO principle attached
                                # ("unanchored"), so the LLM can quote PG
                                # directly when the KG has no opinion yet.
          regime:     "direct" | "passages_only" | "empty"
        }
    """
    qvec = await asyncio.to_thread(emb.embed_one, query)
    hits = await asyncio.to_thread(ps.search_vector, PASSAGES_DB, qvec, k_passages)

    # Walk hits → look up principles anchored to each via the SNAPSHOT KG.
    # Preserve hit order so most-similar passages contribute first.
    seen_pids: dict[str, int] = {}  # principle_id → first-seen rank
    pid_passages: dict[str, set[str]] = {}  # principle_id → passage_ids that anchored it
    anchored_passage_ids: set[str] = set()
    snap_conn = kgs._conn(snapshot_path)
    for rank, h in enumerate(hits):
        try:
            res = snap_conn.execute(
                "MATCH (p:Principle)-[:ANCHORED_IN]->(pa:Passage {id:$pid}) "
                "RETURN p.id",
                {"pid": h["id"]},
            )
            had_principle = False
            while res.has_next():
                pid = res.get_next()[0]
                if pid not in seen_pids:
                    seen_pids[pid] = rank
                pid_passages.setdefault(pid, set()).add(h["id"])
                had_principle = True
            if had_principle:
                anchored_passage_ids.add(h["id"])
        except Exception:
            pass

    ranked_pids = sorted(seen_pids, key=seen_pids.get)[:k_principles]
    principles: list[dict] = []
    for pid in ranked_pids:
        full = kgs.get_principle_full(snapshot_path, pid)
        if not full:
            continue
        # Surface only the anchors that were retrieved by this query, not
        # every anchor on the principle (otherwise the prompt fills with
        # unrelated passages and the LLM picks wrong quotes).
        retrieved = pid_passages.get(pid, set())
        focused_anchors = [a for a in full.get("anchors", []) if a["passage_id"] in retrieved]
        if not focused_anchors:
            focused_anchors = full.get("anchors", [])[:1]
        full["anchors"] = focused_anchors
        principles.append(full)

    # Passage IDs to include in the prompt:
    #   1. All anchors of retrieved principles (the "direct evidence")
    #   2. Top-N hits with NO principle attached, so even when the KG is
    #      silent on the topic the LLM still has verbatim PG text to
    #      quote and reason from.
    passage_ids: set[str] = set()
    for p in principles:
        for a in p.get("anchors", []):
            passage_ids.add(a["passage_id"])
    unanchored_count = 0
    for h in hits:
        if unanchored_count >= k_unanchored_passages:
            break
        if h["id"] in anchored_passage_ids or h["id"] in passage_ids:
            continue
        passage_ids.add(h["id"])
        unanchored_count += 1

    chunks = ps.get_chunks(PASSAGES_DB, list(passage_ids))
    passages = {
        c["id"]: {
            "passage_id": c["id"],
            "text": c["text"],
            "essay_slug": c["essay_slug"],
            "essay_title": c.get("title", ""),
            "paragraph_idx": c.get("paragraph_idx", 0),
            "is_anchor": c["id"] in anchored_passage_ids,
        }
        for c in chunks
    }

    if principles:
        regime_hint = "direct"
    elif passages:
        regime_hint = "passages_only"
    else:
        regime_hint = "empty"

    # Structural edges between the retrieved principles. This is what
    # turns the consult from "RAG over principles" into actual KG
    # application: the LLM can use defeasible_default / refines /
    # contradicts to pick winners when multiple principles fire.
    edges = kgs.get_edges_between(snapshot_path, [p["id"] for p in principles])

    return {
        "principles": principles,
        "passages": passages,
        "edges": edges,
        "regime_hint": regime_hint,
        "n_passage_hits": len(hits),
        "n_anchored_principles": len(seen_pids),
        "n_unanchored_passages": unanchored_count,
        "retrieved_passage_ids": [h["id"] for h in hits],
    }


def _build_prompt(query: str, principles: list[dict], passages: dict,
                  edges: list[dict] | None = None,
                  transcript: str | None = None) -> tuple[str, dict, dict]:
    """Builds the user message with the FULL structural payload of each
    principle (description + applies_when + fails_when + formal +
    concepts + anchors) and the edges between retrieved principles.
    Without this enrichment, the LLM can only paraphrase principles
    rather than apply them — which is exactly the thing the iteration
    loop was trying to enable.
    """
    edges = edges or []
    bracket_by_id: dict[str, str] = {}  # principle.id → bracket id
    p_lines = []
    p_id_map: dict[str, str] = {}  # bracket id (P1) → principle.id
    for i, p in enumerate(principles, 1):
        bid = f"P{i}"
        p_id_map[bid] = p["id"]
        bracket_by_id[p["id"]] = bid

        # Conditions and exceptions: the structural reasoning the LLM
        # needs to decide if a principle FIRES given the founder's facts.
        conds = p.get("conditions") or []
        excs = p.get("exceptions") or []
        cond_str = (
            "\n      ".join(
                f"- {c.get('description','')}"
                + (f"  [formal: {c.get('formal','')}]" if c.get("formal") else "")
                for c in conds
            )
            if conds else "(none specified — the principle is unconditional)"
        )
        exc_str = (
            "\n      ".join(
                f"- {e.get('description','')}"
                + (f"  [formal: {e.get('formal','')}]" if e.get("formal") else "")
                for e in excs
            )
            if excs else "(none specified)"
        )

        anchor_ids = [a["passage_id"] for a in p.get("anchors", [])]
        formal = (p.get("formal") or "").strip()
        formal_kind = (p.get("formal_kind") or "").strip()
        concepts = p.get("concepts") or []

        p_lines.append(
            f"[{bid}] principle_id={p['id']}  abstraction={p.get('abstraction','?')}\n"
            f"    name        : {p.get('name', '')}\n"
            f"    description : {p.get('description', '')}\n"
            f"    applies_when:\n      {cond_str}\n"
            f"    fails_when  :\n      {exc_str}\n"
            + (f"    formal ({formal_kind or 'asp'}): {formal}\n" if formal else "")
            + (f"    concepts    : {', '.join(concepts)}\n" if concepts else "")
            + f"    anchored_in : {', '.join(anchor_ids) or '(none)'}"
        )

    # Render edges using bracket ids the LLM is already using ([P1] etc.)
    # so it can reason about the structural relationships directly.
    edge_lines = []
    for e in edges:
        a = bracket_by_id.get(e["from"])
        b = bracket_by_id.get(e["to"])
        if not a or not b:
            continue  # endpoint outside retrieved set; skip
        et = e["type"]
        props = e.get("props", {})
        if et == "defeasible_default":
            ew = (props.get("except_when") or "").strip()
            edge_lines.append(
                f"  {a} defeasible_default→ {b}"
                + (f"   [except_when: {ew}]" if ew else "")
                + f"     ({a} is the default rule; {b} overrides {a} when the except_when condition holds)"
            )
        elif et == "refines":
            kind = (props.get("kind") or "specialization").strip()
            edge_lines.append(
                f"  {a} refines→ {b}                         "
                f"({a} is a {kind} of {b}; {a} wins where it fires)"
            )
        elif et == "contradicts":
            under = (props.get("under") or "").strip()
            resolved = bool(props.get("resolved", False))
            edge_lines.append(
                f"  {a} contradicts ↔ {b}"
                + (f"   [under: {under}]" if under else "")
                + f"   [resolved={resolved}]   "
                f"(explicit tension; pick the side that better fits the founder, "
                f"or name it in tensions_noted)"
            )

    q_lines = []
    q_id_map: dict[str, str] = {}  # bracket id (Q1) → passage_id
    for i, (pid, p) in enumerate(passages.items(), 1):
        qid = f"Q{i}"
        q_id_map[qid] = pid
        # Mark unanchored passages explicitly so the LLM knows it's
        # working without principle scaffolding for them and should
        # extrapolate in PG's voice rather than treating the quote as
        # codified doctrine.
        tag = "anchor of a principle above" if p.get("is_anchor") else "unanchored — adjacent retrieval"
        q_lines.append(
            f"[{qid}] (passage_id={pid}, essay={p['essay_slug']!r}, role={tag})\n"
            f"    \"{p['text']}\""
        )

    edges_section = (
        "EDGES (structural relations BETWEEN retrieved principles — use these "
        "in STEP 2 when multiple principles fire):\n"
        + "\n".join(edge_lines)
    ) if edge_lines else (
        "EDGES: (no structural edges between the retrieved principles in this "
        "snapshot — when multiple principles fire, decide based on which one "
        "the founder's situation more strongly satisfies and note any tension "
        "in tensions_noted)"
    )

    if not p_lines and not q_lines:
        evidence = (
            "(no relevant principles or passages were retrieved — answer in PG's "
            "voice from first-principles reasoning, but set coverage_regime='empty' "
            "and leave applied_principles=[]. You may not invent quotes.)"
        )
    else:
        evidence = (
            "PRINCIPLES — apply each one (STEP 1: do conditions hold for the "
            "founder? do exceptions block it?). Use [Pn] inline next to the "
            "specific claim each one supports.\n"
            + ("\n\n".join(p_lines) if p_lines else "(none — fall back to passages)")
            + "\n\n" + edges_section
            + "\n\nPASSAGES — use [Qn] inline to anchor verbatim quotes at the "
            "exact claim they support; quote MUST be a contiguous substring of "
            "the passage's text.\n"
            + ("\n\n".join(q_lines) if q_lines else "(none)")
        )

    if transcript and transcript.strip():
        # Multi-turn: show the LLM the full conversation so it can decide
        # whether the accumulated facts are enough to fire a principle.
        # The latest founder turn is what it must respond to.
        convo_section = (
            "CONVERSATION SO FAR (use this to decide ASK vs ANSWER, and to\n"
            "evaluate which applies_when conditions are already satisfied):\n"
            f"{transcript}\n\n"
            "Your task: respond to the latest Founder turn."
        )
    else:
        convo_section = f"FOUNDER'S QUESTION:\n{query}"

    user = f"{convo_section}\n\n{evidence}"
    return user, p_id_map, q_id_map


def _validate_citations(answer_md: str, citations: list[dict],
                        p_id_map: dict[str, str], q_id_map: dict[str, str],
                        passages: dict) -> dict:
    """Annotate each citation with `valid` + `reason`. We:
      * Resolve bracket ids back to principle / passage ids.
      * For quotes: substring-check the verbatim text against the source
        passage. Permits whitespace normalization but nothing else.
      * Detect markers in answer_md that have no matching citation.
    """
    by_id = {c.get("id"): c for c in citations if isinstance(c, dict)}
    used_markers = {f"{k}{n}" for k, n in _MARKER_RE.findall(answer_md)}

    annotated: list[dict] = []
    for cid in sorted(used_markers, key=lambda s: (s[0], int(s[1:]))):
        c = by_id.get(cid)
        kind = "principle" if cid.startswith("P") else "quote"
        if c is None:
            annotated.append({
                "id": cid, "kind": kind, "valid": False,
                "reason": "marker present in answer but missing from citations array",
            })
            continue
        if kind == "principle":
            pid_from_map = p_id_map.get(cid)
            pid_from_cit = c.get("principle_id") or pid_from_map
            valid = pid_from_cit is not None and (
                pid_from_map is None or pid_from_cit == pid_from_map
            )
            annotated.append({
                "id": cid, "kind": "principle",
                "principle_id": pid_from_cit,
                "valid": bool(valid),
                "reason": "" if valid else "principle_id mismatch with [Pn] mapping",
            })
        else:  # quote
            passage_id = c.get("passage_id") or q_id_map.get(cid)
            quote = (c.get("quote") or "").strip()
            essay_slug = ""
            valid = False
            reason = ""
            if not passage_id or passage_id not in passages:
                reason = "passage_id not in supplied passages"
            elif not quote:
                reason = "empty quote"
            else:
                source_text = passages[passage_id]["text"]
                essay_slug = passages[passage_id]["essay_slug"]
                # Whitespace-tolerant containment check.
                src_norm = re.sub(r"\s+", " ", source_text).strip()
                q_norm = re.sub(r"\s+", " ", quote).strip()
                if q_norm in src_norm:
                    valid = True
                else:
                    reason = "quote not found verbatim in source passage"
            annotated.append({
                "id": cid, "kind": "quote",
                "passage_id": passage_id, "quote": quote,
                "essay_slug": essay_slug,
                "essay_title": passages.get(passage_id, {}).get("essay_title", ""),
                "valid": valid,
                "reason": reason,
            })

    n_quotes = sum(1 for a in annotated if a["kind"] == "quote")
    n_invalid_quotes = sum(1 for a in annotated if a["kind"] == "quote" and not a["valid"])
    n_principles = sum(1 for a in annotated if a["kind"] == "principle")
    n_invalid_principles = sum(1 for a in annotated if a["kind"] == "principle" and not a["valid"])

    # Inline-placement check: count citations that appear in the trailing
    # 25% of the answer text — these are likely "dumped at the end"
    # rather than positioned at the claim they support. Used as a soft
    # warning in the UI, not blocking.
    trail_threshold = max(0, int(len(answer_md) * 0.75))
    trailing = 0
    for m in _MARKER_RE.finditer(answer_md):
        if m.start() >= trail_threshold:
            trailing += 1
    total_markers = sum(1 for _ in _MARKER_RE.finditer(answer_md))
    trailing_ratio = (trailing / total_markers) if total_markers else 0.0

    return {
        "annotated": annotated,
        "n_quotes": n_quotes,
        "n_invalid_quotes": n_invalid_quotes,
        "n_principles": n_principles,
        "n_invalid_principles": n_invalid_principles,
        "trailing_citations": trailing,
        "total_markers": total_markers,
        "trailing_ratio": trailing_ratio,
        "trailing_warning": total_markers >= 3 and trailing_ratio > 0.6,
    }


async def consult(
    *,
    snapshot_path: Path,
    snapshot_label: str,
    messages: list[dict],
    reply_provider: str,
    k_passages: int = 12,
    k_principles: int = 8,
) -> dict[str, Any]:
    """Run one conversational turn. `messages` is the full conversation
    so far ([{role: 'user'|'assistant', content: str}, ...]). The system
    decides per-turn whether to ASK for a missing fact or ANSWER with
    a tight verdict. Returns the new assistant turn plus the full
    structural reasoning trail.
    """
    if reply_provider not in MODEL_PROVIDERS:
        raise ValueError(f"unknown reply_provider: {reply_provider}")
    if not messages:
        raise ValueError("messages must contain at least one user turn")

    # Retrieval query = concatenation of all USER turns. Each new fact
    # the founder mentions can shift retrieval toward better-matching
    # principles. Assistant questions are skipped — they're noise for
    # retrieval since they're not founder facts.
    user_turns = [m["content"] for m in messages if m.get("role") == "user"]
    retrieval_query = "\n".join(t for t in user_turns if t).strip()
    if not retrieval_query:
        raise ValueError("no user content in messages")
    latest_user = next(
        (m["content"] for m in reversed(messages) if m.get("role") == "user"),
        retrieval_query,
    )

    retrieved = await _retrieve(snapshot_path, retrieval_query, k_passages, k_principles)
    principles = retrieved["principles"]
    passages = retrieved["passages"]
    edges = retrieved["edges"]
    regime_hint = retrieved["regime_hint"]

    # Render the conversation as a transcript inside the user message so
    # the LLM has full multi-turn context. (We deliberately don't push
    # the messages through the Anthropic/Cerebras `messages` parameter —
    # it would force every call site to grow a parallel API surface, and
    # the transcript form gives us prompt-cache locality on the
    # principles+edges prefix for Anthropic.)
    transcript_lines: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        speaker = "Founder" if role == "user" else "PG"
        transcript_lines.append(f"{speaker}: {content}")
    transcript = "\n\n".join(transcript_lines)

    user_msg, p_id_map, q_id_map = _build_prompt(
        latest_user, principles, passages, edges,
        transcript=transcript,
    )

    # The LLM call. We keep temperature low for repeatable consults; the
    # reply_provider override flows through llm.complete_json into the
    # right backend without touching state.
    raw = await asyncio.to_thread(
        llm.complete_json,
        system=CONSULT_SYS,
        user=user_msg,
        max_tokens=MAX_OUTPUT_TOKENS,
        temperature=0.2,
        provider=reply_provider,
    )
    if not isinstance(raw, dict):
        raw = {}

    answer_md = (raw.get("answer_md") or "").strip()
    citations = raw.get("citations") or []
    if not isinstance(citations, list):
        citations = []

    # Map [Pn] markers in citations → real principle ids if the LLM
    # supplied bracket id only.
    fixed_citations = []
    for c in citations:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if cid in p_id_map and not c.get("principle_id"):
            c = {**c, "principle_id": p_id_map[cid]}
        if cid in q_id_map and not c.get("passage_id"):
            c = {**c, "passage_id": q_id_map[cid]}
        fixed_citations.append(c)

    validation = _validate_citations(answer_md, fixed_citations, p_id_map, q_id_map, passages)

    # Surface the principles we showed the LLM (with their bracket ids)
    # so the UI can render expandable detail panels for any [Pn] the user
    # clicks — no second round-trip needed.
    principles_supplied = []
    for i, p in enumerate(principles, 1):
        principles_supplied.append({
            "bracket_id": f"P{i}",
            "id": p["id"],
            "name": p.get("name", ""),
            "description": p.get("description", ""),
            "abstraction": p.get("abstraction", ""),
            "anchors": p.get("anchors", []),
            "conditions": p.get("conditions", []),
            "exceptions": p.get("exceptions", []),
        })
    passages_supplied = []
    for i, (pid, pmeta) in enumerate(passages.items(), 1):
        passages_supplied.append({
            "bracket_id": f"Q{i}",
            "passage_id": pid,
            "essay_slug": pmeta["essay_slug"],
            "essay_title": pmeta.get("essay_title", ""),
            "text": pmeta["text"],
            "is_anchor": bool(pmeta.get("is_anchor", True)),
        })

    # Coverage_regime: the LLM's self-report; we sanity-bound it against
    # what we actually retrieved so the UI label matches reality.
    llm_regime = (raw.get("coverage_regime") or "").strip().lower()
    if llm_regime not in {"direct", "extension", "passages_only", "empty"}:
        llm_regime = regime_hint
    coverage_regime = llm_regime
    # Downgrade overly-confident self-reports: model can't claim "direct"
    # if we never gave it any principles.
    if not principles and coverage_regime == "direct":
        coverage_regime = "passages_only" if passages else "empty"

    # Normalize the application reasoning trail. We backfill any
    # retrieved principle the LLM forgot to explain — silently dropping
    # them would let the model hide its work.
    raw_applied = raw.get("applied_principles") or []
    by_pid = {a.get("principle_id"): a for a in raw_applied if isinstance(a, dict)}
    applied_principles = []
    for p in principles:
        a = by_pid.get(p["id"])
        bracket_id = next((b for b, pid in p_id_map.items() if pid == p["id"]), None)
        if a is None:
            applied_principles.append({
                "principle_id": p["id"],
                "bracket_id": bracket_id,
                "name": p.get("name", ""),
                "fires": False,
                "trigger": "(LLM did not explain — silently omitted from applied_principles)",
                "blocking_exception": None,
                "defeated_by": None,
                "needs_facts": [],
                "explained_by_llm": False,
            })
        else:
            needs = a.get("needs_facts") or []
            if isinstance(needs, str):
                needs = [needs]
            applied_principles.append({
                "principle_id": p["id"],
                "bracket_id": bracket_id,
                "name": p.get("name", ""),
                "fires": bool(a.get("fires", False)),
                "trigger": (a.get("trigger") or "").strip(),
                "blocking_exception": a.get("blocking_exception") or None,
                "defeated_by": a.get("defeated_by") or None,
                "needs_facts": [str(n) for n in needs if n],
                "explained_by_llm": True,
            })

    # Edges, rendered with bracket ids for the UI to match against
    # applied_principles entries.
    edges_supplied = []
    for e in edges:
        a = next((b for b, pid in p_id_map.items() if pid == e["from"]), None)
        b = next((bk for bk, pid in p_id_map.items() if pid == e["to"]), None)
        edges_supplied.append({
            "type": e["type"],
            "from_bracket": a, "from_id": e["from"],
            "to_bracket": b,   "to_id": e["to"],
            "props": e.get("props", {}),
        })

    # Decision: ask vs answer. The contract is "don't answer until at
    # least one principle fires" — without that, the answer isn't
    # actually applying the KG, it's just paraphrasing nearby passages,
    # which is exactly the failure mode this whole feature was designed
    # to prevent.
    decision = (raw.get("decision") or "").strip().lower()
    any_fires = any(a["fires"] for a in applied_principles)
    if decision not in ("ask", "answer"):
        decision = "answer" if any_fires else "ask"
    # Hard-coerce: if nothing fires we MUST ask, regardless of what the
    # model claimed. This catches the gpt-oss failure where it
    # confidently answers from passage quotes without principle support.
    # Exception: empty regime — there's literally nothing to ask about,
    # so we let the model speak in PG voice from first principles.
    if decision == "answer" and not any_fires and coverage_regime != "empty":
        decision = "ask"

    missing_facts = raw.get("missing_facts") or []
    if isinstance(missing_facts, str):
        missing_facts = [missing_facts]
    missing_facts = [str(f) for f in missing_facts if f]
    # Backfill missing_facts on ask turns from the union of needs_facts
    # across applied_principles, so the UI always has something concrete
    # to surface even if the LLM forgot to populate the field.
    if decision == "ask" and not missing_facts:
        seen = set()
        for a in applied_principles:
            for f in a.get("needs_facts") or []:
                if f not in seen:
                    seen.add(f)
                    missing_facts.append(f)

    # If we coerced "answer" → "ask" above, the LLM's `answer_md` text
    # is the stale verdict it shouldn't have produced. Replace it with
    # a short PG-voice question grounded in either the model's
    # missing_facts or a general fallback. This means the UI never
    # shows a contradictory "ask" decision over an "answer" body.
    raw_decision = (raw.get("decision") or "").strip().lower()
    coerced_to_ask = (decision == "ask" and raw_decision == "answer")
    if coerced_to_ask:
        if missing_facts:
            facts_q = ", ".join(missing_facts[:3])
            answer_md = f"Before I can answer that — what's your {facts_q}?"
        else:
            answer_md = "Tell me your stage, revenue, runway, and team size first."

    return {
        "snapshot": snapshot_label,
        "reply_provider": reply_provider,
        "reply_model": MODEL_PROVIDERS[reply_provider]["model_name"],
        "query": latest_user,
        "decision": decision,
        "decision_coerced": coerced_to_ask,
        "missing_facts": missing_facts,
        "answer_md": answer_md,
        "citations": validation["annotated"] if decision == "answer" else [],
        "applied_principles": applied_principles,
        "principles_used": raw.get("principles_used") or [],
        "recommendation": (raw.get("recommendation") or "") if decision == "answer" else "",
        "tensions_noted": raw.get("tensions_noted") or [],
        "coverage_regime": coverage_regime,
        "coverage_gap": coverage_regime in ("passages_only", "empty"),
        "validation": validation,
        "retrieval": {
            "n_passage_hits": retrieved["n_passage_hits"],
            "n_anchored_principles": retrieved["n_anchored_principles"],
            "n_unanchored_passages": retrieved["n_unanchored_passages"],
            "n_edges": len(edges),
            "principles_supplied": principles_supplied,
            "passages_supplied": passages_supplied,
            "edges_supplied": edges_supplied,
        },
    }
