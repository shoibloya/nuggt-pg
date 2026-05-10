"""Live, approval-based extraction.

Per session, we walk the essay's passages one at a time. For each
passage Sonnet is asked to:

  1) think aloud about what underlying knowledge the passage encodes
     (this is streamed token-by-token so the user sees PG-style
     reasoning happen live);

  2) propose a SHORT, structured list of:
       * axioms (atomic claims, with verbatim quote + extractor reason)
       * edges to existing axioms (refines / overrides / contradicts /
         supports / equivalent — implies is reserved for explicit
         conditional axioms)
       * predicate definitions (when a NEW predicate is needed)

Each proposal is written to the action queue as `pending`. If the
session's mode is `auto`, the extractor immediately commits them; if
`manual`, the loop blocks on the user's approve/reject decisions
before moving to the next passage. The user can flip mode mid-flight
and the loop adapts on the next passage boundary.

Streaming uses a per-session asyncio.Queue. The HTTP SSE handler
subscribes to that queue. Events are ALSO persisted to the DB so a
reconnect can replay history.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import anthropic

from ..config import ANTHROPIC_MODEL, ESSAYS_DIR, MAX_OUTPUT_TOKENS
from ..ingest import parse_essay, chunk_essay
from .. import embeddings as emb
from . import db
from .inference_rules import (
    EDGE_TYPES, INFERENCE_RULES, MODALITIES, SCOPES, STRENGTH_ORDER,
)


# ---------------------------------------------------------------------------
# Semantic ranking — top-K axioms / predicates most relevant to a passage.
# Uses the same OpenAI embedding model + cache as the rest of the codebase.
# Brute-force cosine over a few hundred items is plenty fast at this scale
# (~ms per call once cached); we only switch to a vector index when the
# graph crosses thousands of nodes.
# ---------------------------------------------------------------------------

def _axiom_embed_text(a: dict) -> str:
    """The text we feed to the embedder for an axiom — predicate +
    natural-language statement. Keeps the embedding focused on what the
    axiom MEANS, not which essay it came from."""
    return f"{a.get('predicate','')}: {a.get('natural','')}".strip()


def _predicate_embed_text(p: dict) -> str:
    return f"{p.get('name','')}: {p.get('description','')}".strip()


def _rank_by_similarity(passage_text: str, items: list[dict],
                         text_fn, top_k: int) -> list[tuple[dict, float]]:
    """Rank `items` by cosine similarity of `text_fn(item)` to passage.

    Embeddings are batched in one call (cache-aware, so warm runs cost
    almost nothing). Returns up to top_k (item, score) pairs sorted by
    score descending. Falls back to recency order if embedding fails.
    """
    if not items:
        return []
    passage_text = (passage_text or "").strip()
    if not passage_text:
        return [(it, 0.0) for it in items[:top_k]]
    try:
        all_texts = [passage_text] + [text_fn(it) for it in items]
        vecs = emb.embed_batch(all_texts)
        if len(vecs) < 1:
            raise RuntimeError("empty embedding result")
        q = vecs[0]
        scored = [
            (items[i], emb.cosine(q, vecs[i + 1]))
            for i in range(len(items))
        ]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]
    except Exception:
        # Embedding outage — degrade gracefully to "most recent first".
        return [(it, 0.0) for it in items[:top_k]]


# ---------------------------------------------------------------------------
# Per-session in-memory bus. The HTTP SSE endpoint subscribes to one of
# these queues; the extractor task publishes onto it. Persisted events
# in the DB cover the case where a client reconnects mid-session.
# ---------------------------------------------------------------------------

_buses: dict[str, list[asyncio.Queue]] = defaultdict(list)
_running_tasks: dict[str, asyncio.Task] = {}


def subscribe(session_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=1024)
    _buses[session_id].append(q)
    return q


def unsubscribe(session_id: str, q: asyncio.Queue) -> None:
    if session_id in _buses and q in _buses[session_id]:
        _buses[session_id].remove(q)


async def emit(session_id: str, type: str, payload: dict) -> None:
    """Publish to all live subscribers AND persist to the DB.

    Persistence guarantees the event survives client reconnects; live
    publish keeps the UI responsive without polling.
    """
    db.append_event(session_id, type, payload)
    for q in list(_buses.get(session_id, [])):
        try:
            q.put_nowait({"type": type, "payload": payload, "ts": time.time()})
        except asyncio.QueueFull:
            # Slow subscriber — drop, don't block the producer.
            pass


# ---------------------------------------------------------------------------
# LLM streaming (Anthropic, Sonnet only — no provider switching here)
# ---------------------------------------------------------------------------

_anthropic: anthropic.Anthropic | None = None


def _ac() -> anthropic.Anthropic:
    global _anthropic
    if _anthropic is None:
        _anthropic = anthropic.Anthropic()
    return _anthropic


async def _stream_extract(session_id: str, system: str, user: str,
                           max_tokens: int = 16000) -> str:
    """Run a streaming Sonnet call. As tokens arrive, emit `thought`
    events with the delta so the UI can render PG-voice narration in
    real time. Returns the full text at the end for parsing."""
    parts: list[str] = []

    def _do_stream() -> str:
        out: list[str] = []
        with _ac().messages.stream(
            model=ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            temperature=0.2,
            system=system,
            messages=[{"role": "user", "content": user}],
        ) as stream:
            for delta in stream.text_stream:
                out.append(delta)
                # Push delta to the bus synchronously via a thread-safe
                # mechanism. We use asyncio.run_coroutine_threadsafe
                # against the current loop captured outside.
                _push_delta(session_id, delta)
        return "".join(out)

    loop = asyncio.get_running_loop()
    # Stash loop on a module-global so the sync stream thread can post
    # back. Doing this once per stream is fine; it's the loop binding
    # for that thread's lifetime.
    global _push_loop
    _push_loop = loop
    text = await asyncio.to_thread(_do_stream)
    return text


_push_loop: asyncio.AbstractEventLoop | None = None


def _push_delta(session_id: str, delta: str) -> None:
    """Schedule an emit for a streaming token from the worker thread."""
    if _push_loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(
            emit(session_id, "thought_delta", {"text": delta}),
            _push_loop,
        )
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

EXTRACTOR_SYS = """You are the EXTRACTOR for a Paul-Graham knowledge graph.
Your job: read ONE passage at a time and surface the ATOMIC axioms it
encodes, plus their RELATIONSHIPS to axioms that already exist in the
graph. The graph will later be walked by a reasoner that uses a small
set of NAMED inference rules — your job is to give that reasoner clean,
typed, traceable building blocks.

THINKING (the prose you stream first):
  Talk aloud, in first person. Walk through what the passage is
  actually claiming, what's surface-level vs underlying, where it
  refines or contradicts something already in the graph, and which
  predicates apply. Be PG-honest: if a passage is a rhetorical aside or
  doesn't encode a real claim, say so and propose nothing.

OUTPUT (after the prose, on its own line, machine-parseable):
  A single JSON object inside a ```json fenced block, with this shape:

  {
    "decision": "extract" | "skip",
    "skip_reason": "...",                 // when decision=skip
    "axioms": [
      {
        "predicate": "snake_case_name",   // pick from existing if a fit
        "natural": "PG-voice short sentence stating the claim",
        "formal": "low_runway(S, M) ∧ M ≤ 6 → must_raise_now(S)",
        "verbatim": "exact contiguous quote from the passage",
        "strength": "near-universal|strong|usual|sometimes|rare",
        "modality": "default|strict|contingent",
        "scope": "universal|generic|specific",
        "frame": "PG-voice rephrasing (1 short sentence, the way he'd say it)",
        "extractor_reason": "WHY this passage encodes this axiom in 1-2 sentences",
        "is_new_predicate": true|false,
        "predicate_definition": "if is_new_predicate=true, define the predicate (1 sentence + arity)"
      }
    ],
    "edges": [
      {
        "type": "implies|refines|overrides|contradicts|supports|equivalent",
        "from": "axiom-id-from-this-passage OR existing axiom id",
        "to":   "axiom-id-from-this-passage OR existing axiom id",
        "natural": "1 sentence describing the relationship",
        "condition": "for overrides only: condition under which override fires",
        "strength": "entails|strongly-supports|weakly-supports|contradicts",
        "extractor_reason": "WHY this edge holds"
      }
    ]
  }

  When referring to an axiom you just proposed in THIS turn, use its
  position-based id like "this:0", "this:1". When referring to an
  existing axiom, use its real id (e.g. A_abcdef0123).

RULES OF THE GAME:
  * verbatim MUST be a contiguous substring of the passage. Anything
    paraphrased belongs in `natural`, not `verbatim`.
  * Predicates: prefer reusing one from the EXISTING PREDICATES list.
    Only mint a new predicate when none fit; when you do, set
    is_new_predicate=true and define it.
  * Edges: only propose edges where you can name the existing target by
    id from the EXISTING AXIOMS list, OR the target is another axiom
    you're proposing this turn (use this:N).
  * Granularity: prefer 1–4 axioms per passage. If you'd propose more
    than 6, you're being too granular; merge.
  * Skip pure narrative, transitions, and rhetorical asides. Quality
    over quantity.
  * EVERY axiom you propose must have a reason a curator can audit.
    "PG says X" is not a reason; "this passage names a contingent rule
    of the form A→B; here's how it fits the existing axiom A_xxx" is.
"""


def _format_axiom_block(a: dict, score: float | None = None) -> str:
    score_tag = f"  [sim={score:.2f}]" if score is not None else ""
    return (
        f"- {a['id']}  predicate={a['predicate']}  strength={a['strength']}  "
        f"modality={a['modality']}{score_tag}\n"
        f"    natural: {a['natural']}\n"
        f"    formal:  {a.get('formal') or '(none)'}\n"
        f"    from:    {a['essay_slug']}#p{a['paragraph_idx']}"
    )


def _format_predicate_block(p: dict, score: float | None = None) -> str:
    score_tag = f"  [sim={score:.2f}]" if score is not None else ""
    return f"- {p['name']}/{p['arity']}{score_tag}: {p['description']}"


def _format_existing_axioms(rows: list[dict], cap: int = 30) -> str:
    if not rows:
        return "(graph is empty — no existing axioms yet)"
    lines = [_format_axiom_block(a) for a in rows[:cap]]
    if len(rows) > cap:
        lines.append(f"... and {len(rows) - cap} more (omitted for brevity)")
    return "\n".join(lines)


def _format_existing_predicates(rows: list[dict], cap: int = 40) -> str:
    if not rows:
        return "(no predicates yet — every predicate you use will be new)"
    lines = [_format_predicate_block(p) for p in rows[:cap]]
    if len(rows) > cap:
        lines.append(f"... and {len(rows) - cap} more (omitted)")
    return "\n".join(lines)


def _build_user_prompt(*, passage: dict, existing_axioms: list[dict],
                        existing_predicates: list[dict]) -> str:
    """Build the extractor's user message.

    The big change vs. the dumb-dump version: the existing axioms and
    predicates are partitioned into RELEVANT (top-K by embedding
    similarity to this passage) and BACKGROUND (the rest, capped). The
    LLM is told explicitly to PREFER the relevant set when proposing
    reuses or cross-essay edges. This is what bumps cross-essay edges
    above ~16% and predicate reuse above ~15% from the baseline.
    """
    rules_blurb = "\n".join(
        f"  {r['id']} · {r['name']}: {r['natural']}"
        for r in INFERENCE_RULES
    )
    edge_blurb = "\n".join(
        f"  {e['id']}: {e['natural']} (consumed by {e['consumed_by_rule']})"
        for e in EDGE_TYPES
    )

    # Semantic top-K. Sized so the relevant block stays well under the
    # context budget even with hundreds of axioms in the graph: 25
    # axioms × ~120 tokens each ≈ 3k tokens; 20 predicates × ~30 tokens
    # ≈ 600 tokens. The "background" tail is small and just there to
    # keep awareness wide.
    ranked_axioms = _rank_by_similarity(
        passage["text"], existing_axioms, _axiom_embed_text, top_k=25,
    )
    ranked_predicates = _rank_by_similarity(
        passage["text"], existing_predicates, _predicate_embed_text, top_k=20,
    )
    relevant_axiom_ids = {a["id"] for a, _ in ranked_axioms}
    relevant_pred_names = {p["name"] for p, _ in ranked_predicates}
    background_axioms = [a for a in existing_axioms if a["id"] not in relevant_axiom_ids]
    background_predicates = [p for p in existing_predicates if p["name"] not in relevant_pred_names]

    relevant_axioms_block = (
        "\n".join(_format_axiom_block(a, s) for a, s in ranked_axioms)
        if ranked_axioms else "(none — graph is empty or unrelated)"
    )
    relevant_preds_block = (
        "\n".join(_format_predicate_block(p, s) for p, s in ranked_predicates)
        if ranked_predicates else "(none — predicate vocabulary is empty)"
    )

    return f"""PASSAGE (essay={passage['essay_slug']}, paragraph={passage['paragraph_idx']}):
\"\"\"
{passage['text']}
\"\"\"

══════════════════════════════════════════════════════════════════════
RELEVANT EXISTING PREDICATES (top {len(ranked_predicates)} by semantic similarity to this passage).
PRIORITY: when this passage's claim matches one of these CONCEPTUALLY,
reuse the predicate name verbatim. Do NOT mint a near-synonym.
══════════════════════════════════════════════════════════════════════
{relevant_preds_block}

══════════════════════════════════════════════════════════════════════
RELEVANT EXISTING AXIOMS (top {len(ranked_axioms)} by semantic similarity).
PRIORITY: if this passage REFINES, OVERRIDES, CONTRADICTS, SUPPORTS,
or is EQUIVALENT to any of these, propose an edge to the existing
axiom by id. Cross-essay edges are HIGH VALUE — the graph is useless
if essays sit in disconnected clusters.
══════════════════════════════════════════════════════════════════════
{relevant_axioms_block}

──────────────────────────────────────────────────────────────────────
BACKGROUND (less-relevant predicates and axioms — for awareness only).
You normally won't reference these, but check if any near-match was
missed by the similarity ranking.
──────────────────────────────────────────────────────────────────────
PREDICATES:
{_format_existing_predicates(background_predicates, cap=20)}

AXIOMS:
{_format_existing_axioms(background_axioms, cap=15)}

══════════════════════════════════════════════════════════════════════
INFERENCE RULES THIS GRAPH WILL FEED (FYI — your edges become their inputs):
{rules_blurb}

EDGE TYPES YOU MAY PROPOSE:
{edge_blurb}

STRENGTH LADDER: {' > '.join(STRENGTH_ORDER)}
  Use the FULL ladder. If a claim is hedged in the essay ("often",
  "sometimes", "usually"), the strength must reflect that — don't
  default everything to "strong".

MODALITIES: {', '.join(MODALITIES)}
SCOPES: {', '.join(SCOPES)}

REUSE CHECK before you emit:
  1. For each axiom you're about to propose: scan the RELEVANT block.
     Is there an existing axiom that says the same thing? If yes,
     propose an `equivalent` edge instead of a duplicate axiom.
  2. For each new predicate you're about to mint: scan RELEVANT
     PREDICATES. Is one of them a fit (even with slightly different
     phrasing)? If yes, REUSE it — set is_new_predicate=false.
  3. Look for cross-essay edges: does this passage's claim refine,
     override, or contradict any RELEVANT axiom from a different
     essay? If yes, propose that edge — it's why the graph exists.

Now: think aloud about the passage (call out which existing axioms
seem related and how), then emit the JSON block."""


# ---------------------------------------------------------------------------
# JSON parsing — tolerant
# ---------------------------------------------------------------------------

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
        # Try to trim trailing commentary
        try:
            return json.loads(raw.rsplit("}", 1)[0] + "}")
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Action proposals (axiom / edge / new predicate)
# ---------------------------------------------------------------------------

def _propose_axiom_action(*, axiom: dict, passage: dict, session_id: str) -> dict:
    return db.create_action(
        type="add_axiom",
        payload={
            "predicate": axiom.get("predicate") or "unknown",
            "natural": axiom.get("natural") or "",
            "formal": axiom.get("formal") or "",
            "verbatim": axiom.get("verbatim") or "",
            "essay_slug": passage["essay_slug"],
            "paragraph_idx": passage["paragraph_idx"],
            "strength": axiom.get("strength") or "usual",
            "modality": axiom.get("modality") or "default",
            "scope": axiom.get("scope") or "generic",
            "frame": axiom.get("frame") or "",
            "extractor_reason": axiom.get("extractor_reason") or "",
            "is_new_predicate": bool(axiom.get("is_new_predicate")),
            "predicate_definition": axiom.get("predicate_definition") or "",
        },
        reason=axiom.get("extractor_reason") or "(no reason given)",
        session_id=session_id,
        passage_id=f"{passage['essay_slug']}:p{passage['paragraph_idx']}",
    )


def _propose_edge_action(*, edge: dict, this_turn_axiom_ids: dict[str, str],
                          session_id: str, passage: dict) -> dict | None:
    """Resolve from/to ids — they may reference axioms proposed THIS
    turn (this:0, this:1, ...) or existing axioms (A_xxxx). For
    this-turn references, the existing axiom doesn't exist yet so we
    keep the placeholder; the apply step resolves placeholders after
    sibling actions land.

    Skip the edge entirely (returning None) when an `A_xxx` reference
    points at an axiom the LLM hallucinated — this used to surface as
    a noisy "edge references missing axiom" error at apply-time, even
    though the system was already doing the right thing. Dropping the
    bad edge at proposal-time is cleaner: the curator/auto-mode never
    sees an action destined to fail.
    """
    frm = (edge.get("from") or "").strip()
    to = (edge.get("to") or "").strip()
    if not frm or not to:
        return None
    # Resolve this:N immediately; only `A_xxx` references can be
    # validated against the live graph at this point.
    resolved_frm = this_turn_axiom_ids.get(frm, frm)
    resolved_to = this_turn_axiom_ids.get(to, to)
    for ref, label in ((resolved_frm, "from"), (resolved_to, "to")):
        if ref.startswith("this:"):
            # Will be resolved at apply-time by sibling lookup.
            continue
        if not db.get_axiom(ref):
            # The LLM invented an A_xxx id that doesn't exist. Don't
            # queue a doomed action; surface a quiet warning instead.
            print(
                f"[extractor] skipping add_edge: {label} axiom id {ref!r} "
                f"doesn't exist (passage={passage['essay_slug']}:p{passage['paragraph_idx']}; "
                f"reason={(edge.get('extractor_reason') or '')[:120]!r})"
            )
            return None
    return db.create_action(
        type="add_edge",
        payload={
            "type": edge.get("type") or "supports",
            "from_axiom_id": this_turn_axiom_ids.get(frm, frm),
            "to_axiom_id": this_turn_axiom_ids.get(to, to),
            "from_placeholder": frm if frm.startswith("this:") else None,
            "to_placeholder": to if to.startswith("this:") else None,
            "natural": edge.get("natural") or "",
            "condition": edge.get("condition") or "",
            "strength": edge.get("strength") or "supports",
            "extractor_reason": edge.get("extractor_reason") or "",
        },
        reason=edge.get("extractor_reason") or "(no reason given)",
        session_id=session_id,
        passage_id=f"{passage['essay_slug']}:p{passage['paragraph_idx']}",
    )


# ---------------------------------------------------------------------------
# Apply an approved action
# ---------------------------------------------------------------------------

def apply_action(action: dict, *, decision: str) -> dict:
    """Mutate the graph based on an approved action. Returns the
    materialized object id (axiom id or edge id) on success.

    For add_edge actions whose from/to are still `this:N` placeholders
    (because the target sibling action hasn't been applied yet), we
    look up the freshly-minted sibling-axiom id from the action queue.
    """
    payload = action["payload"]
    session_id = action.get("session_id")
    out = {"action_id": action["id"], "type": action["type"]}

    if action["type"] == "add_axiom":
        if payload.get("is_new_predicate"):
            db.upsert_predicate(
                name=payload["predicate"],
                arity=payload.get("arity", 1),
                description=payload.get("predicate_definition") or "",
                source_session_id=session_id,
            )
        aid = db.insert_axiom(payload, approved_by=decision, session_id=session_id)
        # Stamp the new axiom id back onto the action so siblings can
        # resolve `this:N` references in their payloads.
        payload["materialized_axiom_id"] = aid
        db.update_action_payload(action["id"], payload)
        out["axiom_id"] = aid
        return out

    if action["type"] == "add_edge":
        # Resolve placeholders by looking at sibling actions in the same
        # passage that have been applied.
        frm = payload["from_axiom_id"]
        to = payload["to_axiom_id"]
        if str(frm).startswith("this:") or str(to).startswith("this:"):
            siblings = db.list_actions(
                session_id=session_id,
                passage_id=action["passage_id"],
                status="applied",
            )
            sib_map: dict[str, str] = {}
            for s in siblings:
                if s["type"] == "add_axiom":
                    p = s["payload"]
                    mid = p.get("materialized_axiom_id")
                    if mid:
                        # We don't know the original this:N tag, but the
                        # extractor's prompt hands them out in order. We
                        # rebuild the order by created_at.
                        sib_map[str(len(sib_map))] = mid
            def _resolve(x: str) -> str:
                if str(x).startswith("this:"):
                    n = str(x).split(":", 1)[1]
                    return sib_map.get(n, x)
                return x
            frm = _resolve(frm)
            to = _resolve(to)
        if str(frm).startswith("this:") or str(to).startswith("this:"):
            raise RuntimeError(
                f"unresolved placeholder in edge action {action['id']}: "
                f"from={payload['from_axiom_id']} to={payload['to_axiom_id']}"
            )
        # Verify both axioms now exist
        if not db.get_axiom(frm) or not db.get_axiom(to):
            raise RuntimeError(
                f"edge {action['id']} references missing axiom "
                f"(from={frm}, to={to})"
            )
        eid = db.insert_edge(
            {**payload, "from_axiom_id": frm, "to_axiom_id": to},
            approved_by=decision,
            session_id=session_id,
        )
        out["edge_id"] = eid
        return out

    if action["type"] == "modify_axiom":
        # User-supplied diff applied as a fresh insert + status flip on
        # the original. Preserves audit trail.
        #
        # Critical: the new axiom gets a fresh ID, so every approved edge
        # that pointed to the original ID must be rebound to the new ID.
        # Without this, modify_axiom silently strands all of the axiom's
        # edges (they become orphans whose endpoint is a 'superseded' row).
        # We follow the same dedupe-on-collision rule as merge_axioms: if
        # rebinding would create a duplicate edge (same type + endpoints)
        # we supersede the rebound one instead of inserting a duplicate.
        original_id = payload.get("axiom_id")
        if not original_id:
            raise RuntimeError("modify_axiom requires axiom_id")
        original = db.get_axiom(original_id)
        if not original:
            raise RuntimeError(f"axiom {original_id} not found")
        new_payload = {**original, **payload.get("changes", {})}
        new_payload.pop("id", None)
        new_id = db.insert_axiom(new_payload, approved_by=decision,
                                  session_id=session_id)
        rebound = 0
        deduped = 0
        with db.conn() as c:
            # Rebind from-edges
            from_edges = c.execute(
                "SELECT * FROM edges WHERE from_axiom_id=? AND status='approved'",
                (original_id,),
            ).fetchall()
            for e in from_edges:
                e = dict(e)
                if e["to_axiom_id"] == new_id:
                    c.execute("UPDATE edges SET status='rejected' WHERE id=?", (e["id"],))
                    continue
                dupe = c.execute(
                    "SELECT id FROM edges WHERE from_axiom_id=? AND to_axiom_id=? "
                    "AND type=? AND status='approved'",
                    (new_id, e["to_axiom_id"], e["type"]),
                ).fetchone()
                if dupe:
                    c.execute("UPDATE edges SET status='superseded' WHERE id=?", (e["id"],))
                    deduped += 1
                else:
                    c.execute("UPDATE edges SET from_axiom_id=? WHERE id=?",
                              (new_id, e["id"]))
                    rebound += 1
            # Rebind to-edges
            to_edges = c.execute(
                "SELECT * FROM edges WHERE to_axiom_id=? AND status='approved'",
                (original_id,),
            ).fetchall()
            for e in to_edges:
                e = dict(e)
                if e["from_axiom_id"] == new_id:
                    c.execute("UPDATE edges SET status='rejected' WHERE id=?", (e["id"],))
                    continue
                dupe = c.execute(
                    "SELECT id FROM edges WHERE from_axiom_id=? AND to_axiom_id=? "
                    "AND type=? AND status='approved'",
                    (e["from_axiom_id"], new_id, e["type"]),
                ).fetchone()
                if dupe:
                    c.execute("UPDATE edges SET status='superseded' WHERE id=?", (e["id"],))
                    deduped += 1
                else:
                    c.execute("UPDATE edges SET to_axiom_id=? WHERE id=?",
                              (new_id, e["id"]))
                    rebound += 1
            c.execute("UPDATE axioms SET status='superseded' WHERE id=?", (original_id,))
        out["new_axiom_id"] = new_id
        out["superseded_axiom_id"] = original_id
        out["edges_rebound"] = rebound
        out["edges_deduped"] = deduped
        return out

    if action["type"] == "delete_axiom":
        target = payload.get("axiom_id")
        if not target:
            raise RuntimeError("delete_axiom requires axiom_id")
        with db.conn() as c:
            c.execute("UPDATE axioms SET status='rejected' WHERE id=?", (target,))
        out["deleted_axiom_id"] = target
        return out

    if action["type"] == "delete_edge":
        target = payload.get("edge_id")
        if not target:
            raise RuntimeError("delete_edge requires edge_id")
        with db.conn() as c:
            c.execute("UPDATE edges SET status='rejected' WHERE id=?", (target,))
        out["deleted_edge_id"] = target
        return out

    if action["type"] == "modify_edge":
        # Same supersede pattern as modify_axiom — original is rejected,
        # a fresh edge row is inserted with the modified fields. Keeps
        # the audit trail intact (you can always look up the old version).
        original_id = payload.get("edge_id")
        if not original_id:
            raise RuntimeError("modify_edge requires edge_id")
        original = db.get_edge(original_id)
        if not original:
            raise RuntimeError(f"edge {original_id} not found")
        changes = payload.get("changes", {})
        new_payload = {**original, **changes}
        new_payload.pop("id", None)
        new_id = db.insert_edge(new_payload, approved_by=decision,
                                 session_id=session_id)
        with db.conn() as c:
            c.execute("UPDATE edges SET status='superseded' WHERE id=?", (original_id,))
        out["new_edge_id"] = new_id
        out["superseded_edge_id"] = original_id
        return out

    if action["type"] == "merge_axioms":
        # Collapse `loser_id` into `winner_id`:
        #   1) the winner's `verbatim` is updated to `canonical_verbatim`
        #      (must be the longer of the two — enforced upstream by the
        #      refiner prompt, but we double-check here so the UI can't
        #      bypass);
        #   2) every approved edge whose endpoint is the loser is rebound
        #      to the winner. Self-loops created by the rebind are
        #      dropped, and duplicate edges (same type + endpoints) are
        #      collapsed by superseding the dupe;
        #   3) the loser axiom is marked 'superseded' (NOT deleted —
        #      audit history must survive).
        winner_id = payload.get("winner_id")
        loser_id = payload.get("loser_id")
        canonical_verbatim = payload.get("canonical_verbatim") or ""
        if not winner_id or not loser_id:
            raise RuntimeError("merge_axioms requires winner_id and loser_id")
        if winner_id == loser_id:
            raise RuntimeError("merge_axioms: winner and loser must differ")
        winner = db.get_axiom(winner_id)
        loser = db.get_axiom(loser_id)
        if not winner:
            raise RuntimeError(f"winner axiom {winner_id} not found")
        if not loser:
            raise RuntimeError(f"loser axiom {loser_id} not found")
        # Enforce: canonical_verbatim must be the longer of the two
        # verbatims, and must equal one of them. The point: never
        # invent a verbatim during merge; always pick the longer
        # existing one to preserve the most evidence.
        #
        # Self-healing: if the refiner faithfully copied a prompt-side
        # truncated form (ending with "…" or just a prefix substring of
        # one candidate), snap to that candidate's FULL verbatim. We
        # still reject pure invention.
        candidates = [winner["verbatim"], loser["verbatim"]]
        longer = max(candidates, key=len)
        if not canonical_verbatim:
            canonical_verbatim = longer
        if canonical_verbatim not in candidates:
            stripped = canonical_verbatim.rstrip("…").rstrip(".").rstrip()
            snapped = next(
                (c for c in candidates if c.startswith(stripped) and stripped),
                None,
            )
            if snapped is not None:
                canonical_verbatim = snapped
            else:
                raise RuntimeError(
                    "merge_axioms.canonical_verbatim must equal either the "
                    "winner's or loser's verbatim — refiner cannot invent a quote"
                )
        if len(canonical_verbatim) < len(longer):
            # Auto-promote to the longer candidate when the refiner
            # picked the shorter one — never lose evidence on a merge.
            canonical_verbatim = longer

        rebound = 0
        deduped = 0
        with db.conn() as c:
            # Update winner's verbatim if it changed.
            if canonical_verbatim != winner["verbatim"]:
                c.execute("UPDATE axioms SET verbatim=? WHERE id=?",
                          (canonical_verbatim, winner_id))

            # Rebind from-edges: loser → winner. Then drop self-loops
            # and collapse duplicates.
            from_edges = c.execute(
                "SELECT * FROM edges WHERE from_axiom_id=? AND status='approved'",
                (loser_id,),
            ).fetchall()
            for e in from_edges:
                e = dict(e)
                if e["to_axiom_id"] == winner_id:
                    # Would create a self-loop on the winner — drop.
                    c.execute("UPDATE edges SET status='rejected' WHERE id=?", (e["id"],))
                    continue
                # Look for existing edge of same type from winner to the same target.
                dupe = c.execute(
                    "SELECT id FROM edges WHERE from_axiom_id=? AND to_axiom_id=? "
                    "AND type=? AND status='approved'",
                    (winner_id, e["to_axiom_id"], e["type"]),
                ).fetchone()
                if dupe:
                    c.execute("UPDATE edges SET status='superseded' WHERE id=?", (e["id"],))
                    deduped += 1
                else:
                    c.execute("UPDATE edges SET from_axiom_id=? WHERE id=?",
                              (winner_id, e["id"]))
                    rebound += 1

            to_edges = c.execute(
                "SELECT * FROM edges WHERE to_axiom_id=? AND status='approved'",
                (loser_id,),
            ).fetchall()
            for e in to_edges:
                e = dict(e)
                if e["from_axiom_id"] == winner_id:
                    c.execute("UPDATE edges SET status='rejected' WHERE id=?", (e["id"],))
                    continue
                dupe = c.execute(
                    "SELECT id FROM edges WHERE from_axiom_id=? AND to_axiom_id=? "
                    "AND type=? AND status='approved'",
                    (e["from_axiom_id"], winner_id, e["type"]),
                ).fetchone()
                if dupe:
                    c.execute("UPDATE edges SET status='superseded' WHERE id=?", (e["id"],))
                    deduped += 1
                else:
                    c.execute("UPDATE edges SET to_axiom_id=? WHERE id=?",
                              (winner_id, e["id"]))
                    rebound += 1

            # Supersede the loser. The reason field on the action
            # already records WHY the merge happened — we lean on that
            # for audit instead of duplicating it onto the axiom.
            c.execute("UPDATE axioms SET status='superseded' WHERE id=?", (loser_id,))

        out["winner_id"] = winner_id
        out["loser_id"] = loser_id
        out["edges_rebound"] = rebound
        out["edges_deduped"] = deduped
        return out

    raise RuntimeError(f"unknown action type: {action['type']}")


def commit_action(action_id: str, *, decision: str) -> dict:
    """Mark an action approved + apply it + return the result.
    Wrapped so the route handler doesn't need to know the lifecycle."""
    action = db.get_action(action_id)
    if not action:
        raise RuntimeError(f"action {action_id} not found")
    if action["status"] not in ("pending", "approved"):
        raise RuntimeError(f"action {action_id} is {action['status']}, not pending")
    db.update_action_status(action_id, status="approved", decision=decision)
    try:
        result = apply_action(action, decision=decision)
        db.update_action_status(action_id, status="applied", decision=decision)
        return result
    except Exception as e:
        db.update_action_status(action_id, status="rejected", decision="auto",
                                 notes=f"apply failed: {e}")
        raise


def reject_action(action_id: str, *, notes: str | None) -> None:
    action = db.get_action(action_id)
    if not action:
        raise RuntimeError(f"action {action_id} not found")
    db.update_action_status(action_id, status="rejected", decision="manual",
                             notes=notes)


# ---------------------------------------------------------------------------
# Per-passage extraction
# ---------------------------------------------------------------------------

async def _wait_for_passage_resolution(session_id: str, passage_id: str) -> None:
    """Block until every pending action for the passage is resolved.
    Polls the DB at 250 ms cadence — cheap, and gives us a cancellation
    point on each tick. If the session is paused or stopped mid-wait,
    we abort the wait so the parent loop can react."""
    while True:
        sess = db.get_session(session_id)
        if not sess or sess["status"] in ("paused", "stopped", "done"):
            return
        if sess["mode"] == "auto":
            # Mode flipped to auto while we were waiting — flush
            # remaining pending actions.
            for a in db.list_actions(session_id=session_id,
                                       passage_id=passage_id,
                                       status="pending"):
                try:
                    res = commit_action(a["id"], decision="auto")
                    await emit(session_id, "action_applied",
                               {"action_id": a["id"], "result": res, "by": "auto"})
                except Exception as e:
                    await emit(session_id, "action_error",
                               {"action_id": a["id"], "error": str(e)})
            return
        if not db.has_pending_actions_for_passage(session_id, passage_id):
            return
        await asyncio.sleep(0.25)


async def _process_passage(session_id: str, passage: dict) -> None:
    await emit(session_id, "passage", {
        "passage_id": f"{passage['essay_slug']}:p{passage['paragraph_idx']}",
        "essay_slug": passage["essay_slug"],
        "paragraph_idx": passage["paragraph_idx"],
        "text": passage["text"],
    })

    existing_axioms = db.list_axioms(limit=200)
    existing_predicates = db.list_predicates(limit=120)
    user = _build_user_prompt(
        passage=passage,
        existing_axioms=existing_axioms,
        existing_predicates=existing_predicates,
    )
    await emit(session_id, "thought_start", {"prefix": "thinking aloud about this passage…"})
    text = await _stream_extract(session_id, EXTRACTOR_SYS, user, max_tokens=12000)
    await emit(session_id, "thought_end", {"chars": len(text)})

    parsed = _extract_json(text)
    if not parsed:
        await emit(session_id, "extract_error", {
            "passage_id": f"{passage['essay_slug']}:p{passage['paragraph_idx']}",
            "error": "no parseable JSON in extractor output",
            "head": text[:400],
        })
        return

    if parsed.get("decision") == "skip":
        await emit(session_id, "passage_skipped", {
            "passage_id": f"{passage['essay_slug']}:p{passage['paragraph_idx']}",
            "reason": parsed.get("skip_reason") or "(no reason given)",
        })
        return

    # Propose axiom actions first so subsequent edge actions can refer
    # to them via `this:N` placeholders.
    this_turn_ids: dict[str, str] = {}
    for i, ax in enumerate(parsed.get("axioms") or []):
        action = _propose_axiom_action(axiom=ax, passage=passage, session_id=session_id)
        this_turn_ids[f"this:{i}"] = f"this:{i}"  # resolved at apply time
        await emit(session_id, "action_proposed", action)

    for edge in parsed.get("edges") or []:
        action = _propose_edge_action(
            edge=edge, this_turn_axiom_ids=this_turn_ids,
            session_id=session_id, passage=passage,
        )
        if action:
            await emit(session_id, "action_proposed", action)

    # Auto-apply or wait for human approval.
    sess = db.get_session(session_id)
    if sess and sess["mode"] == "auto":
        for a in db.list_actions(session_id=session_id,
                                   passage_id=f"{passage['essay_slug']}:p{passage['paragraph_idx']}",
                                   status="pending"):
            try:
                result = commit_action(a["id"], decision="auto")
                await emit(session_id, "action_applied",
                           {"action_id": a["id"], "result": result, "by": "auto"})
            except Exception as e:
                await emit(session_id, "action_error",
                           {"action_id": a["id"], "error": str(e)})
    else:
        await _wait_for_passage_resolution(
            session_id, f"{passage['essay_slug']}:p{passage['paragraph_idx']}"
        )


# ---------------------------------------------------------------------------
# Session driver
# ---------------------------------------------------------------------------

def _load_passages(essay_slug: str) -> list[dict]:
    path = ESSAYS_DIR / f"{essay_slug}.txt"
    if not path.exists():
        raise FileNotFoundError(f"essay not found: {essay_slug}")
    essay = parse_essay(path)
    chunks = chunk_essay(essay)
    return [
        {
            "essay_slug": c.essay_slug,
            "paragraph_idx": c.paragraph_idx,
            "text": c.text,
        }
        for c in chunks
    ]


async def run_session(session_id: str) -> None:
    """The driver loop. Started as a background task by /api/reason/start."""
    sess = db.get_session(session_id)
    if not sess:
        return
    try:
        passages = _load_passages(sess["essay_slug"])
    except Exception as e:
        await emit(session_id, "error", {"message": f"could not load essay: {e}"})
        db.update_session(session_id, status="done", finished_at=time.time())
        return
    db.update_session(session_id, total_passages=len(passages))
    await emit(session_id, "session_started", {
        "essay_slug": sess["essay_slug"],
        "total_passages": len(passages),
        "mode": sess["mode"],
    })

    for idx, passage in enumerate(passages):
        sess = db.get_session(session_id)
        if not sess or sess["status"] == "stopped":
            await emit(session_id, "session_stopped", {"at_passage": idx})
            return
        # Pause: spin until resumed or stopped
        while sess and sess["status"] == "paused":
            await emit(session_id, "session_paused", {"at_passage": idx})
            await asyncio.sleep(0.5)
            sess = db.get_session(session_id)
            if sess and sess["status"] == "running":
                await emit(session_id, "session_resumed", {"at_passage": idx})
                break
            if sess and sess["status"] == "stopped":
                return
        db.update_session(session_id, current_passage_idx=idx)
        try:
            await _process_passage(session_id, passage)
        except Exception as e:
            import traceback
            await emit(session_id, "passage_error", {
                "passage_idx": idx, "error": str(e),
                "trace": traceback.format_exc()[-1500:],
            })

    db.update_session(session_id, status="done", finished_at=time.time())
    await emit(session_id, "session_done", {
        "n_axioms": len(db.list_axioms(essay_slug=sess["essay_slug"])),
        "n_edges": len(db.list_edges()),
    })


def start_in_background(session_id: str) -> None:
    """Spawn the run_session coroutine and remember its task.

    MUST be called from the main FastAPI event loop (i.e. from an
    `async def` route). If a previous task is still alive for the same
    session, this is a no-op so the same session can't be double-started.
    """
    if session_id in _running_tasks and not _running_tasks[session_id].done():
        return
    task = asyncio.create_task(run_session(session_id))
    _running_tasks[session_id] = task

    def _on_done(t: asyncio.Task) -> None:
        _running_tasks.pop(session_id, None)
        if t.exception():
            import traceback
            tb = "".join(traceback.format_exception(t.exception()))
            # Schedule the fatal-emit on the same loop the task was on.
            try:
                asyncio.create_task(emit(session_id, "fatal", {"trace": tb[-2000:]}))
            except RuntimeError:
                pass

    task.add_done_callback(_on_done)
