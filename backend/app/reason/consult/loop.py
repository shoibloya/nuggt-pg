"""Per-turn reasoning loop for /reason-test.

What happens on a single user turn:

  1. Persist the incoming user message.
  2. Embed-rank the base-graph axioms by similarity to the message,
     fetch the top-K with edges that touch them, and load all live
     theorems for this chat.
  3. Build the system + user prompts and stream Sonnet 4.6.
  4. As tokens arrive, run them through the marker parser. Emit:
        * `thought_delta`       - prose fragments for the chat trace
        * `focus`               - graph-highlight payloads
        * `theorem_proposed`    - derived knowledge (with reassigned canonical id)
        * `backtrack`           - retract a theorem from earlier in the turn
        * `ask` / `answer`      - terminal decision
        * `validation_*`        - structural problems we caught and fixed
     All events are persisted to consult_events for replay.
  5. After the stream ends, validate the terminal decision:
        * Coerce missing decision into an `ask` for the most useful gap.
        * Verify each `verbatim_substring` cited in `>> ANSWER` is
          actually a substring of the cited axiom's verbatim. Drop bad
          citations and emit `validation_citation_dropped`.
        * Persist new theorems with their canonical T_xxx ids.
  6. Persist the assistant message with the structured payload.

Thread/concurrency notes mirror the extractor: the Anthropic SDK's
streaming client is sync, so we run it on a worker thread and use
`run_coroutine_threadsafe` to push chunks back into the asyncio loop.
"""
from __future__ import annotations

import asyncio
import json
import time
import traceback
from collections import Counter, defaultdict
from typing import Any

import anthropic

from ...config import ANTHROPIC_MODEL, MAX_OUTPUT_TOKENS
from ... import embeddings as emb
from .. import db as base_db
from ..concepts import retriever as concept_retriever
from ..inference_rules import STRENGTH_ORDER
from . import db as cdb
from . import prompts
from . import strict_gate as strict_gate_mod
from .apply_reasoner import runner as apply_runner
from .parser import (
    MarkerStreamParser,
    collect_backtracks,
    collect_focuses,
    collect_terminal_decision,
    collect_theorems,
)


# Top-K caps for retrieval. Keep generous enough that PG can compose
# across essays, tight enough that the prompt fits comfortably.
TOP_K_AXIOMS = 30
TOP_K_THEOREM_LOOKBACK = 50  # cap on how many prior theorems we send
MAX_REASONING_TOKENS = min(8000, MAX_OUTPUT_TOKENS)

# Two-stage retrieval tunables. These are domain-agnostic — they describe
# the *shape* of the retrieval (how many seeds, how far to walk, how much
# the MMR step prioritises novelty over raw relevance, how much any one
# source essay can monopolise the final selection), not anything about
# the corpus content. Defaults are principled, not query-tuned:
#   * RETRIEVE_K_SEED ≈ a third of the final budget — enough to seed
#     multiple topical clusters, small enough that the walk is meaningful.
#   * RETRIEVE_WALK_DEPTH = 2 — captures direct neighbours (refines/
#     overrides/etc.) and one extra hop for cross-essay synthesis edges.
#   * RETRIEVE_MMR_LAMBDA = 0.7 — relevance still dominates; the 0.3
#     novelty term breaks ties so we don't fill all 30 slots with
#     near-duplicate axioms from one over-represented predicate.
#   * RETRIEVE_MAX_PER_ESSAY_FRACTION = 0.5 — no single essay can occupy
#     more than half of the final selection. Prevents a single dense
#     topical cluster from monopolising the prompt when several essays
#     have something to say. Soft: if too few candidates exist in other
#     essays we relax the cap rather than under-fill the budget.
RETRIEVE_K_SEED = 10
RETRIEVE_WALK_DEPTH = 2
RETRIEVE_MMR_LAMBDA = 0.7
RETRIEVE_MAX_PER_ESSAY_FRACTION = 0.5


# ---------------------------------------------------------------------------
# Per-chat in-memory event bus (mirrors extractor.subscribe/emit)
# ---------------------------------------------------------------------------

_buses: dict[str, list[asyncio.Queue]] = defaultdict(list)
_running_turns: dict[str, asyncio.Task] = {}


def subscribe(chat_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=2048)
    _buses[chat_id].append(q)
    return q


def unsubscribe(chat_id: str, q: asyncio.Queue) -> None:
    if chat_id in _buses and q in _buses[chat_id]:
        _buses[chat_id].remove(q)


async def emit(chat_id: str, etype: str, payload: dict) -> None:
    cdb.append_event(chat_id, etype, payload)
    for q in list(_buses.get(chat_id, [])):
        try:
            q.put_nowait({"type": etype, "payload": payload, "ts": time.time()})
        except asyncio.QueueFull:
            pass


# ---------------------------------------------------------------------------
# Anthropic streaming
# ---------------------------------------------------------------------------

_anthropic: anthropic.Anthropic | None = None
_push_loop: asyncio.AbstractEventLoop | None = None


def _ac() -> anthropic.Anthropic:
    global _anthropic
    if _anthropic is None:
        _anthropic = anthropic.Anthropic()
    return _anthropic


async def _stream(chat_id: str, system: str, user: str,
                   on_chunk) -> str:
    """Stream Sonnet, calling `on_chunk(text)` for each token.

    Returns the full concatenated text. The chunk callback is invoked
    inside the event loop (we hop threads via run_coroutine_threadsafe).
    """
    parts: list[str] = []

    def _do_stream() -> str:
        out: list[str] = []
        with _ac().messages.stream(
            model=ANTHROPIC_MODEL,
            max_tokens=MAX_REASONING_TOKENS,
            temperature=0.3,
            system=system,
            messages=[{"role": "user", "content": user}],
        ) as stream:
            for delta in stream.text_stream:
                out.append(delta)
                _push_chunk(delta, on_chunk)
        return "".join(out)

    loop = asyncio.get_running_loop()
    global _push_loop
    _push_loop = loop
    return await asyncio.to_thread(_do_stream)


def _push_chunk(chunk: str, on_chunk) -> None:
    """Marshal a token chunk back to the asyncio loop."""
    if _push_loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(on_chunk(chunk), _push_loop)
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _axiom_embed_text(a: dict) -> str:
    return f"{a.get('predicate','')}: {a.get('natural','')}".strip()


def _rank_axioms(query_text: str, items: list[dict], top_k: int) -> list[tuple[dict, float]]:
    """Pure-cosine ranker. Kept for callers that want a flat top-k by
    similarity (e.g. Stage 1 of the two-stage retriever, smoke tests)."""
    if not items:
        return []
    query_text = (query_text or "").strip()
    if not query_text:
        return [(it, 0.0) for it in items[:top_k]]
    try:
        all_texts = [query_text] + [_axiom_embed_text(it) for it in items]
        vecs = emb.embed_batch(all_texts)
        q = vecs[0]
        scored = [
            (items[i], emb.cosine(q, vecs[i + 1]))
            for i in range(len(items))
        ]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored[:top_k]
    except Exception:
        return [(it, 0.0) for it in items[:top_k]]


def _two_stage_retrieve(
    query_text: str,
    axioms: list[dict],
    edges: list[dict],
    *,
    k_seed: int = RETRIEVE_K_SEED,
    k_final: int = TOP_K_AXIOMS,
    walk_depth: int = RETRIEVE_WALK_DEPTH,
    mmr_lambda: float = RETRIEVE_MMR_LAMBDA,
    max_per_essay_fraction: float = RETRIEVE_MAX_PER_ESSAY_FRACTION,
) -> tuple[list[tuple[dict, float]], dict]:
    """Graph-expanded MMR retrieval with seed and selection diversity.

    Stage 1 (essay-diverse seeds): take the top axiom from each essay
        present in the corpus first (round-robin over essays sorted by
        their best-axiom cosine), then fill the remaining seed budget by
        overall cosine. Pure top-k_seed by cosine routinely picks all
        seeds from one essay when that essay's topical cluster is dense
        and well-aligned to the query, which collapses Stage 2's walk
        into a single neighbourhood. Essay-diverse seeds guarantee the
        BFS explores from multiple clusters.

    Stage 2 (walk): build undirected adjacency from approved edges, then
        BFS from the seed set up to `walk_depth` hops. The candidate pool
        contains seeds plus everything graph-reachable within that radius,
        regardless of how the neighbours score against the query directly.
        If the pool is smaller than `k_final` (sparse subgraph), we top
        it up from global cosine.

    Stage 3 (capped MMR): greedy maximal-marginal-relevance selection
        within the candidate pool, with a soft per-essay cap. At each
        step we pick the axiom maximising
            mmr_lambda * cos(query, c) - (1 - mmr_lambda) * max_s cos(c, s)
        among candidates whose essay hasn't already filled its quota
        (`ceil(k_final * max_per_essay_fraction)`). The cap is "soft":
        if every uncapped essay is exhausted before we hit `k_final`,
        we relax the cap and keep filling — better to over-represent
        one essay than to ship a half-filled prompt. This prevents one
        densely-clustered essay from monopolising the budget while
        preserving topical relevance when only one essay legitimately
        applies.

    Returns:
        (selected_with_scores, debug_info)
        selected_with_scores: list of (axiom, query_cosine) sorted by pick
            order (highest-MMR-score first).
        debug_info: dict with seed ids, candidate pool size, cap stats.
            Surfaced so the consult event stream / smoke tests can show
            how the retrieval was assembled.
    """
    debug = {"seed_ids": [], "seed_essays": {}, "candidate_pool_size": 0,
             "fallback_used": False, "graph_walk_added": 0,
             "cap_relaxed": False, "max_per_essay": 0}
    if not axioms:
        return [], debug
    query_text = (query_text or "").strip()
    if not query_text:
        return [(a, 0.0) for a in axioms[:k_final]], debug

    try:
        all_texts = [query_text] + [_axiom_embed_text(a) for a in axioms]
        vecs = emb.embed_batch(all_texts)
    except Exception:
        return [(a, 0.0) for a in axioms[:k_final]], debug

    q_vec = vecs[0]
    ax_vecs = vecs[1:]
    cos_to_query = [emb.cosine(q_vec, v) for v in ax_vecs]
    id_to_index = {a["id"]: i for i, a in enumerate(axioms)}

    # Stage 1: essay-diverse seeds.
    # Group axioms by essay, sort each group by cosine, then round-robin
    # one-per-essay (in order of each essay's best cosine), then fill the
    # remainder by overall cosine.
    seed_order = sorted(range(len(axioms)),
                        key=lambda i: cos_to_query[i], reverse=True)
    by_essay: dict[str, list[int]] = defaultdict(list)
    for i in seed_order:  # already sorted descending by cosine
        by_essay[axioms[i].get("essay_slug") or "_unknown"].append(i)

    # Order essays by their best-axiom cosine (descending) so the most
    # relevant essay still gets the first seed slot.
    essays_ranked = sorted(
        by_essay.keys(),
        key=lambda e: cos_to_query[by_essay[e][0]],
        reverse=True,
    )

    seed_indices: list[int] = []
    seed_id_set: set[str] = set()
    # First pass: top axiom per essay
    for essay in essays_ranked:
        if len(seed_indices) >= k_seed:
            break
        idx = by_essay[essay][0]
        if axioms[idx]["id"] not in seed_id_set:
            seed_indices.append(idx)
            seed_id_set.add(axioms[idx]["id"])
    # Second pass: fill remaining slots by overall cosine
    for i in seed_order:
        if len(seed_indices) >= k_seed:
            break
        if axioms[i]["id"] not in seed_id_set:
            seed_indices.append(i)
            seed_id_set.add(axioms[i]["id"])

    seed_ids = seed_id_set
    debug["seed_ids"] = list(seed_ids)
    debug["seed_essays"] = {
        e: sum(1 for i in seed_indices
               if (axioms[i].get("essay_slug") or "_unknown") == e)
        for e in essays_ranked
    }

    # Stage 2: graph walk. Build undirected adjacency from edges that
    # touch axioms in the supplied set (so snapshot-pinned chats only
    # walk the snapshot's edges).
    axiom_id_set = set(id_to_index)
    adj: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        f = e.get("from_axiom_id")
        t = e.get("to_axiom_id")
        if f in axiom_id_set and t in axiom_id_set and f != t:
            adj[f].add(t)
            adj[t].add(f)

    candidates: set[str] = set(seed_ids)
    frontier: set[str] = set(seed_ids)
    for _ in range(max(0, walk_depth)):
        new_frontier: set[str] = set()
        for nid in frontier:
            for neighbour in adj.get(nid, ()):
                if neighbour not in candidates:
                    new_frontier.add(neighbour)
        candidates |= new_frontier
        frontier = new_frontier
        if not frontier:
            break
    debug["graph_walk_added"] = len(candidates) - len(seed_ids)

    # Top-up: if the walk didn't yield enough candidates (sparse subgraph
    # or query that lives outside any well-connected neighbourhood), pull
    # extra axioms by global cosine until we have at least k_final.
    if len(candidates) < k_final:
        debug["fallback_used"] = True
        for i in seed_order:
            candidates.add(axioms[i]["id"])
            if len(candidates) >= k_final:
                break

    debug["candidate_pool_size"] = len(candidates)
    candidate_indices = [id_to_index[cid] for cid in candidates
                         if cid in id_to_index]

    # Stage 3: capped MMR selection.
    max_per_essay = max(1, int(round(k_final * max_per_essay_fraction)))
    debug["max_per_essay"] = max_per_essay
    selected: list[int] = []
    remaining = set(candidate_indices)
    essay_count: Counter[str] = Counter()

    def _max_sim_to_selected(idx: int) -> float:
        if not selected:
            return 0.0
        return max(emb.cosine(ax_vecs[idx], ax_vecs[s]) for s in selected)

    def _mmr(i: int) -> float:
        return (mmr_lambda * cos_to_query[i]
                - (1.0 - mmr_lambda) * _max_sim_to_selected(i))

    while len(selected) < k_final and remaining:
        eligible = [
            i for i in remaining
            if essay_count[axioms[i].get("essay_slug") or "_unknown"]
            < max_per_essay
        ]
        if not eligible:
            # Cap relaxation: every essay is at the cap but we still
            # need axioms — fill from whatever's left (preserves k_final).
            debug["cap_relaxed"] = True
            eligible = list(remaining)
        best_idx = max(eligible, key=_mmr)
        selected.append(best_idx)
        remaining.remove(best_idx)
        essay_count[axioms[best_idx].get("essay_slug") or "_unknown"] += 1

    return [(axioms[i], cos_to_query[i]) for i in selected], debug


def _gather_base_context(chat_id: str) -> dict:
    """Sync DB load: chat row, base axioms+edges (snapshot-aware), live
    theorems, and history. Retrieval is run separately in an async
    step because the concept-aware path needs to await the planner LLM.
    """
    chat = cdb.get_chat(chat_id) or {}
    snap_id = chat.get("base_snapshot_id")

    if snap_id:
        snap = base_db.get_snapshot(snap_id)
        if snap is None:
            all_axioms = [a for a in base_db.list_axioms(limit=5000)]
            all_edges = base_db.list_edges(limit=20000)
            graph_source = "live (snapshot missing)"
        else:
            all_axioms = [a for a in (snap.get("axioms") or [])
                          if a.get("status") == "approved"]
            all_edges = [e for e in (snap.get("edges") or [])
                         if e.get("status") == "approved"]
            graph_source = f"snapshot {snap_id}"
    else:
        all_axioms = base_db.list_axioms(limit=5000)
        all_edges = base_db.list_edges(limit=20000)
        graph_source = "live"

    live_theorems = cdb.list_theorems(chat_id)[-TOP_K_THEOREM_LOOKBACK:]
    history = cdb.list_messages(chat_id)
    return {
        "all_axioms": all_axioms,
        "all_edges": all_edges,
        "live_theorems": live_theorems,
        "history": history,
        "graph_source": graph_source,
    }


async def _retrieve(user_message: str, base: dict) -> tuple[list[dict], list[dict], dict, dict]:
    """Run retrieval (concept-aware first; legacy MMR as fallback).

    Returns (relevant_axioms, relevant_edges, ranking_scores,
              retrieval_debug). The four-constraint contract is enforced
    here: concepts only influence WHICH axioms come into the room. The
    reasoner prompt downstream sees axioms+edges+theorems+history with
    NO concept references whatsoever.
    """
    all_axioms = base["all_axioms"]
    all_edges = base["all_edges"]

    def _legacy() -> tuple[list[tuple[dict, float]], dict]:
        return _two_stage_retrieve(user_message, all_axioms, all_edges)

    ranked, retrieval_debug = await concept_retriever.concept_aware_retrieve(
        user_message=user_message, history=base["history"],
        axioms=all_axioms, edges=all_edges,
        fallback=_legacy,
    )
    relevant_axioms = [a for a, _ in ranked]
    axiom_ids = {a["id"] for a in relevant_axioms}
    relevant_edges = [
        e for e in all_edges
        if e["from_axiom_id"] in axiom_ids or e["to_axiom_id"] in axiom_ids
    ]
    ranking_scores = {a["id"]: float(s) for a, s in ranked}
    return relevant_axioms, relevant_edges, ranking_scores, retrieval_debug


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _strength_or_default(s: str | None) -> str:
    if s and s in STRENGTH_ORDER:
        return s
    return "usual"


def _weakest_strength(strengths: list[str]) -> str:
    """Per R9: conclusion strength = weakest input."""
    if not strengths:
        return "usual"
    indices = [STRENGTH_ORDER.index(s) for s in strengths if s in STRENGTH_ORDER]
    if not indices:
        return "usual"
    return STRENGTH_ORDER[max(indices)]  # higher index = weaker


def _validate_theorem_premises(
    raw: dict,
    *,
    available_axiom_ids: set[str],
    local_theorem_map: dict[str, str],   # local_id -> canonical T_xxx
    live_theorem_ids: set[str],
) -> tuple[list[dict], list[dict]]:
    """Return (cleaned_premises, validation_warnings).

    Premises may reference: existing axioms (A_xxx), local theorems
    (T_local_N or T_xxx), or free-form facts the founder mentioned.
    """
    premises = raw.get("premises") or []
    cleaned: list[dict] = []
    warnings: list[dict] = []
    for p in premises:
        kind = (p.get("kind") or "").lower() or "fact"
        pid = p.get("id")
        text = p.get("text") or p.get("natural") or ""
        if kind == "axiom":
            if not pid or pid not in available_axiom_ids:
                warnings.append({"type": "premise_missing_axiom",
                                  "ref": pid, "text": text})
                continue
            cleaned.append({"kind": "axiom", "id": pid, "text": text})
        elif kind == "theorem":
            canonical = local_theorem_map.get(pid)
            if canonical is None and pid in live_theorem_ids:
                canonical = pid
            if canonical is None:
                warnings.append({"type": "premise_missing_theorem",
                                  "ref": pid, "text": text})
                continue
            cleaned.append({"kind": "theorem", "id": canonical, "text": text})
        else:
            cleaned.append({"kind": "fact", "text": text})
    return cleaned, warnings


def _validate_citation(c: dict, axioms_by_id: dict[str, dict],
                       theorem_ids: set[str]) -> tuple[dict | None, dict | None]:
    """Returns (cleaned_citation_or_None, warning_or_None).

    Drops citations that refer to non-existent axioms or whose verbatim
    substring isn't actually a substring of the cited axiom's verbatim.
    """
    kind = (c.get("kind") or "axiom").lower()
    cid = c.get("id")
    if kind == "axiom":
        ax = axioms_by_id.get(cid)
        if ax is None:
            return None, {"type": "citation_unknown_axiom", "ref": cid}
        sub = (c.get("verbatim_substring") or "").strip()
        if sub:
            normalized_v = " ".join((ax.get("verbatim") or "").split())
            normalized_q = " ".join(sub.split())
            if normalized_q not in normalized_v:
                return None, {"type": "citation_verbatim_not_found",
                              "ref": cid, "quote": sub}
        return {"kind": "axiom", "id": cid,
                "verbatim_substring": sub or (ax.get("verbatim") or "")[:160]}, None
    if kind == "theorem":
        if cid not in theorem_ids:
            return None, {"type": "citation_unknown_theorem", "ref": cid}
        return {"kind": "theorem", "id": cid}, None
    return None, {"type": "citation_unknown_kind", "kind": kind}


# ---------------------------------------------------------------------------
# Per-turn driver
# ---------------------------------------------------------------------------

async def run_turn(chat_id: str, user_message_id: str, user_text: str) -> dict:
    """Run a single reasoning turn end-to-end.

    Returns the persisted assistant message dict. Streams events to the
    chat's event bus throughout.
    """
    await emit(chat_id, "turn_started", {
        "user_message_id": user_message_id,
        "user_text": user_text,
    })

    base = await asyncio.to_thread(_gather_base_context, chat_id)
    live_theorems = base["live_theorems"]
    history = base["history"]
    chat_meta = await asyncio.to_thread(cdb.get_chat, chat_id) or {}
    reasoner_mode = (chat_meta.get("reasoner_mode") or "default").lower()

    relevant_axioms, relevant_edges, ranking_scores, retrieval_debug = \
        await _retrieve(user_text, base)

    await emit(chat_id, "context_ready", {
        "axiom_ids": [a["id"] for a in relevant_axioms],
        "edge_ids": [e["id"] for e in relevant_edges],
        "theorem_ids": [t["id"] for t in live_theorems],
        "ranking_scores": ranking_scores,
        "graph_source": base.get("graph_source", "live"),
        "retrieval_debug": retrieval_debug,
    })

    # ------------------------------------------------------------------
    # Apply-reasoner dispatch. When reasoner_mode='apply', we hand the
    # turn off to the defeasible engine in apply_reasoner/. It owns its
    # own LLM-call schedule (atomic batched judges), persists theorems,
    # and persists the final assistant message itself. We share the same
    # retrieval output for fair comparison with default/strict.
    # ------------------------------------------------------------------
    if reasoner_mode == "apply":
        all_axioms_by_id = {a["id"]: a for a in base["all_axioms"]}
        return await apply_runner.run_apply_turn(
            chat_id=chat_id,
            user_message_id=user_message_id,
            user_text=user_text,
            history=history[:-1],   # last entry IS this user message
            relevant_axioms=relevant_axioms,
            relevant_edges=relevant_edges,
            all_axioms_by_id=all_axioms_by_id,
            emit=emit,
        )

    # CONTRACT — the reasoner prompt below is intentionally identical
    # to before the concept layer existed. It receives axioms, edges,
    # theorems, and history; never concepts. Concepts only influenced
    # WHICH axioms ended up in `relevant_axioms` above. This is the
    # binding grounding contract from the user's plan: concepts route,
    # axioms ground, theorems trace, citations validate.
    sys_prompt = prompts.build_system_prompt()
    user_prompt = prompts.build_user_prompt(
        user_message=user_text,
        relevant_axioms=relevant_axioms,
        relevant_edges=relevant_edges,
        live_theorems=live_theorems,
        history=history[:-1],   # last entry IS this user message
    )

    # Live state shared between the streaming callback and the post-stream
    # validator: parser + ordered list of markers as they arrive, so we can
    # surface them to the UI immediately AND replay them to the validator.
    parser = MarkerStreamParser()
    streamed_markers: list[dict] = []
    local_theorem_map: dict[str, str] = {}   # T_local_N -> T_xxx (filled when persisted)
    available_axiom_ids = {a["id"] for a in relevant_axioms}
    live_theorem_ids = {t["id"] for t in live_theorems}

    async def on_chunk(text: str) -> None:
        for ev in parser.feed(text):
            if ev["kind"] == "prose":
                if ev["text"]:
                    await emit(chat_id, "thought_delta", {"text": ev["text"]})
            elif ev["kind"] == "marker":
                streamed_markers.append(ev)
                await _emit_marker_event(chat_id, ev,
                                         available_axiom_ids=available_axiom_ids,
                                         live_theorem_ids=live_theorem_ids)
            elif ev["kind"] == "marker_error":
                await emit(chat_id, "marker_error", {
                    "raw": ev["raw"], "error": ev["error"],
                })

    raw_text = ""
    try:
        raw_text = await _stream(chat_id, sys_prompt, user_prompt, on_chunk)
        for ev in parser.flush():
            if ev["kind"] == "prose":
                if ev["text"]:
                    await emit(chat_id, "thought_delta", {"text": ev["text"]})
            elif ev["kind"] == "marker":
                streamed_markers.append(ev)
                await _emit_marker_event(chat_id, ev,
                                         available_axiom_ids=available_axiom_ids,
                                         live_theorem_ids=live_theorem_ids)
            elif ev["kind"] == "marker_error":
                await emit(chat_id, "marker_error", {
                    "raw": ev["raw"], "error": ev["error"],
                })
    except Exception as e:
        tb = traceback.format_exc()[-1500:]
        await emit(chat_id, "stream_error", {"error": str(e), "trace": tb})
        msg = cdb.insert_message(
            chat_id=chat_id, role="assistant",
            text="(stream failed — see logs)",
            payload={"decision": "error", "error": str(e)},
            raw_text=raw_text,
        )
        await emit(chat_id, "turn_failed", {"message_id": msg["id"]})
        return msg

    # ------------------------------------------------------------------
    # Post-stream: persist theorems, validate decision, persist message
    # ------------------------------------------------------------------
    axioms_by_id = {a["id"]: a for a in relevant_axioms}

    placeholder_msg = cdb.insert_message(
        chat_id=chat_id, role="assistant",
        text="(processing decision...)",
        payload={"decision": "pending"},
        raw_text=raw_text,
    )
    msg_id = placeholder_msg["id"]

    # Persist theorems in stream order so later premises can reference earlier ones.
    persisted_theorems: list[dict] = []
    for raw in collect_theorems([{"name": m["name"], "payload": m["payload"], "raw": m["raw"]}
                                  for m in streamed_markers]):
        cleaned, warnings = _validate_theorem_premises(
            raw,
            available_axiom_ids=available_axiom_ids,
            local_theorem_map=local_theorem_map,
            live_theorem_ids=live_theorem_ids,
        )
        for w in warnings:
            await emit(chat_id, "validation_premise_dropped", w)

        # Compute strength via R9 if not specified.
        declared_strength = _strength_or_default(raw.get("strength"))
        premise_strengths: list[str] = []
        for p in cleaned:
            if p["kind"] == "axiom":
                ax = axioms_by_id.get(p["id"])
                if ax:
                    premise_strengths.append(_strength_or_default(ax.get("strength")))
            elif p["kind"] == "theorem":
                # Look up among either persisted-this-turn or live-from-prior.
                t_match = next((pt for pt in persisted_theorems if pt["id"] == p["id"]), None)
                if t_match is None:
                    t_match = next((lt for lt in live_theorems if lt["id"] == p["id"]), None)
                if t_match:
                    premise_strengths.append(_strength_or_default(t_match.get("strength")))
        composed = _weakest_strength(premise_strengths) if premise_strengths else declared_strength

        rule_id = (raw.get("rule") or "R1").upper()
        natural = (raw.get("natural") or "").strip()
        if not natural:
            await emit(chat_id, "validation_theorem_dropped",
                       {"reason": "empty_natural", "raw": raw})
            continue

        persisted = cdb.insert_theorem(
            chat_id=chat_id,
            derived_in_message_id=msg_id,
            natural=natural,
            formal=raw.get("formal"),
            predicate=raw.get("predicate"),
            strength=composed,
            rule_id=rule_id,
            premises=cleaned,
            reasoning=(raw.get("reasoning") or "").strip(),
        )
        persisted_theorems.append(persisted)
        local_id = raw.get("id") or ""
        if local_id:
            local_theorem_map[local_id] = persisted["id"]
        live_theorem_ids.add(persisted["id"])

        await emit(chat_id, "theorem_committed", {
            "theorem": persisted,
            "local_id": local_id,
        })

    # Process backtracks: retract any theorem id (translate via local map).
    for bt in collect_backtracks([{"name": m["name"], "payload": m["payload"], "raw": m["raw"]}
                                   for m in streamed_markers]):
        ref = bt.get("theorem_id") or bt.get("id")
        canonical = local_theorem_map.get(ref, ref)
        if canonical:
            cdb.retract_theorem(canonical)
            await emit(chat_id, "theorem_retracted", {
                "theorem_id": canonical,
                "reason": bt.get("reason", ""),
            })

    # Terminal decision (ASK or ANSWER).
    terminal = collect_terminal_decision([
        {"name": m["name"], "payload": m["payload"], "raw": m["raw"]}
        for m in streamed_markers
    ])
    decision = terminal["decision"]
    payload = terminal["payload"] or {}

    final_payload: dict[str, Any]
    final_text: str

    if decision == "answer":
        cleaned_citations: list[dict] = []
        warnings: list[dict] = []
        for c in (payload.get("citations") or []):
            cleaned, warn = _validate_citation(c, axioms_by_id, live_theorem_ids)
            if cleaned is not None:
                cleaned_citations.append(cleaned)
            if warn is not None:
                warnings.append(warn)
                await emit(chat_id, "validation_citation_dropped", warn)

        # If LLM tried to ANSWER without any valid citations AND no
        # theorems were derived AND nothing was retrieved, downgrade to
        # an ASK so we never give surface-level advice.
        no_grounding = (not cleaned_citations and not persisted_theorems
                        and not live_theorems and not relevant_axioms)
        if no_grounding:
            await emit(chat_id, "validation_answer_downgraded", {
                "reason": "no_citations_no_theorems_empty_corpus",
            })
            final_payload = {
                "decision": "ask",
                "ask": {
                    "question": (
                        "I don't have enough material in my graph to answer that with "
                        "confidence — can you tell me what specifically you want a take on, "
                        "and any concrete numbers (runway, growth rate, team size, market)?"
                    ),
                    "why_it_matters": "Without grounding I'd be guessing.",
                    "blocked_axioms": [],
                },
                "theorems_derived": [t["id"] for t in persisted_theorems],
                "warnings": warnings,
            }
            final_text = final_payload["ask"]["question"]
        else:
            final_payload = {
                "decision": "answer",
                "answer": {
                    "text": (payload.get("text") or "").strip(),
                    "headline": (payload.get("headline") or "").strip(),
                    "tentative": bool(payload.get("tentative", False)),
                    "citations": cleaned_citations,
                },
                "theorems_derived": [t["id"] for t in persisted_theorems],
                "warnings": warnings,
            }
            final_text = final_payload["answer"]["text"]

            # ----------------------------------------------------------------
            # Strict reasoner mode — run the four-guard gate after a draft
            # ANSWER is built. May downgrade to ASK if blocking conditions
            # are uncertain. See backend/app/reason/consult/strict_gate.py.
            # ----------------------------------------------------------------
            if reasoner_mode == "strict":
                cited_axiom_ids = [c["id"] for c in cleaned_citations
                                    if c.get("kind") == "axiom"]
                cited_axioms_full = [axioms_by_id[i] for i in cited_axiom_ids
                                      if i in axioms_by_id]

                await emit(chat_id, "strict_gate_started", {
                    "n_cited_axioms": len(cited_axioms_full),
                    "draft_answer_preview": final_text[:240],
                })

                report = await strict_gate_mod.run_strict_gate(
                    user_text=user_text,
                    history=history[:-1],
                    draft_answer_text=final_text,
                    cited_axioms=cited_axioms_full,
                    relevant_edges=relevant_edges,
                    axioms_by_id=axioms_by_id,
                )
                # Inference Rule Registration check (Guard #4) — runs on the
                # theorems we already persisted this turn.
                report.rule_checks = strict_gate_mod.validate_theorem_rules(
                    persisted_theorems
                )

                report_dict = report.to_dict()
                final_payload["strict_gate_report"] = report_dict

                await emit(chat_id, "strict_gate_finished", report_dict)

                if report.blocking_decision.get("block"):
                    forced_q = (
                        report.blocking_decision.get("suggested_ask")
                        or "I need one more fact before I can answer that — "
                           "could you tell me more about your situation?"
                    )
                    await emit(chat_id, "strict_gate_blocked_answer", {
                        "reason": report.blocking_decision.get("reason"),
                        "forced_question": forced_q,
                        "uncertain_override_count":
                            report.blocking_decision.get("uncertain_override_count"),
                        "uncertain_prescriptive_count":
                            report.blocking_decision.get("uncertain_prescriptive_count"),
                    })
                    # Preserve the original draft + the gate report; switch
                    # the user-facing decision to ASK with the gate's question.
                    draft_answer_snapshot = dict(final_payload["answer"])
                    final_payload = {
                        "decision": "ask",
                        "ask": {
                            "question": forced_q,
                            "why_it_matters": report.blocking_decision.get("reason") or "",
                            "blocked_axioms": cited_axiom_ids,
                        },
                        "theorems_derived": [t["id"] for t in persisted_theorems],
                        "warnings": warnings + [{
                            "type": "strict_gate_forced_ask",
                            "reason": report.blocking_decision.get("reason"),
                        }],
                        "strict_gate_report": report_dict,
                        "strict_gate_blocked_draft_answer": draft_answer_snapshot,
                    }
                    final_text = forced_q

    elif decision == "ask":
        final_payload = {
            "decision": "ask",
            "ask": {
                "question": (payload.get("question") or "").strip(),
                "why_it_matters": (payload.get("why_it_matters") or "").strip(),
                "blocked_axioms": payload.get("blocked_axioms") or [],
            },
            "theorems_derived": [t["id"] for t in persisted_theorems],
            "warnings": [],
        }
        final_text = final_payload["ask"]["question"]
    else:
        # `incomplete` — stream ended without ASK or ANSWER. Fall back
        # to a soft ASK rather than fabricating a verdict.
        await emit(chat_id, "validation_decision_missing", {
            "raw_tail": raw_text[-400:],
        })
        final_payload = {
            "decision": "ask",
            "ask": {
                "question": (
                    "I started reasoning through your question but didn't finish — "
                    "could you sharpen what you most want to know, or share one more concrete fact?"
                ),
                "why_it_matters": "The graph walk didn't terminate cleanly.",
                "blocked_axioms": [],
            },
            "theorems_derived": [t["id"] for t in persisted_theorems],
            "warnings": [{"type": "no_terminal_marker"}],
        }
        final_text = final_payload["ask"]["question"]

    # Inject focuses (replay) and the canonical theorem map into payload
    # so the UI can render the full trace from the persisted message.
    final_payload["focus_chain"] = [m["payload"] for m in streamed_markers
                                     if m["name"] == "FOCUS"]
    final_payload["local_theorem_map"] = local_theorem_map
    final_payload["context"] = {
        "axiom_ids": [a["id"] for a in relevant_axioms],
        "edge_ids": [e["id"] for e in relevant_edges],
        "theorem_ids": [t["id"] for t in live_theorems],
    }

    cdb.update_message(msg_id, text=final_text, payload=final_payload)

    final_msg = cdb.get_message(msg_id)
    await emit(chat_id, "turn_finished", {
        "message_id": msg_id,
        "decision": decision if decision in ("ask", "answer") else "ask",
        "message": final_msg,
    })
    return final_msg


async def _emit_marker_event(chat_id: str, ev: dict, *,
                              available_axiom_ids: set[str],
                              live_theorem_ids: set[str]) -> None:
    """Translate a parser marker event into a UI-friendly SSE event."""
    name = ev["name"]
    payload = ev["payload"] or {}
    if name == "FOCUS":
        await emit(chat_id, "focus", {
            "axioms": payload.get("axioms") or [],
            "edges": payload.get("edges") or [],
            "note": payload.get("note") or "",
        })
    elif name == "THEOREM":
        await emit(chat_id, "theorem_proposed", payload)
    elif name == "BACKTRACK":
        await emit(chat_id, "backtrack_proposed", payload)
    elif name == "ASK":
        await emit(chat_id, "ask_proposed", payload)
    elif name == "ANSWER":
        await emit(chat_id, "answer_proposed", payload)


# ---------------------------------------------------------------------------
# Background scheduling
# ---------------------------------------------------------------------------

def start_in_background(chat_id: str, user_message_id: str, user_text: str) -> None:
    """Schedule a turn to run on the asyncio loop. Idempotent per chat:
    if a turn is already running we let it finish — the UI prevents the
    user from sending two messages back to back, and the turn lock here
    is purely a safety net."""
    if chat_id in _running_turns and not _running_turns[chat_id].done():
        return

    async def runner():
        try:
            await run_turn(chat_id, user_message_id, user_text)
        except Exception as e:
            tb = traceback.format_exc()[-1500:]
            await emit(chat_id, "fatal", {"error": str(e), "trace": tb})
        finally:
            _running_turns.pop(chat_id, None)

    _running_turns[chat_id] = asyncio.create_task(runner())
