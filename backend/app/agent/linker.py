"""LINKER agent — per-axiom cross-essay structural integration.

Phase 4 of AGENT_SYSTEM_DESIGN.md and the highest-impact piece of the
multi-agent system. Today's /reason extractor + refiner produce 6
disconnected essay-clusters; the Linker is what dissolves the islands.

CONTRACT:
  * Input: ONE axiom (the "focal axiom") and the coordinator-produced
    candidate set of cross-essay axioms.
  * Output: zero or more `propose_edge` actions, each with a verbatim
    evidence quote from BOTH the focal and candidate axioms.
  * Never extracts new axioms. Never proposes intra-essay edges (those
    are the Reader's job during initial extraction).
  * It is correct (and expected) for the Linker to emit zero edges
    per axiom in many cases. We score the Linker by the QUALITY of
    cross-essay edges it produces, not the count.

CANDIDATE GENERATION (the part the LLM does NOT do):
  We pre-compute a small (≤20) candidate set per focal axiom by
  combining three signals from the toolkit:
    1. Top-K cosine semantic neighbours from OTHER essays
       (this catches "same idea, different vocabulary" pairs)
    2. Predicate neighbours that happen to be cross-essay
       (this catches "different idea, same predicate" pairs)
    3. Graph neighbours of the top semantic seeds (depth=1)
       (this catches "structurally adjacent" pairs that cosine misses)
  All three pools are dedup'd and capped. The LLM then sees axiom
  text + ranked candidates and decides which (if any) deserve edges.

Why pre-compute candidates instead of letting the LLM tool-call?
  * Cost: tool-calling needs multi-turn LLM dialogs; candidate
    pre-compute is one prompt one response.
  * Determinism: we can replay the same candidate set across runs
    when debugging Linker quality.
  * We can swap in better retrieval (MMR, learned re-ranking, etc.)
    without touching the LLM prompt.
"""
from __future__ import annotations

import json
import re
from typing import Any

from ..reason import db as reason_db
from . import coordinator as coord
from . import db as adb
from . import llm as agent_llm
from . import prompts
from . import toolkit as tk


_AGENT_ROLE = "linker"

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


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------

def pick_candidates(focal: dict, *, k_semantic: int = 20,
                     k_predicate: int = 8,
                     k_graph_seeds: int = 3,
                     final_cap: int = 20) -> list[dict]:
    """Return cross-essay candidates for one focal axiom, ranked.

    Ranking signal mixes three pools and de-dups by axiom_id. Each
    candidate carries a `signals` dict that lists which pools surfaced
    it — useful both for the Linker prompt (showing the LLM why we
    surfaced it) and for the audit trail.
    """
    focal_id = focal["id"]
    focal_essay = focal["essay_slug"]
    by_id: dict[str, dict] = {}
    rank: dict[str, float] = {}

    sem = tk.semantic_neighbors(
        text=f"{focal.get('predicate','')}: {focal.get('natural','')}".strip(),
        k=k_semantic, exclude_axiom_ids=[focal_id], exclude_essay=focal_essay,
    )
    for i, ax in enumerate(sem):
        aid = ax["id"]
        # Cosine score is the primary signal; we additionally bias
        # toward the top of the list with a positional bonus that
        # decays with rank.
        score = float(ax.get("cosine", 0.0)) + 0.05 * max(0, 10 - i) / 10.0
        by_id[aid] = ax
        rank[aid] = max(rank.get(aid, -1), score)
        ax.setdefault("signals", []).append("semantic")

    pred = tk.predicate_neighbors(
        predicate=focal.get("predicate") or "", k=k_predicate,
    )
    for ax in pred:
        if ax["id"] == focal_id or ax.get("essay_slug") == focal_essay:
            continue
        aid = ax["id"]
        # Predicate match is a strong structural signal even when
        # cosine doesn't fire — bias it up so it survives the cap.
        score = 0.55 + 0.05  # baseline predicate-match score
        if aid in by_id:
            by_id[aid]["signals"].append("predicate")
        else:
            by_id[aid] = ax
            ax.setdefault("signals", []).append("predicate")
        rank[aid] = max(rank.get(aid, -1), score)

    # Graph expansion off the top-K cosine seeds. We only walk hops
    # along structural edge types (refines/implies/overrides/contradicts/
    # equivalent); supports edges are too noisy to seed expansion.
    structural_edges = ["refines", "implies", "overrides",
                         "contradicts", "equivalent"]
    seeds = [s["id"] for s in sem[:k_graph_seeds]]
    for seed_id in seeds:
        for hop in tk.graph_neighbors(
            axiom_id=seed_id, edge_types=structural_edges,
            depth=1, limit=8,
        ):
            # graph_neighbors returns {"axiom": {...}, "via_edge": {...},
            # "hops": int} — flatten to a candidate-shaped dict.
            ax = hop.get("axiom") or {}
            aid = ax.get("id")
            if not aid:
                continue
            if aid == focal_id or ax.get("essay_slug") == focal_essay:
                continue
            score = 0.50  # baseline graph-walk score
            if aid in by_id:
                by_id[aid]["signals"].append("graph")
            else:
                cand = dict(ax)
                cand["signals"] = ["graph"]
                cand["via_edge"] = hop.get("via_edge")
                by_id[aid] = cand
            rank[aid] = max(rank.get(aid, -1), score)

    ranked = sorted(by_id.values(),
                     key=lambda a: (-rank.get(a["id"], 0.0), a["id"]))
    return ranked[:final_cap]


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _format_candidate(ax: dict, *, score: float | None) -> str:
    sig = ",".join(sorted(set(ax.get("signals") or [])))
    score_tag = f"  [score={score:.2f}]" if score is not None else ""
    return (
        f"- {ax['id']}  predicate={ax['predicate']}  "
        f"strength={ax['strength']}  modality={ax.get('modality','default')}  "
        f"signals={sig}{score_tag}\n"
        f"    essay:    {ax['essay_slug']}#p{ax['paragraph_idx']}\n"
        f"    natural:  {ax['natural']}\n"
        f"    verbatim: \"{(ax.get('verbatim') or '')[:300]}\""
    )


def _build_linker_user(focal: dict, candidates: list[dict]) -> str:
    if not candidates:
        cand_block = ("(no cross-essay candidates surfaced — "
                       "respond with an empty edges list)")
    else:
        # Re-derive the rank for display only.
        cand_lines: list[str] = []
        for ax in candidates:
            score = ax.get("cosine")
            cand_lines.append(_format_candidate(ax, score=score))
        cand_block = "\n\n".join(cand_lines)

    return f"""FOCAL AXIOM (the one we're linking):
  id:        {focal['id']}
  predicate: {focal['predicate']}
  strength:  {focal['strength']}
  modality:  {focal.get('modality','default')}
  scope:     {focal.get('scope','generic')}
  essay:     {focal['essay_slug']}#p{focal['paragraph_idx']}
  natural:   {focal['natural']}
  verbatim:  "{focal.get('verbatim','')}"

══════════════════════════════════════════════════════════════════════
CROSS-ESSAY CANDIDATES (top {len(candidates)} by combined cosine +
predicate + graph signals; all from essays OTHER than {focal['essay_slug']}).
══════════════════════════════════════════════════════════════════════
{cand_block}

──────────────────────────────────────────────────────────────────────
For each candidate that has a REAL structural relationship to the
focal axiom (per the rules in your system prompt), emit an edge in
the JSON output. Otherwise emit an empty `edges` list — silence is
better than noise.

Both `from_axiom_id` and `to_axiom_id` MUST come from the focal id
({focal['id']}) and the candidate ids above. Do NOT invent ids and
do NOT reference axioms outside this candidate set."""


# ---------------------------------------------------------------------------
# Single-axiom runner
# ---------------------------------------------------------------------------

async def link_axiom(*, session_id: str, focal_axiom: dict,
                      auto_apply: bool, stream: bool = False,
                      candidate_cap: int = 20) -> dict:
    """Run the Linker on ONE axiom. Returns a per-axiom summary."""
    candidates = pick_candidates(focal_axiom, final_cap=candidate_cap)
    adb.emit_event(
        session_id=session_id,
        type="linker_axiom_started",
        payload={"axiom_id": focal_axiom["id"],
                  "predicate": focal_axiom["predicate"],
                  "essay_slug": focal_axiom["essay_slug"],
                  "n_candidates": len(candidates),
                  "candidate_ids": [c["id"] for c in candidates]},
        agent_role=_AGENT_ROLE,
    )

    if not candidates:
        # No need to spend an LLM call when the candidate set is empty.
        adb.emit_event(
            session_id=session_id,
            type="linker_axiom_done",
            payload={"axiom_id": focal_axiom["id"],
                      "applied_edges": [], "rejected": [],
                      "n_candidates": 0,
                      "skip_reason": "no candidates"},
            agent_role=_AGENT_ROLE,
        )
        adb.increment_session_counters(session_id, steps=1)
        return {"axiom_id": focal_axiom["id"], "applied_edges": [],
                "rejected": [], "decision": "no_candidates",
                "n_candidates": 0,
                "llm": {"input_tokens": 0, "output_tokens": 0,
                          "cost_cents": 0, "elapsed_ms": 0}}

    user_prompt = _build_linker_user(focal_axiom, candidates)

    async def _on_delta(delta: str) -> None:
        adb.emit_event(
            session_id=session_id,
            type="linker_thought_delta",
            payload={"axiom_id": focal_axiom["id"], "text": delta},
            agent_role=_AGENT_ROLE,
        )

    res = await agent_llm.call_llm(
        system=prompts.LINKER_SYS,
        user=user_prompt,
        session_id=session_id,
        agent_role=_AGENT_ROLE,
        on_delta=_on_delta if stream else None,
        label=f"linker/{focal_axiom['id']}",
        max_tokens=4_000,  # Linker output is small (a JSON list); cap budget low
    )

    parsed = _extract_json(res.text)
    if not parsed:
        adb.emit_event(
            session_id=session_id,
            type="linker_parse_error",
            payload={"axiom_id": focal_axiom["id"],
                      "raw_chars": len(res.text)},
            agent_role=_AGENT_ROLE,
        )
        return {"axiom_id": focal_axiom["id"], "applied_edges": [],
                "rejected": [{"type": "propose_edge",
                                "invariant": "linker.parse_error",
                                "notes": f"raw_chars={len(res.text)}"}],
                "decision": "parse_error",
                "n_candidates": len(candidates),
                "llm": _llm_dict(res)}

    valid_target_ids = {c["id"] for c in candidates} | {focal_axiom["id"]}
    applied: list[dict] = []
    rejected: list[dict] = []
    for e in parsed.get("edges") or []:
        from_id = (e.get("from_axiom_id") or "").strip()
        to_id = (e.get("to_axiom_id") or "").strip()
        if from_id not in valid_target_ids or to_id not in valid_target_ids:
            rejected.append({
                "type": "propose_edge",
                "invariant": "linker.ref_off_candidate_set",
                "notes": f"from={from_id!r} to={to_id!r}",
            })
            continue
        if from_id == to_id:
            rejected.append({
                "type": "propose_edge",
                "invariant": "linker.self_loop",
                "notes": f"both ends={from_id}",
            })
            continue
        edge_payload = {
            "from_axiom_id": from_id,
            "to_axiom_id": to_id,
            "type": (e.get("type") or "supports").strip(),
            "natural": (e.get("natural") or "")[:500],
            "condition": e.get("condition") or "",
            "strength": "usual",
            "extractor_reason": (e.get("extractor_reason") or "")[:1000],
            # Evidence quotes — we persist them in the action payload
            # so the audit trail keeps them even though the canonical
            # /reason edge schema doesn't have a column for them.
            "evidence_focal": (e.get("evidence_focal") or "")[:300],
            "evidence_candidate": (e.get("evidence_candidate") or "")[:300],
            "linker_origin": True,
        }
        action = coord.propose(
            session_id=session_id,
            agent_role=_AGENT_ROLE,
            type="propose_edge",
            payload=edge_payload,
            reason=(e.get("extractor_reason") or "")[:1000],
            auto_apply=auto_apply,
        )
        if action["status"] in {"applied", "auto_applied"} and \
           action.get("applied_edge_id"):
            applied.append({
                "id": action["applied_edge_id"],
                "action_id": action["id"],
                "type": edge_payload["type"],
                "from_axiom_id": from_id,
                "to_axiom_id": to_id,
                "evidence_focal": edge_payload["evidence_focal"],
                "evidence_candidate": edge_payload["evidence_candidate"],
            })
        elif action["status"] == "rejected":
            rejected.append({
                "action_id": action["id"],
                "type": "propose_edge",
                "invariant": action.get("rejection_invariant"),
                "notes": action.get("notes"),
            })

    summary = {
        "axiom_id": focal_axiom["id"],
        "decision": "linked",
        "applied_edges": applied,
        "rejected": rejected,
        "n_candidates": len(candidates),
        "thinking": (parsed.get("thinking") or "")[:1000],
        "raw_response_chars": len(res.text),
        "llm": _llm_dict(res),
    }
    adb.emit_event(
        session_id=session_id,
        type="linker_axiom_done",
        payload=summary,
        agent_role=_AGENT_ROLE,
    )
    adb.increment_session_counters(session_id, steps=1)
    return summary


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

async def run_link_axioms(*, session_id: str, axiom_ids: list[str],
                            auto_apply: bool, stream: bool = False,
                            candidate_cap: int = 20) -> dict:
    """Run the Linker over a list of axiom ids, sequentially. We run
    serially (not in parallel) because parallel applies could race
    each other on the duplicate-edge invariant — the coordinator's
    duplicate check is read-then-write, not atomic. Sequential keeps
    determinism and makes the audit log trivially replayable."""
    n_applied = 0
    n_rejected = 0
    n_no_candidates = 0
    n_parse_errors = 0
    per_axiom: list[dict] = []
    for aid in axiom_ids:
        focal = reason_db.get_axiom(aid)
        if not focal:
            adb.emit_event(
                session_id=session_id,
                type="linker_axiom_missing",
                payload={"axiom_id": aid},
                agent_role=_AGENT_ROLE,
            )
            continue
        try:
            per = await link_axiom(
                session_id=session_id, focal_axiom=focal,
                auto_apply=auto_apply, stream=stream,
                candidate_cap=candidate_cap,
            )
        except Exception as exc:
            adb.emit_event(
                session_id=session_id,
                type="linker_axiom_error",
                payload={"axiom_id": aid, "error": str(exc)},
                agent_role=_AGENT_ROLE,
            )
            per_axiom.append({"axiom_id": aid, "decision": "error",
                                "error": str(exc)})
            continue
        per_axiom.append(per)
        n_applied += len(per.get("applied_edges", []))
        n_rejected += len(per.get("rejected", []))
        if per.get("decision") == "no_candidates":
            n_no_candidates += 1
        elif per.get("decision") == "parse_error":
            n_parse_errors += 1

    return {
        "n_axioms": len(axiom_ids),
        "n_axioms_no_candidates": n_no_candidates,
        "n_axioms_parse_errors": n_parse_errors,
        "n_edges_applied": n_applied,
        "n_rejected": n_rejected,
        "per_axiom": per_axiom,
    }


def _llm_dict(res: agent_llm.LLMResult) -> dict:
    return {"input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_cents": res.cost_cents,
            "elapsed_ms": res.elapsed_ms}
