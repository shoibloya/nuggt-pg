"""HTTP surface for /reason — mounted under /api/reason from main.py."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from ..config import ESSAYS_DIR
from ..ingest import parse_essay, chunk_essay
from . import db, extractor, refiner
from .inference_rules import (
    EDGE_TYPES, INFERENCE_RULES, MODALITIES, SCOPES, STRENGTH_ORDER,
)


def _commit_with_session_policy(action_id: str, *, decision: str) -> dict:
    """Approve a pending action, routing through the invariant gate
    when the session is a refine (so manual approvals are gated the
    same way as auto). Returns the apply result.
    """
    a = db.get_action(action_id)
    if not a:
        raise HTTPException(404, f"action {action_id} not found")
    sess_id = a.get("session_id")
    sess = db.get_session(sess_id) if sess_id else None
    if sess and sess.get("kind") == "refine":
        # Reconstruct invariants_start from the session's snapshot.
        snap = db.get_snapshot(sess["snapshot_id"]) if sess.get("snapshot_id") else None
        invariants_start = (snap or {}).get("invariants") or db.compute_invariants()
        return refiner.commit_action_with_invariant(
            action_id, decision=decision,
            session_start_invariants=invariants_start,
        )
    return extractor.commit_action(action_id, decision=decision)


router = APIRouter(prefix="/api/reason", tags=["reason"])


# ---------------------------------------------------------------------------
# Bootstrap data
# ---------------------------------------------------------------------------

@router.get("/inference-rules")
def get_inference_rules():
    return {
        "rules": INFERENCE_RULES,
        "edge_types": EDGE_TYPES,
        "strength_order": STRENGTH_ORDER,
        "modalities": MODALITIES,
        "scopes": SCOPES,
    }


@router.get("/essays")
def list_essays():
    """All available essays + a quick fingerprint of which already have
    extracted axioms (so the UI can show progress)."""
    out: list[dict] = []
    counts: dict[str, int] = {}
    for a in db.list_axioms(limit=10_000):
        counts[a["essay_slug"]] = counts.get(a["essay_slug"], 0) + 1
    for path in sorted(ESSAYS_DIR.glob("*.txt")):
        try:
            essay = parse_essay(path)
        except Exception:
            continue
        out.append({
            "slug": essay.slug,
            "title": essay.title,
            "date": essay.date,
            "url": essay.url,
            "n_axioms": counts.get(essay.slug, 0),
        })
    return {"essays": out}


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

class StartReq(BaseModel):
    essay_slug: str
    mode: str = "manual"  # 'manual' | 'auto'


@router.post("/sessions/start")
async def start_session(req: StartReq):
    """`async def` so the handler runs on the main FastAPI event loop —
    `extractor.start_in_background` schedules a Task on whatever loop
    is running at that moment, and we want it to be the long-lived
    server loop, not a one-shot worker thread loop."""
    if req.mode not in ("manual", "auto"):
        raise HTTPException(400, "mode must be 'manual' or 'auto'")
    path = ESSAYS_DIR / f"{req.essay_slug}.txt"
    if not path.exists():
        raise HTTPException(404, f"essay not found: {req.essay_slug}")
    sess = db.create_session(req.essay_slug, total_passages=0, mode=req.mode)
    extractor.start_in_background(sess["id"])
    return sess


@router.get("/sessions")
def get_sessions(limit: int = 50):
    return {"sessions": db.list_sessions(limit=limit)}


@router.get("/sessions/{session_id}")
def get_session(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    actions = db.list_actions(session_id=session_id, limit=500)
    return {"session": sess, "actions": actions}


class ModeReq(BaseModel):
    mode: str  # 'manual' | 'auto'


@router.post("/sessions/{session_id}/mode")
async def set_mode(session_id: str, req: ModeReq):
    if req.mode not in ("manual", "auto"):
        raise HTTPException(400, "mode must be 'manual' or 'auto'")
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    db.update_session(session_id, mode=req.mode)
    # If we just flipped to auto, flush any backlog of pending actions
    # in this session immediately. Without this the user has to also
    # click into the session for the auto-apply loop to wake.
    if req.mode == "auto":
        for a in db.list_actions(session_id=session_id, status="pending"):
            try:
                result = _commit_with_session_policy(a["id"], decision="auto")
                await extractor.emit(session_id, "action_applied",
                                      {"action_id": a["id"], "result": result, "by": "auto"})
            except refiner.InvariantViolation as iv:
                await extractor.emit(session_id, "action_invariant_rejected",
                                      {"action_id": a["id"], "reason": str(iv)})
            except Exception as e:
                await extractor.emit(session_id, "action_error",
                                      {"action_id": a["id"], "error": str(e)})
    await extractor.emit(session_id, "mode_changed", {"mode": req.mode})
    return db.get_session(session_id)


@router.post("/sessions/{session_id}/pause")
def pause_session(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    db.update_session(session_id, status="paused")
    return db.get_session(session_id)


@router.post("/sessions/{session_id}/resume")
async def resume_session(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    db.update_session(session_id, status="running")
    # If the runner has died (e.g. server restart), respawn the right
    # driver for the session's kind. start_in_background is a no-op
    # when a task is already alive.
    if sess.get("kind") == "refine":
        refiner.start_in_background(session_id)
    else:
        extractor.start_in_background(session_id)
    return db.get_session(session_id)


@router.post("/sessions/{session_id}/stop")
def stop_session(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    db.update_session(session_id, status="stopped")
    return db.get_session(session_id)


# ---------------------------------------------------------------------------
# Action approval
# ---------------------------------------------------------------------------

class ActionDecision(BaseModel):
    notes: str | None = None
    changes: dict | None = None  # for modify_axiom


@router.get("/actions")
def get_pending_actions(session_id: str | None = None, status: str = "pending"):
    return {"actions": db.list_actions(session_id=session_id, status=status, limit=500)}


@router.post("/actions/{action_id}/approve")
async def approve_action(action_id: str, _req: ActionDecision = ActionDecision()):
    try:
        result = _commit_with_session_policy(action_id, decision="manual")
    except refiner.InvariantViolation as iv:
        # User asked to apply but invariants vetoed. Surface as a
        # dedicated SSE event so the UI can show a helpful banner
        # instead of a generic 400 error toast.
        a = db.get_action(action_id)
        if a and a.get("session_id"):
            await extractor.emit(a["session_id"], "action_invariant_rejected",
                                  {"action_id": action_id, "reason": str(iv)})
        raise HTTPException(409, str(iv))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))
    a = db.get_action(action_id)
    await extractor.emit(a["session_id"], "action_applied",
                          {"action_id": action_id, "result": result, "by": "manual"})
    return {"ok": True, "result": result}


@router.post("/actions/{action_id}/reject")
async def reject_action_route(action_id: str, req: ActionDecision):
    try:
        extractor.reject_action(action_id, notes=req.notes)
    except Exception as e:
        raise HTTPException(400, str(e))
    a = db.get_action(action_id)
    await extractor.emit(a["session_id"], "action_rejected",
                          {"action_id": action_id, "notes": req.notes})
    return {"ok": True}


@router.post("/actions/{action_id}/modify")
async def modify_action(action_id: str, req: ActionDecision):
    """In manual mode the user can hand-edit a proposed axiom before
    approving. We mutate the action's payload in place and then commit
    it as if newly approved."""
    if not req.changes:
        raise HTTPException(400, "modify requires `changes`")
    a = db.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    if a["status"] != "pending":
        raise HTTPException(400, f"action is {a['status']}; cannot modify")
    new_payload = {**a["payload"], **req.changes}
    db.update_action_payload(action_id, new_payload)
    try:
        result = _commit_with_session_policy(action_id, decision="manual")
    except refiner.InvariantViolation as iv:
        await extractor.emit(a["session_id"], "action_invariant_rejected",
                              {"action_id": action_id, "reason": str(iv)})
        raise HTTPException(409, str(iv))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))
    await extractor.emit(a["session_id"], "action_applied",
                          {"action_id": action_id, "result": result, "by": "manual_modified"})
    return {"ok": True, "result": result}


# ---------------------------------------------------------------------------
# Graph view
# ---------------------------------------------------------------------------

@router.get("/graph")
def get_graph(essay_slug: str | None = None):
    axioms = db.list_axioms(essay_slug=essay_slug, limit=2000)
    edges = db.list_edges(limit=10_000)
    if essay_slug:
        # Filter edges to those touching THIS essay's axioms (so the UI
        # can render an essay-local subgraph).
        axiom_ids = {a["id"] for a in axioms}
        edges = [e for e in edges if e["from_axiom_id"] in axiom_ids or e["to_axiom_id"] in axiom_ids]
    return {
        "axioms": axioms,
        "edges": edges,
        "n_axioms": len(axioms),
        "n_edges": len(edges),
    }


@router.get("/predicates")
def get_predicates():
    return {"predicates": db.list_predicates(limit=500, with_counts=True)}


class MergePredReq(BaseModel):
    from_predicate: str
    to_predicate: str


# ---------------------------------------------------------------------------
# Refinement (post-extraction holistic pass)
# ---------------------------------------------------------------------------

class RefineStartReq(BaseModel):
    essay_slug: str
    mode: str = "manual"  # 'manual' | 'auto'


@router.post("/refine/start")
async def start_refine(req: RefineStartReq):
    """Spin up a refine session for `essay_slug`. Snapshot of the
    current graph is taken on the first turn of the run loop, so a
    user can hit `restore` to undo the entire pass."""
    if req.mode not in ("manual", "auto"):
        raise HTTPException(400, "mode must be 'manual' or 'auto'")
    path = ESSAYS_DIR / f"{req.essay_slug}.txt"
    if not path.exists():
        raise HTTPException(404, f"essay not found: {req.essay_slug}")
    # Refuse if there are no axioms for this essay yet (refining a
    # never-extracted essay would do nothing useful).
    n = len(db.list_axioms(essay_slug=req.essay_slug, limit=1))
    if n == 0:
        raise HTTPException(
            400,
            f"essay '{req.essay_slug}' has no axioms yet — extract first, then refine.",
        )
    sess = db.create_session(req.essay_slug, total_passages=0,
                              mode=req.mode, kind="refine")
    refiner.start_in_background(sess["id"])
    return sess


@router.get("/sessions/{session_id}/invariants")
def get_session_invariants(session_id: str):
    """Live invariants for the panel header. For refine sessions, also
    returns the snapshot's start invariants so the UI can show a
    used/floor bar."""
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    now = db.compute_invariants()
    out = {"now": now}
    if sess.get("snapshot_id"):
        snap = db.get_snapshot(sess["snapshot_id"])
        if snap:
            out["start"] = snap.get("invariants") or {}
            out["snapshot_id"] = sess["snapshot_id"]
            out["snapshot_label"] = snap.get("label")
    return out


@router.get("/snapshots")
def list_snapshots_route(session_id: str | None = None):
    return {"snapshots": db.list_snapshots(session_id=session_id, limit=100)}


@router.post("/snapshots/{snapshot_id}/restore")
async def restore_snapshot_route(snapshot_id: str):
    """Destructive restore — wipes current approved graph state and
    reinstates the snapshot. Used by the 'undo all refinement' button.
    Emits a session-scoped event if the snapshot belongs to a session."""
    try:
        result = db.restore_snapshot(snapshot_id)
    except ValueError as e:
        raise HTTPException(404, str(e))
    snap = db.get_snapshot(snapshot_id)
    if snap and snap.get("session_id"):
        await extractor.emit(snap["session_id"], "snapshot_restored",
                              {"snapshot_id": snapshot_id, **result})
    return {"ok": True, **result}


# ---------------------------------------------------------------------------
# Essay full text — needed by the refine UI's left panel
# ---------------------------------------------------------------------------

@router.get("/essays/{essay_slug}/paragraphs")
def get_essay_paragraphs(essay_slug: str):
    """Full essay returned as a list of paragraphs with indices, so the
    refine UI can render them with axiom-anchor badges in the margin."""
    path = ESSAYS_DIR / f"{essay_slug}.txt"
    if not path.exists():
        raise HTTPException(404, f"essay not found: {essay_slug}")
    essay = parse_essay(path)
    chunks = chunk_essay(essay)
    return {
        "slug": essay.slug,
        "title": essay.title,
        "date": essay.date,
        "url": essay.url,
        "paragraphs": [
            {"paragraph_idx": c.paragraph_idx, "text": c.text}
            for c in chunks
        ],
    }


# ---------------------------------------------------------------------------
# Predicate maintenance (existing)
# ---------------------------------------------------------------------------

@router.post("/predicates/merge")
def merge_predicates_route(req: MergePredReq):
    """Curator action — collapse `from` into `to`. Every axiom currently
    using `from` is rebound to `to`; the original predicate name is
    recorded in the rebound axiom's extractor_reason so the merge is
    auditable. The deletion is irreversible by API; only sqlite-side
    edits can resurrect the old predicate."""
    try:
        result = db.merge_predicates(
            from_name=req.from_predicate,
            to_name=req.to_predicate,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, **result}


# ---------------------------------------------------------------------------
# SSE stream
# ---------------------------------------------------------------------------

@router.get("/sessions/{session_id}/stream")
async def stream_session(session_id: str, after_id: int = 0):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")

    q = extractor.subscribe(session_id)

    async def event_gen():
        # Replay any history past after_id first, so a fresh client
        # sees what's already happened.
        for e in db.list_events(session_id, after_id=after_id, limit=2000):
            yield {"event": "msg", "data": json.dumps(e)}
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield {"event": "msg", "data": json.dumps(msg)}
                except asyncio.TimeoutError:
                    # Keep the connection alive across idle periods
                    # (proxies often kill silent connections after 30 s).
                    yield {"event": "ping", "data": "{}"}
                # If the session is finished and there's nothing in the
                # queue, end the stream so the client knows to stop.
                cur = db.get_session(session_id)
                if cur and cur["status"] in ("done", "stopped"):
                    if q.empty():
                        break
        finally:
            extractor.unsubscribe(session_id, q)

    return EventSourceResponse(event_gen())
