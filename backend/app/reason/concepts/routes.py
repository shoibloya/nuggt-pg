"""HTTP routes for the concept layer — mounted under /api/reason/concepts."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .. import db as base_db
from . import db as cdb
from . import clustering, curator


router = APIRouter(prefix="/api/reason/concepts", tags=["concepts"])


# ---------------------------------------------------------------------------
# Bootstrap data
# ---------------------------------------------------------------------------

@router.get("/stats")
def get_stats():
    """Snapshot of the concept layer right now — used by the UI overview
    panel and as a quick health-check after each curator session."""
    return cdb.corpus_stats()


@router.get("/edge-types")
def get_edge_types():
    return {"types": list(cdb.CONCEPT_EDGE_TYPES)}


@router.get("/")
def list_concepts(limit: int = 1000, with_members: bool = False):
    out = []
    for c in cdb.list_concepts(limit=limit):
        d = dict(c)
        if with_members:
            d["memberships"] = cdb.list_memberships_for_concept(c["id"])
        else:
            d["n_members"] = len(cdb.list_memberships_for_concept(c["id"]))
        out.append(d)
    return {"concepts": out}


@router.get("/concept-graph")
def get_concept_graph():
    """The concept-level graph — concepts as nodes, concept_edges as
    edges. Intended for an internal admin/debug view; the consultation
    layer never exposes this directly to end users."""
    concepts = cdb.list_concepts(limit=2000)
    edges = cdb.list_concept_edges(limit=10_000)
    members_count = {}
    for c in concepts:
        members_count[c["id"]] = len(cdb.list_memberships_for_concept(c["id"]))
    return {
        "concepts": [{**c, "n_members": members_count.get(c["id"], 0)}
                       for c in concepts],
        "concept_edges": edges,
    }


# NOTE: this catch-all route MUST stay below all specific routes (sessions,
# actions, concept-graph, etc.). FastAPI matches in declaration order, so
# putting it earlier would shadow `/sessions`, `/actions`, etc. and return
# "concept not found" 404s for them. Same reason it's also kept below the
# /sessions/* and /actions/* blocks further down — see the explicit guard
# at the very bottom of this file.


# ---------------------------------------------------------------------------
# Candidate preview (lets the UI show what the curator will see, BEFORE a run)
# ---------------------------------------------------------------------------

class PreviewReq(BaseModel):
    mode: str  # 'bootstrap' | 'incremental' | 'rebalance'
    essay_slug: str | None = None
    new_axiom_ids: list[str] | None = None
    flagged_concept_ids: list[str] | None = None


@router.post("/preview")
def preview_candidates(req: PreviewReq):
    if req.mode not in ("bootstrap", "incremental", "rebalance"):
        raise HTTPException(400, f"unknown mode: {req.mode}")
    scope: dict = {}
    if req.essay_slug:
        scope["essay_slug"] = req.essay_slug
    if req.new_axiom_ids:
        scope["new_axiom_ids"] = req.new_axiom_ids
    if req.flagged_concept_ids:
        scope["flagged_concept_ids"] = req.flagged_concept_ids
    clusters, bridges = curator._build_queue(req.mode, scope)
    return {
        "mode": req.mode,
        "scope": scope,
        "n_candidates": len(clusters),
        "n_bridges": len(bridges),
        "candidates": clusters[:50],   # cap for the UI
        "bridges": bridges[:30],
    }


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

class StartReq(BaseModel):
    mode: str
    approval_mode: str = "manual"   # 'manual' | 'auto'
    essay_slug: str | None = None
    new_axiom_ids: list[str] | None = None
    flagged_concept_ids: list[str] | None = None
    step_budget: int | None = None


@router.post("/sessions/start")
async def start_session(req: StartReq):
    if req.mode not in ("bootstrap", "incremental", "rebalance"):
        raise HTTPException(400, f"unknown mode: {req.mode}")
    if req.approval_mode not in ("manual", "auto"):
        raise HTTPException(400, "approval_mode must be 'manual' or 'auto'")
    scope: dict = {}
    if req.essay_slug:
        scope["essay_slug"] = req.essay_slug
    if req.new_axiom_ids:
        scope["new_axiom_ids"] = req.new_axiom_ids
    if req.flagged_concept_ids:
        scope["flagged_concept_ids"] = req.flagged_concept_ids

    budget = req.step_budget
    if budget is None:
        budget = curator.DEFAULT_STEP_BUDGET.get(req.mode, 0)

    sess = cdb.create_session(
        mode=req.mode, scope=scope,
        approval_mode=req.approval_mode, step_budget=budget,
    )
    curator.start_in_background(sess["id"])
    return sess


@router.get("/sessions")
def list_sessions(mode: str | None = None, limit: int = 50):
    return {"sessions": cdb.list_sessions(mode=mode, limit=limit)}


@router.get("/sessions/{session_id}")
def get_session(session_id: str):
    sess = cdb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    actions = cdb.list_actions(session_id=session_id, limit=500)
    return {"session": sess, "actions": actions}


class ModeReq(BaseModel):
    approval_mode: str  # 'manual' | 'auto'


@router.post("/sessions/{session_id}/mode")
async def set_mode(session_id: str, req: ModeReq):
    if req.approval_mode not in ("manual", "auto"):
        raise HTTPException(400, "approval_mode must be 'manual' or 'auto'")
    sess = cdb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    cdb.update_session(session_id, approval_mode=req.approval_mode)
    if req.approval_mode == "auto":
        # Flush backlog of pending actions immediately.
        for a in cdb.list_actions(session_id=session_id, status="pending"):
            try:
                result = curator.apply_concept_action(a["id"], decision="auto")
                await curator.emit(session_id, "action_applied",
                                    {"action_id": a["id"], "result": result, "by": "auto"})
            except curator.CuratorViolation as cv:
                cdb.update_action_status(
                    a["id"], status="rejected",
                    decision="invariant", notes=str(cv),
                )
                await curator.emit(session_id, "action_invariant_rejected",
                                    {"action_id": a["id"], "reason": str(cv)})
            except Exception as e:
                await curator.emit(session_id, "action_error",
                                    {"action_id": a["id"], "error": str(e)})
    await curator.emit(session_id, "mode_changed",
                       {"approval_mode": req.approval_mode})
    return cdb.get_session(session_id)


@router.post("/sessions/{session_id}/pause")
def pause_session(session_id: str):
    sess = cdb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    cdb.update_session(session_id, status="paused")
    return cdb.get_session(session_id)


@router.post("/sessions/{session_id}/resume")
async def resume_session(session_id: str):
    sess = cdb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    cdb.update_session(session_id, status="running")
    curator.start_in_background(session_id)
    return cdb.get_session(session_id)


@router.post("/sessions/{session_id}/stop")
def stop_session(session_id: str):
    sess = cdb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    cdb.update_session(session_id, status="stopped")
    return cdb.get_session(session_id)


# ---------------------------------------------------------------------------
# Action approval
# ---------------------------------------------------------------------------

class ActionDecision(BaseModel):
    notes: str | None = None
    changes: dict | None = None


@router.get("/actions")
def get_actions(session_id: str | None = None, status: str = "pending"):
    return {"actions": cdb.list_actions(session_id=session_id,
                                          status=status, limit=500)}


@router.get("/actions/{action_id}")
def get_action(action_id: str):
    a = cdb.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    return a


@router.post("/actions/{action_id}/approve")
async def approve_action(action_id: str, _req: ActionDecision = ActionDecision()):
    try:
        result = curator.apply_concept_action(action_id, decision="manual")
    except curator.CuratorViolation as cv:
        a = cdb.get_action(action_id)
        if a:
            cdb.update_action_status(action_id, status="rejected",
                                     decision="invariant", notes=str(cv))
            await curator.emit(a["session_id"], "action_invariant_rejected",
                                {"action_id": action_id, "reason": str(cv)})
        raise HTTPException(409, str(cv))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))
    a = cdb.get_action(action_id)
    await curator.emit(a["session_id"], "action_applied",
                        {"action_id": action_id, "result": result, "by": "manual"})
    return {"ok": True, "result": result}


@router.post("/actions/{action_id}/reject")
async def reject_action(action_id: str, req: ActionDecision):
    a = cdb.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    if a["status"] != "pending":
        raise HTTPException(400, f"action is {a['status']}; cannot reject")
    cdb.update_action_status(action_id, status="rejected",
                              decision="manual", notes=req.notes)
    await curator.emit(a["session_id"], "action_rejected",
                        {"action_id": action_id, "notes": req.notes})
    return {"ok": True}


@router.post("/actions/{action_id}/modify")
async def modify_action(action_id: str, req: ActionDecision):
    if not req.changes:
        raise HTTPException(400, "modify requires `changes`")
    a = cdb.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    if a["status"] != "pending":
        raise HTTPException(400, f"action is {a['status']}; cannot modify")
    new_payload = {**a["payload"], **req.changes}
    cdb.update_action_payload(action_id, new_payload)
    try:
        result = curator.apply_concept_action(action_id, decision="manual")
    except curator.CuratorViolation as cv:
        cdb.update_action_status(action_id, status="rejected",
                                 decision="invariant", notes=str(cv))
        await curator.emit(a["session_id"], "action_invariant_rejected",
                            {"action_id": action_id, "reason": str(cv)})
        raise HTTPException(409, str(cv))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))
    await curator.emit(a["session_id"], "action_applied",
                        {"action_id": action_id, "result": result,
                         "by": "manual_modified"})
    return {"ok": True, "result": result}


# ---------------------------------------------------------------------------
# SSE stream
# ---------------------------------------------------------------------------

@router.get("/sessions/{session_id}/stream")
async def stream_session(session_id: str, after_id: int = 0):
    sess = cdb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")

    q = curator.subscribe(session_id)

    async def event_gen():
        for e in cdb.list_events(session_id, after_id=after_id, limit=2000):
            yield {"event": "msg", "data": json.dumps(e)}
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield {"event": "msg", "data": json.dumps(msg)}
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
                cur = cdb.get_session(session_id)
                if cur and cur["status"] in ("done", "stopped"):
                    if q.empty():
                        break
        finally:
            curator.unsubscribe(session_id, q)

    return EventSourceResponse(event_gen())


# ---------------------------------------------------------------------------
# Catch-all concept detail — defined LAST so it cannot shadow /sessions,
# /actions, /concept-graph, /preview, /edge-types, or /stats.
# ---------------------------------------------------------------------------

@router.get("/{concept_id}")
def get_concept_detail(concept_id: str):
    c = cdb.get_concept(concept_id)
    if not c:
        raise HTTPException(404, "concept not found")
    members = cdb.list_memberships_for_concept(concept_id)
    member_axioms = []
    for m in members:
        a = base_db.get_axiom(m["axiom_id"])
        if a and a.get("status") == "approved":
            member_axioms.append({**a, "membership": m})
    edges_out = cdb.list_concept_edges(from_concept_id=concept_id)
    edges_in = cdb.list_concept_edges(to_concept_id=concept_id)
    return {
        "concept": c,
        "members": member_axioms,
        "concept_edges_out": edges_out,
        "concept_edges_in": edges_in,
    }
