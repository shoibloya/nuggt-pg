"""FastAPI routes for /api/agent.

This is the HTTP surface of the multi-agent system. The routes are
deliberately thin; all logic lives in coordinator.py / toolkit.py /
agent modules. Routes do parameter validation and call into those.

Naming convention:
  - /api/agent/sessions/...    session lifecycle + history
  - /api/agent/actions/...     proposed actions (queue + approval)
  - /api/agent/tickets/...     work tickets (Auditor output)
  - /api/agent/snapshots/...   versioned graph state checkpoints
  - /api/agent/metrics         live 5-metric stats (cheap)
  - /api/agent/diagnostics/... heavier per-axiom / per-essay reports

Routes that START agent work (extract / rebalance / synth) come in
later phases when the agents themselves are wired in.
"""
from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from ..reason import db as reason_db
from . import adjudicator as adjudicator_mod
from . import auditor as auditor_mod
from . import coordinator as coord
from . import db as adb
from . import linker as linker_mod
from . import reader as reader_mod
from . import synthesizer as synthesizer_mod
from . import toolkit as tk


router = APIRouter(prefix="/api/agent", tags=["agent"])

# Session-scoped background tasks. We keep references so the GC doesn't
# drop them (asyncio.create_task returns a weak handle in some setups).
_BG_TASKS: dict[str, asyncio.Task] = {}


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

class StartSessionReq(BaseModel):
    mode: str = Field(...,
                       description="extract_essay | rebalance | targeted")
    scope: dict = Field(default_factory=dict)
    approval_mode: str = Field(default="manual",
                                description="auto | manual")
    step_budget: int = 0
    notes: str | None = None


@router.post("/sessions/start")
async def start_session(req: StartSessionReq):
    if req.mode not in {"extract_essay", "rebalance", "targeted"}:
        raise HTTPException(400, f"unknown mode: {req.mode!r}")
    if req.approval_mode not in {"auto", "manual"}:
        raise HTTPException(400, f"unknown approval_mode: {req.approval_mode!r}")
    sess = coord.start_session(
        mode=req.mode, scope=req.scope,
        approval_mode=req.approval_mode,
        step_budget=req.step_budget,
        notes=req.notes,
    )
    return sess


# ---------------------------------------------------------------------------
# Reader-driven essay extraction (Phase 3)
# ---------------------------------------------------------------------------

class ExtractEssayReq(BaseModel):
    essay_slug: str
    approval_mode: str = Field(default="manual")
    stream: bool = True
    start_idx: int = 0
    limit: int | None = None
    notes: str | None = None


@router.post("/extract")
async def extract_essay(req: ExtractEssayReq):
    """Start a Reader-driven extraction session for one essay.

    Returns immediately with the new session id. The actual work runs
    in the background; the UI subscribes to /sessions/{id}/stream for
    live PG-voice narration + per-paragraph progress.

    auto-mode: every applied axiom hits the canonical /reason graph as
    soon as invariants pass. manual: actions land in the queue and the
    UI must approve each one before the next paragraph runs.
    """
    if req.approval_mode not in {"auto", "manual"}:
        raise HTTPException(400, f"unknown approval_mode: {req.approval_mode!r}")
    sess = coord.start_session(
        mode="extract_essay",
        scope={"essay_slug": req.essay_slug,
                "start_idx": req.start_idx,
                "limit": req.limit},
        approval_mode=req.approval_mode,
        step_budget=0,
        notes=req.notes,
    )
    sid = sess["id"]
    auto_apply = (req.approval_mode == "auto")

    async def _runner():
        try:
            summary = await reader_mod.run_extract_essay(
                session_id=sid,
                essay_slug=req.essay_slug,
                auto_apply=auto_apply,
                stream=req.stream,
                start_idx=req.start_idx,
                limit=req.limit,
            )
            adb.emit_event(
                session_id=sid, type="extract_summary",
                payload=summary, agent_role="reader",
            )
            coord.finish_session(sid, status="done",
                                  notes="reader extraction complete")
        except FileNotFoundError as exc:
            adb.emit_event(
                session_id=sid, type="extract_error",
                payload={"error": str(exc), "kind": "essay_not_found"},
                agent_role="reader",
            )
            coord.finish_session(sid, status="error", notes=str(exc))
        except Exception as exc:
            import traceback as tb
            adb.emit_event(
                session_id=sid, type="extract_error",
                payload={"error": str(exc), "trace": tb.format_exc()[-2000:]},
                agent_role="reader",
            )
            coord.finish_session(sid, status="error", notes=str(exc))
        finally:
            _BG_TASKS.pop(sid, None)

    task = asyncio.create_task(_runner())
    _BG_TASKS[sid] = task
    return {"session_id": sid, "approval_mode": req.approval_mode,
            "background": True}


# ---------------------------------------------------------------------------
# Linker-driven cross-essay edge sweep (Phase 4)
# ---------------------------------------------------------------------------

class LinkAxiomsReq(BaseModel):
    axiom_ids: list[str] | None = Field(
        default=None,
        description="Explicit axiom ids to link. If omitted, the "
                     "coordinator picks all axioms from `essay_slug` (if "
                     "given) or the most recently-added N axioms.")
    essay_slug: str | None = None
    limit: int | None = 50
    approval_mode: str = Field(default="manual")
    stream: bool = False
    candidate_cap: int = 20
    notes: str | None = None


@router.post("/link")
async def link_axioms(req: LinkAxiomsReq):
    """Run the Linker over a set of focal axioms.

    Targeting rules (in order):
      * If `axiom_ids` is given, use exactly that list.
      * Else if `essay_slug` is given, use all axioms from that essay
        (capped by `limit`).
      * Else: take the most recently added `limit` axioms (the typical
        "I just ran extract; now sweep cross-essay edges" workflow).
    """
    if req.approval_mode not in {"auto", "manual"}:
        raise HTTPException(400, f"unknown approval_mode: {req.approval_mode!r}")

    # Resolve target axioms.
    if req.axiom_ids:
        ids = list(req.axiom_ids)
    elif req.essay_slug:
        rows = reason_db.list_axioms(
            essay_slug=req.essay_slug, limit=(req.limit or 1000),
        )
        ids = [r["id"] for r in rows]
    else:
        with reason_db.conn() as c:
            rs = c.execute(
                "SELECT id FROM axioms WHERE status='approved' "
                "ORDER BY created_at DESC LIMIT ?",
                (int(req.limit or 50),),
            ).fetchall()
        ids = [r["id"] for r in rs]
    if not ids:
        raise HTTPException(404,
                              "no axioms matched the targeting rules")

    sess = coord.start_session(
        mode="targeted",
        scope={"task": "link", "essay_slug": req.essay_slug,
                "axiom_ids": ids[:200], "n_axioms": len(ids)},
        approval_mode=req.approval_mode,
        step_budget=len(ids),
        notes=req.notes or f"linker run over {len(ids)} axioms",
    )
    sid = sess["id"]
    auto_apply = (req.approval_mode == "auto")

    async def _runner():
        try:
            summary = await linker_mod.run_link_axioms(
                session_id=sid, axiom_ids=ids,
                auto_apply=auto_apply, stream=req.stream,
                candidate_cap=req.candidate_cap,
            )
            adb.emit_event(
                session_id=sid, type="link_summary",
                payload=summary, agent_role="linker",
            )
            coord.finish_session(sid, status="done",
                                  notes="linker run complete")
        except Exception as exc:
            import traceback as tb
            adb.emit_event(
                session_id=sid, type="link_error",
                payload={"error": str(exc),
                          "trace": tb.format_exc()[-2000:]},
                agent_role="linker",
            )
            coord.finish_session(sid, status="error", notes=str(exc))
        finally:
            _BG_TASKS.pop(sid, None)

    task = asyncio.create_task(_runner())
    _BG_TASKS[sid] = task
    return {"session_id": sid, "n_axioms": len(ids),
            "approval_mode": req.approval_mode, "background": True}


# ---------------------------------------------------------------------------
# Auditor (Phase 5) — pure-code structural-health check + ticket producer
# ---------------------------------------------------------------------------

class AuditReq(BaseModel):
    session_id: str | None = Field(
        default=None,
        description="If given, deficits become real tickets attributed "
                     "to this session. If null, audit is preview-only.")
    targets: dict[str, float] | None = None
    island_top_n: int = 50
    coverage_top_n: int = 50
    emit_tickets: bool = True


@router.post("/audit")
async def audit(req: AuditReq):
    """Run the Auditor against the live graph. Returns metrics, deficits,
    and (if `session_id` is provided and emit_tickets=True) created tickets.

    Always non-destructive against the canonical /reason graph. The
    only side-effects are: agent_tickets rows + one auditor_run event.
    """
    return auditor_mod.run_audit(
        session_id=req.session_id,
        targets=req.targets,
        island_top_n=req.island_top_n,
        coverage_top_n=req.coverage_top_n,
        emit_tickets=bool(req.session_id and req.emit_tickets),
    )


@router.get("/sessions/{session_id}/should_stop")
async def session_should_stop(session_id: str, step_budget: int = 0,
                                history_window: int = 3):
    """Coordinator-facing stop-decision endpoint. Used by the UI to
    decide whether to flip a long-running session to 'done', and by
    automated runners to halt themselves at the right time."""
    return auditor_mod.should_stop(
        session_id=session_id,
        step_budget=step_budget,
        history_window=history_window,
    )


# ---------------------------------------------------------------------------
# Adjudicator (Phase 6) — per-axiom tension/exception resolver
# ---------------------------------------------------------------------------

class AdjudicateReq(BaseModel):
    axiom_ids: list[str] | None = Field(
        default=None,
        description="Explicit axiom ids to adjudicate. If omitted, the "
                     "coordinator pulls prescriptive axioms with no "
                     "existing override/contradicts edge.")
    limit: int | None = 50
    approval_mode: str = Field(default="manual")
    stream: bool = False
    candidate_cap: int = 18
    notes: str | None = None


@router.post("/adjudicate")
async def adjudicate(req: AdjudicateReq):
    """Run the Adjudicator over a set of focal prescriptive axioms.

    Targeting:
      * If `axiom_ids` is given, use exactly that list.
      * Else: use the Auditor's prescriptive-without-tension list,
        capped at `limit`.
    """
    if req.approval_mode not in {"auto", "manual"}:
        raise HTTPException(400, f"unknown approval_mode: {req.approval_mode!r}")
    if req.axiom_ids:
        ids = list(req.axiom_ids)
    else:
        rows = auditor_mod._prescriptive_without_tension(
            top_n=int(req.limit or 50))
        ids = [r["id"] for r in rows]
    if not ids:
        raise HTTPException(404,
                              "no axioms matched the targeting rules "
                              "(corpus may already be fully tensioned)")
    sess = coord.start_session(
        mode="targeted",
        scope={"task": "adjudicate", "axiom_ids": ids[:200],
                "n_axioms": len(ids)},
        approval_mode=req.approval_mode,
        step_budget=len(ids),
        notes=req.notes or f"adjudicator run over {len(ids)} axioms",
    )
    sid = sess["id"]
    auto_apply = (req.approval_mode == "auto")

    async def _runner():
        try:
            summary = await adjudicator_mod.run_adjudicate_axioms(
                session_id=sid, axiom_ids=ids,
                auto_apply=auto_apply, stream=req.stream,
                candidate_cap=req.candidate_cap,
            )
            adb.emit_event(session_id=sid, type="adjudicate_summary",
                            payload=summary, agent_role="adjudicator")
            coord.finish_session(sid, status="done",
                                  notes="adjudicator run complete")
        except Exception as exc:
            import traceback as tb
            adb.emit_event(session_id=sid, type="adjudicate_error",
                            payload={"error": str(exc),
                                      "trace": tb.format_exc()[-2000:]},
                            agent_role="adjudicator")
            coord.finish_session(sid, status="error", notes=str(exc))
        finally:
            _BG_TASKS.pop(sid, None)

    task = asyncio.create_task(_runner())
    _BG_TASKS[sid] = task
    return {"session_id": sid, "n_axioms": len(ids),
            "approval_mode": req.approval_mode, "background": True}


# ---------------------------------------------------------------------------
# Synthesizer (Phase 6) — multi-axiom cluster-level edge proposer
# ---------------------------------------------------------------------------

class SynthesizeReq(BaseModel):
    mode: str = Field(...,
                       description="'predicates' | 'seeds'")
    predicates: list[str] | None = None
    seed_ids: list[str] | None = None
    cluster_cap: int = 12
    approval_mode: str = Field(default="manual")
    stream: bool = False
    notes: str | None = None


@router.post("/synthesize")
async def synthesize(req: SynthesizeReq):
    """Run the Synthesizer over either predicate-clusters or
    semantic-seed-clusters. Both modes accept multiple cluster keys
    in one session.
    """
    if req.approval_mode not in {"auto", "manual"}:
        raise HTTPException(400, f"unknown approval_mode: {req.approval_mode!r}")
    if req.mode not in {"predicates", "seeds"}:
        raise HTTPException(400,
                              "mode must be 'predicates' or 'seeds'")
    if req.mode == "predicates" and not req.predicates:
        raise HTTPException(400, "predicates required for mode=predicates")
    if req.mode == "seeds" and not req.seed_ids:
        raise HTTPException(400, "seed_ids required for mode=seeds")

    n = len(req.predicates or req.seed_ids or [])
    sess = coord.start_session(
        mode="targeted",
        scope={"task": "synthesize", "synth_mode": req.mode,
                "predicates": req.predicates,
                "seed_ids": req.seed_ids,
                "n_clusters": n, "cluster_cap": req.cluster_cap},
        approval_mode=req.approval_mode,
        step_budget=n,
        notes=req.notes or f"synthesizer run over {n} clusters",
    )
    sid = sess["id"]
    auto_apply = (req.approval_mode == "auto")

    async def _runner():
        try:
            if req.mode == "predicates":
                summary = await synthesizer_mod.run_synthesize_predicates(
                    session_id=sid, predicates=req.predicates or [],
                    auto_apply=auto_apply, stream=req.stream,
                    cluster_cap=req.cluster_cap,
                )
            else:
                summary = await synthesizer_mod.run_synthesize_seeds(
                    session_id=sid, seed_ids=req.seed_ids or [],
                    auto_apply=auto_apply, stream=req.stream,
                    cluster_cap=req.cluster_cap,
                )
            adb.emit_event(session_id=sid, type="synthesize_summary",
                            payload=summary, agent_role="synthesizer")
            coord.finish_session(sid, status="done",
                                  notes="synthesizer run complete")
        except Exception as exc:
            import traceback as tb
            adb.emit_event(session_id=sid, type="synthesize_error",
                            payload={"error": str(exc),
                                      "trace": tb.format_exc()[-2000:]},
                            agent_role="synthesizer")
            coord.finish_session(sid, status="error", notes=str(exc))
        finally:
            _BG_TASKS.pop(sid, None)

    task = asyncio.create_task(_runner())
    _BG_TASKS[sid] = task
    return {"session_id": sid, "n_clusters": n,
            "approval_mode": req.approval_mode, "background": True}


@router.get("/sessions")
async def list_sessions(mode: str | None = None, status: str | None = None,
                         limit: int = 50):
    return {"items": adb.list_sessions(mode=mode, status=status, limit=limit)}


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    sess = adb.get_session(session_id)
    if not sess:
        raise HTTPException(404, "session not found")
    return sess


@router.post("/sessions/{session_id}/finish")
async def finish_session(session_id: str, status: str = "done",
                          notes: str | None = None):
    if status not in {"done", "stopped", "error", "paused"}:
        raise HTTPException(400, f"unknown status: {status!r}")
    return coord.finish_session(session_id, status=status, notes=notes)


@router.get("/sessions/{session_id}/events")
async def session_events(session_id: str, after_id: int = 0,
                          types: str | None = None, limit: int = 500):
    type_list = [t.strip() for t in types.split(",")] if types else None
    return {"items": adb.list_events(session_id=session_id,
                                       after_id=after_id,
                                       types=type_list, limit=limit)}


@router.get("/sessions/{session_id}/stream")
async def session_stream(session_id: str, after_id: int = 0):
    """Live SSE stream of session events. Long-poll on the events
    table — cheap for short sessions, fine for long ones (the table
    is small and indexed by session+id).

    Frontend usage: open EventSource('/api/agent/sessions/SID/stream')
    and re-render on every `event` payload.
    """
    if not adb.get_session(session_id):
        raise HTTPException(404, "session not found")

    async def event_gen():
        cursor = after_id
        # Initial primer so EventSource fires `onopen` immediately.
        yield {"event": "ping", "data": json.dumps({"ts": time.time()})}
        idle_pings = 0
        while True:
            evs = adb.list_events(session_id=session_id,
                                    after_id=cursor, limit=200)
            if evs:
                idle_pings = 0
                for ev in evs:
                    cursor = max(cursor, int(ev["id"]))
                    yield {"event": "log", "data": json.dumps(ev)}
            else:
                # Keepalive every ~30s so proxies don't tear the stream.
                idle_pings += 1
                if idle_pings >= 6:
                    yield {"event": "ping",
                            "data": json.dumps({"ts": time.time()})}
                    idle_pings = 0
            sess = adb.get_session(session_id)
            if sess and sess["status"] in {"done", "stopped", "error"}:
                yield {"event": "done",
                        "data": json.dumps({"status": sess["status"],
                                              "session_id": session_id})}
                return
            await asyncio.sleep(0.5)

    return EventSourceResponse(
        event_gen(),
        headers={"Cache-Control": "no-cache, no-transform",
                  "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Actions (manual approval queue)
# ---------------------------------------------------------------------------

@router.get("/actions")
async def list_actions(session_id: str | None = None,
                        status: str | None = None,
                        agent_role: str | None = None,
                        type: str | None = None,
                        limit: int = 500):
    return {"items": adb.list_actions(session_id=session_id, status=status,
                                        agent_role=agent_role, type=type,
                                        limit=limit)}


@router.get("/actions/{action_id}")
async def get_action(action_id: str):
    a = adb.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    return a


@router.get("/actions/{action_id}/trace")
async def trace_action(action_id: str):
    """Full traceability bundle for one action: the action itself, the
    session it belongs to, the ticket (if any) that requested it, and
    the events emitted around it. Replaces ad-hoc DB poking when
    debugging."""
    a = adb.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    sess = adb.get_session(a["session_id"])
    ticket = adb.get_ticket(a["ticket_id"]) if a.get("ticket_id") else None
    # Pull all events that name this action_id explicitly. (Tool calls
    # made by the agent on behalf of this action will reference its id.)
    with adb.conn() as c:
        rows = c.execute(
            """SELECT * FROM agent_events
               WHERE action_id=? OR session_id=?
               ORDER BY id ASC""",
            (action_id, a["session_id"]),
        ).fetchall()
    events = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload_json"])
        except Exception:
            d["payload"] = None
        if d.get("action_id") == action_id:
            events.append(d)
    return {"action": a, "session": sess, "ticket": ticket,
            "events": events}


class DecideActionReq(BaseModel):
    decided_by: str = Field(default="user",
                              description="user | system | <username>")
    notes: str | None = None


@router.post("/actions/{action_id}/approve")
async def approve_action(action_id: str, req: DecideActionReq):
    return coord.apply_action(action_id, decided_by=req.decided_by,
                                decision="manual_approve")


@router.post("/actions/{action_id}/reject")
async def reject_action(action_id: str, req: DecideActionReq):
    a = adb.get_action(action_id)
    if not a:
        raise HTTPException(404, "action not found")
    if a["status"] in {"applied", "auto_applied"}:
        raise HTTPException(409, "action already applied; cannot reject")
    adb.resolve_action(
        action_id, status="rejected", decision="manual_reject",
        decided_by=req.decided_by, notes=req.notes,
    )
    adb.emit_event(
        session_id=a["session_id"],
        type="action_rejected",
        payload={"action_id": action_id,
                  "invariant": "user_rejected",
                  "detail": req.notes,
                  "type": a["type"]},
        agent_role=a["agent_role"],
        action_id=action_id,
        ticket_id=a.get("ticket_id"),
    )
    return adb.get_action(action_id)


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------

@router.get("/tickets")
async def list_tickets(session_id: str | None = None,
                        status: str | None = None,
                        target_agent: str | None = None,
                        limit: int = 500):
    return {"items": adb.list_tickets(session_id=session_id, status=status,
                                        target_agent=target_agent,
                                        limit=limit)}


@router.get("/tickets/{ticket_id}")
async def get_ticket(ticket_id: str):
    t = adb.get_ticket(ticket_id)
    if not t:
        raise HTTPException(404, "ticket not found")
    return t


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

@router.get("/snapshots")
async def list_snapshots(starred_only: bool = False, limit: int = 200):
    return {"items": adb.list_snapshots(starred_only=starred_only,
                                          limit=limit)}


class SaveSnapshotReq(BaseModel):
    label: str | None = None
    notes: str | None = None
    session_id: str | None = None
    starred: bool = False


@router.post("/snapshots/save")
async def save_snapshot(req: SaveSnapshotReq):
    snap_id = coord.take_snapshot(
        session_id=req.session_id, trigger="user_star",
        label=req.label, starred=req.starred, notes=req.notes,
    )
    return {"snapshot_id": snap_id}


@router.get("/snapshots/{snapshot_id}")
async def get_snapshot(snapshot_id: str):
    s = adb.get_snapshot_full(snapshot_id)
    if not s:
        raise HTTPException(404, "snapshot not found")
    # Don't ship the full axioms/edges JSON over HTTP unless asked;
    # they can be huge. Keep summary fields by default.
    s.pop("axioms_json", None)
    s.pop("edges_json", None)
    s.pop("predicates_json", None)
    s.pop("metrics_json", None)
    return s


@router.post("/snapshots/{snapshot_id}/star")
async def star_snapshot(snapshot_id: str):
    if not adb.get_snapshot_full(snapshot_id):
        raise HTTPException(404, "snapshot not found")
    adb.set_snapshot_star(snapshot_id, True)
    return {"ok": True, "starred": True}


@router.post("/snapshots/{snapshot_id}/unstar")
async def unstar_snapshot(snapshot_id: str):
    if not adb.get_snapshot_full(snapshot_id):
        raise HTTPException(404, "snapshot not found")
    adb.set_snapshot_star(snapshot_id, False)
    return {"ok": True, "starred": False}


# ---------------------------------------------------------------------------
# Live metrics & diagnostics
# ---------------------------------------------------------------------------

@router.get("/metrics")
async def live_metrics():
    """Live 5-metric snapshot of the canonical /reason graph. Cheap
    enough to call from the UI on every action approval."""
    return tk.corpus_stats()


@router.get("/diagnostics/cross_essay_matrix")
async def diag_cross_essay_matrix():
    return {"matrix": tk.cross_essay_edge_matrix()}


@router.get("/diagnostics/island_axioms")
async def diag_island_axioms(limit: int = 100):
    items = tk.island_axioms()
    items.sort(key=lambda a: a.get("created_at", 0), reverse=True)
    return {"items": items[:limit], "total": len(items)}


@router.get("/diagnostics/prescriptive_tensions")
async def diag_prescriptive_tensions():
    return {"items": tk.prescriptive_tension_map()}


@router.get("/diagnostics/predicate_concentration")
async def diag_predicate_concentration():
    return tk.predicate_concentration()


# ---------------------------------------------------------------------------
# Toolkit smoke endpoints (used during development; harmless in prod)
# ---------------------------------------------------------------------------

@router.get("/toolkit/semantic_neighbors")
async def tk_semantic_neighbors(text: str, k: int = 10,
                                  exclude_essay: str | None = None):
    return {"items": tk.semantic_neighbors(
        text, k=k, exclude_essay=exclude_essay)}


@router.get("/toolkit/predicate_neighbors")
async def tk_predicate_neighbors(predicate: str, k: int = 10):
    return {"items": tk.predicate_neighbors(predicate, k=k)}


@router.get("/toolkit/graph_neighbors")
async def tk_graph_neighbors(axiom_id: str, depth: int = 1,
                                limit: int = 25,
                                edge_types: str | None = None):
    et = [t.strip() for t in edge_types.split(",")] if edge_types else None
    return {"items": tk.graph_neighbors(axiom_id, depth=depth,
                                          limit=limit, edge_types=et)}


@router.get("/toolkit/find_tensions_for")
async def tk_find_tensions(axiom_id: str):
    return {"items": tk.find_tensions_for(axiom_id)}


@router.get("/toolkit/paragraph_for")
async def tk_paragraph_for(axiom_id: str):
    res = tk.get_paragraph_for_axiom(axiom_id)
    if not res:
        raise HTTPException(404, "axiom or paragraph not found")
    return res
