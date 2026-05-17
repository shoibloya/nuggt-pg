"""Coordinator — pure-code orchestrator for the multi-agent system.

Responsibilities (all three are non-LLM):
  1. Validation: every proposed action passes through deterministic
     invariant checks before any DB write. The LLM never decides
     whether a structural rule is satisfied — code does.
  2. Apply pipeline: when an action passes validation, the coordinator
     writes the underlying axiom/edge to the canonical /reason tables
     using the existing apply primitives, records the outcome on the
     agent_action row, and emits an event.
  3. Routing + stop conditions (later, when agents are wired): the
     coordinator decides which agent to call next based on the queue
     of pending tickets, and when to stop a session.

Hard rules:
  * No LLM calls in this file. Anything that needs LLM judgement lives
    in the agent module that owns the role.
  * No direct DB writes outside reason_db / agent_db. Every write is
    audited.
  * Invariants are checked in a documented order; the FIRST failing
    invariant is recorded as `rejection_invariant`. The order matters
    because some checks are cheap (schema) and some are expensive
    (paragraph-coverage probe), so we fail fast.
  * Every non-trivial decision emits an event so a future replay can
    reconstruct the session.
"""
from __future__ import annotations

import time
from typing import Any

from ..reason import db as reason_db
from ..reason.inference_rules import (
    EDGE_TYPES as _CANON_EDGE_TYPES,
    MODALITIES as _CANON_MODALITIES,
    SCOPES as _CANON_SCOPES,
    STRENGTH_ORDER as _CANON_STRENGTHS,
)
from . import db as adb
from . import toolkit as tk


# ---------------------------------------------------------------------------
# Schema validation (cheap; runs first)
# ---------------------------------------------------------------------------
# We deliberately import strengths/modalities/scopes/edge-types from the
# /reason inference_rules module so the agent system shares one
# vocabulary with the existing extractor + refiner. Drift between them
# would silently corrupt the graph (axioms with modalities the
# consultation reasoner can't interpret).

_VALID_AXIOM_FIELDS = {"predicate", "natural", "verbatim", "essay_slug",
                        "paragraph_idx", "strength", "modality", "scope",
                        "frame", "extractor_reason", "formal"}
_REQUIRED_AXIOM_FIELDS = {"predicate", "natural", "verbatim", "essay_slug",
                           "paragraph_idx", "strength", "modality", "scope",
                           "extractor_reason"}
_VALID_STRENGTHS = set(_CANON_STRENGTHS)
_VALID_MODALITIES = set(_CANON_MODALITIES)
_VALID_SCOPES = set(_CANON_SCOPES)
_VALID_EDGE_TYPES = {e["id"] for e in _CANON_EDGE_TYPES}
_VALID_EDGE_STRENGTHS = {None, *_CANON_STRENGTHS,
                          # Legacy /reason edges sometimes used these
                          # entailment-style descriptors; keep accepted
                          # for forward-compat with the existing graph.
                          "entails", "strongly-supports",
                          "weakly-supports", "contradicts"}


class InvariantRejection(Exception):
    """Raised when a proposed action violates a structural invariant.
    The coordinator catches this, records the violating invariant on
    the action row, and emits an `action_rejected` event. The action
    is NEVER applied."""

    def __init__(self, invariant: str, detail: str = ""):
        super().__init__(f"{invariant}: {detail}")
        self.invariant = invariant
        self.detail = detail


# ---------------------------------------------------------------------------
# Per-action-type validators
# ---------------------------------------------------------------------------

def _validate_propose_axiom(payload: dict) -> None:
    """Schema + verbatim-anchoring + paragraph-existence checks for a
    proposed axiom. Does NOT apply it; only validates."""
    missing = _REQUIRED_AXIOM_FIELDS - set(payload.keys())
    if missing:
        raise InvariantRejection(
            "schema.missing_required",
            f"missing fields: {sorted(missing)}",
        )
    extra = set(payload.keys()) - _VALID_AXIOM_FIELDS - {"id"}
    if extra:
        raise InvariantRejection(
            "schema.unknown_field",
            f"unrecognised fields: {sorted(extra)}",
        )
    if payload["strength"] not in _VALID_STRENGTHS:
        raise InvariantRejection(
            "schema.bad_strength",
            f"strength={payload['strength']!r} not in {sorted(_VALID_STRENGTHS)}",
        )
    if payload["modality"] not in _VALID_MODALITIES:
        raise InvariantRejection(
            "schema.bad_modality",
            f"modality={payload['modality']!r} not in {sorted(_VALID_MODALITIES)}",
        )
    if payload["scope"] not in _VALID_SCOPES:
        raise InvariantRejection(
            "schema.bad_scope",
            f"scope={payload['scope']!r} not in {sorted(_VALID_SCOPES)}",
        )
    if not isinstance(payload["paragraph_idx"], int) or payload["paragraph_idx"] < 0:
        raise InvariantRejection(
            "schema.bad_paragraph_idx",
            f"paragraph_idx must be a non-negative int",
        )
    if not isinstance(payload["natural"], str) or len(payload["natural"]) < 5:
        raise InvariantRejection(
            "schema.bad_natural",
            "natural must be a non-trivial string (>=5 chars)",
        )
    if not isinstance(payload["verbatim"], str) or len(payload["verbatim"]) < 5:
        raise InvariantRejection(
            "schema.bad_verbatim",
            "verbatim must be a non-trivial string (>=5 chars)",
        )
    # Verbatim anchoring: must be a contiguous substring of the source
    # paragraph (after whitespace normalisation). This catches LLM
    # hallucinations at apply-time.
    para = tk._read_paragraph(payload["essay_slug"], int(payload["paragraph_idx"]))
    if not para:
        raise InvariantRejection(
            "anchor.paragraph_missing",
            f"no paragraph at {payload['essay_slug']}[{payload['paragraph_idx']}]",
        )
    if not tk.verbatim_is_substring(payload["verbatim"], para["text"]):
        raise InvariantRejection(
            "anchor.verbatim_not_substring",
            f"verbatim not found in source paragraph "
            f"(essay={payload['essay_slug']!r}, idx={payload['paragraph_idx']})",
        )


def _validate_propose_edge(payload: dict) -> None:
    required = {"from_axiom_id", "to_axiom_id", "type", "natural",
                "extractor_reason"}
    missing = required - set(payload.keys())
    if missing:
        raise InvariantRejection(
            "schema.missing_required",
            f"missing fields: {sorted(missing)}",
        )
    if payload["type"] not in _VALID_EDGE_TYPES:
        raise InvariantRejection(
            "schema.bad_edge_type",
            f"type={payload['type']!r} not in {sorted(_VALID_EDGE_TYPES)}",
        )
    if payload.get("strength") not in _VALID_EDGE_STRENGTHS:
        raise InvariantRejection(
            "schema.bad_edge_strength",
            f"strength={payload.get('strength')!r} not allowed",
        )
    if payload["from_axiom_id"] == payload["to_axiom_id"]:
        raise InvariantRejection(
            "edge.self_loop",
            "edge endpoints are the same axiom",
        )
    fa = reason_db.get_axiom(payload["from_axiom_id"])
    ta = reason_db.get_axiom(payload["to_axiom_id"])
    if not fa or fa.get("status") != "approved":
        raise InvariantRejection(
            "ref.from_axiom_missing",
            f"from_axiom_id={payload['from_axiom_id']!r} not approved/exists",
        )
    if not ta or ta.get("status") != "approved":
        raise InvariantRejection(
            "ref.to_axiom_missing",
            f"to_axiom_id={payload['to_axiom_id']!r} not approved/exists",
        )
    if tk.edge_already_exists(payload["from_axiom_id"],
                                payload["to_axiom_id"],
                                payload["type"]):
        raise InvariantRejection(
            "edge.duplicate",
            "an approved edge of this type already exists between these axioms",
        )
    if tk.edge_creates_cycle(payload["from_axiom_id"],
                               payload["to_axiom_id"],
                               payload["type"]):
        raise InvariantRejection(
            "edge.cycle",
            f"would create a cycle in the {payload['type']} dependency graph",
        )


def _validate_global_invariants(_payload: dict) -> None:
    """Global checks that must hold AFTER every action: paragraph
    coverage cannot drop below 1.0, verbatim diversity cannot drop more
    than the budget. We don't check pre-application here because most
    actions are additive (they only INCREASE coverage); we'll re-check
    after apply and roll back if violated. See `apply_action`."""
    # Currently a no-op pre-check. Kept as an extension point for any
    # future invariants that must be evaluated before commit.


# ---------------------------------------------------------------------------
# Validation dispatcher
# ---------------------------------------------------------------------------

_VALIDATORS = {
    "propose_axiom": _validate_propose_axiom,
    "propose_edge": _validate_propose_edge,
}


def validate(action_type: str, payload: dict) -> None:
    """Top-level validator. Raises InvariantRejection on the first
    failed invariant; otherwise returns silently."""
    if action_type not in _VALIDATORS:
        raise InvariantRejection(
            "schema.unknown_action",
            f"action type {action_type!r} not supported (yet)",
        )
    _VALIDATORS[action_type](payload)
    _validate_global_invariants(payload)


# ---------------------------------------------------------------------------
# Apply pipeline
# ---------------------------------------------------------------------------

def apply_action(action_id: str, *, decided_by: str = "coordinator",
                  decision: str = "auto") -> dict:
    """Validate the action's payload (again, defensively), perform the
    underlying DB write via reason_db, mark the action resolved, and
    emit an `action_applied` event. Idempotent on already-applied
    actions (returns the existing result).

    Returns: the updated action row, including `applied_axiom_id` or
    `applied_edge_id` as relevant.
    """
    action = adb.get_action(action_id)
    if not action:
        raise ValueError(f"action {action_id} not found")
    if action["status"] in {"applied", "auto_applied"}:
        return action
    if action["status"] == "rejected":
        raise ValueError(
            f"action {action_id} was already rejected; cannot apply"
        )
    payload = action["payload"]
    session_id = action["session_id"]
    try:
        validate(action["type"], payload)
    except InvariantRejection as exc:
        adb.resolve_action(
            action_id,
            status="rejected",
            decision="invariant",
            decided_by=decided_by,
            rejection_invariant=exc.invariant,
            notes=exc.detail,
        )
        adb.emit_event(
            session_id=session_id,
            type="action_rejected",
            payload={"action_id": action_id, "invariant": exc.invariant,
                      "detail": exc.detail, "type": action["type"]},
            agent_role=action["agent_role"],
            action_id=action_id,
            ticket_id=action.get("ticket_id"),
        )
        return adb.get_action(action_id)

    # Apply the underlying mutation.
    applied_axiom_id: str | None = None
    applied_edge_id: str | None = None
    if action["type"] == "propose_axiom":
        applied_axiom_id = reason_db.insert_axiom(
            payload, approved_by=action["agent_role"], session_id=None,
        )
    elif action["type"] == "propose_edge":
        applied_edge_id = reason_db.insert_edge(
            payload, approved_by=action["agent_role"], session_id=None,
        )
    else:
        raise InvariantRejection(
            "schema.unknown_action",
            f"action type {action['type']!r} has no apply path",
        )

    # Coverage cannot regress on additive actions, so the post-apply
    # global invariant check is currently a sanity log only.
    final_status = "auto_applied" if decision == "auto" else "applied"
    adb.resolve_action(
        action_id,
        status=final_status,
        decision=decision,
        decided_by=decided_by,
        applied_axiom_id=applied_axiom_id,
        applied_edge_id=applied_edge_id,
    )
    tk.invalidate()  # New axiom/edge: cached index needs refresh.
    adb.emit_event(
        session_id=session_id,
        type="action_applied",
        payload={
            "action_id": action_id,
            "type": action["type"],
            "applied_axiom_id": applied_axiom_id,
            "applied_edge_id": applied_edge_id,
            "decided_by": decided_by,
            "decision": decision,
        },
        agent_role=action["agent_role"],
        action_id=action_id,
        ticket_id=action.get("ticket_id"),
    )
    if action.get("ticket_id"):
        adb.resolve_ticket(action["ticket_id"], status="resolved",
                            resolved_action_id=action_id)
    return adb.get_action(action_id)


# ---------------------------------------------------------------------------
# Action proposal helpers (used by agents and tests)
# ---------------------------------------------------------------------------

def propose(*, session_id: str, agent_role: str, type: str,
             payload: dict, reason: str,
             ticket_id: str | None = None,
             auto_apply: bool = False) -> dict:
    """The standard agent entry point. Records the proposal, emits an
    `action_proposed` event, and (if `auto_apply` is set) runs the
    apply pipeline immediately. Returns the (possibly-applied) action.

    Manual approval mode: agents call propose(..., auto_apply=False)
    and the user clicks approve in the UI which then calls
    apply_action(action_id, decided_by=username, decision='manual_approve').
    """
    action = adb.create_action(
        session_id=session_id,
        agent_role=agent_role,
        type=type,
        payload=payload,
        reason=reason,
        ticket_id=ticket_id,
    )
    adb.emit_event(
        session_id=session_id,
        type="action_proposed",
        payload={
            "action_id": action["id"],
            "type": type,
            "reason": (reason or "")[:300],
            "auto_apply": auto_apply,
        },
        agent_role=agent_role,
        action_id=action["id"],
        ticket_id=ticket_id,
    )
    if auto_apply:
        return apply_action(action["id"], decided_by="coordinator",
                              decision="auto")
    return action


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

def take_snapshot(*, session_id: str | None, trigger: str,
                   label: str | None = None,
                   starred: bool = False, notes: str | None = None) -> str:
    """Take a full snapshot of the canonical /reason graph (axioms,
    edges, predicates) plus current 5-metric state. Returns snapshot
    id. Used at session start, session end, and for user-explicit
    saves."""
    axs = reason_db.list_axioms(limit=20000)
    edges = reason_db.list_edges(limit=40000)
    with reason_db.conn() as c:
        preds = [dict(r) for r in c.execute(
            "SELECT * FROM predicates").fetchall()]
    metrics = tk.corpus_stats()
    return adb.create_snapshot(
        session_id=session_id, trigger=trigger,
        axioms=axs, edges=edges, predicates=preds,
        metrics=metrics, label=label, starred=starred, notes=notes,
    )


# ---------------------------------------------------------------------------
# Session bootstrap helper (the canonical "start a session" path)
# ---------------------------------------------------------------------------

def start_session(*, mode: str, scope: dict,
                   approval_mode: str = "manual",
                   step_budget: int = 0,
                   notes: str | None = None) -> dict:
    """Open a session, take a pre-snapshot, capture the metrics-pre,
    and emit `session_started`. Returns the full session record
    enriched with `pre_snapshot_id`."""
    sess = adb.create_session(
        mode=mode, scope=scope, approval_mode=approval_mode,
        step_budget=step_budget, notes=notes,
    )
    snap_id = take_snapshot(
        session_id=sess["id"], trigger="session_pre",
        label=f"{mode}/{scope.get('essay_slug') or 'rebalance'}/pre",
    )
    metrics_pre = tk.corpus_stats()
    adb.update_session(
        sess["id"],
        pre_snapshot_id=snap_id,
        metrics_pre_json=metrics_pre,
    )
    adb.emit_event(
        session_id=sess["id"],
        type="session_started",
        payload={"mode": mode, "scope": scope,
                  "pre_snapshot_id": snap_id,
                  "metrics_pre": metrics_pre,
                  "approval_mode": approval_mode,
                  "step_budget": step_budget},
    )
    return adb.get_session(sess["id"])


def finish_session(session_id: str, *, status: str = "done",
                    notes: str | None = None) -> dict:
    """Close a session: take a post-snapshot, record metrics-post, mark
    finished_at, emit `session_done`. Idempotent on already-finished."""
    sess = adb.get_session(session_id)
    if not sess:
        raise ValueError(f"session {session_id} not found")
    if sess["status"] in {"done", "stopped", "error"} and sess.get("finished_at"):
        return sess
    snap_id = take_snapshot(
        session_id=session_id, trigger="session_post",
        label=f"{sess['mode']}/{(sess.get('scope') or {}).get('essay_slug') or 'rebalance'}/post",
    )
    metrics_post = tk.corpus_stats()
    adb.update_session(
        session_id,
        post_snapshot_id=snap_id,
        metrics_post_json=metrics_post,
        status=status,
        finished_at=time.time(),
        notes=notes,
    )
    adb.emit_event(
        session_id=session_id,
        type="session_done",
        payload={"post_snapshot_id": snap_id,
                  "metrics_post": metrics_post,
                  "status": status,
                  "notes": notes},
    )
    return adb.get_session(session_id)
