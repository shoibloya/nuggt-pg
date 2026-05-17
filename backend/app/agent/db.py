"""SQLite storage for /agent.

We share the same physical SQLite file as /reason (`<DATA_DIR>/reason/graph.db`)
because the agent system READS axioms and edges from there constantly. Using
a separate file would mean either replicating those tables (sync nightmare)
or losing transactional consistency (a coordinator-applied edge wouldn't be
visible to a same-transaction invariant probe).

What this module owns:
- agent_sessions
- agent_actions
- agent_events
- agent_tickets
- agent_snapshots

What this module DOES NOT own (and never mutates schemas of):
- axioms       (owned by app.reason.db)
- edges        (owned by app.reason.db)
- predicates   (owned by app.reason.db)
- sessions     (owned by app.reason.db — that's reason's session table)
- actions      (owned by app.reason.db)
- snapshots    (owned by app.reason.db)
- events       (owned by app.reason.db)

The naming convention `agent_*` keeps the two systems' tables namespace-
clean inside the same DB file.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from ..reason import db as reason_db


SCHEMA = """
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS agent_sessions (
  id TEXT PRIMARY KEY,                    -- "asess_<uuid8>"
  mode TEXT NOT NULL,                     -- 'extract_essay' | 'rebalance' | 'targeted'
  scope_json TEXT NOT NULL,               -- {essay_slug, tickets, ...}
  status TEXT NOT NULL,                   -- 'running' | 'paused' | 'done' | 'stopped' | 'error'
  approval_mode TEXT NOT NULL,            -- 'auto' | 'manual'
  step_budget INTEGER NOT NULL DEFAULT 0, -- 0 = no limit
  step_count INTEGER NOT NULL DEFAULT 0,
  llm_call_count INTEGER NOT NULL DEFAULT 0,
  llm_cost_usd_cents INTEGER NOT NULL DEFAULT 0,
  metrics_pre_json TEXT,                  -- 5-metric snapshot at session start
  metrics_post_json TEXT,                 -- 5-metric snapshot at session end
  started_at REAL NOT NULL,
  finished_at REAL,
  notes TEXT,
  pre_snapshot_id TEXT,                   -- snapshot taken at session start
  post_snapshot_id TEXT                   -- snapshot taken at session end
);

CREATE INDEX IF NOT EXISTS idx_agent_sessions_status ON agent_sessions(status);

CREATE TABLE IF NOT EXISTS agent_actions (
  id TEXT PRIMARY KEY,                    -- "aact_<uuid8>"
  session_id TEXT NOT NULL,
  agent_role TEXT NOT NULL,               -- 'reader' | 'linker' | 'synthesizer' | 'adjudicator' | 'auditor'
  ticket_id TEXT,                         -- if action came from a routed ticket
  type TEXT NOT NULL,                     -- 'propose_axiom' | 'propose_edge' | 'propose_modify_axiom' | ...
  payload_json TEXT NOT NULL,
  reason TEXT NOT NULL,                   -- agent's stated reason (truncate to 1000 chars)
  status TEXT NOT NULL,                   -- 'pending' | 'applied' | 'rejected' | 'auto_applied'
  rejection_invariant TEXT,               -- which invariant fired, if rejected
  decision TEXT,                          -- 'auto' | 'manual_approve' | 'manual_reject' | 'invariant'
  decided_by TEXT,                        -- 'coordinator' | '<user>'
  applied_axiom_id TEXT,                  -- for propose_axiom: resulting axiom id
  applied_edge_id TEXT,                   -- for propose_edge: resulting edge id
  llm_call_count INTEGER NOT NULL DEFAULT 0,
  llm_cost_usd_cents INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  resolved_at REAL,
  notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_agent_actions_session ON agent_actions(session_id);
CREATE INDEX IF NOT EXISTS idx_agent_actions_status  ON agent_actions(status);
CREATE INDEX IF NOT EXISTS idx_agent_actions_agent   ON agent_actions(agent_role);
CREATE INDEX IF NOT EXISTS idx_agent_actions_ticket  ON agent_actions(ticket_id);

CREATE TABLE IF NOT EXISTS agent_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  type TEXT NOT NULL,                     -- 'session_started' | 'action_proposed' |
                                          -- 'action_applied' | 'action_rejected' |
                                          -- 'tool_call' | 'auditor_report' |
                                          -- 'ticket_routed' | 'session_done' | ...
  payload_json TEXT NOT NULL,
  agent_role TEXT,
  action_id TEXT,
  ticket_id TEXT,
  created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_events_session ON agent_events(session_id, id);
CREATE INDEX IF NOT EXISTS idx_agent_events_type ON agent_events(type);

CREATE TABLE IF NOT EXISTS agent_tickets (
  id TEXT PRIMARY KEY,                    -- "atick_<uuid8>"
  session_id TEXT NOT NULL,
  origin TEXT NOT NULL,                   -- 'auditor' | 'agent_conflict' | 'user_request' | 'coordinator'
  target_agent TEXT NOT NULL,             -- 'linker' | 'synthesizer' | 'adjudicator'
  payload_json TEXT NOT NULL,
  status TEXT NOT NULL,                   -- 'pending' | 'in_progress' | 'resolved' | 'abandoned'
  resolved_action_id TEXT,                -- which action closed this ticket
  created_at REAL NOT NULL,
  resolved_at REAL,
  reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_agent_tickets_session ON agent_tickets(session_id);
CREATE INDEX IF NOT EXISTS idx_agent_tickets_status ON agent_tickets(status);
CREATE INDEX IF NOT EXISTS idx_agent_tickets_target ON agent_tickets(target_agent);

CREATE TABLE IF NOT EXISTS agent_snapshots (
  id TEXT PRIMARY KEY,                    -- "asnap_<uuid8>"
  session_id TEXT,
  trigger TEXT NOT NULL,                  -- 'session_pre' | 'session_post' | 'user_star' | 'milestone'
  label TEXT,                             -- user-supplied label (optional)
  starred INTEGER NOT NULL DEFAULT 0,
  axioms_json TEXT NOT NULL,              -- full axioms snapshot
  edges_json TEXT NOT NULL,               -- full edges snapshot
  predicates_json TEXT NOT NULL,
  metrics_json TEXT NOT NULL,             -- 5-metric snapshot at this point
  created_at REAL NOT NULL,
  notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_agent_snapshots_session ON agent_snapshots(session_id);
CREATE INDEX IF NOT EXISTS idx_agent_snapshots_starred ON agent_snapshots(starred);
"""


def init_db() -> None:
    """Create the agent_* tables in the shared /reason graph DB.

    Calling this is idempotent: every CREATE TABLE uses IF NOT EXISTS.
    Safe to invoke at FastAPI startup alongside reason_db.init_db().
    """
    reason_db.init_db()  # Make sure the parent DB + dir exist first.
    with reason_db.conn() as c:
        c.executescript(SCHEMA)


@contextmanager
def conn() -> Iterator[sqlite3.Connection]:
    """Re-export of reason_db.conn() — agent reads/writes share the same
    DB file. We re-export rather than aliasing the import so future
    changes to connection management (per-session WAL pinning, etc.)
    can be made in one place.
    """
    with reason_db.conn() as c:
        yield c


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def new_session_id() -> str:
    return f"asess_{uuid.uuid4().hex[:8]}"


def new_action_id() -> str:
    return f"aact_{uuid.uuid4().hex[:8]}"


def new_ticket_id() -> str:
    return f"atick_{uuid.uuid4().hex[:8]}"


def new_snapshot_id() -> str:
    return f"asnap_{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def create_session(*, mode: str, scope: dict, approval_mode: str = "manual",
                    step_budget: int = 0, notes: str | None = None) -> dict:
    """Open a new agent session. The pre-snapshot is taken by the
    coordinator (not here) immediately after, so we don't pin a
    `pre_snapshot_id` at creation time."""
    sid = new_session_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO agent_sessions(id, mode, scope_json, status,
                approval_mode, step_budget, step_count, llm_call_count,
                llm_cost_usd_cents, started_at, notes)
               VALUES (?, ?, ?, 'running', ?, ?, 0, 0, 0, ?, ?)""",
            (sid, mode, json.dumps(scope), approval_mode, step_budget, ts, notes),
        )
    return get_session(sid)


def get_session(session_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM agent_sessions WHERE id=?",
                        (session_id,)).fetchone()
        return _decode_session(dict(row)) if row else None


def list_sessions(*, mode: str | None = None, status: str | None = None,
                   limit: int = 50) -> list[dict]:
    sql = "SELECT * FROM agent_sessions WHERE 1=1"
    args: list[Any] = []
    if mode:
        sql += " AND mode=?"; args.append(mode)
    if status:
        sql += " AND status=?"; args.append(status)
    sql += " ORDER BY started_at DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    return [_decode_session(dict(r)) for r in rows]


def update_session(session_id: str, **fields) -> None:
    """Update session columns. JSON columns can be passed as dicts and
    will be auto-encoded."""
    if not fields:
        return
    encoded: dict[str, Any] = {}
    for k, v in fields.items():
        if k.endswith("_json") and not isinstance(v, str):
            encoded[k] = json.dumps(v)
        else:
            encoded[k] = v
    cols = ", ".join(f"{k}=?" for k in encoded.keys())
    vals = list(encoded.values()) + [session_id]
    with conn() as c:
        c.execute(f"UPDATE agent_sessions SET {cols} WHERE id=?", vals)


def increment_session_counters(session_id: str, *,
                                steps: int = 0,
                                llm_calls: int = 0,
                                llm_cost_cents: int = 0) -> None:
    if steps == 0 and llm_calls == 0 and llm_cost_cents == 0:
        return
    with conn() as c:
        c.execute(
            """UPDATE agent_sessions
               SET step_count = step_count + ?,
                   llm_call_count = llm_call_count + ?,
                   llm_cost_usd_cents = llm_cost_usd_cents + ?
               WHERE id=?""",
            (steps, llm_calls, llm_cost_cents, session_id),
        )


def _decode_session(row: dict) -> dict:
    for k in ("scope_json", "metrics_pre_json", "metrics_post_json"):
        if row.get(k):
            try:
                row[k.removesuffix("_json")] = json.loads(row[k])
            except Exception:
                row[k.removesuffix("_json")] = None
    return row


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def create_action(*, session_id: str, agent_role: str, type: str,
                   payload: dict, reason: str,
                   ticket_id: str | None = None) -> dict:
    aid = new_action_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO agent_actions(id, session_id, agent_role, ticket_id,
                type, payload_json, reason, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
            (aid, session_id, agent_role, ticket_id, type, json.dumps(payload),
             (reason or "")[:1000], ts),
        )
    return get_action(aid)


def get_action(action_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM agent_actions WHERE id=?",
                        (action_id,)).fetchone()
    return _decode_action(dict(row)) if row else None


def list_actions(*, session_id: str | None = None, status: str | None = None,
                  agent_role: str | None = None, type: str | None = None,
                  limit: int = 500) -> list[dict]:
    sql = "SELECT * FROM agent_actions WHERE 1=1"
    args: list[Any] = []
    if session_id: sql += " AND session_id=?"; args.append(session_id)
    if status:     sql += " AND status=?";     args.append(status)
    if agent_role: sql += " AND agent_role=?"; args.append(agent_role)
    if type:       sql += " AND type=?";       args.append(type)
    sql += " ORDER BY created_at ASC LIMIT ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    return [_decode_action(dict(r)) for r in rows]


def resolve_action(action_id: str, *, status: str, decision: str,
                    decided_by: str = "coordinator",
                    rejection_invariant: str | None = None,
                    applied_axiom_id: str | None = None,
                    applied_edge_id: str | None = None,
                    llm_calls: int = 0, llm_cost_cents: int = 0,
                    notes: str | None = None) -> None:
    """Mark an action as applied / auto_applied / rejected. Idempotent
    on no-op (writing the same status twice is a no-op write but doesn't
    error)."""
    with conn() as c:
        c.execute(
            """UPDATE agent_actions SET status=?, decision=?, decided_by=?,
                rejection_invariant=?, applied_axiom_id=?, applied_edge_id=?,
                llm_call_count = llm_call_count + ?,
                llm_cost_usd_cents = llm_cost_usd_cents + ?,
                resolved_at=?, notes=COALESCE(?, notes)
               WHERE id=?""",
            (status, decision, decided_by, rejection_invariant,
             applied_axiom_id, applied_edge_id, llm_calls, llm_cost_cents,
             time.time(), notes, action_id),
        )


def _decode_action(row: dict) -> dict:
    if row.get("payload_json"):
        try:
            row["payload"] = json.loads(row["payload_json"])
        except Exception:
            row["payload"] = None
    return row


# ---------------------------------------------------------------------------
# Events (the audit trail)
# ---------------------------------------------------------------------------

def emit_event(*, session_id: str, type: str, payload: dict,
                agent_role: str | None = None,
                action_id: str | None = None,
                ticket_id: str | None = None) -> int:
    ts = time.time()
    with conn() as c:
        cur = c.execute(
            """INSERT INTO agent_events(session_id, type, payload_json,
                agent_role, action_id, ticket_id, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (session_id, type, json.dumps(payload), agent_role,
             action_id, ticket_id, ts),
        )
        return int(cur.lastrowid)


def list_events(*, session_id: str, after_id: int = 0,
                 types: list[str] | None = None, limit: int = 500) -> list[dict]:
    sql = "SELECT * FROM agent_events WHERE session_id=? AND id>?"
    args: list[Any] = [session_id, after_id]
    if types:
        placeholders = ",".join(["?"] * len(types))
        sql += f" AND type IN ({placeholders})"
        args.extend(types)
    sql += " ORDER BY id ASC LIMIT ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload_json"])
        except Exception:
            d["payload"] = None
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Tickets (work queue produced by Auditor / agent conflicts)
# ---------------------------------------------------------------------------

def create_ticket(*, session_id: str, origin: str, target_agent: str,
                   payload: dict, reason: str | None = None) -> dict:
    tid = new_ticket_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO agent_tickets(id, session_id, origin, target_agent,
                payload_json, status, created_at, reason)
               VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)""",
            (tid, session_id, origin, target_agent,
             json.dumps(payload), ts, (reason or "")[:1000]),
        )
    return get_ticket(tid)


def get_ticket(ticket_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM agent_tickets WHERE id=?",
                        (ticket_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    try:
        d["payload"] = json.loads(d["payload_json"])
    except Exception:
        d["payload"] = None
    return d


def list_tickets(*, session_id: str | None = None, status: str | None = None,
                  target_agent: str | None = None, limit: int = 500) -> list[dict]:
    sql = "SELECT * FROM agent_tickets WHERE 1=1"
    args: list[Any] = []
    if session_id:    sql += " AND session_id=?";    args.append(session_id)
    if status:        sql += " AND status=?";         args.append(status)
    if target_agent:  sql += " AND target_agent=?";   args.append(target_agent)
    sql += " ORDER BY created_at ASC LIMIT ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload_json"])
        except Exception:
            d["payload"] = None
        out.append(d)
    return out


def resolve_ticket(ticket_id: str, *, status: str,
                    resolved_action_id: str | None = None) -> None:
    with conn() as c:
        c.execute(
            """UPDATE agent_tickets SET status=?, resolved_action_id=?,
                resolved_at=? WHERE id=?""",
            (status, resolved_action_id, time.time(), ticket_id),
        )


def mark_ticket_in_progress(ticket_id: str) -> None:
    with conn() as c:
        c.execute("UPDATE agent_tickets SET status='in_progress' WHERE id=?",
                  (ticket_id,))


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------

def create_snapshot(*, session_id: str | None, trigger: str,
                     axioms: list[dict], edges: list[dict],
                     predicates: list[dict], metrics: dict,
                     label: str | None = None,
                     starred: bool = False, notes: str | None = None) -> str:
    sid = new_snapshot_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO agent_snapshots(id, session_id, trigger, label,
                starred, axioms_json, edges_json, predicates_json,
                metrics_json, created_at, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, session_id, trigger, label, 1 if starred else 0,
             json.dumps(axioms), json.dumps(edges), json.dumps(predicates),
             json.dumps(metrics), ts, notes),
        )
    return sid


def list_snapshots(*, starred_only: bool = False, limit: int = 200) -> list[dict]:
    sql = """SELECT id, session_id, trigger, label, starred, metrics_json,
                    created_at, notes FROM agent_snapshots"""
    args: list[Any] = []
    if starred_only:
        sql += " WHERE starred=1"
    sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["metrics"] = json.loads(d["metrics_json"])
        except Exception:
            d["metrics"] = {}
        out.append(d)
    return out


def get_snapshot_full(snapshot_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM agent_snapshots WHERE id=?",
                        (snapshot_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    for k in ("axioms_json", "edges_json", "predicates_json", "metrics_json"):
        if d.get(k):
            try:
                d[k.removesuffix("_json")] = json.loads(d[k])
            except Exception:
                d[k.removesuffix("_json")] = None
    return d


def set_snapshot_star(snapshot_id: str, starred: bool) -> None:
    with conn() as c:
        c.execute("UPDATE agent_snapshots SET starred=? WHERE id=?",
                  (1 if starred else 0, snapshot_id))
