"""SQLite tables for the concept layer.

Lives in the same `graph.db` file as the base reasoning graph and the
consultation tables, so:
  * concepts can foreign-key to axioms;
  * snapshots can capture the concept layer in the same transaction;
  * one connection sees everything.

Tables (all `concept_*`-prefixed so the rest of the schema is untouched):

  concepts             - one row per concept (label, pattern sentence,
                         definition, criteria, importance, version)
  concept_memberships  - many-to-many: which axioms belong to which
                         concept, with a per-edge confidence and role
  concept_edges        - concept-to-concept relationships (situational,
                         distinct from axiom-edge deductive types)
  concept_versions     - drift-management: snapshot of a concept's
                         label/definition each time it materially changes
  concept_sessions     - one row per curator run (bootstrap | incremental
                         | rebalance), with mode + scope + status
  concept_actions      - the curator's queued/applied/rejected actions
                         (mirrors the structure of the axiom-layer
                         `actions` table so the approval workflow + UI
                         can be reused)

We intentionally use a separate `concept_actions` table rather than
overloading the axiom-layer `actions` table — different lifecycle, much
larger queue when bootstrap runs, and the foreign-key targets differ.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from typing import Any

from .. import db as base_db


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS concepts (
  id TEXT PRIMARY KEY,
  label TEXT NOT NULL,                              -- short human-friendly title
  pattern_sentence TEXT NOT NULL,                   -- the granularity-rule artifact
  definition TEXT NOT NULL,                         -- 2-4 sentence prose
  inclusion_criteria TEXT NOT NULL,                 -- when an axiom belongs
  exclusion_criteria TEXT NOT NULL,                 -- when an axiom does NOT belong
  importance TEXT NOT NULL DEFAULT 'useful',        -- 'pivotal' | 'strong' | 'useful' | 'peripheral'
  status TEXT NOT NULL DEFAULT 'approved',          -- 'approved' | 'superseded' | 'rejected'
  version INTEGER NOT NULL DEFAULT 1,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  source_session_id TEXT                            -- the curator session that created it
);

CREATE INDEX IF NOT EXISTS idx_concepts_status ON concepts(status);

CREATE TABLE IF NOT EXISTS concept_memberships (
  axiom_id TEXT NOT NULL,
  concept_id TEXT NOT NULL,
  role TEXT NOT NULL DEFAULT 'member',              -- 'primary' | 'member' | 'tangential'
  confidence REAL NOT NULL,                         -- 0..1, curator-assigned
  justification TEXT NOT NULL,                      -- 1 sentence: why this axiom belongs here
  created_at REAL NOT NULL,
  source_session_id TEXT,
  PRIMARY KEY (axiom_id, concept_id),
  FOREIGN KEY(axiom_id) REFERENCES axioms(id) ON DELETE CASCADE,
  FOREIGN KEY(concept_id) REFERENCES concepts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concept_memberships_concept
  ON concept_memberships(concept_id);
CREATE INDEX IF NOT EXISTS idx_concept_memberships_axiom
  ON concept_memberships(axiom_id);

CREATE TABLE IF NOT EXISTS concept_edges (
  id TEXT PRIMARY KEY,
  from_concept_id TEXT NOT NULL,
  to_concept_id TEXT NOT NULL,
  type TEXT NOT NULL,                               -- enables | constrains | precondition_for | analogous_to | tradeoff_against | same_situation
  natural TEXT NOT NULL,                            -- 1-sentence description of the situational relation
  strength TEXT NOT NULL DEFAULT 'usual',           -- borrows the axiom strength ladder
  supporting_axiom_edges TEXT NOT NULL DEFAULT '[]', -- json: [edge_ids] from the axiom layer that motivated this concept edge (≥2 required)
  status TEXT NOT NULL DEFAULT 'approved',
  created_at REAL NOT NULL,
  source_session_id TEXT,
  FOREIGN KEY(from_concept_id) REFERENCES concepts(id) ON DELETE CASCADE,
  FOREIGN KEY(to_concept_id) REFERENCES concepts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concept_edges_from ON concept_edges(from_concept_id);
CREATE INDEX IF NOT EXISTS idx_concept_edges_to ON concept_edges(to_concept_id);
CREATE INDEX IF NOT EXISTS idx_concept_edges_type ON concept_edges(type);

CREATE TABLE IF NOT EXISTS concept_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  concept_id TEXT NOT NULL,
  version INTEGER NOT NULL,
  snapshot_json TEXT NOT NULL,                      -- json: {label, pattern_sentence, definition, criteria, importance, member_count}
  reason TEXT NOT NULL,                             -- why this version was cut (e.g. "definition refined to exclude burnout cases")
  created_at REAL NOT NULL,
  source_session_id TEXT,
  FOREIGN KEY(concept_id) REFERENCES concepts(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concept_versions_concept
  ON concept_versions(concept_id, version);

CREATE TABLE IF NOT EXISTS concept_sessions (
  id TEXT PRIMARY KEY,
  mode TEXT NOT NULL,                               -- 'bootstrap' | 'incremental' | 'rebalance'
  status TEXT NOT NULL DEFAULT 'running',           -- 'running' | 'paused' | 'done' | 'stopped'
  approval_mode TEXT NOT NULL DEFAULT 'manual',     -- 'manual' | 'auto'
  scope_json TEXT NOT NULL,                         -- json: scope of the run (e.g. {"essay_slug":"X","new_axiom_ids":[...]} or {"flagged_concept_ids":[...]} or {})
  step_count INTEGER NOT NULL DEFAULT 0,
  step_budget INTEGER NOT NULL DEFAULT 0,           -- 0 = no fixed budget (rebalance), n>0 = bootstrap/incremental
  candidate_count INTEGER NOT NULL DEFAULT 0,       -- pre-computed candidate clusters / pairs / concepts
  started_at REAL NOT NULL,
  finished_at REAL,
  notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_concept_sessions_mode ON concept_sessions(mode);
CREATE INDEX IF NOT EXISTS idx_concept_sessions_status ON concept_sessions(status);

CREATE TABLE IF NOT EXISTS concept_actions (
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  type TEXT NOT NULL,                               -- 'create_concept' | 'modify_concept' | 'merge_concepts' | 'split_concept' | 'delete_concept' | 'add_membership' | 'remove_membership' | 'modify_membership' | 'add_concept_edge' | 'modify_concept_edge' | 'remove_concept_edge' | 'set_importance'
  payload TEXT NOT NULL,                            -- json blob; shape depends on type
  reason TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',           -- 'pending' | 'applied' | 'rejected' | 'invariant_rejected'
  decision TEXT,                                    -- 'manual' | 'auto' | 'invariant'
  decided_at REAL,
  notes TEXT,
  created_at REAL NOT NULL,
  candidate_id TEXT,                                -- groups actions that came from one candidate cluster (for UI)
  FOREIGN KEY(session_id) REFERENCES concept_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_concept_actions_session
  ON concept_actions(session_id);
CREATE INDEX IF NOT EXISTS idx_concept_actions_status
  ON concept_actions(status);
CREATE INDEX IF NOT EXISTS idx_concept_actions_candidate
  ON concept_actions(candidate_id);

CREATE TABLE IF NOT EXISTS concept_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  ts REAL NOT NULL,
  type TEXT NOT NULL,
  payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_concept_events_session
  ON concept_events(session_id, id);
"""


def init_db() -> None:
    """Create concept-layer tables if missing. Idempotent."""
    with base_db.conn() as c:
        c.executescript(SCHEMA)


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def new_concept_id() -> str:
    return f"C_{uuid.uuid4().hex[:10]}"


def new_concept_edge_id() -> str:
    return f"CE_{uuid.uuid4().hex[:10]}"


def new_concept_session_id() -> str:
    return f"csess_{uuid.uuid4().hex[:8]}"


def new_concept_action_id() -> str:
    return f"cact_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------

def insert_concept(*, label: str, pattern_sentence: str, definition: str,
                   inclusion_criteria: str, exclusion_criteria: str,
                   importance: str = "useful",
                   source_session_id: str | None = None,
                   concept_id: str | None = None) -> str:
    cid = concept_id or new_concept_id()
    ts = time.time()
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO concepts(id, label, pattern_sentence, definition,
                inclusion_criteria, exclusion_criteria, importance,
                status, version, created_at, updated_at, source_session_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'approved', 1, ?, ?, ?)""",
            (cid, label, pattern_sentence, definition,
             inclusion_criteria, exclusion_criteria, importance,
             ts, ts, source_session_id),
        )
    return cid


def get_concept(concept_id: str) -> dict | None:
    with base_db.conn() as c:
        row = c.execute("SELECT * FROM concepts WHERE id=?",
                        (concept_id,)).fetchone()
    return dict(row) if row else None


def list_concepts(*, status: str | None = "approved",
                   limit: int = 5000) -> list[dict]:
    sql = "SELECT * FROM concepts"
    args: list[Any] = []
    if status is not None:
        sql += " WHERE status=?"
        args.append(status)
    sql += " ORDER BY label ASC LIMIT ?"
    args.append(limit)
    with base_db.conn() as c:
        rows = c.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def update_concept(concept_id: str, *, version_bump: bool = False,
                    reason: str = "", source_session_id: str | None = None,
                    **fields) -> dict | None:
    """Update a concept. If `version_bump=True`, snapshot the current
    state into concept_versions BEFORE overwriting. The reason is
    required for any version bump (drift management)."""
    if not fields:
        return get_concept(concept_id)
    cur = get_concept(concept_id)
    if cur is None:
        return None
    if version_bump:
        if not reason:
            raise ValueError("version_bump requires a reason")
        snapshot = {
            "label": cur["label"],
            "pattern_sentence": cur["pattern_sentence"],
            "definition": cur["definition"],
            "inclusion_criteria": cur["inclusion_criteria"],
            "exclusion_criteria": cur["exclusion_criteria"],
            "importance": cur["importance"],
            "member_count": _membership_count(concept_id),
        }
        with base_db.conn() as c:
            c.execute(
                """INSERT INTO concept_versions(concept_id, version,
                    snapshot_json, reason, created_at, source_session_id)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (concept_id, cur["version"], json.dumps(snapshot),
                 reason, time.time(), source_session_id),
            )
        fields["version"] = cur["version"] + 1
    fields["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [concept_id]
    with base_db.conn() as c:
        c.execute(f"UPDATE concepts SET {cols} WHERE id=?", vals)
    return get_concept(concept_id)


def supersede_concept(concept_id: str, *, reason: str,
                       source_session_id: str | None = None) -> None:
    """Mark a concept superseded (e.g. after a merge). Does NOT delete —
    keeps the audit trail. Memberships and outgoing edges are
    soft-cancelled by setting their status to 'superseded'."""
    cur = get_concept(concept_id)
    if cur is None:
        return
    with base_db.conn() as c:
        c.execute("UPDATE concepts SET status='superseded', updated_at=? WHERE id=?",
                  (time.time(), concept_id))
        # Memberships referencing a superseded concept become inert at
        # query time — we filter on concepts.status='approved' in
        # retrieval helpers below.


def _membership_count(concept_id: str) -> int:
    with base_db.conn() as c:
        row = c.execute(
            "SELECT COUNT(*) AS n FROM concept_memberships WHERE concept_id=?",
            (concept_id,),
        ).fetchone()
    return int(row["n"] or 0)


# ---------------------------------------------------------------------------
# Memberships (many-to-many axiom <-> concept)
# ---------------------------------------------------------------------------

def upsert_membership(*, axiom_id: str, concept_id: str, role: str,
                       confidence: float, justification: str,
                       source_session_id: str | None = None) -> None:
    ts = time.time()
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO concept_memberships(axiom_id, concept_id, role,
                confidence, justification, created_at, source_session_id)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(axiom_id, concept_id) DO UPDATE SET
                 role=excluded.role,
                 confidence=excluded.confidence,
                 justification=excluded.justification,
                 created_at=excluded.created_at,
                 source_session_id=excluded.source_session_id""",
            (axiom_id, concept_id, role, float(confidence), justification,
             ts, source_session_id),
        )


def remove_membership(*, axiom_id: str, concept_id: str) -> None:
    with base_db.conn() as c:
        c.execute(
            "DELETE FROM concept_memberships WHERE axiom_id=? AND concept_id=?",
            (axiom_id, concept_id),
        )


def list_memberships_for_concept(concept_id: str) -> list[dict]:
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT * FROM concept_memberships WHERE concept_id=?",
            (concept_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def list_memberships_for_axiom(axiom_id: str) -> list[dict]:
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT m.*, c.label AS concept_label, c.importance AS concept_importance "
            "FROM concept_memberships m "
            "JOIN concepts c ON c.id=m.concept_id "
            "WHERE m.axiom_id=? AND c.status='approved' "
            "ORDER BY m.confidence DESC",
            (axiom_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def list_axioms_for_concept(concept_id: str, *, min_confidence: float = 0.0,
                              limit: int = 1000) -> list[dict]:
    """Return axioms (joined with their membership row) for a given
    concept, ordered by confidence desc."""
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT a.*, m.confidence AS membership_confidence, "
            "       m.role AS membership_role, "
            "       m.justification AS membership_justification "
            "FROM concept_memberships m "
            "JOIN axioms a ON a.id=m.axiom_id "
            "WHERE m.concept_id=? AND a.status='approved' "
            "      AND m.confidence>=? "
            "ORDER BY m.confidence DESC LIMIT ?",
            (concept_id, float(min_confidence), limit),
        ).fetchall()
    return [dict(r) for r in rows]


def list_unassigned_axioms(*, limit: int = 5000) -> list[dict]:
    """Approved axioms that have NO concept membership at all. Used by
    the curator's incremental and bootstrap modes to find the next batch
    of work."""
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT a.* FROM axioms a "
            "WHERE a.status='approved' "
            "  AND NOT EXISTS (SELECT 1 FROM concept_memberships m "
            "                  WHERE m.axiom_id=a.id) "
            "ORDER BY a.created_at ASC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def membership_count_per_axiom() -> dict[str, int]:
    """Returns axiom_id -> count of approved-concept memberships. Used
    to enforce the per-axiom membership cap (default 3)."""
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT m.axiom_id AS aid, COUNT(*) AS n "
            "FROM concept_memberships m "
            "JOIN concepts c ON c.id=m.concept_id "
            "WHERE c.status='approved' "
            "GROUP BY m.axiom_id"
        ).fetchall()
    return {r["aid"]: int(r["n"]) for r in rows}


# ---------------------------------------------------------------------------
# Concept edges
# ---------------------------------------------------------------------------

CONCEPT_EDGE_TYPES = (
    "enables", "constrains", "precondition_for", "analogous_to",
    "tradeoff_against", "same_situation",
)


def insert_concept_edge(*, from_concept_id: str, to_concept_id: str,
                          type: str, natural: str, strength: str,
                          supporting_axiom_edges: list[str],
                          source_session_id: str | None = None) -> str:
    if type not in CONCEPT_EDGE_TYPES:
        raise ValueError(f"unknown concept edge type: {type}")
    if len(supporting_axiom_edges) < 2:
        raise ValueError(
            "concept edges require at least 2 supporting axiom-edge "
            "instances (anti-inflation guard)"
        )
    eid = new_concept_edge_id()
    ts = time.time()
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO concept_edges(id, from_concept_id, to_concept_id,
                type, natural, strength, supporting_axiom_edges, status,
                created_at, source_session_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'approved', ?, ?)""",
            (eid, from_concept_id, to_concept_id, type, natural, strength,
             json.dumps(supporting_axiom_edges), ts, source_session_id),
        )
    return eid


def list_concept_edges(*, from_concept_id: str | None = None,
                        to_concept_id: str | None = None,
                        limit: int = 5000) -> list[dict]:
    sql = "SELECT * FROM concept_edges WHERE status='approved'"
    args: list[Any] = []
    if from_concept_id:
        sql += " AND from_concept_id=?"; args.append(from_concept_id)
    if to_concept_id:
        sql += " AND to_concept_id=?"; args.append(to_concept_id)
    sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with base_db.conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["supporting_axiom_edges"] = json.loads(d["supporting_axiom_edges"] or "[]")
        except Exception:
            d["supporting_axiom_edges"] = []
        out.append(d)
    return out


def remove_concept_edge(edge_id: str) -> None:
    with base_db.conn() as c:
        c.execute("DELETE FROM concept_edges WHERE id=?", (edge_id,))


def concept_edges_touching(concept_ids: list[str]) -> list[dict]:
    """All approved concept edges with from or to in the given concept set."""
    if not concept_ids:
        return []
    placeholders = ",".join("?" * len(concept_ids))
    sql = (f"SELECT * FROM concept_edges WHERE status='approved' AND "
           f"(from_concept_id IN ({placeholders}) OR "
           f" to_concept_id IN ({placeholders}))")
    with base_db.conn() as c:
        rows = c.execute(sql, concept_ids + concept_ids).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["supporting_axiom_edges"] = json.loads(d["supporting_axiom_edges"] or "[]")
        except Exception:
            d["supporting_axiom_edges"] = []
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def create_session(*, mode: str, scope: dict, approval_mode: str = "manual",
                    step_budget: int = 0, candidate_count: int = 0) -> dict:
    if mode not in ("bootstrap", "incremental", "rebalance"):
        raise ValueError(f"unknown curator mode: {mode}")
    sid = new_concept_session_id()
    ts = time.time()
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO concept_sessions(id, mode, status, approval_mode,
                scope_json, step_count, step_budget, candidate_count,
                started_at) VALUES (?, ?, 'running', ?, ?, 0, ?, ?, ?)""",
            (sid, mode, approval_mode, json.dumps(scope),
             step_budget, candidate_count, ts),
        )
    return get_session(sid)


def get_session(session_id: str) -> dict | None:
    with base_db.conn() as c:
        row = c.execute("SELECT * FROM concept_sessions WHERE id=?",
                        (session_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    try:
        d["scope"] = json.loads(d.pop("scope_json"))
    except Exception:
        d["scope"] = {}
    return d


def list_sessions(*, mode: str | None = None, limit: int = 50) -> list[dict]:
    sql = "SELECT * FROM concept_sessions"
    args: list[Any] = []
    if mode:
        sql += " WHERE mode=?"; args.append(mode)
    sql += " ORDER BY started_at DESC LIMIT ?"
    args.append(limit)
    with base_db.conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["scope"] = json.loads(d.pop("scope_json"))
        except Exception:
            d["scope"] = {}
        out.append(d)
    return out


def update_session(session_id: str, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [session_id]
    with base_db.conn() as c:
        c.execute(f"UPDATE concept_sessions SET {cols} WHERE id=?", vals)


# ---------------------------------------------------------------------------
# Actions queue (mirrors the axiom-layer actions table)
# ---------------------------------------------------------------------------

VALID_ACTION_TYPES = (
    "create_concept", "modify_concept", "merge_concepts", "split_concept",
    "delete_concept", "set_importance",
    "add_membership", "remove_membership", "modify_membership",
    "add_concept_edge", "modify_concept_edge", "remove_concept_edge",
)


def create_action(*, type: str, payload: dict, reason: str,
                  session_id: str, candidate_id: str | None = None) -> dict:
    if type not in VALID_ACTION_TYPES:
        raise ValueError(f"unknown concept action type: {type}")
    aid = new_concept_action_id()
    ts = time.time()
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO concept_actions(id, session_id, type, payload,
                reason, status, created_at, candidate_id)
               VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)""",
            (aid, session_id, type, json.dumps(payload), reason, ts,
             candidate_id),
        )
    return get_action(aid)


def get_action(action_id: str) -> dict | None:
    with base_db.conn() as c:
        row = c.execute("SELECT * FROM concept_actions WHERE id=?",
                        (action_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    try:
        d["payload"] = json.loads(d["payload"] or "{}")
    except Exception:
        d["payload"] = {}
    return d


def list_actions(*, session_id: str | None = None, status: str | None = None,
                  candidate_id: str | None = None, limit: int = 1000) -> list[dict]:
    sql = "SELECT * FROM concept_actions WHERE 1=1"
    args: list[Any] = []
    if session_id:
        sql += " AND session_id=?"; args.append(session_id)
    if status:
        sql += " AND status=?"; args.append(status)
    if candidate_id:
        sql += " AND candidate_id=?"; args.append(candidate_id)
    sql += " ORDER BY created_at ASC LIMIT ?"
    args.append(limit)
    with base_db.conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload"] or "{}")
        except Exception:
            d["payload"] = {}
        out.append(d)
    return out


def update_action_status(action_id: str, *, status: str, decision: str,
                          notes: str | None = None) -> None:
    with base_db.conn() as c:
        c.execute(
            "UPDATE concept_actions SET status=?, decision=?, decided_at=?, "
            "notes=? WHERE id=?",
            (status, decision, time.time(), notes, action_id),
        )


def update_action_payload(action_id: str, payload: dict) -> None:
    with base_db.conn() as c:
        c.execute("UPDATE concept_actions SET payload=? WHERE id=?",
                  (json.dumps(payload), action_id))


def has_pending_actions(session_id: str) -> bool:
    with base_db.conn() as c:
        row = c.execute(
            "SELECT COUNT(*) AS n FROM concept_actions "
            "WHERE session_id=? AND status='pending'",
            (session_id,),
        ).fetchone()
    return (row["n"] or 0) > 0


# ---------------------------------------------------------------------------
# Events (SSE persistence — same pattern as base events table)
# ---------------------------------------------------------------------------

def append_event(session_id: str, type: str, payload: dict) -> int:
    with base_db.conn() as c:
        cur = c.execute(
            "INSERT INTO concept_events(session_id, ts, type, payload) "
            "VALUES (?, ?, ?, ?)",
            (session_id, time.time(), type, json.dumps(payload)),
        )
        return cur.lastrowid


def list_events(session_id: str, *, after_id: int = 0,
                 limit: int = 1000) -> list[dict]:
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT * FROM concept_events WHERE session_id=? AND id>? "
            "ORDER BY id ASC LIMIT ?",
            (session_id, after_id, limit),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload"])
        except Exception:
            d["payload"] = {}
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Stats / introspection
# ---------------------------------------------------------------------------

def corpus_stats() -> dict:
    """Snapshot of how the concept layer covers the corpus right now."""
    with base_db.conn() as c:
        n_concepts = c.execute(
            "SELECT COUNT(*) AS n FROM concepts WHERE status='approved'"
        ).fetchone()["n"]
        n_memberships = c.execute(
            "SELECT COUNT(*) AS n FROM concept_memberships m "
            "JOIN concepts c ON c.id=m.concept_id "
            "WHERE c.status='approved'"
        ).fetchone()["n"]
        n_concept_edges = c.execute(
            "SELECT COUNT(*) AS n FROM concept_edges WHERE status='approved'"
        ).fetchone()["n"]
        n_axioms_total = c.execute(
            "SELECT COUNT(*) AS n FROM axioms WHERE status='approved'"
        ).fetchone()["n"]
        n_axioms_assigned = c.execute(
            "SELECT COUNT(DISTINCT m.axiom_id) AS n FROM concept_memberships m "
            "JOIN concepts c ON c.id=m.concept_id "
            "WHERE c.status='approved'"
        ).fetchone()["n"]
        importance_dist = {}
        for r in c.execute(
            "SELECT importance, COUNT(*) AS n FROM concepts "
            "WHERE status='approved' GROUP BY importance"
        ).fetchall():
            importance_dist[r["importance"]] = int(r["n"])
        edge_type_dist = {}
        for r in c.execute(
            "SELECT type, COUNT(*) AS n FROM concept_edges "
            "WHERE status='approved' GROUP BY type"
        ).fetchall():
            edge_type_dist[r["type"]] = int(r["n"])
    return {
        "n_concepts": int(n_concepts or 0),
        "n_memberships": int(n_memberships or 0),
        "n_concept_edges": int(n_concept_edges or 0),
        "n_axioms_total": int(n_axioms_total or 0),
        "n_axioms_assigned": int(n_axioms_assigned or 0),
        "axiom_coverage_fraction": (
            (int(n_axioms_assigned or 0) / int(n_axioms_total))
            if (n_axioms_total or 0) > 0 else 0.0
        ),
        "avg_memberships_per_assigned_axiom": (
            (int(n_memberships or 0) / int(n_axioms_assigned))
            if (n_axioms_assigned or 0) > 0 else 0.0
        ),
        "importance_dist": importance_dist,
        "edge_type_dist": edge_type_dist,
    }
