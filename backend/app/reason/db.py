"""SQLite storage for /reason.

Single-file DB at <DATA_DIR>/reason/graph.db. Independent of the legacy
Kuzu/passages stores so we can iterate on the schema freely without
breaking the existing iteration loop.

Why SQLite (not Kuzu) for the graph:
  * The graph is small (target: ~1k axioms, ~3k edges).
  * Approval-workflow + event log + sessions all want relational tables.
  * No need for cypher; the LLM walks the graph via the natural-language
    `natural` field, not by graph-pattern queries.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..config import DATA_DIR


REASON_DIR = DATA_DIR / "reason"
DB_PATH = REASON_DIR / "graph.db"

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS axioms (
  id TEXT PRIMARY KEY,
  predicate TEXT NOT NULL,
  natural TEXT NOT NULL,
  formal TEXT,
  verbatim TEXT NOT NULL,
  essay_slug TEXT NOT NULL,
  paragraph_idx INTEGER NOT NULL,
  strength TEXT NOT NULL,
  modality TEXT NOT NULL,
  scope TEXT NOT NULL,
  frame TEXT,
  extractor_reason TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'approved',
  created_at REAL NOT NULL,
  approved_by TEXT,
  session_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_axioms_essay ON axioms(essay_slug);
CREATE INDEX IF NOT EXISTS idx_axioms_predicate ON axioms(predicate);

CREATE TABLE IF NOT EXISTS edges (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,
  from_axiom_id TEXT NOT NULL,
  to_axiom_id TEXT NOT NULL,
  natural TEXT NOT NULL,
  condition TEXT,
  strength TEXT,
  extractor_reason TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'approved',
  created_at REAL NOT NULL,
  approved_by TEXT,
  session_id TEXT,
  FOREIGN KEY(from_axiom_id) REFERENCES axioms(id) ON DELETE CASCADE,
  FOREIGN KEY(to_axiom_id) REFERENCES axioms(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON edges(from_axiom_id);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_axiom_id);
CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(type);

CREATE TABLE IF NOT EXISTS actions (
  id TEXT PRIMARY KEY,
  type TEXT NOT NULL,
  payload TEXT NOT NULL,
  reason TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending',
  decision TEXT,
  decided_at REAL,
  notes TEXT,
  created_at REAL NOT NULL,
  session_id TEXT,
  passage_id TEXT
);

CREATE INDEX IF NOT EXISTS idx_actions_session ON actions(session_id);
CREATE INDEX IF NOT EXISTS idx_actions_status ON actions(status);
CREATE INDEX IF NOT EXISTS idx_actions_passage ON actions(passage_id);

CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  essay_slug TEXT NOT NULL,
  current_passage_idx INTEGER NOT NULL DEFAULT 0,
  total_passages INTEGER NOT NULL DEFAULT 0,
  mode TEXT NOT NULL DEFAULT 'manual',
  status TEXT NOT NULL DEFAULT 'idle',
  started_at REAL NOT NULL,
  finished_at REAL,
  notes TEXT,
  kind TEXT NOT NULL DEFAULT 'extract',  -- 'extract' | 'refine'
  snapshot_id TEXT,                       -- snapshot taken at session start (refine only)
  step_count INTEGER NOT NULL DEFAULT 0   -- how many refiner steps used (refine only)
);

-- A snapshot is a frozen copy of the approved graph state. We take one
-- before every refine session so the user can undo the entire pass with
-- a single click. Snapshots store the full rows, so restoration is a
-- destructive-replace operation: anything added since the snapshot is
-- gone, anything deleted is back.
CREATE TABLE IF NOT EXISTS snapshots (
  id TEXT PRIMARY KEY,
  session_id TEXT,                  -- the session this snapshot was taken FOR (nullable for ad-hoc snapshots)
  label TEXT NOT NULL,              -- human-readable label, e.g. "pre-refine essay-13"
  essay_slug TEXT,                  -- the essay being refined, if applicable
  created_at REAL NOT NULL,
  axioms_json TEXT NOT NULL,        -- JSON list of full axiom rows at snapshot time
  edges_json TEXT NOT NULL,         -- JSON list of full edge rows
  predicates_json TEXT NOT NULL,    -- JSON list of full predicate rows
  invariants_json TEXT NOT NULL     -- {paragraph_coverage, verbatim_diversity, ...}
);

CREATE INDEX IF NOT EXISTS idx_snapshots_session ON snapshots(session_id);

CREATE TABLE IF NOT EXISTS predicates (
  name TEXT PRIMARY KEY,
  arity INTEGER NOT NULL,
  description TEXT NOT NULL,
  examples TEXT,
  created_at REAL NOT NULL,
  source_session_id TEXT
);

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  ts REAL NOT NULL,
  type TEXT NOT NULL,
  payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
"""


def init_db() -> None:
    REASON_DIR.mkdir(parents=True, exist_ok=True)
    with conn() as c:
        c.executescript(SCHEMA)
        _migrate(c)


def _migrate(c: sqlite3.Connection) -> None:
    """Additive migrations for DBs that pre-date a column.

    SQLite has no IF NOT EXISTS for ADD COLUMN, so we introspect the
    table first. Keeps existing graphs untouched while letting refine
    sessions grow the schema.
    """
    cols = {row["name"] for row in c.execute("PRAGMA table_info(sessions)").fetchall()}
    if "kind" not in cols:
        c.execute("ALTER TABLE sessions ADD COLUMN kind TEXT NOT NULL DEFAULT 'extract'")
    if "snapshot_id" not in cols:
        c.execute("ALTER TABLE sessions ADD COLUMN snapshot_id TEXT")
    if "step_count" not in cols:
        c.execute("ALTER TABLE sessions ADD COLUMN step_count INTEGER NOT NULL DEFAULT 0")

    snap_cols = {row["name"] for row in c.execute("PRAGMA table_info(snapshots)").fetchall()}
    if "starred" not in snap_cols:
        c.execute("ALTER TABLE snapshots ADD COLUMN starred INTEGER NOT NULL DEFAULT 0")
    if "starred_at" not in snap_cols:
        c.execute("ALTER TABLE snapshots ADD COLUMN starred_at REAL")
    if "name" not in snap_cols:
        # Optional human-friendly nickname applied at star-time
        # ("baseline-5-essays", "after-ds-refine", etc).
        c.execute("ALTER TABLE snapshots ADD COLUMN name TEXT")


@contextmanager
def conn() -> Iterator[sqlite3.Connection]:
    """Per-call connection. SQLite3 connections are not thread-safe by
    default; opening per-call is the safest pattern for FastAPI's mixed
    sync/async handlers and keeps the schema migrations single-writer."""
    REASON_DIR.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(DB_PATH))
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON;")
    try:
        yield c
        c.commit()
    finally:
        c.close()


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def new_axiom_id() -> str:
    return f"A_{uuid.uuid4().hex[:10]}"

def new_edge_id() -> str:
    return f"E_{uuid.uuid4().hex[:10]}"

def new_action_id() -> str:
    return f"act_{uuid.uuid4().hex[:10]}"

def new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:8]}"

def new_snapshot_id() -> str:
    return f"snap_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def create_session(essay_slug: str, total_passages: int, mode: str = "manual",
                   *, kind: str = "extract", snapshot_id: str | None = None) -> dict:
    sid = new_session_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            "INSERT INTO sessions(id, essay_slug, current_passage_idx, total_passages, "
            "mode, status, started_at, kind, snapshot_id) "
            "VALUES (?, ?, 0, ?, ?, 'running', ?, ?, ?)",
            (sid, essay_slug, total_passages, mode, ts, kind, snapshot_id),
        )
    return get_session(sid)


def get_session(session_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None


def list_sessions(limit: int = 50) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def update_session(session_id: str, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields.keys())
    vals = list(fields.values()) + [session_id]
    with conn() as c:
        c.execute(f"UPDATE sessions SET {cols} WHERE id=?", vals)


# ---------------------------------------------------------------------------
# Axioms
# ---------------------------------------------------------------------------

def insert_axiom(payload: dict, *, approved_by: str, session_id: str | None) -> str:
    aid = payload.get("id") or new_axiom_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO axioms(id, predicate, natural, formal, verbatim,
                essay_slug, paragraph_idx, strength, modality, scope, frame,
                extractor_reason, status, created_at, approved_by, session_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'approved', ?, ?, ?)""",
            (
                aid,
                payload["predicate"],
                payload["natural"],
                payload.get("formal"),
                payload["verbatim"],
                payload["essay_slug"],
                int(payload["paragraph_idx"]),
                payload["strength"],
                payload["modality"],
                payload["scope"],
                payload.get("frame"),
                payload["extractor_reason"],
                ts,
                approved_by,
                session_id,
            ),
        )
    return aid


def list_axioms(*, essay_slug: str | None = None, limit: int = 1000) -> list[dict]:
    sql = "SELECT * FROM axioms WHERE status='approved'"
    args: list[Any] = []
    if essay_slug:
        sql += " AND essay_slug=?"
        args.append(essay_slug)
    sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    with conn() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def get_axiom(axiom_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM axioms WHERE id=?", (axiom_id,)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------

def insert_edge(payload: dict, *, approved_by: str, session_id: str | None) -> str:
    eid = payload.get("id") or new_edge_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO edges(id, type, from_axiom_id, to_axiom_id, natural,
                condition, strength, extractor_reason, status, created_at,
                approved_by, session_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'approved', ?, ?, ?)""",
            (
                eid,
                payload["type"],
                payload["from_axiom_id"],
                payload["to_axiom_id"],
                payload["natural"],
                payload.get("condition"),
                payload.get("strength"),
                payload["extractor_reason"],
                ts,
                approved_by,
                session_id,
            ),
        )
    return eid


def list_edges(limit: int = 5000) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM edges WHERE status='approved' ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Actions (the approval queue)
# ---------------------------------------------------------------------------

def create_action(*, type: str, payload: dict, reason: str,
                  session_id: str | None, passage_id: str | None) -> dict:
    actid = new_action_id()
    ts = time.time()
    with conn() as c:
        c.execute(
            """INSERT INTO actions(id, type, payload, reason, status, created_at,
                session_id, passage_id) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)""",
            (actid, type, json.dumps(payload), reason, ts, session_id, passage_id),
        )
    return get_action(actid)


def get_action(action_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["payload"] = json.loads(d["payload"])
        except Exception:
            pass
        return d


def list_actions(*, session_id: str | None = None, status: str | None = None,
                 passage_id: str | None = None, limit: int = 200) -> list[dict]:
    sql = "SELECT * FROM actions WHERE 1=1"
    args: list[Any] = []
    if session_id:
        sql += " AND session_id=?"; args.append(session_id)
    if status:
        sql += " AND status=?"; args.append(status)
    if passage_id:
        sql += " AND passage_id=?"; args.append(passage_id)
    sql += " ORDER BY created_at ASC LIMIT ?"
    args.append(limit)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload"])
        except Exception:
            pass
        out.append(d)
    return out


def update_action_status(action_id: str, *, status: str, decision: str,
                          notes: str | None = None) -> None:
    with conn() as c:
        c.execute(
            "UPDATE actions SET status=?, decision=?, decided_at=?, notes=? WHERE id=?",
            (status, decision, time.time(), notes, action_id),
        )


def update_action_payload(action_id: str, payload: dict) -> None:
    with conn() as c:
        c.execute("UPDATE actions SET payload=? WHERE id=?",
                  (json.dumps(payload), action_id))


def has_pending_actions_for_passage(session_id: str, passage_id: str) -> bool:
    with conn() as c:
        row = c.execute(
            "SELECT COUNT(*) AS n FROM actions WHERE session_id=? AND passage_id=? AND status='pending'",
            (session_id, passage_id),
        ).fetchone()
    return (row["n"] or 0) > 0


# ---------------------------------------------------------------------------
# Events (persisted stream — replayable for reconnects)
# ---------------------------------------------------------------------------

def append_event(session_id: str, type: str, payload: dict) -> int:
    with conn() as c:
        cur = c.execute(
            "INSERT INTO events(session_id, ts, type, payload) VALUES (?, ?, ?, ?)",
            (session_id, time.time(), type, json.dumps(payload)),
        )
        return cur.lastrowid


def list_events(session_id: str, *, after_id: int = 0, limit: int = 1000) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM events WHERE session_id=? AND id>? ORDER BY id ASC LIMIT ?",
            (session_id, after_id, limit),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload"])
        except Exception:
            pass
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Predicates (controlled vocabulary)
# ---------------------------------------------------------------------------

def upsert_predicate(name: str, arity: int, description: str,
                     examples: list[str] | None = None,
                     source_session_id: str | None = None) -> None:
    with conn() as c:
        c.execute(
            """INSERT INTO predicates(name, arity, description, examples,
                created_at, source_session_id)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(name) DO UPDATE SET
                 arity=excluded.arity,
                 description=excluded.description,
                 examples=COALESCE(excluded.examples, predicates.examples)""",
            (name, arity, description, json.dumps(examples or []), time.time(),
             source_session_id),
        )


def list_predicates(limit: int = 500, *, with_counts: bool = False) -> list[dict]:
    """List all predicates. With `with_counts=True`, each row gets an
    extra `axiom_count` field reporting how many APPROVED axioms use
    that predicate — needed for the merge UI to surface the dominant
    predicate as the obvious 'merge into' target."""
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM predicates ORDER BY name ASC LIMIT ?", (limit,)
        ).fetchall()
        if with_counts:
            counts = {
                r["predicate"]: r["n"]
                for r in c.execute(
                    "SELECT predicate, COUNT(*) AS n FROM axioms "
                    "WHERE status='approved' GROUP BY predicate"
                ).fetchall()
            }
        else:
            counts = {}
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["examples"] = json.loads(d["examples"] or "[]")
        except Exception:
            d["examples"] = []
        if with_counts:
            d["axiom_count"] = counts.get(d["name"], 0)
        out.append(d)
    return out


def merge_predicates(*, from_name: str, to_name: str) -> dict:
    """Merge predicate `from_name` into `to_name`.

    Effects (in one transaction):
      1. Every approved axiom with predicate=from_name is rebound to
         predicate=to_name. Status stays 'approved'; original predicate
         is recorded in a marker comment in extractor_reason for audit.
      2. The `from_name` predicate row is deleted from `predicates`.
      3. A small audit event is appended (caller fires the SSE).

    Returns counts so the route can report what changed.
    """
    if from_name == to_name:
        raise ValueError("from_name and to_name must differ")
    with conn() as c:
        # Both predicates must exist (or the `to` must exist; merging to
        # a fresh name is unusual but allowed).
        from_row = c.execute("SELECT * FROM predicates WHERE name=?", (from_name,)).fetchone()
        if not from_row:
            raise ValueError(f"unknown predicate: {from_name}")
        to_row = c.execute("SELECT * FROM predicates WHERE name=?", (to_name,)).fetchone()
        if not to_row:
            raise ValueError(f"unknown predicate: {to_name}")
        n_axioms = c.execute(
            "SELECT COUNT(*) AS n FROM axioms WHERE predicate=? AND status='approved'",
            (from_name,),
        ).fetchone()["n"]
        # Append a merge marker to extractor_reason on every rebound
        # axiom so the audit trail records that the predicate was
        # changed by curator merge (not by the extractor itself).
        c.execute(
            "UPDATE axioms SET predicate=?, "
            "extractor_reason = extractor_reason || ' [predicate merged from ' || ? || ' by curator]' "
            "WHERE predicate=? AND status='approved'",
            (to_name, from_name, from_name),
        )
        c.execute("DELETE FROM predicates WHERE name=?", (from_name,))
    return {
        "from": from_name,
        "to": to_name,
        "axioms_rebound": n_axioms,
    }


# ---------------------------------------------------------------------------
# Invariants — knowledge-preservation metrics. Joint gate for the refiner.
# ---------------------------------------------------------------------------

def compute_invariants(*, essay_slug: str | None = None) -> dict:
    """Two metrics that together act as the refiner's safety floor.

    `paragraph_coverage`:
        Number of distinct (essay_slug, paragraph_idx) pairs with at
        least one APPROVED axiom anchored there. If a refiner deletes
        the only axiom from paragraph 17, this drops by 1 and the
        action is rejected. We compute global coverage AND per-essay
        breakdown so the gate can fire on any essay losing coverage.

    `verbatim_diversity`:
        Sum of character lengths of distinct verbatim quotes across
        approved axioms. Captures "how much of PG's actual words are
        anchored". A merge that loses one of two verbatims drops this
        by len(loser.verbatim); a delete drops by len(deleted.verbatim).
        We tolerate small drops per session (10% of session-start) but
        not unbounded shrinkage.

    Both metrics are cheap (O(n_axioms) over a few hundred rows).
    """
    sql = "SELECT essay_slug, paragraph_idx, verbatim FROM axioms WHERE status='approved'"
    args: list[Any] = []
    if essay_slug:
        sql += " AND essay_slug=?"
        args.append(essay_slug)
    with conn() as c:
        rows = c.execute(sql, args).fetchall()
    paragraphs: set[tuple[str, int]] = set()
    seen_verbatims: set[str] = set()
    by_essay_paragraphs: dict[str, set[int]] = {}
    for r in rows:
        es = r["essay_slug"]
        pi = r["paragraph_idx"]
        paragraphs.add((es, pi))
        by_essay_paragraphs.setdefault(es, set()).add(pi)
        v = (r["verbatim"] or "").strip()
        if v:
            seen_verbatims.add(v)
    return {
        "paragraph_coverage": len(paragraphs),
        "verbatim_diversity": sum(len(v) for v in seen_verbatims),
        "n_unique_verbatims": len(seen_verbatims),
        "n_axioms": len(rows),
        "by_essay_paragraph_coverage": {k: len(v) for k, v in by_essay_paragraphs.items()},
    }


# ---------------------------------------------------------------------------
# Snapshots — frozen graph state. Take one before refine starts so a
# whole pass can be undone with one click.
# ---------------------------------------------------------------------------

def take_snapshot(*, label: str, session_id: str | None = None,
                   essay_slug: str | None = None) -> str:
    """Freeze the current approved graph state into a row.

    Stores full rows (not just IDs) so restoration works even if the
    schema evolves between snapshot and restore. Restoration is
    destructive-replace — all current approved axioms/edges/predicates
    are dropped and reinserted from the snapshot.
    """
    sid = new_snapshot_id()
    ts = time.time()
    with conn() as c:
        # Capture EVERY row regardless of status. restore_snapshot does
        # a full DELETE+reinsert; if we only captured approved rows here
        # then any superseded/rejected rows that existed at snapshot
        # time would be wiped on restore and lost forever — destroying
        # audit history (e.g. the original of a modify_axiom whose
        # supersede happened earlier in the session). Snapshot size is
        # still small (the JSON includes all statuses but is bounded
        # by table size, ~hundreds of rows).
        axioms = [dict(r) for r in c.execute(
            "SELECT * FROM axioms"
        ).fetchall()]
        edges = [dict(r) for r in c.execute(
            "SELECT * FROM edges"
        ).fetchall()]
        predicates = [dict(r) for r in c.execute(
            "SELECT * FROM predicates"
        ).fetchall()]
    # Always store GLOBAL invariants on the snapshot. The refiner's
    # invariant gate checks per-essay paragraph coverage across the
    # whole graph (a merge can touch any essay), so the floor we
    # compare against has to be global too. The `essay_slug` field
    # on the snapshot row is metadata for the UI ("which essay was
    # being refined?"), not a filter.
    inv = compute_invariants()
    with conn() as c:
        c.execute(
            """INSERT INTO snapshots(id, session_id, label, essay_slug,
                created_at, axioms_json, edges_json, predicates_json,
                invariants_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, session_id, label, essay_slug, ts,
             json.dumps(axioms), json.dumps(edges),
             json.dumps(predicates), json.dumps(inv)),
        )
    return sid


def get_snapshot(snapshot_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM snapshots WHERE id=?", (snapshot_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        for k in ("axioms_json", "edges_json", "predicates_json", "invariants_json"):
            try:
                d[k.removesuffix("_json")] = json.loads(d.pop(k))
            except Exception:
                d[k.removesuffix("_json")] = []
        return d


def list_snapshots(*, session_id: str | None = None, limit: int = 50,
                    starred_only: bool = False) -> list[dict]:
    """List snapshots (lightweight: invariants only, no full graph json).

    `starred_only=True` returns the user-curated set — these are the
    snapshots intended for the consult dropdown. Starred snapshots come
    back ordered by star-time (most recently starred first), then
    creation time. Unstarred lists keep the original creation-time order.
    """
    sql = ("SELECT id, session_id, label, name, essay_slug, created_at, "
           "starred, starred_at, invariants_json FROM snapshots")
    where: list[str] = []
    args: list[Any] = []
    if session_id:
        where.append("session_id=?")
        args.append(session_id)
    if starred_only:
        where.append("starred=1")
    if where:
        sql += " WHERE " + " AND ".join(where)
    if starred_only:
        sql += " ORDER BY starred_at DESC, created_at DESC LIMIT ?"
    else:
        sql += " ORDER BY created_at DESC LIMIT ?"
    args.append(limit)
    out = []
    with conn() as c:
        for r in c.execute(sql, args).fetchall():
            d = dict(r)
            try:
                d["invariants"] = json.loads(d.pop("invariants_json"))
            except Exception:
                d["invariants"] = {}
            d["starred"] = bool(d.get("starred"))
            out.append(d)
    return out


def star_snapshot(snapshot_id: str, *, name: str | None = None) -> dict | None:
    """Mark a snapshot as starred (curated). Optionally attach/replace a
    human-friendly nickname. Idempotent — re-starring just refreshes
    starred_at and (if provided) name."""
    with conn() as c:
        cur = c.execute(
            "UPDATE snapshots SET starred=1, starred_at=?, "
            "name = COALESCE(?, name) WHERE id=?",
            (time.time(), name, snapshot_id),
        )
        if cur.rowcount == 0:
            return None
    return _snapshot_meta(snapshot_id)


def unstar_snapshot(snapshot_id: str) -> dict | None:
    with conn() as c:
        cur = c.execute(
            "UPDATE snapshots SET starred=0, starred_at=NULL WHERE id=?",
            (snapshot_id,),
        )
        if cur.rowcount == 0:
            return None
    return _snapshot_meta(snapshot_id)


def _snapshot_meta(snapshot_id: str) -> dict | None:
    """Fetch the lightweight (no full json) metadata row for a snapshot."""
    with conn() as c:
        row = c.execute(
            "SELECT id, session_id, label, name, essay_slug, created_at, "
            "starred, starred_at, invariants_json FROM snapshots WHERE id=?",
            (snapshot_id,),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    try:
        d["invariants"] = json.loads(d.pop("invariants_json"))
    except Exception:
        d["invariants"] = {}
    d["starred"] = bool(d.get("starred"))
    return d


def restore_snapshot(snapshot_id: str) -> dict:
    """Destructive-replace: rewind every axiom/edge/predicate row
    (regardless of status) to the snapshot's state.

    The wipe is unconditional (DELETE FROM, no WHERE clause), so the
    snapshot MUST also capture every row regardless of status — see
    take_snapshot. If we only captured approved rows but wiped all
    rows, any superseded/rejected rows present at snapshot time would
    be silently destroyed, breaking the audit trail (e.g. the original
    of a modify_axiom whose supersede happened earlier).

    Returns counts so the caller can report what changed.
    """
    snap = get_snapshot(snapshot_id)
    if not snap:
        raise ValueError(f"snapshot not found: {snapshot_id}")
    axioms = snap["axioms"]
    edges = snap["edges"]
    predicates = snap["predicates"]

    with conn() as c:
        # Block FK cascade noise during the rebuild. We rebuild edges
        # ourselves in step 4, so cascade-delete is unnecessary.
        c.execute("PRAGMA foreign_keys=OFF;")
        try:
            c.execute("BEGIN")
            # 1) Wipe ALL current edges + axioms + predicates entirely
            #    (status irrelevant — restore is a clean snapshot replace).
            c.execute("DELETE FROM edges")
            c.execute("DELETE FROM axioms")
            c.execute("DELETE FROM predicates")
            # 2) Reinsert from snapshot. We trust the snapshot's column
            #    set matches the live schema (additive migrations only).
            for a in axioms:
                cols = ", ".join(a.keys())
                placeholders = ", ".join("?" * len(a))
                c.execute(f"INSERT INTO axioms({cols}) VALUES ({placeholders})",
                          list(a.values()))
            for e in edges:
                cols = ", ".join(e.keys())
                placeholders = ", ".join("?" * len(e))
                c.execute(f"INSERT INTO edges({cols}) VALUES ({placeholders})",
                          list(e.values()))
            for p in predicates:
                cols = ", ".join(p.keys())
                placeholders = ", ".join("?" * len(p))
                c.execute(f"INSERT INTO predicates({cols}) VALUES ({placeholders})",
                          list(p.values()))
            c.execute("COMMIT")
        except Exception:
            c.execute("ROLLBACK")
            raise
        finally:
            c.execute("PRAGMA foreign_keys=ON;")
    return {
        "snapshot_id": snapshot_id,
        "restored_axioms": len(axioms),
        "restored_edges": len(edges),
        "restored_predicates": len(predicates),
    }


# ---------------------------------------------------------------------------
# Edge helpers needed by the refiner (modify_edge, merge_axioms)
# ---------------------------------------------------------------------------

def get_edge(edge_id: str) -> dict | None:
    with conn() as c:
        row = c.execute("SELECT * FROM edges WHERE id=?", (edge_id,)).fetchone()
        return dict(row) if row else None


def list_edges_touching(axiom_ids: list[str]) -> list[dict]:
    """All approved edges with from or to in the given axiom set."""
    if not axiom_ids:
        return []
    placeholders = ",".join("?" * len(axiom_ids))
    sql = (f"SELECT * FROM edges WHERE status='approved' AND "
           f"(from_axiom_id IN ({placeholders}) OR to_axiom_id IN ({placeholders}))")
    with conn() as c:
        rows = c.execute(sql, axiom_ids + axiom_ids).fetchall()
    return [dict(r) for r in rows]
