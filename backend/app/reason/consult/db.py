"""SQLite tables for the consultation layer.

Lives in the SAME database file as the base reasoning graph so that:
  * theorems and chats can foreign-key to base axioms;
  * a single connection sees everything (no cross-db joins);
  * we don't fork the persistence story.

But the tables are namespaced (`consult_*`) so the extraction/refinement
loop can't accidentally touch them and vice-versa.

Lifecycle:
  consult_chats     - one row per chat session (Sonnet only, snapshot id pinned at start)
  consult_messages  - chat history (user + assistant turns + structured assistant payload)
  consult_theorems  - derived axioms scoped to a chat (purple nodes in UI)
  consult_events    - persisted SSE event log for replay on reconnect
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from .. import db as base_db


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS consult_chats (
  id TEXT PRIMARY KEY,
  title TEXT,
  status TEXT NOT NULL DEFAULT 'active',           -- 'active' | 'closed'
  base_snapshot_id TEXT,                           -- pin to a snapshot if user picks one
  reply_model TEXT NOT NULL DEFAULT 'sonnet',
  reasoner_mode TEXT NOT NULL DEFAULT 'default',   -- 'default' | 'strict' | 'apply' (defeasible-engine reasoner)
  created_at REAL NOT NULL,
  last_activity_at REAL NOT NULL,
  meta TEXT                                        -- json blob (e.g. essay focus filters)
);

CREATE INDEX IF NOT EXISTS idx_consult_chats_activity
  ON consult_chats(last_activity_at DESC);

CREATE TABLE IF NOT EXISTS consult_messages (
  id TEXT PRIMARY KEY,
  chat_id TEXT NOT NULL,
  turn_idx INTEGER NOT NULL,                       -- 0-based ordering inside the chat
  role TEXT NOT NULL,                              -- 'user' | 'assistant' | 'system'
  text TEXT NOT NULL,                              -- user message body OR assistant final answer/ask text
  payload TEXT,                                    -- assistant: full structured json (decision, citations, theorems, focus chain)
  raw_text TEXT,                                   -- assistant: full streamed text incl. markers (for replay/debug)
  created_at REAL NOT NULL,
  FOREIGN KEY(chat_id) REFERENCES consult_chats(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_consult_messages_chat
  ON consult_messages(chat_id, turn_idx);

CREATE TABLE IF NOT EXISTS consult_theorems (
  id TEXT PRIMARY KEY,
  chat_id TEXT NOT NULL,
  derived_in_message_id TEXT NOT NULL,             -- the assistant turn that proposed it
  natural TEXT NOT NULL,
  formal TEXT,
  predicate TEXT,                                  -- optional categorization
  strength TEXT NOT NULL,                          -- inherits weakest input per R9
  rule_id TEXT NOT NULL,                           -- inference rule id (R1..R10)
  premises_json TEXT NOT NULL,                     -- json: [{kind:'axiom'|'theorem'|'fact', id?:..., text:...}]
  reasoning TEXT NOT NULL,                         -- pg-voice rationale for this derivation
  created_at REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'live',             -- 'live' | 'retracted' (after backtrack)
  FOREIGN KEY(chat_id) REFERENCES consult_chats(id) ON DELETE CASCADE,
  FOREIGN KEY(derived_in_message_id) REFERENCES consult_messages(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_consult_theorems_chat ON consult_theorems(chat_id);

CREATE TABLE IF NOT EXISTS consult_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  chat_id TEXT NOT NULL,
  ts REAL NOT NULL,
  type TEXT NOT NULL,
  payload TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_consult_events_chat ON consult_events(chat_id, id);
"""


def init_db() -> None:
    with base_db.conn() as c:
        c.executescript(SCHEMA)
        # Backfill migration: add reasoner_mode column to existing chats tables.
        # Idempotent — sqlite ALTER TABLE ADD COLUMN is safe via try/except for
        # the "duplicate column" error path.
        try:
            c.execute(
                "ALTER TABLE consult_chats ADD COLUMN reasoner_mode TEXT "
                "NOT NULL DEFAULT 'default'"
            )
        except sqlite3.OperationalError:
            pass


# ---------------------------------------------------------------------------
# ID helpers
# ---------------------------------------------------------------------------

def new_chat_id() -> str:
    return f"chat_{uuid.uuid4().hex[:10]}"


def new_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:10]}"


def new_theorem_id() -> str:
    return f"T_{uuid.uuid4().hex[:10]}"


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

def create_chat(*, title: str | None, base_snapshot_id: str | None = None,
                reply_model: str = "sonnet",
                reasoner_mode: str = "default",
                meta: dict | None = None) -> dict:
    cid = new_chat_id()
    ts = time.time()
    if reasoner_mode not in ("default", "strict", "apply"):
        reasoner_mode = "default"
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO consult_chats(id, title, status, base_snapshot_id,
                 reply_model, reasoner_mode, created_at, last_activity_at, meta)
               VALUES (?, ?, 'active', ?, ?, ?, ?, ?, ?)""",
            (cid, title, base_snapshot_id, reply_model, reasoner_mode,
             ts, ts, json.dumps(meta) if meta else None),
        )
    return get_chat(cid)


def get_chat(chat_id: str) -> dict | None:
    with base_db.conn() as c:
        row = c.execute("SELECT * FROM consult_chats WHERE id=?", (chat_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("meta"):
            try:
                d["meta"] = json.loads(d["meta"])
            except Exception:
                d["meta"] = None
        return d


def list_chats(limit: int = 50) -> list[dict]:
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT * FROM consult_chats ORDER BY last_activity_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        if d.get("meta"):
            try:
                d["meta"] = json.loads(d["meta"])
            except Exception:
                d["meta"] = None
        out.append(d)
    return out


def touch_chat(chat_id: str) -> None:
    with base_db.conn() as c:
        c.execute(
            "UPDATE consult_chats SET last_activity_at=? WHERE id=?",
            (time.time(), chat_id),
        )


def close_chat(chat_id: str) -> None:
    with base_db.conn() as c:
        c.execute("UPDATE consult_chats SET status='closed' WHERE id=?", (chat_id,))


def delete_chat(chat_id: str) -> None:
    with base_db.conn() as c:
        c.execute("DELETE FROM consult_chats WHERE id=?", (chat_id,))


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

def next_turn_idx(chat_id: str) -> int:
    with base_db.conn() as c:
        row = c.execute(
            "SELECT COALESCE(MAX(turn_idx), -1) AS m FROM consult_messages WHERE chat_id=?",
            (chat_id,),
        ).fetchone()
        return int(row["m"]) + 1


def insert_message(*, chat_id: str, role: str, text: str,
                   payload: dict | None = None,
                   raw_text: str | None = None,
                   turn_idx: int | None = None) -> dict:
    mid = new_message_id()
    ts = time.time()
    if turn_idx is None:
        turn_idx = next_turn_idx(chat_id)
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO consult_messages(id, chat_id, turn_idx, role, text,
                 payload, raw_text, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (mid, chat_id, turn_idx, role, text,
             json.dumps(payload) if payload is not None else None,
             raw_text, ts),
        )
    touch_chat(chat_id)
    return get_message(mid)


def update_message(message_id: str, **fields) -> None:
    if not fields:
        return
    cols, vals = [], []
    for k, v in fields.items():
        if k == "payload" and v is not None and not isinstance(v, str):
            v = json.dumps(v)
        cols.append(f"{k}=?")
        vals.append(v)
    vals.append(message_id)
    with base_db.conn() as c:
        c.execute(
            f"UPDATE consult_messages SET {', '.join(cols)} WHERE id=?", vals,
        )


def get_message(message_id: str) -> dict | None:
    with base_db.conn() as c:
        row = c.execute(
            "SELECT * FROM consult_messages WHERE id=?", (message_id,),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    if d.get("payload"):
        try:
            d["payload"] = json.loads(d["payload"])
        except Exception:
            d["payload"] = None
    return d


def list_messages(chat_id: str) -> list[dict]:
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT * FROM consult_messages WHERE chat_id=? ORDER BY turn_idx ASC",
            (chat_id,),
        ).fetchall()
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        if d.get("payload"):
            try:
                d["payload"] = json.loads(d["payload"])
            except Exception:
                d["payload"] = None
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# Theorems
# ---------------------------------------------------------------------------

def insert_theorem(*, chat_id: str, derived_in_message_id: str,
                   natural: str, formal: str | None, predicate: str | None,
                   strength: str, rule_id: str,
                   premises: list[dict], reasoning: str) -> dict:
    tid = new_theorem_id()
    ts = time.time()
    with base_db.conn() as c:
        c.execute(
            """INSERT INTO consult_theorems(id, chat_id, derived_in_message_id,
                 natural, formal, predicate, strength, rule_id,
                 premises_json, reasoning, created_at, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'live')""",
            (tid, chat_id, derived_in_message_id, natural, formal, predicate,
             strength, rule_id, json.dumps(premises), reasoning, ts),
        )
    return get_theorem(tid)


def get_theorem(theorem_id: str) -> dict | None:
    with base_db.conn() as c:
        row = c.execute(
            "SELECT * FROM consult_theorems WHERE id=?", (theorem_id,),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    try:
        d["premises"] = json.loads(d.pop("premises_json"))
    except Exception:
        d["premises"] = []
    return d


def list_theorems(chat_id: str, *, include_retracted: bool = False) -> list[dict]:
    sql = "SELECT * FROM consult_theorems WHERE chat_id=?"
    params: list[Any] = [chat_id]
    if not include_retracted:
        sql += " AND status='live'"
    sql += " ORDER BY created_at ASC"
    with base_db.conn() as c:
        rows = c.execute(sql, params).fetchall()
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        try:
            d["premises"] = json.loads(d.pop("premises_json"))
        except Exception:
            d["premises"] = []
        out.append(d)
    return out


def retract_theorem(theorem_id: str) -> None:
    with base_db.conn() as c:
        c.execute(
            "UPDATE consult_theorems SET status='retracted' WHERE id=?",
            (theorem_id,),
        )


# ---------------------------------------------------------------------------
# Events (persisted SSE log)
# ---------------------------------------------------------------------------

def append_event(chat_id: str, etype: str, payload: dict) -> int:
    with base_db.conn() as c:
        cur = c.execute(
            "INSERT INTO consult_events(chat_id, ts, type, payload) VALUES (?, ?, ?, ?)",
            (chat_id, time.time(), etype, json.dumps(payload)),
        )
        return int(cur.lastrowid)


def list_events(chat_id: str, *, after_id: int = 0, limit: int = 5000) -> list[dict]:
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT id, ts, type, payload FROM consult_events "
            "WHERE chat_id=? AND id > ? ORDER BY id ASC LIMIT ?",
            (chat_id, after_id, limit),
        ).fetchall()
    out: list[dict] = []
    for r in rows:
        d = dict(r)
        try:
            d["payload"] = json.loads(d["payload"])
        except Exception:
            d["payload"] = {}
        out.append(d)
    return out
