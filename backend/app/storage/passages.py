"""L1 storage: SQLite (via apsw) with FTS5 + sqlite-vec for paragraph chunks."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import apsw
import sqlite_vec

from ..ingest import Chunk
from ..config import EMBEDDING_DIM


def _connect(db_path: Path) -> apsw.Connection:
    conn = apsw.Connection(str(db_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    return conn


def _rows(cursor) -> list[dict]:
    desc = cursor.getdescription() if hasattr(cursor, "getdescription") else None
    if not desc:
        return []
    cols = [d[0] for d in desc]
    return [dict(zip(cols, r)) for r in cursor]


def _fetchone(cursor) -> dict | None:
    try:
        desc = cursor.getdescription()
    except apsw.ExecutionCompleteError:
        return None
    cols = [d[0] for d in desc]
    for r in cursor:
        return dict(zip(cols, r))
    return None


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS essays (
          slug TEXT PRIMARY KEY,
          title TEXT, date TEXT, url TEXT,
          body TEXT, n_paragraphs INTEGER,
          split TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
          id TEXT PRIMARY KEY,
          essay_slug TEXT,
          title TEXT, date TEXT,
          paragraph_idx INTEGER,
          char_start INTEGER, char_end INTEGER,
          text TEXT,
          FOREIGN KEY (essay_slug) REFERENCES essays(slug)
        )
        """
    )
    cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_essay ON chunks(essay_slug)")
    cur.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(id UNINDEXED, text, tokenize='porter')"
    )
    cur.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0("
        f"chunk_id TEXT PRIMARY KEY, embedding FLOAT[{EMBEDDING_DIM}])"
    )
    conn.close()


def upsert_essay(db_path: Path, slug: str, title: str, date: str, url: str, body: str, n_paras: int, split: str) -> None:
    conn = _connect(db_path)
    conn.execute(
        "INSERT OR REPLACE INTO essays (slug, title, date, url, body, n_paragraphs, split) VALUES (?,?,?,?,?,?,?)",
        (slug, title, date, url, body, n_paras, split),
    )
    conn.close()


def upsert_chunks(db_path: Path, chunks: Iterable[Chunk]) -> int:
    conn = _connect(db_path)
    n = 0
    with conn:
        for c in chunks:
            conn.execute(
                "INSERT OR REPLACE INTO chunks (id, essay_slug, title, date, paragraph_idx, char_start, char_end, text) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (c.id, c.essay_slug, c.title, c.date, c.paragraph_idx, c.char_start, c.char_end, c.text),
            )
            conn.execute("DELETE FROM chunks_fts WHERE id = ?", (c.id,))
            conn.execute("INSERT INTO chunks_fts (id, text) VALUES (?, ?)", (c.id, c.text))
            n += 1
    conn.close()
    return n


def upsert_embeddings(db_path: Path, items: list[tuple[str, list[float]]]) -> int:
    conn = _connect(db_path)
    with conn:
        for chunk_id, vec in items:
            conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, json.dumps(vec)),
            )
    conn.close()
    return len(items)


def chunks_missing_embeddings(db_path: Path, limit: int | None = None) -> list[str]:
    conn = _connect(db_path)
    q = (
        "SELECT c.id FROM chunks c LEFT JOIN chunks_vec v ON c.id = v.chunk_id "
        "WHERE v.chunk_id IS NULL ORDER BY c.id"
    )
    if limit:
        q += f" LIMIT {int(limit)}"
    rows = [r[0] for r in conn.execute(q)]
    conn.close()
    return rows


def get_chunks(db_path: Path, ids: list[str]) -> list[dict]:
    if not ids:
        return []
    conn = _connect(db_path)
    placeholders = ",".join(["?"] * len(ids))
    rows = _rows(conn.execute(f"SELECT * FROM chunks WHERE id IN ({placeholders})", ids))
    conn.close()
    by_id = {r["id"]: r for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def all_chunks(db_path: Path, split: str | None = None) -> list[dict]:
    conn = _connect(db_path)
    if split:
        rows = _rows(conn.execute(
            "SELECT c.* FROM chunks c JOIN essays e ON c.essay_slug = e.slug WHERE e.split = ? "
            "ORDER BY c.essay_slug, c.paragraph_idx",
            (split,),
        ))
    else:
        rows = _rows(conn.execute("SELECT * FROM chunks ORDER BY essay_slug, paragraph_idx"))
    conn.close()
    return rows


def all_essays(db_path: Path, split: str | None = None) -> list[dict]:
    conn = _connect(db_path)
    if split:
        rows = _rows(conn.execute("SELECT * FROM essays WHERE split = ? ORDER BY slug", (split,)))
    else:
        rows = _rows(conn.execute("SELECT * FROM essays ORDER BY slug"))
    conn.close()
    return rows


def search_lexical(db_path: Path, query: str, k: int = 20) -> list[dict]:
    conn = _connect(db_path)
    rows = _rows(conn.execute(
        "SELECT c.*, bm25(chunks_fts) AS score FROM chunks_fts JOIN chunks c ON chunks_fts.id = c.id "
        "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
        (query, k),
    ))
    conn.close()
    return rows


def search_vector(db_path: Path, query_vec: list[float], k: int = 20) -> list[dict]:
    conn = _connect(db_path)
    rows = _rows(conn.execute(
        "SELECT c.*, v.distance FROM chunks_vec v JOIN chunks c ON v.chunk_id = c.id "
        "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
        (json.dumps(query_vec), k),
    ))
    conn.close()
    return rows


def set_split(db_path: Path, train_slugs: list[str], test_slugs: list[str]) -> dict:
    """Rewrite the per-essay split column. Used when re-stratifying without
    re-ingesting. Returns counts {train, test, untouched} for diagnostics."""
    train_set = set(train_slugs)
    test_set = set(test_slugs)
    conn = _connect(db_path)
    counts = {"train": 0, "test": 0, "untouched": 0}
    with conn:
        for row in conn.execute("SELECT slug FROM essays"):
            slug = row[0]
            if slug in train_set:
                conn.execute("UPDATE essays SET split = 'train' WHERE slug = ?", (slug,))
                counts["train"] += 1
            elif slug in test_set:
                conn.execute("UPDATE essays SET split = 'test' WHERE slug = ?", (slug,))
                counts["test"] += 1
            else:
                counts["untouched"] += 1
    conn.close()
    return counts


def all_chunk_embeddings(db_path: Path) -> dict[str, list[float]]:
    """Return {chunk_id: embedding} for every chunk that has one. Used for
    per-essay mean-pooling when clustering."""
    import struct
    conn = _connect(db_path)
    out: dict[str, list[float]] = {}
    cur = conn.execute("SELECT chunk_id, embedding FROM chunks_vec")
    for cid, blob in cur:
        if not isinstance(blob, (bytes, bytearray)):
            continue
        n = len(blob) // 4
        try:
            out[cid] = list(struct.unpack(f"{n}f", blob))
        except Exception:
            continue
    conn.close()
    return out


def chunk_to_essay(db_path: Path) -> dict[str, str]:
    """Return {chunk_id: essay_slug}. Cheap join used by clustering."""
    conn = _connect(db_path)
    out = {row[0]: row[1] for row in conn.execute("SELECT id, essay_slug FROM chunks")}
    conn.close()
    return out


def stats(db_path: Path) -> dict:
    conn = _connect(db_path)
    n_essays = next(conn.execute("SELECT COUNT(*) FROM essays"))[0]
    n_chunks = next(conn.execute("SELECT COUNT(*) FROM chunks"))[0]
    n_train = next(conn.execute("SELECT COUNT(*) FROM essays WHERE split='train'"))[0]
    n_test = next(conn.execute("SELECT COUNT(*) FROM essays WHERE split='test'"))[0]
    n_vec = next(conn.execute("SELECT COUNT(*) FROM chunks_vec"))[0]
    conn.close()
    return {
        "essays": n_essays,
        "chunks": n_chunks,
        "train_essays": n_train,
        "test_essays": n_test,
        "embeddings": n_vec,
    }
