"""L2 KG storage: Kuzu (embedded, Cypher-like).

Wraps init, write, query so the rest of the pipeline doesn't have to care
about Kuzu's quirks.

DURABILITY MODEL (important — Kuzu 0.10+):
  Kuzu writes go to a sister `<db>.wal` file and are *only* materialized
  into the main DB file on either (a) explicit `CHECKPOINT` Cypher, (b)
  graceful close of the Database object, or (c) when the WAL exceeds an
  internal threshold. If the process is killed (uvicorn `--reload`,
  SIGKILL, OOM) before the WAL is flushed, the WAL is sometimes orphaned
  and the data is unrecoverable.

  Therefore:
    * `checkpoint()` should be called before any snapshot.
    * `close_kg()` must be called on graceful shutdown.
    * `reset_kg()` must close the cached Database before unlinking files,
      otherwise mmap-held inodes leak the WAL of the *previous* DB into
      the new (post-reset) connection's view.
"""
from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path
from typing import Any

import kuzu

from ..schema import KUZU_SCHEMA_DDL


_DB_CACHE: dict[str, kuzu.Database] = {}
_CONN_CACHE: dict[str, kuzu.Connection] = {}


def _wal_path(db_path: Path) -> Path:
    """Kuzu's write-ahead log lives next to the main file with `.wal` suffix."""
    return db_path.with_name(db_path.name + ".wal")


def _conn(db_path: Path) -> kuzu.Connection:
    key = str(db_path)
    if key not in _CONN_CACHE:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        db = kuzu.Database(str(db_path))
        _DB_CACHE[key] = db
        _CONN_CACHE[key] = kuzu.Connection(db)
    return _CONN_CACHE[key]


def init_kg(db_path: Path) -> None:
    conn = _conn(db_path)
    for ddl in KUZU_SCHEMA_DDL:
        try:
            conn.execute(ddl)
        except Exception as e:
            msg = str(e)
            if "already exists" in msg.lower():
                continue
            raise


def checkpoint(db_path: Path) -> bool:
    """Flush the WAL into the main DB file so on-disk state matches memory.
    Returns True if the checkpoint succeeded. Safe to call when there's
    nothing to flush.
    """
    key = str(db_path)
    if key not in _CONN_CACHE:
        return False
    try:
        _CONN_CACHE[key].execute("CHECKPOINT")
        return True
    except Exception:
        return False


def close_kg(db_path: Path) -> None:
    """Checkpoint + close the cached Database/Connection so the OS releases
    the mmap and the .wal file is safely truncated. Must be called before
    deleting the underlying file or the WAL leaks via the held inode.
    """
    key = str(db_path)
    conn = _CONN_CACHE.pop(key, None)
    db = _DB_CACHE.pop(key, None)
    if conn is not None:
        try:
            conn.execute("CHECKPOINT")
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass
    if db is not None:
        try:
            db.close()
        except Exception:
            pass
    # Force collection so any lingering kuzu C++ objects holding the file
    # are released before the caller tries to unlink the path.
    gc.collect()


def open_snapshot(snap_path: Path) -> Path:
    """Open a snapshot KG for read access alongside the live KG.

    The snapshot's path is registered with the connection cache so all
    existing kg.* helpers (list_principles, get_principle_full, etc.)
    accept it directly. Snapshots are READ-ONLY by convention from
    callers (the consult endpoint never mutates them); we do not
    enforce read-only at the Kuzu layer because the snapshot file
    might be co-opened from the live process which can checkpoint
    on shutdown — that's a no-op when no writes occurred.
    """
    if not snap_path.exists():
        raise FileNotFoundError(f"snapshot does not exist: {snap_path}")
    _ = _conn(snap_path)
    return snap_path


def close_snapshot(snap_path: Path) -> None:
    """Release a snapshot's mmap so the OS can reclaim memory. Safe to
    call repeatedly; no-op if not open."""
    close_kg(snap_path)


def reset_kg(db_path: Path) -> None:
    """Clear all KG state. Used between iterations when extraction is rerun
    from scratch. Closes the active connection FIRST so the unlink doesn't
    orphan the WAL on macOS (where unlink + mmap = invisible-but-alive
    file held by the process).
    """
    close_kg(db_path)
    wal = _wal_path(db_path)
    if wal.exists():
        try:
            wal.unlink()
        except Exception:
            pass
    if db_path.exists():
        if db_path.is_dir():
            shutil.rmtree(db_path)
        else:
            db_path.unlink()
    init_kg(db_path)


def upsert_essay(db_path: Path, slug: str, title: str, date: str, url: str) -> None:
    conn = _conn(db_path)
    conn.execute(
        "MERGE (e:Essay {slug: $slug}) SET e.title=$title, e.date=$date, e.url=$url",
        {"slug": slug, "title": title or "", "date": date or "", "url": url or ""},
    )


def upsert_passage(db_path: Path, c: dict) -> None:
    conn = _conn(db_path)
    conn.execute(
        """MERGE (p:Passage {id: $id})
           SET p.essay_slug=$slug, p.paragraph_idx=$idx,
               p.char_from=$cfrom, p.char_to=$cto, p.text=$text""",
        {
            "id": c["id"],
            "slug": c["essay_slug"],
            "idx": c["paragraph_idx"],
            "cfrom": c["char_start"],
            "cto": c["char_end"],
            "text": c["text"],
        },
    )
    conn.execute(
        """MATCH (p:Passage {id: $pid}), (e:Essay {slug: $slug})
           MERGE (p)-[:PASSAGE_OF]->(e)""",
        {"pid": c["id"], "slug": c["essay_slug"]},
    )


def upsert_principle(db_path: Path, p: dict, iteration: int) -> None:
    conn = _conn(db_path)
    conn.execute(
        """MERGE (pr:Principle {id: $pid})
           SET pr.name=$pname, pr.description=$pdesc, pr.abstraction=$pabs,
               pr.formal=$pformal, pr.formal_kind=$pfkind,
               pr.created_iter=COALESCE(pr.created_iter, $piter),
               pr.last_updated_iter=$piter,
               pr.status='active'""",
        {
            "pid": p["id"],
            "pname": p.get("name", ""),
            "pdesc": p.get("description", ""),
            "pabs": p.get("abstraction", "tactical"),
            "pformal": p.get("formal") or "",
            "pfkind": p.get("formal_kind") or "",
            "piter": iteration,
        },
    )
    for i, cond in enumerate(p.get("conditions", []) or []):
        cid = f"{p['id']}_cond_{i}"
        conn.execute(
            "MERGE (c:Condition {id:$cid}) SET c.description=$cdesc, c.formal=$cformal",
            {"cid": cid, "cdesc": cond.get("description", ""), "cformal": cond.get("formal") or ""},
        )
        conn.execute(
            """MATCH (pr:Principle {id:$prid}),(c:Condition {id:$cid})
               MERGE (pr)-[:APPLIES_WHEN]->(c)""",
            {"prid": p["id"], "cid": cid},
        )
    for i, exc in enumerate(p.get("exceptions", []) or []):
        eid = f"{p['id']}_exc_{i}"
        conn.execute(
            "MERGE (e:Exception {id:$eid}) SET e.description=$edesc, e.formal=$eformal",
            {"eid": eid, "edesc": exc.get("description", ""), "eformal": exc.get("formal") or ""},
        )
        conn.execute(
            """MATCH (pr:Principle {id:$prid}),(e:Exception {id:$eid})
               MERGE (pr)-[:FAILS_WHEN]->(e)""",
            {"prid": p["id"], "eid": eid},
        )
    for anchor in p.get("anchors", []) or []:
        pid = anchor.get("passage_id")
        if not pid:
            continue
        conn.execute(
            """MATCH (pr:Principle {id:$prid}), (pa:Passage {id:$paid})
               MERGE (pr)-[r:ANCHORED_IN]->(pa)
               SET r.kind='quote', r.confidence=COALESCE($conf, 1.0)""",
            {"prid": p["id"], "paid": pid, "conf": float(anchor.get("confidence") or 1.0)},
        )
    for concept in p.get("concepts", []) or []:
        conn.execute(
            "MERGE (c:Concept {name:$cname}) SET c.description=COALESCE(c.description,'')",
            {"cname": concept},
        )
        conn.execute(
            "MATCH (pr:Principle {id:$prid}),(c:Concept {name:$cname}) MERGE (pr)-[:ABOUT]->(c)",
            {"prid": p["id"], "cname": concept},
        )


def add_edge(db_path: Path, edge: dict) -> None:
    conn = _conn(db_path)
    et = edge.get("type")
    a, b = edge.get("from"), edge.get("to")
    if not (a and b):
        return
    if et == "defeasible_default":
        conn.execute(
            """MATCH (x:Principle {id:$xid}),(y:Principle {id:$yid})
               MERGE (x)-[r:DEFEASIBLE_DEFAULT]->(y) SET r.except_when=$ew""",
            {"xid": a, "yid": b, "ew": edge.get("except_when", "")},
        )
    elif et == "contradicts":
        conn.execute(
            """MATCH (x:Principle {id:$xid}),(y:Principle {id:$yid})
               MERGE (x)-[r:CONTRADICTS]->(y) SET r.under=$pred, r.resolved=false""",
            {"xid": a, "yid": b, "pred": edge.get("under", "")},
        )
    elif et == "refines":
        conn.execute(
            """MATCH (x:Principle {id:$xid}),(y:Principle {id:$yid})
               MERGE (x)-[r:REFINES]->(y) SET r.kind=$rkind""",
            {"xid": a, "yid": b, "rkind": edge.get("kind", "specialization")},
        )


def delete_principle(db_path: Path, principle_id: str) -> None:
    conn = _conn(db_path)
    conn.execute("MATCH (p:Principle {id:$id}) DETACH DELETE p", {"id": principle_id})


def list_principles(db_path: Path) -> list[dict]:
    conn = _conn(db_path)
    res = conn.execute(
        "MATCH (p:Principle) RETURN p.id, p.name, p.description, p.abstraction, p.formal, p.formal_kind, p.created_iter, p.last_updated_iter, p.status ORDER BY p.id"
    )
    out = []
    while res.has_next():
        row = res.get_next()
        out.append({
            "id": row[0], "name": row[1], "description": row[2],
            "abstraction": row[3], "formal": row[4], "formal_kind": row[5],
            "created_iter": row[6], "last_updated_iter": row[7], "status": row[8],
        })
    return out


def get_principle_full(db_path: Path, pid: str) -> dict | None:
    conn = _conn(db_path)
    res = conn.execute(
        "MATCH (p:Principle {id:$id}) RETURN p.id, p.name, p.description, p.abstraction, p.formal, p.formal_kind",
        {"id": pid},
    )
    if not res.has_next():
        return None
    row = res.get_next()
    base = {
        "id": row[0], "name": row[1], "description": row[2],
        "abstraction": row[3], "formal": row[4], "formal_kind": row[5],
    }
    res = conn.execute(
        "MATCH (p:Principle {id:$id})-[:APPLIES_WHEN]->(c:Condition) RETURN c.id, c.description, c.formal",
        {"id": pid},
    )
    conds = []
    while res.has_next():
        r = res.get_next()
        conds.append({"id": r[0], "description": r[1], "formal": r[2]})
    base["conditions"] = conds
    res = conn.execute(
        "MATCH (p:Principle {id:$id})-[:FAILS_WHEN]->(e:Exception) RETURN e.id, e.description, e.formal",
        {"id": pid},
    )
    excs = []
    while res.has_next():
        r = res.get_next()
        excs.append({"id": r[0], "description": r[1], "formal": r[2]})
    base["exceptions"] = excs
    res = conn.execute(
        "MATCH (p:Principle {id:$id})-[r:ANCHORED_IN]->(pa:Passage) RETURN pa.id, pa.text, r.confidence",
        {"id": pid},
    )
    anchors = []
    while res.has_next():
        r = res.get_next()
        anchors.append({"passage_id": r[0], "text": r[1], "confidence": r[2]})
    base["anchors"] = anchors
    res = conn.execute(
        "MATCH (p:Principle {id:$id})-[:ABOUT]->(c:Concept) RETURN c.name",
        {"id": pid},
    )
    concepts = []
    while res.has_next():
        concepts.append(res.get_next()[0])
    base["concepts"] = concepts
    return base


def get_edges_between(db_path: Path, principle_ids: list[str]) -> list[dict]:
    """Edges whose BOTH endpoints are in `principle_ids`.

    Used by the consult endpoint to give the LLM the structural context
    it needs to APPLY the principles (resolve tensions, pick winners
    when two principles compete) rather than just paraphrasing them.

    Returns:
      [
        {"type": "defeasible_default", "from": "P_x", "to": "P_y",
         "props": {"except_when": "..."}},
        {"type": "contradicts", "from": "P_x", "to": "P_y",
         "props": {"under": "...", "resolved": False}},
        {"type": "refines", "from": "P_x", "to": "P_y",
         "props": {"kind": "specialization"}},
      ]
    """
    if not principle_ids:
        return []
    conn = _conn(db_path)
    pid_set = set(principle_ids)
    out: list[dict] = []
    res = conn.execute(
        "MATCH (a:Principle)-[r:DEFEASIBLE_DEFAULT]->(b:Principle) "
        "WHERE a.id IN $ids AND b.id IN $ids "
        "RETURN a.id, b.id, r.except_when",
        {"ids": list(pid_set)},
    )
    while res.has_next():
        row = res.get_next()
        out.append({"type": "defeasible_default", "from": row[0], "to": row[1],
                    "props": {"except_when": row[2] or ""}})
    res = conn.execute(
        "MATCH (a:Principle)-[r:CONTRADICTS]->(b:Principle) "
        "WHERE a.id IN $ids AND b.id IN $ids "
        "RETURN a.id, b.id, r.under, r.resolved",
        {"ids": list(pid_set)},
    )
    while res.has_next():
        row = res.get_next()
        out.append({"type": "contradicts", "from": row[0], "to": row[1],
                    "props": {"under": row[2] or "", "resolved": bool(row[3])}})
    res = conn.execute(
        "MATCH (a:Principle)-[r:REFINES]->(b:Principle) "
        "WHERE a.id IN $ids AND b.id IN $ids "
        "RETURN a.id, b.id, r.kind",
        {"ids": list(pid_set)},
    )
    while res.has_next():
        row = res.get_next()
        out.append({"type": "refines", "from": row[0], "to": row[1],
                    "props": {"kind": row[2] or ""}})
    return out


def list_edges(db_path: Path) -> list[dict]:
    conn = _conn(db_path)
    out: list[dict] = []
    # Kuzu has no properties(r) function; enumerate per rel type.
    res = conn.execute(
        "MATCH (a:Principle)-[r:DEFEASIBLE_DEFAULT]->(b:Principle) "
        "RETURN a.id, b.id, r.except_when"
    )
    while res.has_next():
        row = res.get_next()
        out.append({"type": "defeasible_default", "from": row[0], "to": row[1],
                    "props": {"except_when": row[2]}})
    res = conn.execute(
        "MATCH (a:Principle)-[r:CONTRADICTS]->(b:Principle) "
        "RETURN a.id, b.id, r.under, r.resolved"
    )
    while res.has_next():
        row = res.get_next()
        out.append({"type": "contradicts", "from": row[0], "to": row[1],
                    "props": {"under": row[2], "resolved": row[3]}})
    res = conn.execute(
        "MATCH (a:Principle)-[r:REFINES]->(b:Principle) "
        "RETURN a.id, b.id, r.kind"
    )
    while res.has_next():
        row = res.get_next()
        out.append({"type": "refines", "from": row[0], "to": row[1],
                    "props": {"kind": row[2]}})
    return out


def kg_stats(db_path: Path) -> dict:
    conn = _conn(db_path)
    def count(node):
        res = conn.execute(f"MATCH (n:{node}) RETURN count(n)")
        return res.get_next()[0] if res.has_next() else 0
    def rel_count(rel):
        res = conn.execute(f"MATCH ()-[r:{rel}]->() RETURN count(r)")
        return res.get_next()[0] if res.has_next() else 0
    return {
        "principles": count("Principle"),
        "passages": count("Passage"),
        "conditions": count("Condition"),
        "exceptions": count("Exception"),
        "concepts": count("Concept"),
        "anchored_in": rel_count("ANCHORED_IN"),
        "applies_when": rel_count("APPLIES_WHEN"),
        "fails_when": rel_count("FAILS_WHEN"),
        "contradicts": rel_count("CONTRADICTS"),
        "defeasible_default": rel_count("DEFEASIBLE_DEFAULT"),
        "refines": rel_count("REFINES"),
    }


def anchored_passage_ids(db_path: Path) -> set[str]:
    conn = _conn(db_path)
    res = conn.execute("MATCH (:Principle)-[:ANCHORED_IN]->(p:Passage) RETURN DISTINCT p.id")
    out: set[str] = set()
    while res.has_next():
        out.add(res.get_next()[0])
    return out
