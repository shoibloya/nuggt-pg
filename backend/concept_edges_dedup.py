"""Dedupe the concept_edges table.

Phase 3 of a curator session can spam the same `add_concept_edge` for
the same (from_concept_id, to_concept_id, type) triple many times when
the bridge queue isn't decremented after edges are added. The apply
layer is idempotent on the underlying graph but creates a new DB row
each time, so the table fills with redundant rows even though the
*logical* graph is unchanged.

This script removes those redundant rows. For each unique
(from_concept_id, to_concept_id, type) triple, the EARLIEST row by
created_at wins; all later rows for the same triple are deleted. Tie
break on id (deterministic).

What this script does NOT touch:
  - concepts (no merges/splits/relabels)
  - concept_memberships (every axiom→concept assignment preserved)
  - concept_versions (drift history preserved)
  - concept_sessions / concept_actions / concept_events
    (the audit trail of what was proposed remains intact)

Result: planner and retriever immediately see the deduplicated graph
on the next request. No LLM cost. The `n_concept_edges` corpus stat
will drop to the true logical edge count.

Run from `backend/`:

    source .venv/bin/activate
    python concept_edges_dedup.py            # show plan, confirm, then dedup
    python concept_edges_dedup.py --yes      # skip confirmation
"""
from __future__ import annotations

import sys
from collections import Counter

from app.reason import db as base_db
from app.reason.concepts import db as cdb


def _scan() -> dict:
    """Walk the concept_edges table once, decide which rows to keep
    (the earliest per (from, to, type)) and which to drop."""
    with base_db.conn() as c:
        rows = c.execute(
            "SELECT id, from_concept_id, to_concept_id, type, created_at, "
            "source_session_id "
            "FROM concept_edges WHERE status='approved' "
            "ORDER BY created_at ASC, id ASC"
        ).fetchall()

    seen: dict[tuple[str, str, str], dict] = {}
    to_delete: list[dict] = []
    duplicate_pair_counts: Counter = Counter()
    sessions_touched: Counter = Counter()
    for r in rows:
        key = (r["from_concept_id"], r["to_concept_id"], r["type"])
        if key in seen:
            to_delete.append(dict(r))
            duplicate_pair_counts[key] += 1
            sessions_touched[r["source_session_id"] or "(no session)"] += 1
        else:
            seen[key] = dict(r)

    return {
        "total_rows_before": len(rows),
        "kept": list(seen.values()),
        "to_delete": to_delete,
        "duplicate_pair_counts": duplicate_pair_counts,
        "sessions_touched": sessions_touched,
    }


def main() -> None:
    skip_confirm = "--yes" in sys.argv[1:]

    base_db.init_db()
    cdb.init_db()

    pre_stats = cdb.corpus_stats()
    plan = _scan()

    print("CONCEPT_EDGES DEDUP PLAN")
    print(f"  rows in table now:           {plan['total_rows_before']}")
    print(f"  unique (from, to, type) keys: {len(plan['kept'])}")
    print(f"  rows to DELETE (duplicates):  {len(plan['to_delete'])}")
    print()
    print("CORPUS STATE BEFORE:")
    print(f"  n_concepts={pre_stats['n_concepts']}  "
          f"n_memberships={pre_stats['n_memberships']}  "
          f"n_concept_edges={pre_stats['n_concept_edges']}")

    if plan["to_delete"]:
        print()
        print("TOP 10 most-duplicated edges (by # of duplicate rows being deleted):")
        for (fr, to, et), n in plan["duplicate_pair_counts"].most_common(10):
            print(f"  -{n:>3}  {fr[:14]} -> {to[:14]}  ({et})")
        print()
        print("Sessions whose duplicate rows will be removed:")
        for sid, n in plan["sessions_touched"].most_common():
            print(f"  -{n:>4} rows from session {sid}")
    else:
        print("\nNothing to delete — table is already clean.")
        return

    if not skip_confirm:
        ans = input("\nproceed with delete? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("aborted.")
            sys.exit(0)

    delete_ids = [r["id"] for r in plan["to_delete"]]
    BATCH = 500
    deleted_total = 0
    with base_db.conn() as c:
        for i in range(0, len(delete_ids), BATCH):
            chunk = delete_ids[i: i + BATCH]
            placeholders = ",".join(["?"] * len(chunk))
            c.execute(f"DELETE FROM concept_edges WHERE id IN ({placeholders})",
                      chunk)
            deleted_total += len(chunk)

    post_stats = cdb.corpus_stats()
    with base_db.conn() as c:
        post_count = c.execute(
            "SELECT COUNT(*) AS n FROM concept_edges"
        ).fetchone()["n"]
        post_unique = c.execute(
            "SELECT COUNT(*) AS n FROM "
            "(SELECT DISTINCT from_concept_id, to_concept_id, type FROM concept_edges)"
        ).fetchone()["n"]

    print()
    print(f"DELETED: {deleted_total} duplicate rows")
    print()
    print("CORPUS STATE AFTER:")
    print(f"  n_concepts={post_stats['n_concepts']}  "
          f"n_memberships={post_stats['n_memberships']}  "
          f"n_concept_edges={post_stats['n_concept_edges']}")
    print(f"  rows in table:                {post_count}")
    print(f"  unique (from, to, type) keys: {post_unique}")
    if post_count == post_unique:
        print("\ntable is now fully deduplicated.")
    else:
        print("\nWARNING: rows != unique keys after delete. Inspect manually.")

    print()
    print("DELTA (concept_edges only):")
    print(f"  {pre_stats['n_concept_edges']} → {post_stats['n_concept_edges']} "
          f"(Δ {post_stats['n_concept_edges'] - pre_stats['n_concept_edges']:+d})")
    print()
    print("Concepts and memberships are unchanged (verify):")
    print(f"  concepts:    {pre_stats['n_concepts']} → {post_stats['n_concepts']}")
    print(f"  memberships: {pre_stats['n_memberships']} → {post_stats['n_memberships']}")


if __name__ == "__main__":
    main()
