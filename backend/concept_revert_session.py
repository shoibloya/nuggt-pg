"""Surgically revert all writes from one curator session.

Removes every concept, membership, concept-edge, and concept-version
created with `source_session_id == <session_id>`. Then deletes the
session row, its actions, and its events. The base axiom graph is
NEVER touched.

Used to roll back a misbehaving curator pass (e.g. the rebalance run
that inflated the catalogue because of the phase-hint bug). Every
concept-layer write is tagged with source_session_id, so the revert
is precise.

Run from `backend/`:

    source .venv/bin/activate
    python concept_revert_session.py <session_id>            # confirm then revert
    python concept_revert_session.py <session_id> --yes      # skip confirmation
"""
from __future__ import annotations

import sys

from app.reason import db as base_db
from app.reason.concepts import db as cdb


def _counts(sid: str) -> dict[str, int]:
    out: dict[str, int] = {}
    with base_db.conn() as c:
        out["concepts"] = c.execute(
            "SELECT COUNT(*) AS n FROM concepts WHERE source_session_id=?", (sid,)
        ).fetchone()["n"]
        out["concept_memberships"] = c.execute(
            "SELECT COUNT(*) AS n FROM concept_memberships WHERE source_session_id=?", (sid,)
        ).fetchone()["n"]
        out["concept_edges"] = c.execute(
            "SELECT COUNT(*) AS n FROM concept_edges WHERE source_session_id=?", (sid,)
        ).fetchone()["n"]
        out["concept_versions"] = c.execute(
            "SELECT COUNT(*) AS n FROM concept_versions WHERE source_session_id=?", (sid,)
        ).fetchone()["n"]
        out["concept_actions"] = c.execute(
            "SELECT COUNT(*) AS n FROM concept_actions WHERE session_id=?", (sid,)
        ).fetchone()["n"]
        out["concept_events"] = c.execute(
            "SELECT COUNT(*) AS n FROM concept_events WHERE session_id=?", (sid,)
        ).fetchone()["n"]
        out["concept_sessions"] = c.execute(
            "SELECT COUNT(*) AS n FROM concept_sessions WHERE id=?", (sid,)
        ).fetchone()["n"]
    return out


def _global_stats() -> dict:
    return cdb.corpus_stats()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
        print(__doc__)
        print("ERROR: must pass <session_id> as the first argument.")
        sys.exit(2)

    sid = sys.argv[1]
    skip_confirm = "--yes" in sys.argv[2:]

    base_db.init_db()
    cdb.init_db()

    sess = cdb.get_session(sid)
    if not sess:
        print(f"session {sid} not found.")
        sys.exit(1)

    print(f"SESSION TO REVERT: {sid}")
    print(f"  mode={sess.get('mode')}  status={sess.get('status')}  step_count={sess.get('step_count')}")

    pre = _counts(sid)
    print()
    print("ROWS THAT WILL BE DELETED:")
    for k in ("concepts", "concept_memberships", "concept_edges",
              "concept_versions", "concept_actions", "concept_events",
              "concept_sessions"):
        print(f"  {pre[k]:>6}  {k}")

    print()
    pre_stats = _global_stats()
    print("CORPUS STATE BEFORE REVERT:")
    print(f"  n_concepts={pre_stats['n_concepts']}  "
          f"n_memberships={pre_stats['n_memberships']}  "
          f"n_concept_edges={pre_stats['n_concept_edges']}  "
          f"avg_memberships/axiom={pre_stats['avg_memberships_per_assigned_axiom']:.2f}")

    if not skip_confirm:
        ans = input("\nproceed with delete? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("aborted.")
            sys.exit(0)

    # Delete in safe order: leaf rows first (memberships, versions),
    # then concepts/edges (which would cascade to surviving memberships
    # via FK ON DELETE CASCADE — but we want to be explicit), then the
    # session and its actions/events.
    with base_db.conn() as c:
        c.execute("DELETE FROM concept_memberships WHERE source_session_id=?", (sid,))
        c.execute("DELETE FROM concept_versions WHERE source_session_id=?", (sid,))
        c.execute("DELETE FROM concept_edges WHERE source_session_id=?", (sid,))
        c.execute("DELETE FROM concepts WHERE source_session_id=?", (sid,))
        c.execute("DELETE FROM concept_actions WHERE session_id=?", (sid,))
        c.execute("DELETE FROM concept_events WHERE session_id=?", (sid,))
        c.execute("DELETE FROM concept_sessions WHERE id=?", (sid,))

    post = _counts(sid)
    post_stats = _global_stats()

    print()
    print("AFTER REVERT — rows still tagged to this session:")
    for k in ("concepts", "concept_memberships", "concept_edges",
              "concept_versions", "concept_actions", "concept_events",
              "concept_sessions"):
        print(f"  {post[k]:>6}  {k}")

    print()
    print("CORPUS STATE AFTER REVERT:")
    print(f"  n_concepts={post_stats['n_concepts']}  "
          f"n_memberships={post_stats['n_memberships']}  "
          f"n_concept_edges={post_stats['n_concept_edges']}  "
          f"avg_memberships/axiom={post_stats['avg_memberships_per_assigned_axiom']:.2f}")

    print()
    print("DELTA:")
    print(f"  concepts: {pre_stats['n_concepts']} → {post_stats['n_concepts']} "
          f"(Δ {post_stats['n_concepts'] - pre_stats['n_concepts']:+d})")
    print(f"  memberships: {pre_stats['n_memberships']} → {post_stats['n_memberships']} "
          f"(Δ {post_stats['n_memberships'] - pre_stats['n_memberships']:+d})")
    print(f"  concept_edges: {pre_stats['n_concept_edges']} → {post_stats['n_concept_edges']} "
          f"(Δ {post_stats['n_concept_edges'] - pre_stats['n_concept_edges']:+d})")

    if all(v == 0 for v in post.values()):
        print("\nrevert clean — every row tagged to this session has been removed.")
    else:
        print("\nWARNING: some rows survived. Inspect manually.")


if __name__ == "__main__":
    main()
