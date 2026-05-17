"""Wipe the concept layer back to a clean slate.

Truncates all concept_* tables (concepts, memberships, edges, versions,
sessions, actions, events). Leaves the axiom graph, refiner sessions,
and consult chats completely untouched.

Run from `backend/` after sourcing the venv:

    source .venv/bin/activate
    python concept_reset.py            # confirms then wipes
    python concept_reset.py --yes      # skip confirmation

Safe to run while the backend is up — it operates through the same
SQLite file. Any in-flight curator task will simply error on its next
write, which is the desired outcome.
"""
from __future__ import annotations

import sys

from app.reason import db as base_db
from app.reason.concepts import db as cdb


TABLES = [
    "concept_events",
    "concept_actions",
    "concept_sessions",
    "concept_versions",
    "concept_memberships",
    "concept_edges",
    "concepts",
]


def _counts() -> dict[str, int]:
    out: dict[str, int] = {}
    with base_db.conn() as c:
        for t in TABLES:
            r = c.execute(f"SELECT COUNT(*) AS n FROM {t}").fetchone()
            out[t] = int(r["n"]) if r else 0
    return out


def main() -> None:
    base_db.init_db()
    cdb.init_db()

    before = _counts()
    total = sum(before.values())
    print("concept-layer current state:")
    for t in TABLES:
        print(f"  {before[t]:>6}  {t}")
    print(f"  {total:>6}  TOTAL rows")

    if total == 0:
        print("\nalready empty — nothing to do.")
        return

    if "--yes" not in sys.argv:
        ans = input("\nwipe all of these? [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("aborted.")
            sys.exit(0)

    with base_db.conn() as c:
        for t in TABLES:
            c.execute(f"DELETE FROM {t}")

    after = _counts()
    print("\nafter wipe:")
    for t in TABLES:
        print(f"  {after[t]:>6}  {t}")
    print("\ndone. /concepts is back to a clean slate; click Start to bootstrap.")


if __name__ == "__main__":
    main()
