"""Single-axiom Linker smoke test (Phase 4 of AGENT_SYSTEM_DESIGN.md).

Verifies the full Linker pipeline end-to-end:

  pick_candidates → Linker prompt → LLM call → JSON parse →
  per-edge propose_edge → coordinator validation → apply or reject →
  events emitted → cleanup-revert any new edges.

Costs ~3-5 cents per axiom because the Linker's prompt is small
(focal + ~20 candidates, output is short).

Default behaviour: pick the most-recently-added axiom from the most-
covered essay, run the Linker on it in auto-apply mode, then revert
any edges it added so the canonical /reason graph is unchanged.

Usage:

    cd backend
    source .venv/bin/activate
    DATA_DIR=./data python linker_smoke.py
    DATA_DIR=./data python linker_smoke.py --axiom A_xxxxxxxx
    DATA_DIR=./data python linker_smoke.py --keep
    DATA_DIR=./data python linker_smoke.py --essay startupideas --n 3

The --n flag runs the Linker over the first N axioms from the chosen
essay (sequentially). Useful for getting a quick sense of cross-essay
edge yield before committing to a full essay sweep.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import traceback

from app.reason import db as reason_db
from app.agent import coordinator as coord
from app.agent import db as adb
from app.agent import linker as linker_mod


def _ok(label: str) -> None:
    print(f"  OK  {label}")


def _fail(label: str, exc: BaseException | None = None) -> None:
    print(f"FAIL  {label}")
    if exc is not None:
        traceback.print_exc()


def _section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def _delete_edge(edge_id: str) -> None:
    with reason_db.conn() as c:
        c.execute("DELETE FROM edges WHERE id=?", (edge_id,))


def _pick_axiom_ids(*, axiom_id: str | None, essay: str | None,
                     n: int) -> list[str]:
    if axiom_id:
        return [axiom_id]
    if essay:
        rows = reason_db.list_axioms(essay_slug=essay, limit=n)
        return [r["id"] for r in rows]
    # Default: most recent N approved axioms.
    with reason_db.conn() as c:
        rs = c.execute(
            "SELECT id FROM axioms WHERE status='approved' "
            "ORDER BY created_at DESC LIMIT ?",
            (int(n),),
        ).fetchall()
    return [r["id"] for r in rs]


async def main_async(axiom_id: str | None, essay: str | None, n: int,
                      keep: bool, candidate_cap: int) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set in env — required for the Linker. "
              "Refusing to run.")
        return 1
    reason_db.init_db()
    adb.init_db()
    failures = 0

    _section("1. Pick focal axiom(s)")
    ids = _pick_axiom_ids(axiom_id=axiom_id, essay=essay, n=n)
    print(f"  selected {len(ids)} axiom(s):")
    for aid in ids[:5]:
        ax = reason_db.get_axiom(aid)
        if not ax:
            print(f"    {aid}  (NOT FOUND)")
            continue
        print(f"    {aid}  predicate={ax['predicate']}  "
              f"essay={ax['essay_slug']}#p{ax['paragraph_idx']}")

    _section("2. Open a Linker session (auto-apply)")
    sess = coord.start_session(
        mode="targeted",
        scope={"task": "link_smoke", "axiom_ids": ids},
        approval_mode="auto",
        step_budget=len(ids),
        notes=f"linker_smoke ({'keep' if keep else 'revert'}) "
              f"over {len(ids)} axioms",
    )
    sid = sess["id"]
    _ok(f"session {sid} (pre_snapshot_id={sess['pre_snapshot_id']})")

    _section("3. Run the Linker over each axiom")
    summary = await linker_mod.run_link_axioms(
        session_id=sid, axiom_ids=ids, auto_apply=True, stream=False,
        candidate_cap=candidate_cap,
    )

    print(f"  axioms processed:           {summary['n_axioms']}")
    print(f"  axioms with no candidates:  {summary['n_axioms_no_candidates']}")
    print(f"  axioms with parse errors:   {summary['n_axioms_parse_errors']}")
    print(f"  edges applied (cross-essay): {summary['n_edges_applied']}")
    print(f"  rejected:                    {summary['n_rejected']}")

    _section("4. Per-axiom detail (first 5)")
    for per in summary["per_axiom"][:5]:
        aid = per["axiom_id"]
        decision = per.get("decision")
        cand_count = per.get("n_candidates", 0)
        applied = per.get("applied_edges", [])
        rejected = per.get("rejected", [])
        print(f"  {aid}  decision={decision}  candidates={cand_count}  "
              f"applied={len(applied)}  rejected={len(rejected)}")
        if per.get("thinking"):
            print(f"    thinking: {per['thinking'][:200]}")
        for e in applied[:3]:
            print(f"    APPLIED  {e['type']:13s}  -> "
                  f"{e['to_axiom_id'][:14]} "
                  f"(focal={e['from_axiom_id'][:14]})")
            if e.get("evidence_focal"):
                print(f"      ev_focal: {e['evidence_focal'][:120]!r}")
            if e.get("evidence_candidate"):
                print(f"      ev_cand:  {e['evidence_candidate'][:120]!r}")
        for r in rejected[:3]:
            print(f"    REJECTED {r.get('type')}  "
                  f"invariant={r.get('invariant')!r}  "
                  f"notes={(r.get('notes') or '')[:100]!r}")

    _section("5. Verify event log")
    events = adb.list_events(session_id=sid, limit=2000)
    types = {e["type"] for e in events}
    print(f"  total events: {len(events)}  unique types: {sorted(types)}")
    expected = {"session_started", "linker_axiom_started",
                 "linker_axiom_done"}
    missing = expected - types
    if missing:
        failures += 1
        _fail(f"missing expected event types: {sorted(missing)}")
    else:
        _ok("all expected event types emitted")
    if summary["n_edges_applied"] > 0 and "action_applied" not in types:
        failures += 1
        _fail("edges claimed applied but no action_applied event emitted")

    _section("6. Cleanup")
    if keep:
        print("  --keep specified; not reverting Linker's additions")
    else:
        n_reverted = 0
        for per in summary["per_axiom"]:
            for e in per.get("applied_edges", []):
                _delete_edge(e["id"])
                n_reverted += 1
        _ok(f"reverted {n_reverted} edges")

    _section("7. Close session")
    closed = coord.finish_session(sid, status="done",
                                    notes="linker_smoke complete")
    print(f"  status={closed['status']} "
          f"post_snapshot_id={closed.get('post_snapshot_id')}")
    print(f"  total llm calls: {closed['llm_call_count']}")
    print(f"  total cost: {closed['llm_cost_usd_cents']/100:.4f} USD")

    _section("Smoke summary")
    if failures == 0:
        print("  all checks passed")
    else:
        print(f"  {failures} check(s) failed")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--axiom", default=None,
                         help="explicit axiom id to link")
    parser.add_argument("--essay", default=None,
                         help="essay slug to take focal axioms from")
    parser.add_argument("--n", type=int, default=1,
                         help="number of axioms to link (when --axiom omitted)")
    parser.add_argument("--keep", action="store_true",
                         help="keep new edges instead of reverting")
    parser.add_argument("--cap", type=int, default=20,
                         help="candidate set cap per axiom")
    args = parser.parse_args()
    return asyncio.run(main_async(args.axiom, args.essay, args.n,
                                     args.keep, args.cap))


if __name__ == "__main__":
    sys.exit(main())
