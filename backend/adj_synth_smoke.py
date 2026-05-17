"""Combined smoke test for the Adjudicator + Synthesizer (Phase 6).

Each section runs ONE LLM call against the live graph and reverts any
edges it adds. Total cost ~10-15 cents.

Usage:

    cd backend
    source .venv/bin/activate
    DATA_DIR=./data python adj_synth_smoke.py
    DATA_DIR=./data python adj_synth_smoke.py --keep
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import traceback

from app.reason import db as reason_db
from app.agent import (adjudicator as adj_mod, auditor, coordinator as coord,
                        db as adb, synthesizer as syn_mod)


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


async def main_async(keep: bool) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set in env. Refusing to run.")
        return 1
    reason_db.init_db()
    adb.init_db()
    failures = 0
    edges_to_revert: list[str] = []

    # ---- 1. Adjudicator ----
    _section("1. Adjudicator: pick a prescriptive axiom missing tension")
    candidates = auditor._prescriptive_without_tension(top_n=5)
    if not candidates:
        print("  no prescriptive axioms missing tension — skipping")
    else:
        focal_id = candidates[0]["id"]
        focal = reason_db.get_axiom(focal_id)
        print(f"  focal: {focal_id}  predicate={focal['predicate']!r}")
        print(f"  natural: {focal['natural'][:160]}")

        sess = coord.start_session(
            mode="targeted",
            scope={"task": "adj_smoke", "axiom_id": focal_id},
            approval_mode="auto", step_budget=1,
            notes=f"adjudicator_smoke ({'keep' if keep else 'revert'})",
        )
        sid = sess["id"]
        _ok(f"session {sid} (pre_snapshot={sess['pre_snapshot_id']})")
        try:
            per = await adj_mod.adjudicate_axiom(
                session_id=sid, focal_axiom=focal,
                auto_apply=True, stream=False, candidate_cap=18,
            )
        except Exception as exc:
            failures += 1
            _fail("adjudicate_axiom crashed", exc)
            coord.finish_session(sid, status="error", notes=str(exc))
        else:
            print(f"  decision={per['decision']}  candidates={per['n_candidates']}  "
                  f"applied={len(per['applied_edges'])}  rejected={len(per['rejected'])}")
            if per.get("thinking"):
                print(f"  thinking: {per['thinking'][:200]}")
            for e in per["applied_edges"][:3]:
                print(f"    APPLIED  {e['type']}  -> {e['to_axiom_id'][:14]}")
                if e.get("condition"):
                    print(f"      condition: {e['condition'][:160]!r}")
                if e.get("evidence_focal"):
                    print(f"      ev_focal:  {e['evidence_focal'][:120]!r}")
                if e.get("evidence_candidate"):
                    print(f"      ev_cand:   {e['evidence_candidate'][:120]!r}")
            for r in per["rejected"][:3]:
                print(f"    REJECTED {r.get('type')} "
                      f"invariant={r.get('invariant')!r} "
                      f"notes={(r.get('notes') or '')[:100]!r}")
            for e in per["applied_edges"]:
                edges_to_revert.append(e["id"])
            _ok(f"adjudicator: {len(per['applied_edges'])} edges applied")
            coord.finish_session(sid, status="done",
                                  notes="adjudicator_smoke complete")

    # ---- 2. Synthesizer (semantic seed) ----
    _section("2. Synthesizer: semantic-cluster around a seed axiom")
    # Use a high-traffic axiom likely to have a rich semantic cluster.
    seed = reason_db.list_axioms(essay_slug="startupideas", limit=5)
    if not seed:
        print("  no axioms found — skipping")
    else:
        seed_ax = seed[0]
        print(f"  seed: {seed_ax['id']}  predicate={seed_ax['predicate']!r}  "
              f"essay={seed_ax['essay_slug']}")
        cluster = syn_mod.semantic_cluster(seed_ax, cap=10)
        print(f"  cluster size: {len(cluster)}  "
              f"essays: {sorted(set(a['essay_slug'] for a in cluster))}")

        sess = coord.start_session(
            mode="targeted",
            scope={"task": "syn_smoke_seed", "seed_id": seed_ax["id"]},
            approval_mode="auto", step_budget=1,
            notes=f"synthesizer_smoke (seed) ({'keep' if keep else 'revert'})",
        )
        sid = sess["id"]
        _ok(f"session {sid} (pre_snapshot={sess['pre_snapshot_id']})")
        try:
            per = await syn_mod.synthesize_cluster(
                session_id=sid, label=f"seed:{seed_ax['id']}",
                cluster=cluster, cluster_kind="semantic",
                seed_id=seed_ax["id"],
                auto_apply=True, stream=False,
            )
        except Exception as exc:
            failures += 1
            _fail("synthesize_cluster crashed", exc)
            coord.finish_session(sid, status="error", notes=str(exc))
        else:
            print(f"  decision={per['decision']}  members={per['n_members']}  "
                  f"applied={len(per['applied_edges'])}  rejected={len(per['rejected'])}")
            if per.get("thinking"):
                print(f"  thinking: {per['thinking'][:200]}")
            for e in per["applied_edges"][:5]:
                print(f"    APPLIED  {e['type']}  "
                      f"{e['from_axiom_id'][:14]} -> {e['to_axiom_id'][:14]}")
            for r in per["rejected"][:5]:
                print(f"    REJECTED {r.get('type')} "
                      f"invariant={r.get('invariant')!r} "
                      f"notes={(r.get('notes') or '')[:100]!r}")
            for e in per["applied_edges"]:
                edges_to_revert.append(e["id"])
            _ok(f"synthesizer: {len(per['applied_edges'])} edges applied")
            coord.finish_session(sid, status="done",
                                  notes="synthesizer_smoke complete")

    # ---- 3. Cleanup ----
    _section("3. Cleanup")
    if keep:
        print("  --keep specified; leaving edges in place")
    else:
        for eid in edges_to_revert:
            _delete_edge(eid)
        _ok(f"reverted {len(edges_to_revert)} edges")

    _section("Smoke summary")
    if failures == 0:
        print("  all checks passed")
    else:
        print(f"  {failures} check(s) failed")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true",
                         help="keep edges instead of reverting")
    args = parser.parse_args()
    return asyncio.run(main_async(args.keep))


if __name__ == "__main__":
    sys.exit(main())
