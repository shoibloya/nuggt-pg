"""End-to-end test of the multi-agent system on ONE fresh essay
(Phase 8 of AGENT_SYSTEM_DESIGN.md).

Pipeline:
  0. Take baseline metric snapshot via the toolkit.
  1. Reader: extract a fresh essay (Reader's whole pipeline).
  2. Linker: cross-essay sweep over the new axioms.
  3. Auditor: deficit report + ticket production attached to a session.
  4. Adjudicator: tackle the prescriptive-without-tension subset.
  5. Final metric snapshot + delta report.

Default essay: `5founders` (14 paragraphs, not extracted yet, small
enough to finish in ~5 minutes for ~$0.40 of LLM budget).

By default the script REVERTS everything it adds so the canonical
graph is unchanged. Pass --keep to leave the work in place; useful
when you want to actually use the result via /reason-test or /agent.

Usage:

    cd backend
    source .venv/bin/activate
    DATA_DIR=./data python agent_e2e.py
    DATA_DIR=./data python agent_e2e.py --essay alien --limit 10
    DATA_DIR=./data python agent_e2e.py --keep
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path

from app.reason import db as reason_db
from app.agent import (
    adjudicator as adj_mod, auditor, coordinator as coord, db as adb,
    linker as linker_mod, reader as reader_mod, toolkit as tk,
)


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _ok(s: str) -> None:
    print(f"  OK  {s}")


def _fail(s: str, exc: BaseException | None = None) -> None:
    print(f"FAIL  {s}")
    if exc is not None:
        traceback.print_exc()


def _section(title: str) -> None:
    print()
    print("=" * 70)
    print(f" {title}")
    print("=" * 70)


def _phase(title: str) -> None:
    print()
    print(f"--- {title} ---")


def _delta(label: str, before: float | None, after: float | None,
            fmt: str = "{:.3f}") -> None:
    if before is None or after is None:
        print(f"    {label:30s}: (n/a)")
        return
    d = after - before
    arrow = "↑" if d > 1e-9 else ("↓" if d < -1e-9 else "·")
    print(f"    {label:30s}: " + fmt.format(before) +
           "  →  " + fmt.format(after) +
           f"   {arrow} {d:+.3f}")


def _pct(d: dict, key: str = "fraction") -> float | None:
    if not isinstance(d, dict):
        return None
    return float(d.get(key)) if d.get(key) is not None else None


# ---------------------------------------------------------------------------
# Snapshot of the metric vector
# ---------------------------------------------------------------------------

def take_metric_snapshot() -> dict:
    return {
        "n_axioms": len(reason_db.list_axioms(limit=20000)),
        "n_edges": len(reason_db.list_edges(limit=40000)),
        "paragraph_coverage": tk.paragraph_coverage(),
        "verbatim_diversity": tk.verbatim_diversity(),
        "synthesis_density": tk.synthesis_density(),
        "tension_coverage": tk.tension_coverage(),
        "n_islands": len(tk.island_axioms()),
    }


def print_metric_diff(before: dict, after: dict) -> None:
    print()
    print("    Metric                          before        after        delta")
    print("    " + "-" * 64)
    print(f"    {'n_axioms':30s}: "
          f"{before['n_axioms']:6d}        {after['n_axioms']:6d}      "
          f"  {after['n_axioms']-before['n_axioms']:+d}")
    print(f"    {'n_edges':30s}: "
          f"{before['n_edges']:6d}        {after['n_edges']:6d}      "
          f"  {after['n_edges']-before['n_edges']:+d}")
    print(f"    {'n_islands (no cross-essay)':30s}: "
          f"{before['n_islands']:6d}        {after['n_islands']:6d}      "
          f"  {after['n_islands']-before['n_islands']:+d}")
    _delta("paragraph_coverage",
            _pct(before["paragraph_coverage"]),
            _pct(after["paragraph_coverage"]))
    _delta("verbatim_diversity",
            _pct(before["verbatim_diversity"], "ratio"),
            _pct(after["verbatim_diversity"], "ratio"))
    _delta("synthesis_density (cross-essay)",
            _pct(before["synthesis_density"]),
            _pct(after["synthesis_density"]))
    _delta("tension_coverage",
            _pct(before["tension_coverage"]),
            _pct(after["tension_coverage"]))


# ---------------------------------------------------------------------------
# Cleanup helpers — only used when --keep is NOT passed
# ---------------------------------------------------------------------------

def revert_axioms_and_edges(axiom_ids: list[str], edge_ids: list[str]) -> None:
    with reason_db.conn() as c:
        for eid in edge_ids:
            c.execute("DELETE FROM edges WHERE id=?", (eid,))
        for aid in axiom_ids:
            # Edges touching this axiom (e.g. Linker's adds against
            # pre-existing axioms) are removed too.
            c.execute(
                "DELETE FROM edges WHERE from_axiom_id=? OR to_axiom_id=?",
                (aid, aid),
            )
            c.execute("DELETE FROM axioms WHERE id=?", (aid,))


def collect_applied_axiom_ids(reader_summary: dict) -> list[str]:
    out: list[str] = []
    for per in reader_summary.get("paragraphs") or []:
        for a in per.get("applied_axioms") or []:
            if a.get("id") and not a.get("pending"):
                out.append(a["id"])
    return out


def collect_applied_edge_ids(*summaries: dict) -> list[str]:
    out: list[str] = []
    for s in summaries:
        # Reader summary: per-paragraph applied_edges
        for per in s.get("paragraphs") or []:
            for e in per.get("applied_edges") or []:
                out.append(e["id"])
        # Linker / Adjudicator summary: per-axiom applied_edges
        for per in s.get("per_axiom") or []:
            for e in per.get("applied_edges") or []:
                out.append(e["id"])
    return out


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

async def run_pipeline(*, essay_slug: str, limit: int | None,
                          adj_limit: int, link_cap: int,
                          adj_cap: int, keep: bool) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set — refusing to run.")
        return 1
    reason_db.init_db()
    adb.init_db()
    failures = 0
    t0 = time.time()

    _section(f"END-TO-END AGENT RUN  ·  essay={essay_slug}  "
              f"limit={limit or 'all'}  keep={keep}")

    _phase("Phase 0: baseline metrics")
    before = take_metric_snapshot()
    print(f"  axioms:   {before['n_axioms']}")
    print(f"  edges:    {before['n_edges']}")
    print(f"  islands:  {before['n_islands']}")
    print(f"  synth:    {_pct(before['synthesis_density']):.3f}")
    print(f"  tension:  {_pct(before['tension_coverage']):.3f}")

    e2e_session_ids: list[str] = []

    # ---- Phase 1: Reader -------------------------------------------------
    _phase("Phase 1: Reader (per-paragraph extraction)")
    sess1 = coord.start_session(
        mode="extract_essay",
        scope={"essay_slug": essay_slug, "task": "e2e_reader",
                "limit": limit},
        approval_mode="auto", step_budget=0,
        notes=f"e2e Reader for {essay_slug}",
    )
    sid1 = sess1["id"]
    e2e_session_ids.append(sid1)
    _ok(f"reader session {sid1}")
    try:
        reader_sum = await reader_mod.run_extract_essay(
            session_id=sid1, essay_slug=essay_slug,
            auto_apply=True, stream=False,
            start_idx=0, limit=limit,
        )
    except Exception as exc:
        failures += 1
        _fail("reader crashed", exc)
        coord.finish_session(sid1, status="error", notes=str(exc))
        return failures
    coord.finish_session(sid1, status="done", notes="reader complete")
    print(f"  paragraphs processed: {reader_sum['n_paragraphs_processed']}/"
          f"{reader_sum['n_paragraphs_total']}")
    print(f"  axioms applied:       {reader_sum['n_axioms_applied']}")
    print(f"  edges applied:        {reader_sum['n_edges_applied']}")
    print(f"  skipped paragraphs:   {reader_sum['n_skipped']}")
    print(f"  rejected proposals:   {reader_sum['n_rejected']}")
    print(f"  parse errors:         {reader_sum['n_parse_errors']}")

    new_axiom_ids = collect_applied_axiom_ids(reader_sum)
    if not new_axiom_ids:
        print("  (Reader produced no axioms — pipeline stops here)")
        if not keep:
            print("  nothing to revert.")
        return failures
    print(f"  new axiom IDs (first 5): {new_axiom_ids[:5]}")

    # ---- Phase 2: Linker -------------------------------------------------
    _phase("Phase 2: Linker (cross-essay sweep over new axioms)")
    sess2 = coord.start_session(
        mode="targeted",
        scope={"task": "e2e_linker", "axiom_ids": new_axiom_ids[:200],
                "n_axioms": len(new_axiom_ids)},
        approval_mode="auto", step_budget=len(new_axiom_ids),
        notes=f"e2e Linker over {len(new_axiom_ids)} axioms",
    )
    sid2 = sess2["id"]
    e2e_session_ids.append(sid2)
    _ok(f"linker session {sid2}")
    try:
        linker_sum = await linker_mod.run_link_axioms(
            session_id=sid2, axiom_ids=new_axiom_ids,
            auto_apply=True, stream=False, candidate_cap=link_cap,
        )
    except Exception as exc:
        failures += 1
        _fail("linker crashed", exc)
        coord.finish_session(sid2, status="error", notes=str(exc))
        return failures
    coord.finish_session(sid2, status="done", notes="linker complete")
    print(f"  axioms processed:        {linker_sum['n_axioms']}")
    print(f"  with no candidates:      {linker_sum['n_axioms_no_candidates']}")
    print(f"  parse errors:            {linker_sum['n_axioms_parse_errors']}")
    print(f"  cross-essay edges added: {linker_sum['n_edges_applied']}")
    print(f"  rejected:                {linker_sum['n_rejected']}")

    # ---- Phase 3: Auditor ------------------------------------------------
    _phase("Phase 3: Auditor (deficit report + tickets)")
    sess3 = coord.start_session(
        mode="targeted",
        scope={"task": "e2e_auditor"},
        approval_mode="auto", step_budget=0,
        notes="e2e Auditor sweep",
    )
    sid3 = sess3["id"]
    e2e_session_ids.append(sid3)
    audit_res = auditor.run_audit(session_id=sid3, emit_tickets=True)
    coord.finish_session(sid3, status="done", notes="auditor complete")
    print(f"  deficits:  {len(audit_res['deficits'])}")
    for d in audit_res["deficits"]:
        print(f"    [{d['severity']}] {d['code']}: target={d['target_value']}  "
              f"actual={d['actual_value']}  → {d['target_agent']} "
              f"({d['n_candidates']} cands)")
    print(f"  tickets emitted: {len(audit_res['tickets'])}")
    print(f"  stop_recommendation: {audit_res['stop_recommendation']['reason']}")

    # ---- Phase 4: Adjudicator -------------------------------------------
    _phase("Phase 4: Adjudicator (prescriptive-without-tension)")
    presc = auditor._prescriptive_without_tension(top_n=adj_limit)
    if not presc:
        print("  no prescriptive axioms missing tension — Adjudicator skipped")
        adj_sum = {"n_axioms": 0, "n_edges_applied": 0, "n_rejected": 0,
                    "per_axiom": []}
    else:
        adj_ids = [a["id"] for a in presc]
        sess4 = coord.start_session(
            mode="targeted",
            scope={"task": "e2e_adjudicator", "axiom_ids": adj_ids},
            approval_mode="auto", step_budget=len(adj_ids),
            notes=f"e2e Adjudicator over {len(adj_ids)} axioms",
        )
        sid4 = sess4["id"]
        e2e_session_ids.append(sid4)
        _ok(f"adjudicator session {sid4}")
        try:
            adj_sum = await adj_mod.run_adjudicate_axioms(
                session_id=sid4, axiom_ids=adj_ids,
                auto_apply=True, stream=False, candidate_cap=adj_cap,
            )
        except Exception as exc:
            failures += 1
            _fail("adjudicator crashed", exc)
            coord.finish_session(sid4, status="error", notes=str(exc))
            adj_sum = {"n_axioms": 0, "n_edges_applied": 0, "n_rejected": 0,
                        "per_axiom": []}
        coord.finish_session(sid4, status="done",
                              notes="adjudicator complete")
        print(f"  axioms processed:        {adj_sum['n_axioms']}")
        print(f"  tension edges added:     {adj_sum['n_edges_applied']}")
        print(f"  rejected:                {adj_sum['n_rejected']}")

    # ---- Phase 5: Final metrics + delta report --------------------------
    _phase("Phase 5: Final metrics + delta report")
    after = take_metric_snapshot()
    print_metric_diff(before, after)

    elapsed = time.time() - t0
    print()
    print(f"  total elapsed: {elapsed:.1f}s ({elapsed/60:.1f}m)")
    # Aggregate cost across ONLY the sessions this run created (don't
    # count older sessions that share `notes` patterns like 'reader
    # complete').
    total_cost_cents = 0
    total_calls = 0
    for sid in e2e_session_ids:
        s = adb.get_session(sid) or {}
        total_cost_cents += int(s.get("llm_cost_usd_cents") or 0)
        total_calls += int(s.get("llm_call_count") or 0)
    print(f"  total LLM cost: ${total_cost_cents/100:.4f} "
          f"across {total_calls} calls")
    per_phase = []
    for sid in e2e_session_ids:
        s = adb.get_session(sid) or {}
        per_phase.append(
            f"    {sid:18s}  calls={s.get('llm_call_count', 0):>3}  "
            f"cost=${int(s.get('llm_cost_usd_cents') or 0)/100:.4f}  "
            f"({(s.get('notes') or '')[:40]})"
        )
    print("\n".join(per_phase))

    # ---- Phase 6: Cleanup ----------------------------------------------
    _phase("Phase 6: Cleanup")
    if keep:
        print("  --keep specified; leaving Reader/Linker/Adjudicator additions in place")
    else:
        new_edge_ids = collect_applied_edge_ids(reader_sum, linker_sum, adj_sum)
        revert_axioms_and_edges(new_axiom_ids, new_edge_ids)
        _ok(f"reverted {len(new_axiom_ids)} axioms + {len(new_edge_ids)} edges")
        # Verify the metric snapshot is back to baseline.
        rolled = take_metric_snapshot()
        if (rolled["n_axioms"] == before["n_axioms"]
                and rolled["n_edges"] == before["n_edges"]):
            _ok("graph counts back to baseline")
        else:
            failures += 1
            _fail(f"graph not at baseline: "
                   f"axioms {rolled['n_axioms']}≠{before['n_axioms']}, "
                   f"edges {rolled['n_edges']}≠{before['n_edges']}")

    _section("E2E SUMMARY")
    if failures == 0:
        print("  all phases completed")
    else:
        print(f"  {failures} failure(s)")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--essay", default="5founders",
                         help="essay slug (must exist in pg_essays/)")
    parser.add_argument("--limit", type=int, default=None,
                         help="max paragraphs to extract")
    parser.add_argument("--adj-limit", type=int, default=15,
                         help="how many prescriptive axioms the Adjudicator processes")
    parser.add_argument("--link-cap", type=int, default=18,
                         help="Linker candidate cap per focal axiom")
    parser.add_argument("--adj-cap", type=int, default=15,
                         help="Adjudicator candidate cap per focal axiom")
    parser.add_argument("--keep", action="store_true",
                         help="keep results instead of reverting")
    args = parser.parse_args()
    return asyncio.run(run_pipeline(
        essay_slug=args.essay, limit=args.limit,
        adj_limit=args.adj_limit, link_cap=args.link_cap,
        adj_cap=args.adj_cap, keep=args.keep,
    ))


if __name__ == "__main__":
    sys.exit(main())
