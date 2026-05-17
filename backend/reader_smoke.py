"""Single-paragraph Reader smoke test (Phase 3 of AGENT_SYSTEM_DESIGN.md).

This DOES make a real Anthropic call (one LLM call per paragraph
processed). Cost is small (a few cents) but it's not free. Use it to
verify the full Reader pipeline end-to-end:

  Reader → LLM → JSON parse → coordinator.propose → invariant gate →
  reason_db.insert_axiom/insert_edge → events emitted

By default the test runs on ONE paragraph, in auto-apply mode, and
then deletes everything it added so the corpus is unchanged. Pass
`--keep` to retain the additions, or `--essay <slug>` to pick a
different essay, or `--idx <N>` to pick a different paragraph.

Usage:

    cd backend
    source .venv/bin/activate
    DATA_DIR=./data python reader_smoke.py
    DATA_DIR=./data python reader_smoke.py --essay startupideas --idx 0
    DATA_DIR=./data python reader_smoke.py --keep   # keep the new axioms

This script requires ANTHROPIC_API_KEY to be set in backend/.env (the
same env file the existing /reason extractor uses).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import traceback

from app.config import ESSAYS_DIR
from app.ingest import parse_essay, chunk_essay
from app.reason import db as reason_db
from app.agent import coordinator as coord
from app.agent import db as adb
from app.agent import reader as reader_mod


def _ok(label: str) -> None:
    print(f"  OK  {label}")


def _fail(label: str, exc: BaseException | None = None) -> None:
    print(f"FAIL  {label}")
    if exc is not None:
        traceback.print_exc()


def _section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def _pick_passage(essay_slug: str, idx: int) -> dict:
    path = ESSAYS_DIR / f"{essay_slug}.txt"
    if not path.exists():
        raise SystemExit(f"essay not found: {path}")
    essay = parse_essay(path)
    chunks = chunk_essay(essay)
    if not (0 <= idx < len(chunks)):
        raise SystemExit(
            f"paragraph index {idx} out of range "
            f"(essay has {len(chunks)} paragraphs)"
        )
    c = chunks[idx]
    return {"essay_slug": c.essay_slug, "paragraph_idx": c.paragraph_idx,
             "text": c.text, "n_paragraphs_in_essay": len(chunks)}


def _delete_axiom(axiom_id: str) -> None:
    """Hard-delete an axiom and all edges touching it. Used to revert
    a smoke-test session so the canonical /reason graph is unchanged
    afterwards."""
    with reason_db.conn() as c:
        # Edges first (foreign keys CASCADE on the schema, but be
        # explicit so the rollback is auditable).
        c.execute(
            "DELETE FROM edges WHERE from_axiom_id=? OR to_axiom_id=?",
            (axiom_id, axiom_id),
        )
        c.execute("DELETE FROM axioms WHERE id=?", (axiom_id,))


def _delete_edge(edge_id: str) -> None:
    with reason_db.conn() as c:
        c.execute("DELETE FROM edges WHERE id=?", (edge_id,))


async def main_async(essay_slug: str, idx: int, keep: bool,
                      stream: bool) -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set in env — required for the Reader. "
              "Refusing to run.")
        return 1

    reason_db.init_db()
    adb.init_db()
    failures = 0

    _section("1. Pick the test passage")
    passage = _pick_passage(essay_slug, idx)
    print(f"  essay: {essay_slug}  paragraph_idx: {idx}  "
          f"({passage['n_paragraphs_in_essay']} total in essay)")
    print(f"  text[:200]: {passage['text'][:200]!r}")

    _section("2. Open a Reader session (auto-apply)")
    sess = coord.start_session(
        mode="extract_essay",
        scope={"essay_slug": essay_slug,
                "test": "reader_smoke",
                "paragraph_idx": idx},
        approval_mode="auto",
        step_budget=10,
        notes=f"reader_smoke for {essay_slug} p{idx} "
              f"({'keep' if keep else 'will revert'})",
    )
    sid = sess["id"]
    _ok(f"session {sid} (pre_snapshot_id={sess['pre_snapshot_id']})")

    _section("3. Pull existing axioms + predicates (Reader's input context)")
    existing_axioms = reason_db.list_axioms(limit=20000)
    with reason_db.conn() as c:
        existing_predicates = [dict(r) for r in c.execute(
            "SELECT * FROM predicates").fetchall()]
    print(f"  existing axioms: {len(existing_axioms)}")
    print(f"  existing predicates: {len(existing_predicates)}")

    _section("4. Run the Reader (one Anthropic call)")
    t0 = time.time()
    try:
        per = await reader_mod.read_paragraph(
            session_id=sid, passage=passage,
            existing_axioms=existing_axioms,
            existing_predicates=existing_predicates,
            auto_apply=True, stream=stream,
        )
    except Exception as exc:
        failures += 1
        _fail("read_paragraph crashed", exc)
        coord.finish_session(sid, status="error", notes=str(exc))
        return failures
    elapsed = time.time() - t0
    _ok(f"read_paragraph completed in {elapsed:.1f}s")

    print(f"  decision: {per['decision']}")
    print(f"  llm: in={per['llm']['input_tokens']} "
          f"out={per['llm']['output_tokens']} "
          f"cost={per['llm']['cost_cents']/100:.3f}USD "
          f"elapsed={per['llm']['elapsed_ms']}ms")
    print(f"  applied axioms: {len(per['applied_axioms'])}")
    print(f"  applied edges:  {len(per['applied_edges'])}")
    print(f"  rejected:       {len(per['rejected'])}")
    for r in per["rejected"][:5]:
        print(f"    REJECT {r.get('type')} "
              f"invariant={r.get('invariant')!r} "
              f"notes={(r.get('notes') or '')[:120]!r}")

    if per["decision"] == "skip":
        _ok(f"Reader chose to skip this paragraph "
              f"(reason: {per.get('skip_reason')})")
    elif per["decision"] == "parse_error":
        failures += 1
        _fail("Reader response failed JSON parse")
    else:
        if per["applied_axioms"]:
            _ok(f"applied {len(per['applied_axioms'])} axioms")
            for a in per["applied_axioms"][:3]:
                print(f"    {a['id']} predicate={a['predicate']!r}")
                print(f"      natural: {a['natural'][:120]!r}")
        if per["applied_edges"]:
            _ok(f"applied {len(per['applied_edges'])} edges")
            for e in per["applied_edges"][:5]:
                print(f"    {e['id']} {e['type']} "
                      f"{e['from_axiom_id'][:14]} -> {e['to_axiom_id'][:14]}")

    _section("5. Verify event log")
    events = adb.list_events(session_id=sid, limit=500)
    types = [e["type"] for e in events]
    print(f"  total events: {len(events)}")
    expected_subset = {"session_started",
                        "reader_paragraph_started",
                        "llm_start", "llm_end"}
    missing = expected_subset - set(types)
    if missing:
        failures += 1
        _fail(f"missing expected event types: {sorted(missing)}")
    else:
        _ok(f"event types present: {sorted(set(types))}")

    if per["applied_axioms"] and not any(t == "action_applied" for t in types):
        failures += 1
        _fail("axioms claimed applied but no action_applied event was emitted")

    _section("6. Cleanup")
    if keep:
        print("  --keep specified; not reverting Reader's additions")
    else:
        for e in per["applied_edges"]:
            _delete_edge(e["id"])
        for a in per["applied_axioms"]:
            if a.get("id"):
                _delete_axiom(a["id"])
        _ok(f"reverted {len(per['applied_axioms'])} axioms + "
              f"{len(per['applied_edges'])} edges")

    _section("7. Close session")
    closed = coord.finish_session(sid, status="done",
                                    notes="reader_smoke complete")
    print(f"  status={closed['status']} "
          f"post_snapshot_id={closed.get('post_snapshot_id')}")
    print(f"  total llm calls in session: {closed['llm_call_count']}")
    print(f"  total cost: {closed['llm_cost_usd_cents']/100:.4f} USD")

    _section("Smoke summary")
    if failures == 0:
        print("  all checks passed")
    else:
        print(f"  {failures} check(s) failed")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--essay", default="13sentences",
                         help="essay slug to extract from")
    parser.add_argument("--idx", type=int, default=0,
                         help="paragraph index within the essay")
    parser.add_argument("--keep", action="store_true",
                         help="keep Reader's additions instead of reverting")
    parser.add_argument("--no-stream", action="store_true",
                         help="disable streaming (faster for tests)")
    args = parser.parse_args()
    return asyncio.run(main_async(args.essay, args.idx,
                                     args.keep, not args.no_stream))


if __name__ == "__main__":
    sys.exit(main())
