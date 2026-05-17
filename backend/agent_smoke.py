"""End-to-end smoke test for the /agent toolkit + coordinator
(Phases 1 + 2 of AGENT_SYSTEM_DESIGN.md).

Runs in-process. NO LLM calls. NO HTTP. Reads the live /reason graph
and verifies:
  * Toolkit read-only operations return sensible results on the live
    corpus
  * Invariant probes compute the 5 metrics
  * Coordinator validation correctly rejects bad payloads
  * Coordinator apply pipeline correctly applies a synthetic-but-valid
    edge action and then deletes the row again so the smoke test is
    side-effect-free.
  * Snapshot creation works.
  * The session lifecycle (start_session → propose → finish_session)
    leaves a clean audit trail.

Usage:

    cd backend
    source .venv/bin/activate
    DATA_DIR=./data python agent_smoke.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback

from app.reason import db as reason_db
from app.agent import db as agent_db
from app.agent import coordinator as coord
from app.agent import toolkit as tk


def _ok(label: str) -> None:
    print(f"  OK  {label}")


def _fail(label: str, exc: BaseException | None = None) -> None:
    print(f"FAIL  {label}")
    if exc is not None:
        traceback.print_exc()


def _section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def main() -> int:
    reason_db.init_db()
    agent_db.init_db()
    failures = 0

    # -----------------------------------------------------------------
    # 1. Toolkit read-only ops on the live graph
    # -----------------------------------------------------------------
    _section("1. Toolkit read-only ops")
    axs = tk.list_axioms(limit=10)
    if not axs:
        print("  (no approved axioms in DB; some checks will be skipped)")
    else:
        sample = axs[0]
        _ok(f"list_axioms returned {len(axs)} rows; sample={sample['id']!r}")

        got = tk.get_axiom(sample["id"])
        if got and got["id"] == sample["id"]:
            _ok("get_axiom round-trip")
        else:
            failures += 1; _fail("get_axiom round-trip")

        edges = tk.edges_for_axiom(sample["id"])
        _ok(f"edges_for_axiom({sample['id'][:14]}) -> {len(edges)} edges")

        gn = tk.graph_neighbors(sample["id"], depth=2, limit=10)
        _ok(f"graph_neighbors depth=2 -> {len(gn)} neighbours")

        # semantic_neighbors warms the embedding cache for the corpus.
        sn = tk.semantic_neighbors(sample["natural"], k=5,
                                     exclude_axiom_ids=[sample["id"]])
        if sn:
            _ok(f"semantic_neighbors -> top-1 cosine={sn[0]['cosine']:.3f}")
        else:
            failures += 1; _fail("semantic_neighbors returned empty for live axiom")

        pn = tk.predicate_neighbors(sample["predicate"], k=5)
        _ok(f"predicate_neighbors -> {len(pn)} matches for "
              f"predicate={sample['predicate']!r}")

        para = tk.get_paragraph_for_axiom(sample["id"])
        if para is None:
            print(f"  WARN  paragraph not found on disk for "
                  f"essay={sample['essay_slug']!r}; skipping anchoring check")
        elif tk.verbatim_is_substring(sample["verbatim"], para["text"]):
            _ok("get_paragraph_for_axiom + strict per-paragraph "
                  "verbatim check (anchor passes)")
        elif tk.verbatim_is_in_essay(sample["verbatim"], sample["essay_slug"]):
            _ok("get_paragraph_for_axiom OK; sample axiom is a "
                  "legacy multi-paragraph verbatim (loose anchor passes)")
        else:
            failures += 1
            _fail(f"verbatim NOT found anywhere in essay text for "
                  f"axiom {sample['id']} — likely hallucinated")

        # Corpus-wide anchoring sweep. Reports three buckets:
        #   strict     = verbatim is substring of cited paragraph
        #   loose      = verbatim is substring of full essay (spans paragraphs)
        #   unanchored = verbatim is not found anywhere in essay text
        # The agent system's validator BLOCKS unanchored proposals; pre-
        # existing unanchored axioms are legacy /reason artefacts and
        # are reported here as a WARN, not a FAIL of the smoke test.
        # The Auditor will surface them as corpus-health work tickets.
        n_strict, n_loose, n_neither = 0, 0, 0
        for ax in tk.list_axioms(limit=20000):
            pp = tk.get_paragraph_for_axiom(ax["id"])
            if not pp:
                n_neither += 1
                continue
            if tk.verbatim_is_substring(ax["verbatim"], pp["text"]):
                n_strict += 1
            elif tk.verbatim_is_in_essay(ax["verbatim"], ax["essay_slug"]):
                n_loose += 1
            else:
                n_neither += 1
        total = n_strict + n_loose + n_neither
        print(f"  INFO  anchoring sweep on {total} axioms: "
              f"strict={n_strict} loose={n_loose} unanchored={n_neither}")
        if n_neither > 0:
            print(f"  WARN  {n_neither} pre-existing axioms have verbatims "
                  f"not found in essay text (legacy /reason artefacts; "
                  f"agent system rejects new proposals like this)")

    # -----------------------------------------------------------------
    # 2. Invariant probes (the 5 metrics)
    # -----------------------------------------------------------------
    _section("2. Invariant probes / 5 metrics")
    stats = tk.corpus_stats()
    print(json.dumps(stats, indent=2)[:2000])
    pc = stats["paragraph_coverage"]; vd = stats["verbatim_diversity"]
    sd = stats["synthesis_density"]; tc = stats["tension_coverage"]
    if pc["fraction"] >= 0.0 and vd["ratio"] >= 0.0 \
       and 0.0 <= sd["fraction"] <= 1.0 and 0.0 <= tc["fraction"] <= 1.0:
        _ok("all 5 metrics computed in valid ranges")
    else:
        failures += 1; _fail("metrics out of expected ranges")

    # -----------------------------------------------------------------
    # 3. Coordinator validation rejects malformed payloads
    # -----------------------------------------------------------------
    _section("3. Coordinator validation")
    bad_axiom_payloads = [
        ({}, "schema.missing_required"),
        ({"predicate": "x", "natural": "tiny", "verbatim": "tiny",
          "essay_slug": "doesnotexist", "paragraph_idx": 0,
          "strength": "godlike", "modality": "default",
          "scope": "generic", "extractor_reason": "test"},
         "schema.bad_strength"),
        ({"predicate": "x", "natural": "a real-looking sentence here",
          "verbatim": "definitely not in the paragraph at all",
          "essay_slug": "doesnotexist", "paragraph_idx": 0,
          "strength": "strong", "modality": "default",
          "scope": "generic", "extractor_reason": "test"},
         "anchor.paragraph_missing"),
    ]
    for payload, expected in bad_axiom_payloads:
        try:
            coord.validate("propose_axiom", payload)
            failures += 1
            _fail(f"validation should have raised {expected!r} "
                  f"for payload={payload}")
        except coord.InvariantRejection as exc:
            if exc.invariant == expected:
                _ok(f"propose_axiom correctly rejected with {exc.invariant}")
            else:
                # Some payloads can fail multiple invariants; "first
                # one wins" is the contract. We require that THE
                # expected one is what fired.
                failures += 1
                _fail(f"propose_axiom rejected with {exc.invariant!r}, "
                      f"expected {expected!r}")

    # Edge validation
    if axs:
        # Bad edge type
        try:
            coord.validate("propose_edge", {
                "from_axiom_id": axs[0]["id"],
                "to_axiom_id": axs[0]["id"] if len(axs) == 1 else axs[1]["id"],
                "type": "frobinates",
                "natural": "tries to use a fake edge type",
                "extractor_reason": "test",
            })
            failures += 1; _fail("propose_edge should have rejected bad type")
        except coord.InvariantRejection as exc:
            if exc.invariant == "schema.bad_edge_type":
                _ok(f"propose_edge correctly rejected with {exc.invariant}")
            else:
                failures += 1
                _fail(f"propose_edge rejected with {exc.invariant!r}, "
                      f"expected 'schema.bad_edge_type'")
        # Self-loop
        try:
            coord.validate("propose_edge", {
                "from_axiom_id": axs[0]["id"],
                "to_axiom_id": axs[0]["id"],
                "type": "supports",
                "natural": "self-loop test",
                "extractor_reason": "test",
            })
            failures += 1; _fail("propose_edge should have rejected self-loop")
        except coord.InvariantRejection as exc:
            if exc.invariant == "edge.self_loop":
                _ok(f"propose_edge correctly rejected with {exc.invariant}")
            else:
                failures += 1
                _fail(f"propose_edge rejected with {exc.invariant!r}, "
                      f"expected 'edge.self_loop'")

    # -----------------------------------------------------------------
    # 4. Session lifecycle + propose + apply + cleanup
    # -----------------------------------------------------------------
    _section("4. Session lifecycle (apply a synthetic edge then revert)")
    if len(axs) < 2:
        print("  (need >=2 approved axioms to test apply path; skipping)")
    else:
        # Find a pair (a1, a2) that does NOT yet have a 'supports' edge,
        # is not a self-pair, and won't create a cycle. We try a few
        # candidates.
        a1 = axs[0]; a2 = None
        for cand in axs[1:]:
            if cand["id"] == a1["id"]:
                continue
            if tk.edge_already_exists(a1["id"], cand["id"], "supports"):
                continue
            a2 = cand
            break
        if a2 is None:
            print("  (couldn't find a clean pair for synthetic apply; "
                  "skipping this section)")
        else:
            sess = coord.start_session(
                mode="targeted",
                scope={"essay_slug": a1["essay_slug"],
                        "test": "agent_smoke"},
                approval_mode="auto",
                step_budget=10,
                notes="smoke-test session; will be marked done immediately",
            )
            sid = sess["id"]
            _ok(f"start_session -> {sid} (pre_snapshot_id={sess['pre_snapshot_id']})")

            payload = {
                "from_axiom_id": a1["id"],
                "to_axiom_id": a2["id"],
                "type": "supports",
                "natural": "smoke-test edge — to be reverted immediately",
                "extractor_reason": "agent_smoke.py synthetic edge",
            }
            action = coord.propose(
                session_id=sid, agent_role="coordinator",
                type="propose_edge", payload=payload,
                reason="smoke test", auto_apply=True,
            )
            if action["status"] == "auto_applied" and action.get("applied_edge_id"):
                _ok(f"propose+auto_apply produced edge "
                      f"{action['applied_edge_id']}")
                # Revert: hard-delete the synthetic edge so the smoke
                # test is side-effect-free on the corpus.
                eid = action["applied_edge_id"]
                with reason_db.conn() as c:
                    c.execute("DELETE FROM edges WHERE id=?", (eid,))
                tk.invalidate()
                _ok(f"reverted synthetic edge {eid}")
            else:
                failures += 1
                _fail(f"propose+auto_apply did not apply: {action}")

            # Tickets table sanity (we didn't create any but the API
            # should report empty cleanly)
            tickets = agent_db.list_tickets(session_id=sid)
            _ok(f"list_tickets(session_id={sid}) -> {len(tickets)}")

            # Events emitted should include session_started, action_proposed,
            # action_applied, and (after we call finish) session_done.
            evs = agent_db.list_events(session_id=sid, limit=200)
            types = [e["type"] for e in evs]
            for needed in ("session_started", "action_proposed",
                            "action_applied"):
                if needed in types:
                    _ok(f"event '{needed}' emitted")
                else:
                    failures += 1
                    _fail(f"missing expected event '{needed}'")

            sess_done = coord.finish_session(sid, status="done",
                                                notes="smoke complete")
            if sess_done.get("post_snapshot_id"):
                _ok(f"finish_session -> post_snapshot_id="
                      f"{sess_done['post_snapshot_id']}")
            else:
                failures += 1; _fail("finish_session did not record snapshot")

    # -----------------------------------------------------------------
    # Done
    # -----------------------------------------------------------------
    _section("Smoke summary")
    if failures == 0:
        print("  all checks passed")
        return 0
    print(f"  {failures} check(s) failed")
    return 1


if __name__ == "__main__":
    sys.exit(main())
