"""A/B test harness for the consult-layer retrieval.

Compares the prior pure-cosine top-K with the new graph-expanded MMR
retrieval on a set of representative startup-consultation queries. Prints
per-essay distributions and per-query overlap so we can tell whether the
new algorithm:
  (a) restores diagnostic axioms that were previously displaced by a
      newer essay's dense topical cluster (the AI-avatar regression);
  (b) does NOT degrade retrieval for queries that genuinely live inside
      a single essay's neighbourhood (no over-correction).

Usage:
    DATA_DIR=backend/data backend/.venv/bin/python backend/scripts/retrieval_ab_test.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

# Allow running as a script from anywhere.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.reason import db  # noqa: E402
from app.reason.consult.loop import (  # noqa: E402
    _rank_axioms,
    _two_stage_retrieve,
    TOP_K_AXIOMS,
)


# Representative consult queries. The first is the regression case the
# user surfaced; the others stress-test that the new retrieval still
# behaves well for queries that legitimately live inside one essay.
QUERIES: list[tuple[str, str]] = [
    (
        "ai-avatar-professor",
        "I am creating an AI Avatar of a university professor to then teach the "
        "lecture to students. the lecture content comes from the professor. and "
        "the students learn one-on-one with the avatar and they can ask questions "
        "to get answers immediately. what do you think about this startup idea? "
        "any good?",
    ),
    (
        "growth-rate-question",
        "I'm at 5 percent week-over-week growth on a SaaS that's been live 4 "
        "months. I have 80 paying customers, MRR around $4k. Is that a good "
        "growth rate or am I in trouble?",
    ),
    (
        "fundraise-vs-bootstrap",
        "Should I raise venture money or stay bootstrapped? My co-founder and I "
        "have 8 months of runway, we're profitable on a small base, but we think "
        "the market window is closing.",
    ),
]


def _summarise(label: str, ranked: list, axiom_ids_of_interest: set[str]) -> None:
    by_essay = Counter(a["essay_slug"] for a, _ in ranked)
    by_predicate = Counter(a["predicate"] for a, _ in ranked)
    top_essay, top_count = by_essay.most_common(1)[0]
    top_pred, top_pred_count = by_predicate.most_common(1)[0]
    hits = [a["id"] for a, _ in ranked if a["id"] in axiom_ids_of_interest]
    print(f"  [{label}] essays={dict(by_essay)}")
    print(f"           top essay = {top_essay} ({top_count}/{len(ranked)})")
    print(f"           top predicate = {top_pred} ({top_pred_count})")
    if axiom_ids_of_interest:
        print(f"           displaced-axiom hits in top-{len(ranked)}: "
              f"{len(hits)}/{len(axiom_ids_of_interest)}  ids={hits}")


def main() -> None:
    db.init_db()
    axioms = db.list_axioms(limit=5000)
    edges = db.list_edges(limit=20000)
    print(f"Corpus: {len(axioms)} axioms, {len(edges)} edges\n")

    # The four diagnostic axioms the user remembers as having been
    # displaced when startupideas was added. We'll watch whether the new
    # retrieval restores any of them. NOT used by the algorithm itself —
    # only as a measurement on the test side.
    DISPLACED_DIAGNOSTICS = {
        "single_genuine_user_as_sufficient_toehold",
        "manual_user_recruitment_required_early",
        "narrow_market_focus_as_ignition_strategy",
        "early_adopter_peer_network_required_for_organic_initial_market",
    }
    of_interest = {a["id"] for a in axioms if a["predicate"] in DISPLACED_DIAGNOSTICS}
    print(f"Watch list: {len(of_interest)} axioms across "
          f"{len(DISPLACED_DIAGNOSTICS)} diagnostic predicates\n")

    for name, query in QUERIES:
        print("=" * 100)
        print(f"QUERY: {name}")
        print(f"  >> {query[:160]}{'...' if len(query) > 160 else ''}")
        print("-" * 100)

        # Old behaviour: pure cosine top-K.
        old_ranked = _rank_axioms(query, axioms, TOP_K_AXIOMS)
        _summarise("OLD (cosine-only)", old_ranked, of_interest)
        print()

        # New behaviour: graph-expanded MMR with essay-diverse seeds + soft cap.
        new_ranked, debug = _two_stage_retrieve(query, axioms, edges)
        _summarise("NEW (graph+MMR+cap)", new_ranked, of_interest)
        print(f"           seed_essays={debug['seed_essays']}, "
              f"max_per_essay={debug['max_per_essay']}, "
              f"cap_relaxed={debug['cap_relaxed']}")
        print(f"           graph_walk_added={debug['graph_walk_added']}, "
              f"candidate_pool={debug['candidate_pool_size']}, "
              f"fallback={debug['fallback_used']}")
        print()

        old_ids = {a["id"] for a, _ in old_ranked}
        new_ids = {a["id"] for a, _ in new_ranked}
        common = old_ids & new_ids
        only_new = new_ids - old_ids
        only_old = old_ids - new_ids
        print(f"  overlap: {len(common)}/{TOP_K_AXIOMS} kept, "
              f"{len(only_new)} new, {len(only_old)} dropped")

        # Show the new arrivals (typically the displaced diagnostics if
        # the algorithm is doing its job).
        ax_by_id = {a["id"]: a for a in axioms}
        if only_new:
            print(f"\n  NEW ARRIVALS (axioms the graph walk + MMR pulled in):")
            for aid in only_new:
                a = ax_by_id[aid]
                tag = "  <-- watch list" if aid in of_interest else ""
                print(f"    [{a['essay_slug']:<14}] {a['predicate']:<48} "
                      f"{a['natural'][:80]}{tag}")
        if only_old:
            print(f"\n  DROPPED (axioms the new retriever decided were redundant):")
            for aid in only_old:
                a = ax_by_id[aid]
                print(f"    [{a['essay_slug']:<14}] {a['predicate']:<48} "
                      f"{a['natural'][:80]}")
        print()


if __name__ == "__main__":
    main()
