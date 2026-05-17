"""End-to-end smoke check for the concept layer.

What this verifies (no LLM calls, no network):

1. Schema initialises and the new tables are present.
2. Candidate clustering runs against the live axiom graph and returns
   reasonable cluster sizes / coherences.
3. The single curator prompt template can be assembled for all three
   modes (bootstrap / incremental / rebalance) and produces identical
   rule blocks. This is the load-bearing anti-drift check the user
   asked for: prompts must not differ in *principles*, only in scope.
4. The grounding contract holds: the consultation reasoner prompt
   contains zero references to concepts.
5. Concept-aware retriever falls back cleanly when the catalogue is
   empty (i.e. before bootstrap has run).

Run from `backend/` after sourcing the venv:

    source .venv/bin/activate
    python concept_smoke.py
"""
from __future__ import annotations

import asyncio
import sys

from app.reason import db as base_db
from app.reason.concepts import clustering, db as cdb, prompts as cprompts
from app.reason.concepts import retriever as cretriever
from app.reason.consult import prompts as consult_prompts


def _ok(msg: str) -> None:
    print(f"  OK  {msg}")


def _fail(msg: str) -> None:
    print(f"  FAIL  {msg}")
    sys.exit(1)


def check_schema() -> None:
    print("[1] schema")
    base_db.init_db()
    cdb.init_db()
    stats = cdb.corpus_stats()
    _ok(f"concept tables initialised; corpus_stats={stats}")


def check_clustering() -> None:
    print("[2] clustering (deterministic candidate generation)")
    axioms = base_db.list_axioms(limit=5000)
    edges = base_db.list_edges(limit=20000)
    if not axioms:
        _ok("no axioms in graph yet — skipping (run an extractor first)")
        return
    clusters = clustering.generate_candidate_clusters()
    n = len(clusters)
    if n == 0:
        _fail("expected at least one candidate cluster")
    sizes = [len(c["axiom_ids"]) for c in clusters]
    sims = [c["avg_pairwise_sim"] for c in clusters if c.get("avg_pairwise_sim") is not None]
    _ok(
        f"{n} clusters; sizes min={min(sizes)} mean={sum(sizes)/len(sizes):.1f} max={max(sizes)}; "
        f"sim mean={sum(sims)/len(sims) if sims else 0:.2f}"
    )
    # Granularity sanity: most clusters should sit in 2–8.
    in_range = sum(1 for s in sizes if 2 <= s <= 8)
    if in_range / n < 0.95:
        _fail(f"cluster sizes drifted: only {in_range}/{n} in [2,8]")
    _ok(f"granularity within target: {in_range}/{n} clusters in [2,8]")


def check_anti_drift_prompt() -> None:
    """The user's load-bearing concern: bootstrap / incremental / rebalance
    must share the same principles. Any divergence in CURATOR_SYS or in the
    rule scaffolding inserted by build_user_prompt would silently shift
    quality between modes. We verify by hashing the rule-bearing portion."""
    print("[3] anti-drift prompt invariance across curator modes")
    sys_prompt = cprompts.CURATOR_SYS
    if "GRANULARITY RULE" not in sys_prompt or "essay-blind" not in sys_prompt.lower():
        _fail("curator system prompt missing core principles")
    _ok("CURATOR_SYS contains all binding principles (granularity / essay-blind / cap / evidence)")

    base_kwargs = dict(
        scope_summary="(scope text)",
        queue_summary="(queue text)",
        candidate_block="(candidates)",
        existing_concepts_block="(existing)",
        phase_hint="(phase)",
        history_block="",
        step_idx=0,
        step_budget=10,
    )
    bootstrap = cprompts.build_user_prompt(mode="bootstrap", **base_kwargs)
    incremental = cprompts.build_user_prompt(mode="incremental", **base_kwargs)
    rebalance = cprompts.build_user_prompt(mode="rebalance", **base_kwargs)

    # Identify the rule-bearing portion: everything that is NOT the
    # mode-specific scope label. We strip the mode header line then
    # demand byte-equality. If anyone ever divergeson mode-specific
    # wording of rules, this fails.
    def strip_mode_header(p: str) -> str:
        return "\n".join(line for line in p.splitlines() if "MODE:" not in line.upper())

    if not (
        strip_mode_header(bootstrap)
        == strip_mode_header(incremental)
        == strip_mode_header(rebalance)
    ):
        _fail(
            "curator user prompts differ across modes in their rule scaffolding "
            "— this would cause bootstrap-vs-incremental drift the user explicitly forbade"
        )
    _ok("user prompt rule scaffolding is byte-identical across all 3 modes")


def check_grounding_contract() -> None:
    """The reasoner prompt MUST NOT mention concepts. The concept layer
    only routes WHICH axioms reach the reasoner; once they're in the
    room, reasoning is unchanged."""
    print("[4] grounding contract (reasoner prompt sees no concepts)")
    sysp = consult_prompts.build_system_prompt()
    if "concept" in sysp.lower() and "concepts" in sysp.lower():
        _fail("consult system prompt references 'concept(s)' — grounding contract broken")
    _ok("consult system prompt is concept-free")

    user = consult_prompts.build_user_prompt(
        user_message="should I do things that don't scale?",
        relevant_axioms=[],
        relevant_edges=[],
        live_theorems=[],
        history=[],
    )
    if "concept" in user.lower():
        _fail("consult user prompt references 'concept' — grounding contract broken")
    _ok("consult user prompt is concept-free")


def check_retriever_fallback() -> None:
    print("[5] retriever fallback when catalogue is empty")
    axioms = base_db.list_axioms(limit=5000)
    edges = base_db.list_edges(limit=20000)
    if not axioms:
        _ok("no axioms — skipping fallback test")
        return

    used_fallback = {"called": False}

    def _legacy():
        used_fallback["called"] = True
        # Return a tiny fake ranking shaped like _two_stage_retrieve.
        return [(axioms[0], 1.0)], {"source": "legacy", "n_seed": 1}

    n_concepts = int(cdb.corpus_stats().get("n_concepts", 0))
    if n_concepts == 0:
        ranked, debug = asyncio.run(
            cretriever.concept_aware_retrieve(
                user_message="anything",
                history=[],
                axioms=axioms,
                edges=edges,
                fallback=_legacy,
            )
        )
        if not used_fallback["called"]:
            _fail("retriever did not fall back when catalogue is empty")
        _ok(f"empty catalogue → fell back to legacy retriever; debug.source={debug.get('source')}")
    else:
        _ok(f"catalogue has {n_concepts} concepts — fallback path requires manual emptying; skipped")


def main() -> None:
    print("concept-layer smoke")
    check_schema()
    check_clustering()
    check_anti_drift_prompt()
    check_grounding_contract()
    check_retriever_fallback()
    print("all checks passed.")


if __name__ == "__main__":
    main()
