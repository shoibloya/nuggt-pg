"""Recursive override chain resolution for the apply reasoner.

The KG can have override chains up to 9 deep (per the audit) — an
override edge B→A may itself be undermined by C→B, which may be
undermined by D→C, etc. To use axiom A correctly, we must check
the whole chain.

The user's non-negotiable #3 says: an axiom can only fire if NONE of
the overrides in its chain fire (after recursive resolution).

Algorithm (one axiom A):
  1. Find all overrides edges where A is the OVERRIDDEN axiom: list of
     (overriding_axiom B, condition_B).
  2. For each B, resolve B's own overrides recursively (depth-first,
     with cycle detection).
  3. B is "alive" if NONE of its own overrides fire.
  4. If B is alive AND its condition_B HOLDS for the founder → B fires
     → A is OVERRIDDEN.
  5. If any B is determined to fire → return ("blocks_with_chain")
  6. If all B's conditions DOES_NOT_HOLD or B itself is overridden →
     A is unblocked.
  7. If at least one chain remains UNKNOWN → return UNKNOWN with the
     missing facts. The evaluator marks A as BLOCKED_ON_QUESTION.

Cycle detection: track the in-progress override set; never re-enter.
Empty-condition overrides: per the audit, ~102 Linker overrides have
empty conditions. We treat these as ALWAYS FIRING (the Linker said
"this overrides that" without a condition, so it's an unconditional
override). The evaluator may downgrade their priority via a separate
flag.

This module is purely deterministic — it CALLS the condition judge
in batched fashion (orchestrated by the evaluator) but does not own
the LLM call. Instead, the evaluator pre-computes condition verdicts
in one batched call and passes a verdict map in here.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .types import JudgeResult, OverrideStep, Verdict
from . import retrieval as ret


# Max recursion depth for chain walking — guards against pathological
# graphs (the actual KG max is 9; 12 leaves headroom).
MAX_CHAIN_DEPTH = 12


def collect_override_conditions_for_eval(
    *,
    candidate_axioms: list[dict],
    edges_by_axiom: dict[str, list[dict]],
    all_axioms_by_id: dict[str, dict],
) -> list[dict]:
    """Walk every override edge transitively reachable from any
    overridden-axiom in the candidate set, and return the FULL list of
    distinct override edges that must be condition-judged.

    This is what the evaluator passes to judge_conditions_batch — one
    batched LLM call covers the entire override chain space for the
    turn, no matter the depth.
    """
    seen_edge_ids: set[str] = set()
    conditions: list[dict] = []

    def _walk(axiom_id: str, depth: int, visited: set[str]) -> None:
        if depth > MAX_CHAIN_DEPTH:
            return
        if axiom_id in visited:
            return
        visited = visited | {axiom_id}
        for e in ret.overrides_targeting(axiom_id, edges_by_axiom):
            eid = e["id"]
            if eid in seen_edge_ids:
                continue
            seen_edge_ids.add(eid)
            overriding_id = e["from_axiom_id"]
            overridden_id = e["to_axiom_id"]
            ovrng = all_axioms_by_id.get(overriding_id)
            ovrdn = all_axioms_by_id.get(overridden_id)
            cond_text = (e.get("condition") or "").strip()
            conditions.append({
                "edge_id": eid,
                "condition_text": cond_text or "(no condition recorded)",
                "override_natural": (e.get("natural") or "").strip(),
                "overriding_axiom_id": overriding_id,
                "overridden_axiom_id": overridden_id,
                "overriding_axiom_natural": ovrng.get("natural", "") if ovrng else "",
                "overridden_axiom_natural": ovrdn.get("natural", "") if ovrdn else "",
                "_empty_condition": not cond_text,
            })
            # Recurse — does the OVERRIDING axiom itself have overrides?
            _walk(overriding_id, depth + 1, visited)

    for ax in candidate_axioms:
        _walk(ax["id"], 0, set())
    return conditions


def resolve_override_chain(
    *,
    axiom_id: str,
    edges_by_axiom: dict[str, list[dict]],
    all_axioms_by_id: dict[str, dict],
    condition_verdicts: dict[str, dict],   # edge_id -> {verdict, reasoning, missing_fact}
) -> tuple[OverrideStep | None, list[OverrideStep], JudgeResult | None]:
    """For a single axiom, determine whether it is OVERRIDDEN.

    Returns (fired_override_or_None, all_evaluated_steps, blocking_unknown_or_None).

    - fired_override:    the OverrideStep that BLOCKS the axiom (if any)
    - all_evaluated_steps: every override edge we examined for this axiom
                            (for traceability in the UI)
    - blocking_unknown:  if the chain has at least one UNKNOWN that
                          could flip the result, return a synthesised
                          JudgeResult capturing the missing fact (so the
                          evaluator can enqueue a question)

    Logic precedence:
        FIRES (HOLDS) > UNKNOWN > DOES_NOT_HOLD
    so if any override fires, we return it (and stop walking deeper for
    THAT branch, since A is already overridden). If none fires but at
    least one is UNKNOWN, we return blocking_unknown.
    """
    evaluated: list[OverrideStep] = []
    blocking_unknown: JudgeResult | None = None
    fired: OverrideStep | None = None

    def _eval_chain(target_axiom_id: str, depth: int,
                     visited: set[str]) -> tuple[bool, JudgeResult | None]:
        """Returns (any_override_fires_for_target, blocking_unknown).

        any_override_fires_for_target=True means at least one immediate
        override of target_axiom_id is alive AND its condition holds.
        """
        nonlocal fired
        if depth > MAX_CHAIN_DEPTH:
            return False, None
        if target_axiom_id in visited:
            return False, None
        visited = visited | {target_axiom_id}

        local_unknown: JudgeResult | None = None
        any_alive_firing = False

        for e in ret.overrides_targeting(target_axiom_id, edges_by_axiom):
            eid = e["id"]
            overriding_id = e["from_axiom_id"]
            overridden_id = e["to_axiom_id"]
            cond_text = (e.get("condition") or "").strip()
            v = condition_verdicts.get(eid) or {}

            # Translate verdict
            v_str = (v.get("verdict") or "UNKNOWN").upper()
            jr = JudgeResult(
                verdict=Verdict[v_str] if v_str in Verdict.__members__ else Verdict.UNKNOWN,
                reasoning=v.get("reasoning", ""),
                missing_fact=v.get("missing_fact", ""),
                cached=bool(v.get("_cached", False)),
            )

            # Empty conditions are treated as ALWAYS-HOLDS unless the LLM
            # judged them otherwise (the evaluator may also include
            # _empty_condition=true so we know the LLM saw "(no condition recorded)").
            empty_cond = not cond_text
            if empty_cond and jr.verdict == Verdict.UNKNOWN:
                # No condition + LLM doesn't know → treat as always-firing.
                # Linker overrides without conditions ARE genuine overrides
                # (the Linker said "this overrides that"); they just lack
                # a refining condition. We must respect them.
                jr = JudgeResult(
                    verdict=Verdict.HOLDS,
                    reasoning="empty/unconditional override — treated as always firing",
                    missing_fact="",
                )

            # Now check whether the overriding axiom itself is overridden
            # (recurse before deciding whether this override fires)
            sub_fires, sub_unknown = _eval_chain(overriding_id, depth + 1, visited)
            nested_fired_ids: list[str] = []
            if sub_fires:
                # Overriding axiom is itself overridden; mark step but
                # do NOT count its firing toward target.
                step = OverrideStep(
                    edge_id=eid,
                    overriding_axiom_id=overriding_id,
                    overridden_axiom_id=overridden_id,
                    condition_text=cond_text or "(no condition)",
                    judge=jr,
                    fires=False,
                    chain_summary=(f"override {overriding_id}→{overridden_id} "
                                    f"is itself overridden by deeper rule"),
                )
                evaluated.append(step)
                continue

            # Step's own verdict decides firing
            if jr.verdict == Verdict.HOLDS:
                step = OverrideStep(
                    edge_id=eid,
                    overriding_axiom_id=overriding_id,
                    overridden_axiom_id=overridden_id,
                    condition_text=cond_text or "(no condition)",
                    judge=jr,
                    fires=True,
                    chain_summary=(f"override fires: {overriding_id} "
                                    f"blocks {overridden_id}"),
                )
                evaluated.append(step)
                any_alive_firing = True
                if target_axiom_id == axiom_id and fired is None:
                    fired = step
            elif jr.verdict == Verdict.UNKNOWN:
                step = OverrideStep(
                    edge_id=eid,
                    overriding_axiom_id=overriding_id,
                    overridden_axiom_id=overridden_id,
                    condition_text=cond_text or "(no condition)",
                    judge=jr,
                    fires=False,
                    chain_summary=(f"unresolved: condition for "
                                    f"{overriding_id}→{overridden_id} unknown"),
                )
                evaluated.append(step)
                if local_unknown is None and target_axiom_id == axiom_id:
                    local_unknown = jr
            else:  # DOES_NOT_HOLD
                step = OverrideStep(
                    edge_id=eid,
                    overriding_axiom_id=overriding_id,
                    overridden_axiom_id=overridden_id,
                    condition_text=cond_text or "(no condition)",
                    judge=jr,
                    fires=False,
                    chain_summary=(f"override dormant: {overriding_id}'s "
                                    "condition does not hold"),
                )
                evaluated.append(step)

        return any_alive_firing, local_unknown

    fires, unknown = _eval_chain(axiom_id, 0, set())
    if not fires and unknown is not None:
        blocking_unknown = unknown

    return fired, evaluated, blocking_unknown
