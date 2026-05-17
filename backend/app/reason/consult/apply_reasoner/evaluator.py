"""Stage 5 — Defeasible evaluation loop.

Pipeline (purely deterministic control flow, atomic LLM calls only via
the judges layer):

    A) Applicability check    — for each candidate axiom, does its premise
                                hold given the facts? Batched LLM call.
    B) Override resolution    — for each axiom, walk its override chain
                                recursively. Conditions are pre-judged in
                                ONE batched LLM call.
    C) Contradiction check    — for each contradicts edge among APPLIED
                                axioms, does the tension actually fire?
                                Batched LLM call.
    D) Specialization         — for each refines edge, does the child's
                                extra premise hold? Batched LLM call.
                                If yes, child wins, parent demoted.
    E) Status finalisation    — assemble per-axiom AxiomEvaluation records
                                with status one of:
                                  APPLIED | OVERRIDDEN | DROPPED |
                                  BLOCKED_ON_QUESTION | DEMOTED

Order matters: applicability is run first to prune axioms whose premise
clearly doesn't hold (saves later cost). Overrides resolve next so we
don't waste contradiction checks on axioms that are already overridden.
Specialization runs last because it operates only on APPLIED parents.

Streaming: we emit events at each step so the UI can render the
evaluation trace live (not just at the end).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from . import judges, overrides as overrides_mod, retrieval as ret
from .types import (
    AxiomEvaluation, AxiomStatus, JudgeResult, OverrideStep,
    SpecializationStep, TensionRecord, Verdict,
)


@dataclass
class EvaluationOutput:
    evaluations: list[AxiomEvaluation]
    # Quick lookup by id for downstream stages
    by_id: dict[str, AxiomEvaluation]
    # Convenience filtered views
    applied_axiom_ids: list[str]
    blocked_on_question_axiom_ids: list[str]
    overridden_axiom_ids: list[str]
    fired_tensions: list[TensionRecord]
    fired_overrides: list[OverrideStep]
    fired_specializations: list[SpecializationStep]


async def run_stage5(
    *,
    goal_dict: dict,
    facts_dicts: list[dict],
    candidate_axioms: list[dict],
    edges_by_axiom: dict[str, list[dict]],
    all_axioms_by_id: dict[str, dict],
    cache: judges.JudgeCache,
    on_event=None,
) -> EvaluationOutput:
    """Run the full Stage 5 pipeline. Returns an EvaluationOutput.

    `on_event(name, payload)` is an optional async callback used to stream
    progress to the UI (used by the runner). It's never awaited inline
    in batched judge calls — only between stages — so it never gates
    the pipeline.
    """
    async def _emit(name: str, payload: dict) -> None:
        if on_event is not None:
            try:
                await on_event(name, payload)
            except Exception:
                pass

    evaluations: dict[str, AxiomEvaluation] = {
        a["id"]: AxiomEvaluation(axiom_id=a["id"]) for a in candidate_axioms
    }

    # ------------------------------------------------------------------
    # Step A — applicability (batched, parallel)
    # ------------------------------------------------------------------
    await _emit("apply_stage5_step_started",
                 {"step": "A_applicability", "n_axioms": len(candidate_axioms)})

    a_verdicts = await judges.judge_applicability_batch(
        goal=goal_dict, facts=facts_dicts, axioms=candidate_axioms, cache=cache,
    )
    fact_ids = [f["fact_id"] for f in facts_dicts]
    for v in a_verdicts:
        aid = v["axiom_id"]
        ev = evaluations.get(aid)
        if ev is None:
            continue
        try:
            verdict = Verdict[v["verdict"]]
        except KeyError:
            verdict = Verdict.UNKNOWN
        ev.applicability = JudgeResult(
            verdict=verdict,
            reasoning=v.get("reasoning", ""),
            missing_fact=v.get("missing_fact", ""),
        )
        # Track which fact ids the verdict implicitly used (we have no
        # per-call fact provenance; conservatively record all for trace).
        ev.facts_used = list(fact_ids)

        if verdict == Verdict.DOES_NOT_HOLD:
            ev.status = AxiomStatus.DROPPED
            ev.notes.append("dropped: applicability check returned DOES_NOT_HOLD")

    await _emit("apply_stage5_step_finished",
                 {"step": "A_applicability",
                  "n_dropped": sum(1 for e in evaluations.values()
                                    if e.status == AxiomStatus.DROPPED)})

    # ------------------------------------------------------------------
    # Step B — override chain resolution
    # Only evaluate overrides for axioms that haven't already been DROPPED
    # in step A.
    # ------------------------------------------------------------------
    live_axioms = [a for a in candidate_axioms
                    if evaluations[a["id"]].status != AxiomStatus.DROPPED]

    await _emit("apply_stage5_step_started",
                 {"step": "B_overrides", "n_axioms_with_chain_to_check": len(live_axioms)})

    override_conditions = overrides_mod.collect_override_conditions_for_eval(
        candidate_axioms=live_axioms,
        edges_by_axiom=edges_by_axiom,
        all_axioms_by_id=all_axioms_by_id,
    )
    if override_conditions:
        cond_verdicts_list = await judges.judge_conditions_batch(
            goal=goal_dict, facts=facts_dicts,
            conditions=override_conditions, cache=cache,
        )
        cond_verdict_map = {v["edge_id"]: v for v in cond_verdicts_list}
    else:
        cond_verdict_map = {}

    # Resolve each axiom's chain (deterministic; no LLM here)
    n_overridden = 0
    n_blocked_on_q = 0
    for ax in live_axioms:
        ev = evaluations[ax["id"]]
        fired, all_steps, blocking_unknown = overrides_mod.resolve_override_chain(
            axiom_id=ax["id"],
            edges_by_axiom=edges_by_axiom,
            all_axioms_by_id=all_axioms_by_id,
            condition_verdicts=cond_verdict_map,
        )
        ev.overrides_evaluated = all_steps

        if fired is not None:
            ev.fired_override = fired
            ev.status = AxiomStatus.OVERRIDDEN
            ev.notes.append(
                f"overridden by {fired.overriding_axiom_id} via {fired.edge_id}"
            )
            n_overridden += 1
        elif blocking_unknown is not None:
            # Chain has unresolved condition(s) — block until founder answers
            ev.status = AxiomStatus.BLOCKED_ON_QUESTION
            ev.notes.append("blocked on unresolved override condition")
            # We tag the question with the missing fact later in gating.py
            ev.applicability = ev.applicability  # leave as-is
            # The edge ids of the unresolved overrides are already in
            # ev.overrides_evaluated; we'll grep for UNKNOWN ones in gating.
            n_blocked_on_q += 1

    await _emit("apply_stage5_step_finished",
                 {"step": "B_overrides",
                  "n_overridden": n_overridden,
                  "n_blocked_on_question": n_blocked_on_q,
                  "n_override_conditions_judged": len(override_conditions)})

    # ------------------------------------------------------------------
    # Step C — contradictions among axioms still in the running
    # An axiom is "in the running" if applicability HOLDS or UNKNOWN
    # (because UNKNOWN may resolve to APPLIED) AND it isn't OVERRIDDEN.
    # We focus on contradicts edges where BOTH endpoints are in-running.
    # ------------------------------------------------------------------
    in_running_ids = {
        eid for eid, ev in evaluations.items()
        if ev.status in (AxiomStatus.PENDING, AxiomStatus.BLOCKED_ON_QUESTION)
        and ev.applicability is not None
        and ev.applicability.verdict in (Verdict.HOLDS, Verdict.UNKNOWN)
    }

    contradiction_edges_seen: set[str] = set()
    contradiction_pairs: list[dict] = []
    for ax_id in in_running_ids:
        for e in ret.contradicts_involving(ax_id, edges_by_axiom):
            other = e["to_axiom_id"] if e["from_axiom_id"] == ax_id else e["from_axiom_id"]
            if other not in in_running_ids:
                continue
            if e["id"] in contradiction_edges_seen:
                continue
            contradiction_edges_seen.add(e["id"])
            ax_a = all_axioms_by_id.get(e["from_axiom_id"])
            ax_b = all_axioms_by_id.get(e["to_axiom_id"])
            contradiction_pairs.append({
                "edge_id": e["id"],
                "axiom_a_id": e["from_axiom_id"],
                "axiom_b_id": e["to_axiom_id"],
                "condition_text": (e.get("condition") or ""),
                "edge_natural": (e.get("natural") or ""),
                "axiom_a_natural": (ax_a or {}).get("natural", ""),
                "axiom_b_natural": (ax_b or {}).get("natural", ""),
            })

    await _emit("apply_stage5_step_started",
                 {"step": "C_contradictions",
                  "n_pairs_to_check": len(contradiction_pairs)})

    fired_tensions: list[TensionRecord] = []
    if contradiction_pairs:
        c_verdicts = await judges.judge_contradictions_batch(
            goal=goal_dict, facts=facts_dicts,
            pairs=contradiction_pairs, cache=cache,
        )
        c_verdict_map = {v["edge_id"]: v for v in c_verdicts}
        for pair in contradiction_pairs:
            v = c_verdict_map.get(pair["edge_id"]) or {}
            v_str = (v.get("verdict") or "UNKNOWN").upper()
            jr = JudgeResult(
                verdict={
                    "FIRES": Verdict.HOLDS,
                    "DOES_NOT_FIRE": Verdict.DOES_NOT_HOLD,
                    "UNKNOWN": Verdict.UNKNOWN,
                }.get(v_str, Verdict.UNKNOWN),
                reasoning=v.get("reasoning", ""),
            )
            fires = (jr.verdict == Verdict.HOLDS)
            tr = TensionRecord(
                edge_id=pair["edge_id"],
                axiom_a_id=pair["axiom_a_id"],
                axiom_b_id=pair["axiom_b_id"],
                condition_text=pair["condition_text"],
                judge=jr,
                fires=fires,
            )
            evaluations[pair["axiom_a_id"]].tensions.append(tr)
            evaluations[pair["axiom_b_id"]].tensions.append(tr)
            if fires:
                fired_tensions.append(tr)

    await _emit("apply_stage5_step_finished",
                 {"step": "C_contradictions",
                  "n_fired": len(fired_tensions)})

    # ------------------------------------------------------------------
    # Step D — specialisation. For each refines edge where the parent is
    # in the in-running set AND the child is also a candidate, judge the
    # child's extra premise. If HOLDS, demote parent.
    # ------------------------------------------------------------------
    specialization_pairs: list[dict] = []
    seen_refines: set[str] = set()
    for ax_id in list(in_running_ids):
        for e in ret.refines_where_parent(ax_id, edges_by_axiom):
            if e["id"] in seen_refines:
                continue
            child_id = e["from_axiom_id"]   # child=specific (`from`)
            parent_id = e["to_axiom_id"]     # parent=general (`to`)
            if child_id not in evaluations:
                continue
            child_ev = evaluations[child_id]
            # Only consider promotion if the child hasn't been DROPPED
            if child_ev.status == AxiomStatus.DROPPED:
                continue
            seen_refines.add(e["id"])
            child_ax = all_axioms_by_id.get(child_id)
            parent_ax = all_axioms_by_id.get(parent_id)
            specialization_pairs.append({
                "refines_edge_id": e["id"],
                "parent_axiom_id": parent_id,
                "child_axiom_id": child_id,
                "edge_natural": (e.get("natural") or ""),
                "parent_natural": (parent_ax or {}).get("natural", ""),
                "child_natural": (child_ax or {}).get("natural", ""),
            })

    await _emit("apply_stage5_step_started",
                 {"step": "D_specialisation",
                  "n_pairs_to_check": len(specialization_pairs)})

    fired_specs: list[SpecializationStep] = []
    if specialization_pairs:
        s_verdicts = await judges.judge_specializations_batch(
            goal=goal_dict, facts=facts_dicts,
            pairs=specialization_pairs, cache=cache,
        )
        s_verdict_map = {v["refines_edge_id"]: v for v in s_verdicts}
        for pair in specialization_pairs:
            v = s_verdict_map.get(pair["refines_edge_id"]) or {}
            v_str = (v.get("verdict") or "UNKNOWN").upper()
            verdict = Verdict[v_str] if v_str in Verdict.__members__ else Verdict.UNKNOWN
            jr = JudgeResult(
                verdict=verdict,
                reasoning=v.get("reasoning", ""),
                missing_fact=v.get("missing_fact", ""),
            )
            promoted = (verdict == Verdict.HOLDS)
            ss = SpecializationStep(
                refines_edge_id=pair["refines_edge_id"],
                parent_axiom_id=pair["parent_axiom_id"],
                child_axiom_id=pair["child_axiom_id"],
                judge=jr,
                promoted=promoted,
            )
            evaluations[pair["parent_axiom_id"]].specializations.append(ss)
            evaluations[pair["child_axiom_id"]].specializations.append(ss)
            if promoted:
                fired_specs.append(ss)
                # Demote parent — but only if parent isn't already
                # OVERRIDDEN/DROPPED/BLOCKED_ON_QUESTION (those statuses
                # are stronger blockers).
                p_ev = evaluations[pair["parent_axiom_id"]]
                if p_ev.status in (AxiomStatus.PENDING,):
                    p_ev.status = AxiomStatus.DEMOTED
                    p_ev.demoted_by_axiom_id = pair["child_axiom_id"]
                    p_ev.notes.append(
                        f"demoted: more-specific child {pair['child_axiom_id']} applies"
                    )

    await _emit("apply_stage5_step_finished",
                 {"step": "D_specialisation",
                  "n_promoted": len(fired_specs)})

    # ------------------------------------------------------------------
    # Step E — finalise statuses for anything still PENDING
    # ------------------------------------------------------------------
    for ev in evaluations.values():
        if ev.status != AxiomStatus.PENDING:
            continue
        # Pending means: passed step A (HOLDS or UNKNOWN), no override
        # fired, no specialization demoted it.
        if ev.applicability is None:
            ev.status = AxiomStatus.DROPPED
            ev.notes.append("dropped: no applicability verdict (LLM failure)")
            continue
        if ev.applicability.verdict == Verdict.HOLDS:
            ev.status = AxiomStatus.APPLIED
        elif ev.applicability.verdict == Verdict.UNKNOWN:
            # Applicability UNKNOWN with no override blocker → block on the
            # missing applicability fact.
            ev.status = AxiomStatus.BLOCKED_ON_QUESTION
            ev.notes.append("blocked: applicability is UNKNOWN, "
                             "needs founder to clarify")
        else:
            ev.status = AxiomStatus.DROPPED

    fired_overrides = [
        ev.fired_override for ev in evaluations.values()
        if ev.fired_override is not None
    ]

    out = EvaluationOutput(
        evaluations=list(evaluations.values()),
        by_id=evaluations,
        applied_axiom_ids=[eid for eid, ev in evaluations.items()
                            if ev.status == AxiomStatus.APPLIED],
        blocked_on_question_axiom_ids=[
            eid for eid, ev in evaluations.items()
            if ev.status == AxiomStatus.BLOCKED_ON_QUESTION
        ],
        overridden_axiom_ids=[eid for eid, ev in evaluations.items()
                                if ev.status == AxiomStatus.OVERRIDDEN],
        fired_tensions=fired_tensions,
        fired_overrides=fired_overrides,
        fired_specializations=fired_specs,
    )

    await _emit("apply_stage5_finished", {
        "n_applied": len(out.applied_axiom_ids),
        "n_overridden": len(out.overridden_axiom_ids),
        "n_blocked_on_question": len(out.blocked_on_question_axiom_ids),
        "n_dropped": sum(1 for e in evaluations.values()
                         if e.status == AxiomStatus.DROPPED),
        "n_demoted": sum(1 for e in evaluations.values()
                         if e.status == AxiomStatus.DEMOTED),
        "n_fired_tensions": len(fired_tensions),
    })

    return out
