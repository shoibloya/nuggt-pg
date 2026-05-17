"""End-to-end orchestrator for the apply reasoner.

Wires Stages 1-8 together. The public entry point `run_apply_turn` is
called by `consult.loop.run_turn` when `reasoner_mode == 'apply'`.

Lifecycle within a single turn:

   1. Stage 1: extract goal              (1 LLM call)
   2. Stage 2: extract facts             (1 LLM call)        — parallel with 3
   3. Stage 3: retrieval                 (deterministic, embeddings)
   4. Stage 4: graph expansion           (deterministic)
   5. Stage 5: defeasible evaluation     (3-7 batched LLM calls)
   6. Stage 6: question gating           (0-1 LLM call)
       └─ if asking → SHORT-CIRCUIT, build ASK payload, persist message,
                       emit turn_finished, RETURN.
   7. Stage 7: theorem assembly          (deterministic) + persist via cdb
   8. Stage 8: answer synthesis          (1 LLM call)
                                         + citation validation
                                         → if all citations dropped, downgrade
                                            to soft ASK
   9. Persist message + emit turn_finished

Every stage emits SSE events so the UI can render the inner workings
in real time.
"""
from __future__ import annotations

import asyncio
import time
import traceback
from typing import Awaitable, Callable

from .. import db as cdb
from . import facts as facts_mod
from . import gating as gating_mod
from . import goal as goal_mod
from . import judges
from . import retrieval as ret
from . import synthesizer as synth_mod
from . import theorems as theorems_mod
from .evaluator import EvaluationOutput, run_stage5
from .types import (
    ApplyReport, AxiomEvaluation, AxiomStatus, Fact, Goal, Question,
    TheoremRecord, Verdict,
)


EmitFn = Callable[[str, str, dict], Awaitable[None]]


async def run_apply_turn(
    *,
    chat_id: str,
    user_message_id: str,
    user_text: str,
    history: list[dict],
    relevant_axioms: list[dict],   # already retrieved by the consult loop
    relevant_edges: list[dict],
    all_axioms_by_id: dict[str, dict],
    emit: EmitFn,
) -> dict:
    """Run a full apply-mode turn. Returns the persisted assistant message.

    Mirrors `consult.loop.run_turn`'s contract so the consult loop can
    hand off cleanly. Streams events via the supplied `emit` function
    (signature: emit(chat_id, event_name, payload_dict)).
    """
    started = time.time()
    cache = judges.JudgeCache()
    report = ApplyReport(
        started_at=started, finished_at=0.0, elapsed_ms=0,
    )
    stage_starts: dict[str, float] = {}

    def _stage_start(name: str) -> None:
        stage_starts[name] = time.time()

    def _stage_done(name: str) -> None:
        if name in stage_starts:
            report.stage_timings_ms[name] = int(
                (time.time() - stage_starts[name]) * 1000
            )

    async def _emit(name: str, payload: dict) -> None:
        await emit(chat_id, name, payload)

    try:
        await _emit("apply_turn_started", {
            "user_message_id": user_message_id,
            "user_text_preview": user_text[:240],
            "n_retrieved_axioms": len(relevant_axioms),
            "n_retrieved_edges": len(relevant_edges),
        })

        # ------------------------------------------------------------------
        # Stage 1 + 2 in PARALLEL
        # ------------------------------------------------------------------
        _stage_start("stage1_goal")
        _stage_start("stage2_facts")
        await _emit("apply_stage_started",
                     {"stage": "stage1_2_goal_and_facts"})

        goal_task = asyncio.create_task(goal_mod.extract_goal(
            history=history, current_message=user_text, cache=cache,
        ))
        facts_task = asyncio.create_task(facts_mod.extract_facts(
            history=history, current_message=user_text, cache=cache,
        ))
        goal_obj, facts_list = await asyncio.gather(goal_task, facts_task)

        report.goal = goal_obj
        report.facts = facts_list
        _stage_done("stage1_goal")
        _stage_done("stage2_facts")

        await _emit("apply_goal_extracted", {
            "goal_natural": goal_obj.natural,
            "goal_type": goal_obj.goal_type,
            "decision_required": goal_obj.decision_required,
        })
        await _emit("apply_facts_extracted", {
            "facts": [f.to_dict() for f in facts_list],
        })

        # ------------------------------------------------------------------
        # Stage 3 + 4 — retrieval already done by consult.loop. We just
        # need to expand into the apply-reasoner candidate set.
        # ------------------------------------------------------------------
        _stage_start("stage4_expand")
        await _emit("apply_stage_started", {"stage": "stage4_graph_expansion"})

        candidate_axioms, edges_by_axiom, kept_edges = ret.expand_candidates(
            seed_axioms=relevant_axioms,
            all_axioms_by_id=all_axioms_by_id,
            all_edges=relevant_edges,
        )
        report.seed_axiom_ids = [a["id"] for a in relevant_axioms]
        report.candidate_axiom_ids = [a["id"] for a in candidate_axioms]
        _stage_done("stage4_expand")

        await _emit("apply_graph_expanded", {
            "n_seeds": len(relevant_axioms),
            "n_candidates": len(candidate_axioms),
            "n_kept_edges": len(kept_edges),
            "candidate_axiom_ids": report.candidate_axiom_ids,
        })

        # ------------------------------------------------------------------
        # Stage 5 — defeasible evaluation (the meat of the system)
        # ------------------------------------------------------------------
        _stage_start("stage5_evaluate")
        goal_dict = {
            "goal_natural": goal_obj.natural,
            "goal_type": goal_obj.goal_type,
            "decision_required": goal_obj.decision_required,
        }
        facts_dicts = [f.to_dict() for f in facts_list]

        stage5: EvaluationOutput = await run_stage5(
            goal_dict=goal_dict,
            facts_dicts=facts_dicts,
            candidate_axioms=candidate_axioms,
            edges_by_axiom=edges_by_axiom,
            all_axioms_by_id=all_axioms_by_id,
            cache=cache,
            on_event=_emit,
        )
        report.evaluations = stage5.evaluations
        _stage_done("stage5_evaluate")

        await _emit("apply_evaluations_ready", {
            "evaluations": [e.to_dict() for e in stage5.evaluations],
            "applied_axiom_ids": stage5.applied_axiom_ids,
            "blocked_on_question_axiom_ids": stage5.blocked_on_question_axiom_ids,
            "overridden_axiom_ids": stage5.overridden_axiom_ids,
            "fired_tensions": [t.to_dict() for t in stage5.fired_tensions],
            "fired_overrides": [o.to_dict() for o in stage5.fired_overrides],
        })

        # ------------------------------------------------------------------
        # Stage 6 — question gating. If we ask, we short-circuit.
        # ------------------------------------------------------------------
        _stage_start("stage6_gating")
        questions, chosen_q, q_text, q_why = await gating_mod.gate_questions(
            stage5=stage5, goal_natural=goal_obj.natural,
            candidate_axioms=candidate_axioms, cache=cache, on_event=_emit,
        )
        report.questions = questions
        report.chosen_question = chosen_q
        _stage_done("stage6_gating")

        if chosen_q is not None:
            return await _finalise_ask(
                chat_id=chat_id, report=report, cache=cache,
                question=chosen_q, q_text=q_text, q_why=q_why,
                stage5=stage5, candidate_axioms=candidate_axioms,
                relevant_edges=kept_edges, emit=_emit,
                started=started,
            )

        # ------------------------------------------------------------------
        # Stage 7 — theorem assembly (deterministic, persist each).
        # ------------------------------------------------------------------
        _stage_start("stage7_theorems")
        await _emit("apply_stage_started", {"stage": "stage7_theorems"})

        theorem_records = theorems_mod.assemble_theorems(
            stage5=stage5,
            candidate_axioms=candidate_axioms,
            edges_by_axiom=edges_by_axiom,
            facts=facts_list,
        )

        # Persist theorems via cdb so they appear in the consult_theorems
        # table (and the graph viz). We need a placeholder message id
        # to attach them to; we create the assistant message now and
        # update its content at the very end.
        placeholder_msg = cdb.insert_message(
            chat_id=chat_id, role="assistant",
            text="(processing apply reasoner...)",
            payload={"decision": "pending", "reasoner_mode": "apply"},
            raw_text=None,
        )
        msg_id = placeholder_msg["id"]

        for tr in theorem_records:
            persisted = cdb.insert_theorem(
                chat_id=chat_id,
                derived_in_message_id=msg_id,
                natural=tr.natural,
                formal=tr.formal,
                predicate=tr.predicate,
                strength=tr.strength,
                rule_id=tr.rule_id,
                premises=tr.premises,
                reasoning=tr.reasoning,
            )
            tr.theorem_id = persisted["id"]
            await _emit("theorem_committed", {
                "theorem": persisted, "local_id": tr.theorem_id,
            })

        report.theorems = theorem_records
        _stage_done("stage7_theorems")

        # ------------------------------------------------------------------
        # Stage 8 — answer synthesis
        # ------------------------------------------------------------------
        _stage_start("stage8_synthesize")
        await _emit("apply_stage_started", {"stage": "stage8_synthesize"})

        applied_axioms = [
            all_axioms_by_id[aid] for aid in stage5.applied_axiom_ids
            if aid in all_axioms_by_id
        ]
        blocked_overrides_dicts = [o.to_dict() for o in stage5.fired_overrides]
        fired_tensions_dicts = [t.to_dict() for t in stage5.fired_tensions]

        if not applied_axioms and not theorem_records:
            # Nothing to ground an answer in — emit a soft ASK
            await _emit("apply_no_grounding", {})
            return await _finalise_no_grounding(
                chat_id=chat_id, msg_id=msg_id, report=report,
                cache=cache, started=started, emit=_emit,
            )

        answer_payload, warnings, raw_synth = await synth_mod.synthesize_answer(
            goal_dict=goal_dict, facts=facts_list,
            applied_axioms=applied_axioms,
            blocked_overrides=blocked_overrides_dicts,
            fired_tensions=fired_tensions_dicts,
            theorems=theorem_records,
            cache=cache,
        )
        _stage_done("stage8_synthesize")

        # If synthesis produced no usable text, bail to soft ASK
        if not (answer_payload.get("text") or "").strip():
            await _emit("apply_synthesis_failed", {"warnings": warnings})
            return await _finalise_no_grounding(
                chat_id=chat_id, msg_id=msg_id, report=report,
                cache=cache, started=started, emit=_emit,
                extra_warnings=warnings,
            )

        # ------------------------------------------------------------------
        # Finalise — persist message + emit turn_finished
        # ------------------------------------------------------------------
        report.final_decision = "answer"
        report.answer_text = answer_payload["text"]
        report.answer_headline = answer_payload["headline"]
        report.answer_tentative = answer_payload["tentative"]
        report.cited_axiom_ids = [c["id"] for c in answer_payload["citations"]
                                    if c["kind"] == "axiom"]
        report.cited_theorem_ids = [c["id"] for c in answer_payload["citations"]
                                      if c["kind"] == "theorem"]
        report.llm_call_count = cache.calls
        report.llm_cache_hits = cache.hits
        report.finished_at = time.time()
        report.elapsed_ms = int((report.finished_at - started) * 1000)

        final_payload = {
            "decision": "answer",
            "reasoner_mode": "apply",
            "answer": answer_payload,
            "theorems_derived": [t.theorem_id for t in theorem_records],
            "warnings": warnings,
            "apply_report": report.to_dict(),
            "context": {
                "axiom_ids": [a["id"] for a in candidate_axioms],
                "edge_ids": [e["id"] for e in kept_edges],
                "theorem_ids": [t.theorem_id for t in theorem_records],
            },
        }

        cdb.update_message(msg_id,
                            text=answer_payload["text"],
                            payload=final_payload,
                            raw_text=raw_synth)
        final_msg = cdb.get_message(msg_id)

        await _emit("turn_finished", {
            "message_id": msg_id, "decision": "answer", "message": final_msg,
        })
        return final_msg

    except Exception as exc:
        tb = traceback.format_exc()[-1500:]
        await _emit("apply_fatal", {"error": str(exc), "trace": tb})
        # Try to persist an error message so the UI doesn't hang
        try:
            err_msg = cdb.insert_message(
                chat_id=chat_id, role="assistant",
                text="(apply reasoner failed — see logs)",
                payload={
                    "decision": "error",
                    "reasoner_mode": "apply",
                    "error": str(exc),
                    "trace": tb,
                    "apply_report": report.to_dict(),
                },
                raw_text=None,
            )
            await _emit("turn_failed", {"message_id": err_msg["id"]})
            return err_msg
        except Exception:
            return {}


# ---------------------------------------------------------------------------
# ASK finalisation path (Stage 6 chose to ask)
# ---------------------------------------------------------------------------

async def _finalise_ask(
    *,
    chat_id: str,
    report: ApplyReport,
    cache: judges.JudgeCache,
    question: Question,
    q_text: str, q_why: str,
    stage5: EvaluationOutput,
    candidate_axioms: list[dict],
    relevant_edges: list[dict],
    emit,
    started: float,
) -> dict:
    """Persist an ASK assistant message — no theorems are persisted on
    an ASK turn (we haven't ground them yet)."""
    report.final_decision = "ask"
    report.llm_call_count = cache.calls
    report.llm_cache_hits = cache.hits
    report.finished_at = time.time()
    report.elapsed_ms = int((report.finished_at - started) * 1000)

    # Even on ASK we want the candidate context for the UI viz
    final_payload = {
        "decision": "ask",
        "reasoner_mode": "apply",
        "ask": {
            "question": q_text,
            "why_it_matters": q_why,
            "blocked_axioms": question.blocking_axiom_ids,
        },
        "theorems_derived": [],
        "warnings": [],
        "apply_report": report.to_dict(),
        "context": {
            "axiom_ids": [a["id"] for a in candidate_axioms],
            "edge_ids": [e["id"] for e in relevant_edges],
            "theorem_ids": [],
        },
    }

    msg = cdb.insert_message(
        chat_id=chat_id, role="assistant",
        text=q_text, payload=final_payload, raw_text=None,
    )
    await emit("turn_finished", {
        "message_id": msg["id"], "decision": "ask", "message": msg,
    })
    return msg


# ---------------------------------------------------------------------------
# No-grounding fallback (Stage 8 had nothing to synthesise)
# ---------------------------------------------------------------------------

async def _finalise_no_grounding(
    *,
    chat_id: str,
    msg_id: str,                    # placeholder we already inserted
    report: ApplyReport,
    cache: judges.JudgeCache,
    started: float,
    emit,
    extra_warnings: list[dict] | None = None,
) -> dict:
    report.final_decision = "no_ground"
    report.llm_call_count = cache.calls
    report.llm_cache_hits = cache.hits
    report.finished_at = time.time()
    report.elapsed_ms = int((report.finished_at - started) * 1000)

    fallback_q = (
        "I don't have enough material in the graph to answer that with "
        "confidence yet — could you tell me more about your specific "
        "situation (stage, runway, team size, what you've tried)?"
    )

    final_payload = {
        "decision": "ask",
        "reasoner_mode": "apply",
        "ask": {
            "question": fallback_q,
            "why_it_matters": "Without grounded axioms I'd be guessing.",
            "blocked_axioms": [],
        },
        "theorems_derived": [],
        "warnings": (extra_warnings or []) + [{
            "type": "apply_no_grounding",
            "reason": "no axioms applied AND no theorems derived",
        }],
        "apply_report": report.to_dict(),
        "context": {
            "axiom_ids": report.candidate_axiom_ids,
            "edge_ids": [],
            "theorem_ids": [],
        },
    }

    cdb.update_message(msg_id, text=fallback_q, payload=final_payload, raw_text=None)
    final_msg = cdb.get_message(msg_id)
    await emit("turn_finished", {
        "message_id": msg_id, "decision": "ask", "message": final_msg,
    })
    return final_msg
