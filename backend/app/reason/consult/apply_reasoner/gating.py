"""Stage 6 — Question gating + R4 counterfactual branching.

If Stage 5 left any axiom in BLOCKED_ON_QUESTION, we MUST either:
  (a) ask the founder a question (and halt this turn), OR
  (b) prove via R4 (counterfactual branching) that the question doesn't
      matter — i.e. the answer is the same regardless of the missing
      fact's value.

This module:
  1. Builds a Question per blocking axiom (multiple axioms may share
     a question if they need the same missing fact — we cluster them).
  2. Ranks questions by FLIP IMPACT — number of axioms whose final
     application status would flip given the missing fact.
  3. For the highest-impact question, attempts R4 branching: would the
     final answer be the same under both possible answers (HOLDS /
     DOES_NOT_HOLD)? If yes, drop the question and proceed.
     (R4 branching is implemented as a CHEAP heuristic: if all axioms
     blocked by this question are tangential — i.e. the applied set is
     non-empty without them — we skip. The full simulation would be too
     expensive; this heuristic captures the most common case.)
  4. If we still need to ask, render the highest-impact question via the
     LLM and return it.
"""
from __future__ import annotations

import asyncio
import hashlib

from . import judges
from .evaluator import EvaluationOutput
from .types import (
    AxiomEvaluation, AxiomStatus, Question, Verdict,
)


def _missing_fact_for_axiom(ev: AxiomEvaluation) -> tuple[str, list[str]]:
    """Returns (missing_fact_text, blocking_override_edge_ids).

    Picks the most-likely-blocking missing fact:
      1. If applicability is UNKNOWN → its missing_fact is the blocker.
      2. Otherwise, the first UNKNOWN override step's missing_fact.
    """
    edge_ids: list[str] = []

    # Override unknowns take priority — they're more specific
    for step in ev.overrides_evaluated:
        if step.judge.verdict == Verdict.UNKNOWN:
            edge_ids.append(step.edge_id)

    if (ev.applicability is not None
            and ev.applicability.verdict == Verdict.UNKNOWN
            and ev.applicability.missing_fact):
        return ev.applicability.missing_fact, edge_ids

    for step in ev.overrides_evaluated:
        if step.judge.verdict == Verdict.UNKNOWN and step.judge.missing_fact:
            return step.judge.missing_fact, edge_ids

    # Last resort — synthesise something from the reasoning
    if ev.applicability and ev.applicability.reasoning:
        return f"Whether: {ev.applicability.reasoning[:160]}", edge_ids

    return "more details about your situation", edge_ids


def _question_cluster_key(text: str) -> str:
    """Cluster questions whose missing_fact text is semantically the same.
    Cheap heuristic — normalised lowercase prefix. Good enough to avoid
    asking 4 near-identical questions."""
    normalised = " ".join(text.lower().strip().split())
    return hashlib.sha1(normalised[:200].encode("utf-8")).hexdigest()[:12]


def build_questions(stage5: EvaluationOutput) -> list[Question]:
    """Cluster blocked axioms by missing-fact semantic key, build a
    Question per cluster with flip_impact = cluster size.
    """
    clusters: dict[str, dict] = {}
    for aid in stage5.blocked_on_question_axiom_ids:
        ev = stage5.by_id[aid]
        missing, edge_ids = _missing_fact_for_axiom(ev)
        key = _question_cluster_key(missing)
        bucket = clusters.setdefault(key, {
            "missing_fact_text": missing,
            "blocking_axiom_ids": [],
            "blocking_override_edge_ids": [],
        })
        bucket["blocking_axiom_ids"].append(aid)
        bucket["blocking_override_edge_ids"].extend(edge_ids)

    out: list[Question] = []
    for i, (_k, b) in enumerate(clusters.items()):
        # Dedup edge ids within the cluster
        dedup_edges: list[str] = []
        seen: set[str] = set()
        for e in b["blocking_override_edge_ids"]:
            if e not in seen:
                seen.add(e)
                dedup_edges.append(e)
        out.append(Question(
            question_id=f"Q{i}",
            natural="",     # filled in by render step
            missing_fact_text=b["missing_fact_text"],
            blocking_axiom_ids=list(b["blocking_axiom_ids"]),
            blocking_override_edge_ids=dedup_edges,
            flip_impact=len(b["blocking_axiom_ids"]),
        ))
    # Highest impact first
    out.sort(key=lambda q: q.flip_impact, reverse=True)
    return out


def attempt_r4_branching(question: Question, stage5: EvaluationOutput) -> bool:
    """Returns True if the question can be SKIPPED via R4 branching.

    Heuristic (cheap, no LLM):
      Skip iff the set of currently-APPLIED axioms is already non-empty
      AND the cluster blocks ≤ 25% of the in-running set. The intuition:
      we have enough applied axioms to give a useful answer without
      waiting on this fact. The user can always follow up.

      We DO NOT skip if the cluster blocks ≥ half the candidates — those
      would meaningfully change the answer.

    The full R4 (re-run Stage 5 with HOLDS, then with DOES_NOT_HOLD,
    compare answers) is theoretically cleaner but doubles cost. The
    heuristic catches the most common case (one tangential precondition
    that doesn't change the dominant advice).
    """
    n_applied = len(stage5.applied_axiom_ids)
    n_candidates = len(stage5.evaluations) or 1
    blocked_ratio = question.flip_impact / n_candidates

    if n_applied == 0:
        # We have nothing to say without this fact — must ask
        return False
    if blocked_ratio > 0.25:
        return False
    if question.flip_impact >= 4:
        # If 4+ axioms are blocked on this fact, it's load-bearing
        return False
    return True


async def render_question(*, question: Question,
                           stage5: EvaluationOutput,
                           goal_natural: str,
                           candidate_axioms: list[dict],
                           cache: judges.JudgeCache) -> tuple[str, str]:
    """Render the question into PG-voice natural language.
    Returns (question_text, why_it_matters)."""
    by_id = {a["id"]: a for a in candidate_axioms}
    blocking_naturals = []
    for aid in question.blocking_axiom_ids[:5]:
        ax = by_id.get(aid)
        if ax:
            blocking_naturals.append(ax.get("natural", ""))

    _raw, parsed = await judges.judge_render_question(
        missing_fact=question.missing_fact_text,
        blocking_axiom_naturals=blocking_naturals,
        goal_natural=goal_natural,
        cache=cache,
    )
    if not parsed or "_error" in parsed or "_parse_failed" in parsed:
        # Fallback — synthesise something usable directly from the missing fact
        q_text = (
            f"Before I can answer that, I need one fact: {question.missing_fact_text}"
        )
        return q_text, "It gates which Paul-Graham rules apply to your situation."
    return (
        (parsed.get("question") or "").strip()
            or f"Could you tell me about: {question.missing_fact_text}",
        (parsed.get("why_it_matters") or "").strip()
            or "It gates which Paul-Graham rules apply.",
    )


async def gate_questions(*, stage5: EvaluationOutput,
                          goal_natural: str,
                          candidate_axioms: list[dict],
                          cache: judges.JudgeCache,
                          on_event=None) -> tuple[list[Question], Question | None,
                                                   str, str]:
    """Build, rank, branch, and (if necessary) render the question.

    Returns:
      questions:        all built Question objects (with ranks)
      chosen_question:  the rendered one to ask, or None if we proceed to answer
      question_text:    the natural-language question (empty if chosen None)
      why_it_matters:   the rationale (empty if chosen None)
    """
    async def _emit(name: str, payload: dict) -> None:
        if on_event is not None:
            try:
                await on_event(name, payload)
            except Exception:
                pass

    questions = build_questions(stage5)
    await _emit("apply_stage6_questions_built", {
        "n_questions": len(questions),
        "questions": [q.to_dict() for q in questions],
    })

    if not questions:
        return questions, None, "", ""

    # Try R4 branching on the top question (and only the top — if the top
    # is load-bearing, lower-ranked questions are too).
    top_q = questions[0]
    if attempt_r4_branching(top_q, stage5):
        top_q.branch_attempted = True
        top_q.branch_skip_reason = (
            "blocks tangential axioms only; applied set non-empty (R4)"
        )
        await _emit("apply_stage6_branch_skipped", {
            "question_id": top_q.question_id,
            "reason": top_q.branch_skip_reason,
        })
        return questions, None, "", ""

    top_q.branch_attempted = True
    top_q.branch_skip_reason = ""

    q_text, why = await render_question(
        question=top_q, stage5=stage5,
        goal_natural=goal_natural,
        candidate_axioms=candidate_axioms,
        cache=cache,
    )
    top_q.natural = q_text

    await _emit("apply_stage6_question_chosen", {
        "question_id": top_q.question_id,
        "question": q_text,
        "why_it_matters": why,
        "flip_impact": top_q.flip_impact,
        "blocking_axiom_ids": top_q.blocking_axiom_ids,
    })

    return questions, top_q, q_text, why
