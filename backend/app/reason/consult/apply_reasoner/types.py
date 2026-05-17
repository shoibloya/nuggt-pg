"""Dataclasses and enums for the apply reasoner.

Naming:
  Verdict          — atomic LLM judgment (HOLDS / DOES_NOT_HOLD / UNKNOWN)
  Fact             — a structured user-asserted fact extracted from history
  Goal             — what proposition the turn is trying to decide
  Question         — a queued ASK with provenance back to the blocking axiom
  OverrideStep     — one step in an override chain resolution
  AxiomEvaluation  — the full record for one axiom in Stage 5
  TheoremRecord    — the deterministic theorem-assembly output
  Tension          — a recorded R6 contradiction surfacing
  ApplyReport      — the top-level structured report serialised for UI
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Atomic verdicts
# ---------------------------------------------------------------------------

class Verdict(str, Enum):
    """Used for both applicability and condition checks."""
    HOLDS = "HOLDS"
    DOES_NOT_HOLD = "DOES_NOT_HOLD"
    UNKNOWN = "UNKNOWN"


class AxiomStatus(str, Enum):
    PENDING = "PENDING"            # initial state, not yet evaluated
    APPLIED = "APPLIED"            # passed all checks
    OVERRIDDEN = "OVERRIDDEN"      # a firing override blocks application
    DROPPED = "DROPPED"            # premise doesn't match the situation
    BLOCKED_ON_QUESTION = "BLOCKED_ON_QUESTION"   # waiting for user info
    DEMOTED = "DEMOTED"            # superseded by a more-specific axiom


# ---------------------------------------------------------------------------
# Stage-1 / Stage-2 inputs
# ---------------------------------------------------------------------------

@dataclass
class Goal:
    natural: str            # "should the founder raise money now?"
    goal_type: str          # "recommend" | "explain" | "diagnose" | "decide"
    decision_required: str  # the binary or short-answer the answer must contain
    raw_llm_text: str = ""


@dataclass
class Fact:
    text: str                                # natural-language assertion
    source_msg_idx: int = -1                 # index into chat history; -1 = current msg
    confidence: str = "HIGH"                 # HIGH | MEDIUM | LOW
    negation: bool = False
    fact_id: str = ""                        # stable per-turn id, e.g. F0..Fn

    def to_dict(self) -> dict:
        return {
            "fact_id": self.fact_id,
            "text": self.text,
            "source_msg_idx": self.source_msg_idx,
            "confidence": self.confidence,
            "negation": self.negation,
        }


# ---------------------------------------------------------------------------
# Stage-5 records
# ---------------------------------------------------------------------------

@dataclass
class JudgeResult:
    """The output of any atomic LLM judge call."""
    verdict: Verdict
    reasoning: str = ""
    missing_fact: str = ""           # only when verdict=UNKNOWN
    raw_llm_text: str = ""
    cached: bool = False             # set True if served from per-turn cache


@dataclass
class OverrideStep:
    """One step in walking an override chain. Always recursive: an
    override may itself be overridden."""
    edge_id: str
    overriding_axiom_id: str         # the axiom doing the overriding
    overridden_axiom_id: str         # the axiom being overridden
    condition_text: str
    judge: JudgeResult
    nested_overrides_fired: list[str] = field(default_factory=list)
    # Final verdict on whether THIS override fires (after recursing into
    # its own potential overrides). True = the original axiom is blocked.
    fires: bool = False
    chain_summary: str = ""

    def to_dict(self) -> dict:
        return {
            "edge_id": self.edge_id,
            "overriding_axiom_id": self.overriding_axiom_id,
            "overridden_axiom_id": self.overridden_axiom_id,
            "condition_text": self.condition_text,
            "verdict": self.judge.verdict.value,
            "reasoning": self.judge.reasoning,
            "missing_fact": self.judge.missing_fact,
            "fires": self.fires,
            "nested_overrides_fired": self.nested_overrides_fired,
            "chain_summary": self.chain_summary,
            "cached": self.judge.cached,
        }


@dataclass
class TensionRecord:
    edge_id: str
    axiom_a_id: str
    axiom_b_id: str
    condition_text: str       # may be empty
    judge: JudgeResult        # whether the contradiction fires under the facts
    # When True, both axioms are in conflict under the user's situation
    # and the answer must surface both via R6.
    fires: bool = False

    def to_dict(self) -> dict:
        return {
            "edge_id": self.edge_id,
            "axiom_a_id": self.axiom_a_id,
            "axiom_b_id": self.axiom_b_id,
            "condition_text": self.condition_text,
            "verdict": self.judge.verdict.value,
            "reasoning": self.judge.reasoning,
            "fires": self.fires,
            "cached": self.judge.cached,
        }


@dataclass
class SpecializationStep:
    refines_edge_id: str
    parent_axiom_id: str         # the more general axiom (this axiom)
    child_axiom_id: str          # the more specific candidate
    judge: JudgeResult           # whether child's extra premise holds
    promoted: bool = False       # True if child wins, parent demoted

    def to_dict(self) -> dict:
        return {
            "refines_edge_id": self.refines_edge_id,
            "parent_axiom_id": self.parent_axiom_id,
            "child_axiom_id": self.child_axiom_id,
            "verdict": self.judge.verdict.value,
            "reasoning": self.judge.reasoning,
            "promoted": self.promoted,
            "cached": self.judge.cached,
        }


@dataclass
class AxiomEvaluation:
    """Full record of how one axiom was evaluated in Stage 5."""
    axiom_id: str
    status: AxiomStatus = AxiomStatus.PENDING
    applicability: JudgeResult | None = None
    overrides_evaluated: list[OverrideStep] = field(default_factory=list)
    fired_override: OverrideStep | None = None     # the one that blocked
    tensions: list[TensionRecord] = field(default_factory=list)
    specializations: list[SpecializationStep] = field(default_factory=list)
    blocking_question_ids: list[str] = field(default_factory=list)
    demoted_by_axiom_id: str | None = None
    facts_used: list[str] = field(default_factory=list)   # fact ids
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "axiom_id": self.axiom_id,
            "status": self.status.value,
            "applicability": (self.applicability and {
                "verdict": self.applicability.verdict.value,
                "reasoning": self.applicability.reasoning,
                "missing_fact": self.applicability.missing_fact,
                "cached": self.applicability.cached,
            }),
            "overrides_evaluated": [o.to_dict() for o in self.overrides_evaluated],
            "fired_override": self.fired_override.to_dict() if self.fired_override else None,
            "tensions": [t.to_dict() for t in self.tensions],
            "specializations": [s.to_dict() for s in self.specializations],
            "blocking_question_ids": list(self.blocking_question_ids),
            "demoted_by_axiom_id": self.demoted_by_axiom_id,
            "facts_used": list(self.facts_used),
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# Stage 6 — questions
# ---------------------------------------------------------------------------

@dataclass
class Question:
    question_id: str               # stable per-turn id, e.g. Q0..Qn
    natural: str                   # the question as it would be asked
    missing_fact_text: str         # raw missing-fact text from the judge
    blocking_axiom_ids: list[str] = field(default_factory=list)
    blocking_override_edge_ids: list[str] = field(default_factory=list)
    flip_impact: int = 0           # number of axioms blocked (for ranking)
    branch_attempted: bool = False
    branch_skip_reason: str = ""   # set if R4 branching let us skip

    def to_dict(self) -> dict:
        return {
            "question_id": self.question_id,
            "natural": self.natural,
            "missing_fact_text": self.missing_fact_text,
            "blocking_axiom_ids": list(self.blocking_axiom_ids),
            "blocking_override_edge_ids": list(self.blocking_override_edge_ids),
            "flip_impact": self.flip_impact,
            "branch_attempted": self.branch_attempted,
            "branch_skip_reason": self.branch_skip_reason,
        }


# ---------------------------------------------------------------------------
# Stage 7 — theorems
# ---------------------------------------------------------------------------

@dataclass
class TheoremRecord:
    """Built deterministically in Stage 7. Persisted by the runner via
    cdb.insert_theorem so it joins the consult_theorems table for replay."""
    rule_id: str                      # R1 | R3 | R6 | R7 (R9 is composition not derivation)
    natural: str                      # human-readable derived conclusion
    reasoning: str                    # full NL derivation chain
    strength: str                     # composed via R9 (weakest input)
    premises: list[dict] = field(default_factory=list)  # {kind, id?, text}
    formal: str | None = None
    predicate: str | None = None
    # Filled in by the persistence step:
    theorem_id: str = ""              # canonical T_xxx after insert

    def to_dict(self) -> dict:
        return {
            "theorem_id": self.theorem_id,
            "rule_id": self.rule_id,
            "natural": self.natural,
            "reasoning": self.reasoning,
            "strength": self.strength,
            "premises": list(self.premises),
            "formal": self.formal,
            "predicate": self.predicate,
        }


# ---------------------------------------------------------------------------
# Top-level report
# ---------------------------------------------------------------------------

@dataclass
class ApplyReport:
    """Top-level serialisable report — included in the assistant message
    payload so the UI can render the full inner workings panel."""
    started_at: float
    finished_at: float
    elapsed_ms: int
    goal: Goal | None = None
    facts: list[Fact] = field(default_factory=list)
    seed_axiom_ids: list[str] = field(default_factory=list)
    candidate_axiom_ids: list[str] = field(default_factory=list)
    evaluations: list[AxiomEvaluation] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)
    theorems: list[TheoremRecord] = field(default_factory=list)
    chosen_question: Question | None = None
    final_decision: str = ""           # "ask" | "answer" | "no_ground"
    answer_text: str = ""
    answer_headline: str = ""
    answer_tentative: bool = False
    cited_axiom_ids: list[str] = field(default_factory=list)
    cited_theorem_ids: list[str] = field(default_factory=list)
    llm_call_count: int = 0
    llm_cache_hits: int = 0
    stage_timings_ms: dict[str, int] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_ms": self.elapsed_ms,
            "goal": (self.goal and {
                "natural": self.goal.natural,
                "goal_type": self.goal.goal_type,
                "decision_required": self.goal.decision_required,
            }),
            "facts": [f.to_dict() for f in self.facts],
            "seed_axiom_ids": list(self.seed_axiom_ids),
            "candidate_axiom_ids": list(self.candidate_axiom_ids),
            "evaluations": [e.to_dict() for e in self.evaluations],
            "questions": [q.to_dict() for q in self.questions],
            "theorems": [t.to_dict() for t in self.theorems],
            "chosen_question": self.chosen_question.to_dict() if self.chosen_question else None,
            "final_decision": self.final_decision,
            "answer_text": self.answer_text,
            "answer_headline": self.answer_headline,
            "answer_tentative": self.answer_tentative,
            "cited_axiom_ids": list(self.cited_axiom_ids),
            "cited_theorem_ids": list(self.cited_theorem_ids),
            "llm_call_count": self.llm_call_count,
            "llm_cache_hits": self.llm_cache_hits,
            "stage_timings_ms": dict(self.stage_timings_ms),
            "error": self.error,
        }
