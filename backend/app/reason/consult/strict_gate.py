"""Strict reasoner gate.

A post-ANSWER validation layer that hard-enforces the asking discipline the
default reasoner only suggests via prompt. Implements four guards:

  1. Override Gate
       For each `overrides` edge attached to a cited axiom, decide whether
       the override's `condition` is satisfied / not satisfied / uncertain
       given the conversation. Any "uncertain" → block ANSWER, force ASK.

  2. Required-Fact Gate (prescriptive preconditions)
       For each cited prescriptive axiom (modality strict / prescribed, or
       natural containing must / should / need), check whether the axiom's
       preconditions are established by facts in the conversation. Any
       "uncertain" → block ANSWER, force ASK.

  3. Tension Surfacing Gate
       For each `contradicts` edge between two cited axioms, check whether
       the draft answer text acknowledges both sides. Failure → warn (does
       NOT block; one-sided contradictions are bad form but not unsafe).

  4. Inference Rule Registration
       Every theorem's `rule_id` must be one of R1..R10. Caller validates
       this; this module just exposes the canonical valid set.

The first three are implemented as a SINGLE LLM judgment call so we pay one
call per turn (only when strict mode is on AND the gate has anything to
check). The structured JSON return makes the inner workings inspectable;
the UI renders every check as its own row.

Cost per turn (strict mode): ~$0.005 - $0.015 when the gate fires, $0 when
no overrides / no prescriptive cites / no contradicts (passes through).
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic

from ..inference_rules import INFERENCE_RULES
from ...config import ANTHROPIC_MODEL


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_RULE_IDS: set[str] = {r["id"] for r in INFERENCE_RULES}

_PRESCRIPTIVE_MODALITIES = {"prescribed", "required", "must", "should", "strict"}
_PRESCRIPTIVE_PRED_TOKENS = {"must", "should", "requires", "needs",
                              "prescribed", "required", "mandate",
                              "mandates", "imperative"}
_PRESCRIPTIVE_NATURAL_PATTERNS = re.compile(
    r"\b(must|should|need to|ought to|always|never)\b", re.IGNORECASE,
)


def _is_prescriptive(a: dict) -> bool:
    """Same heuristic as backend/app/agent/toolkit.py:_is_prescriptive but
    duplicated here to keep this module independent of /agent."""
    mod = (a.get("modality") or "").lower()
    if mod in _PRESCRIPTIVE_MODALITIES:
        return True
    pred = (a.get("predicate") or "").lower()
    pred_tokens = {t for t in pred.replace("_", " ").split() if t}
    if pred_tokens & _PRESCRIPTIVE_PRED_TOKENS:
        return True
    nat = a.get("natural") or ""
    return bool(_PRESCRIPTIVE_NATURAL_PATTERNS.search(nat))


# ---------------------------------------------------------------------------
# LLM judgment prompt
# ---------------------------------------------------------------------------

STRICT_GATE_SYS = """You are the STRICT VALIDATION GATE for a Paul-Graham
consultation reasoner.

The main reasoner has just produced a draft answer to a founder's question,
citing specific axioms from a knowledge graph. Before that answer is
delivered, your job is to hard-check three things:

(1) Every OVERRIDE edge attached to a cited axiom — does the override's
    `condition` hold for THIS founder, based on facts they've shared?
       satisfied      → override fires; the standard rule does NOT apply.
       not_satisfied  → override does not fire; the standard rule stands.
       uncertain      → we don't have the conversational evidence to tell.

(2) Every cited PRESCRIPTIVE axiom (must / should / need-to rules) — are
    its preconditions established by facts in the conversation?
       satisfied      → the precondition is on the table.
       not_satisfied  → conversation contradicts the precondition.
       uncertain      → the founder has not addressed the precondition.

(3) Every CONTRADICTS edge between two cited axioms — does the draft answer
    acknowledge both sides of the tension, or does it pick one silently?
       acknowledged   → the answer surfaces the conflict explicitly.
       not_acknowledged → the answer cherry-picks one side.

CRITICAL RULES
--------------
- "uncertain" is a real verdict. Never guess. If a founder hasn't told us
  their runway and an override condition is `runway_short(S, M ≤ 6)` →
  uncertain.
- Answers are blocked only when at least one OVERRIDE or PRESCRIPTIVE check
  is uncertain. Tension acknowledgment failures warn but do not block —
  surfacing tension is good form but not safety-critical.
- When blocking, propose the SINGLE most impactful question to ask. Be
  concrete and short (e.g. "How many months of runway do you have left?").
- Be calibrated. Most overrides will pass through with definitive verdicts;
  blocking should be rare and only fire when the answer would genuinely
  mislead the founder.

OUTPUT (single ```json fenced block, machine-parseable):

{
  "override_checks": [
    {
      "edge_id": "E_xxx",
      "from_axiom_id": "A_xxx",
      "to_axiom_id": "A_yyy",
      "condition": "(verbatim from edge)",
      "verdict": "satisfied | not_satisfied | uncertain",
      "reason": "1 sentence on why"
    }
  ],
  "prescriptive_checks": [
    {
      "axiom_id": "A_xxx",
      "preconditions_summary": "what facts the axiom assumes",
      "verdict": "satisfied | not_satisfied | uncertain",
      "reason": "1 sentence on why"
    }
  ],
  "tension_checks": [
    {
      "edge_id": "E_xxx",
      "from_axiom_id": "A_xxx",
      "to_axiom_id": "A_yyy",
      "acknowledged": true,
      "reason": "1 sentence on why"
    }
  ],
  "blocking_decision": {
    "block": false,
    "reason": "1 sentence on why",
    "suggested_ask": "the single question to ask the founder if block=true (else empty string)"
  }
}

If a section has nothing to check (e.g. no override edges among cited
axioms), emit an empty list for that section. If `block` is false, leave
`suggested_ask` as the empty string.
"""


def _format_axiom_for_gate(a: dict) -> str:
    return (
        f"  {a['id']}  modality={a.get('modality')}  scope={a.get('scope')}\n"
        f"      natural:  {a.get('natural')}\n"
        f"      formal:   {a.get('formal') or '(none)'}\n"
        f"      verbatim: \"{(a.get('verbatim') or '').strip()}\""
    )


def _format_edge_for_gate(e: dict, axioms_by_id: dict[str, dict]) -> str:
    fa = axioms_by_id.get(e["from_axiom_id"])
    ta = axioms_by_id.get(e["to_axiom_id"])
    fa_nat = fa["natural"] if fa else "(unknown)"
    ta_nat = ta["natural"] if ta else "(unknown)"
    cond = e.get("condition") or "(no condition recorded)"
    return (
        f"  {e['id']}  type={e['type']}\n"
        f"      from {e['from_axiom_id']}: {fa_nat}\n"
        f"      to   {e['to_axiom_id']}: {ta_nat}\n"
        f"      condition: {cond}\n"
        f"      natural:   {e.get('natural') or '(none)'}"
    )


def _format_history(history: list[dict]) -> str:
    """Render the most recent turns as plain dialogue. Skip the placeholder
    'pending' assistant message that the loop creates while validation runs."""
    if not history:
        return "(no prior turns)"
    lines: list[str] = []
    for m in history[-12:]:  # cap context — strict gate doesn't need full chat
        role = m.get("role", "?")
        text = (m.get("text") or "").strip()
        if not text or text == "(processing decision...)":
            continue
        lines.append(f"[{role}] {text}")
    return "\n".join(lines) if lines else "(no relevant prior turns)"


def _build_user_prompt(*, user_text: str, history: list[dict],
                        draft_answer_text: str,
                        cited_axioms: list[dict],
                        prescriptive_axioms: list[dict],
                        override_edges: list[dict],
                        contradicts_edges: list[dict],
                        axioms_by_id: dict[str, dict]) -> str:
    parts = ["CONVERSATION HISTORY (most recent last)",
             "=========================================",
             _format_history(history),
             "",
             "LATEST FOUNDER MESSAGE",
             "----------------------",
             user_text.strip(),
             "",
             "DRAFT ANSWER FROM REASONER",
             "--------------------------",
             draft_answer_text.strip() or "(empty)",
             "",
             "CITED AXIOMS",
             "------------"]
    if not cited_axioms:
        parts.append("  (the reasoner cited no axioms)")
    else:
        for a in cited_axioms:
            parts.append(_format_axiom_for_gate(a))

    parts += ["",
              "OVERRIDE EDGES TOUCHING CITED AXIOMS",
              "------------------------------------"]
    if not override_edges:
        parts.append("  (no override edges to check)")
    else:
        for e in override_edges:
            parts.append(_format_edge_for_gate(e, axioms_by_id))

    parts += ["",
              "PRESCRIPTIVE AXIOMS AMONG CITED (must/should rules)",
              "---------------------------------------------------"]
    if not prescriptive_axioms:
        parts.append("  (no prescriptive axioms cited)")
    else:
        for a in prescriptive_axioms:
            parts.append(_format_axiom_for_gate(a))

    parts += ["",
              "CONTRADICTS EDGES BETWEEN CITED AXIOMS",
              "--------------------------------------"]
    if not contradicts_edges:
        parts.append("  (no contradicting pairs cited)")
    else:
        for e in contradicts_edges:
            parts.append(_format_edge_for_gate(e, axioms_by_id))

    parts += ["",
              "TASK",
              "----",
              "Run the four checks defined in your system prompt and emit",
              "the JSON verdict. If sections have nothing to check, emit",
              "empty arrays — do not skip the keys."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

_anthropic_async: anthropic.AsyncAnthropic | None = None


def _ac_async() -> anthropic.AsyncAnthropic:
    global _anthropic_async
    if _anthropic_async is None:
        _anthropic_async = anthropic.AsyncAnthropic()
    return _anthropic_async


_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_FALLBACK = re.compile(r"(\{.*\})", re.DOTALL)


def _extract_json(raw: str) -> dict | None:
    if not raw:
        return None
    m = _JSON_BLOCK.search(raw)
    blob = m.group(1) if m else None
    if blob is None:
        m = _JSON_FALLBACK.search(raw)
        if not m:
            return None
        blob = m.group(1)
    try:
        return json.loads(blob)
    except Exception:
        return None


async def _llm_judge(system: str, user: str) -> tuple[str, dict | None]:
    """One non-streaming call. Returns (raw_text, parsed_json_or_none)."""
    msg = await _ac_async().messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=2400,
        temperature=0.0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    raw = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    parsed = _extract_json(raw)
    return raw, parsed


# ---------------------------------------------------------------------------
# Blocking logic (in code, not LLM)
# ---------------------------------------------------------------------------

def _decide_blocking(judgment: dict) -> dict:
    """Look at LLM verdicts and decide whether to block the answer.

    Block ONLY when at least one override or prescriptive check is
    `uncertain`. Tension failures do not block.
    """
    uncertain_overrides = [
        c for c in (judgment.get("override_checks") or [])
        if c.get("verdict") == "uncertain"
    ]
    uncertain_prescriptives = [
        c for c in (judgment.get("prescriptive_checks") or [])
        if c.get("verdict") == "uncertain"
    ]

    block = bool(uncertain_overrides) or bool(uncertain_prescriptives)
    suggested_ask = ""
    reason = ""

    if block:
        # Prefer an override-derived question if available; otherwise
        # use a prescriptive one. The LLM may have provided a global
        # `suggested_ask` in `blocking_decision` — honor that if present.
        gate_decision = judgment.get("blocking_decision") or {}
        suggested_ask = (gate_decision.get("suggested_ask") or "").strip()
        reason = (gate_decision.get("reason") or "").strip()
        if not suggested_ask:
            if uncertain_overrides:
                first = uncertain_overrides[0]
                suggested_ask = (
                    f"Before I can answer that, can you tell me whether this "
                    f"applies to your situation: {first.get('condition') or first.get('reason') or ''}?"
                ).strip()
            elif uncertain_prescriptives:
                first = uncertain_prescriptives[0]
                suggested_ask = (
                    f"Before I can apply that rule, I need one fact: "
                    f"{first.get('preconditions_summary') or first.get('reason') or ''}"
                ).strip()
        if not reason:
            reason = (
                f"{len(uncertain_overrides)} override condition(s) "
                f"and {len(uncertain_prescriptives)} prescriptive precondition(s) "
                "are unevaluated; one of them must be resolved before answering."
            )

    return {
        "block": block,
        "reason": reason,
        "suggested_ask": suggested_ask,
        "uncertain_override_count": len(uncertain_overrides),
        "uncertain_prescriptive_count": len(uncertain_prescriptives),
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

@dataclass
class StrictGateReport:
    """Structured report — serialized to JSON for transport via SSE +
    persisted in the assistant message payload for later replay."""
    started_at: float
    finished_at: float
    elapsed_ms: int
    inputs_summary: dict
    judgment: dict
    blocking_decision: dict
    rule_checks: list[dict] = field(default_factory=list)
    raw_llm_text: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_ms": self.elapsed_ms,
            "inputs_summary": self.inputs_summary,
            "judgment": self.judgment,
            "blocking_decision": self.blocking_decision,
            "rule_checks": self.rule_checks,
            "raw_llm_text": self.raw_llm_text[:4000],
            "error": self.error,
        }


def validate_theorem_rules(theorems: list[dict]) -> list[dict]:
    """Inference Rule Registration check (Guard #4).

    Caller passes the persisted theorems for this turn. Returns a list of
    per-theorem check rows. A theorem with `rule_id` not in R1..R10 is
    flagged invalid; the loop can choose to drop or warn.
    """
    out: list[dict] = []
    for t in theorems or []:
        rid = (t.get("rule_id") or "").strip()
        valid = rid in VALID_RULE_IDS
        out.append({
            "theorem_id": t.get("id"),
            "rule_id": rid,
            "natural": (t.get("natural") or "")[:200],
            "valid": valid,
            "reason": "" if valid else (
                f"rule_id {rid!r} is not one of the registered "
                f"R1..R10 rules"
            ),
        })
    return out


async def run_strict_gate(*, user_text: str, history: list[dict],
                           draft_answer_text: str,
                           cited_axioms: list[dict],
                           relevant_edges: list[dict],
                           axioms_by_id: dict[str, dict]) -> StrictGateReport:
    """Run the strict gate. Returns a StrictGateReport.

    `cited_axioms` are the axioms whose IDs appear in the validated answer
    citations (NOT the entire relevant_axioms set). This keeps the gate
    focused on what the reasoner actually used.

    `relevant_edges` is the full edge set passed to the reasoner; we filter
    to overrides + contradicts touching cited axioms.
    """
    started = time.time()
    cited_ids = {a["id"] for a in cited_axioms}

    override_edges = [
        e for e in (relevant_edges or [])
        if e.get("type") == "overrides"
        and (e.get("from_axiom_id") in cited_ids
             or e.get("to_axiom_id") in cited_ids)
    ]
    contradicts_edges = [
        e for e in (relevant_edges or [])
        if e.get("type") == "contradicts"
        and e.get("from_axiom_id") in cited_ids
        and e.get("to_axiom_id") in cited_ids
    ]
    prescriptive_axioms = [a for a in cited_axioms if _is_prescriptive(a)]

    inputs_summary = {
        "n_cited_axioms": len(cited_axioms),
        "n_override_edges_to_check": len(override_edges),
        "n_prescriptive_to_check": len(prescriptive_axioms),
        "n_contradicts_pairs_to_check": len(contradicts_edges),
        "history_turns_considered": min(len(history), 12),
    }

    # Fast-path: if NOTHING needs checking, skip the LLM call entirely.
    nothing_to_check = (
        not override_edges and not prescriptive_axioms and not contradicts_edges
    )
    if nothing_to_check:
        finished = time.time()
        return StrictGateReport(
            started_at=started,
            finished_at=finished,
            elapsed_ms=int((finished - started) * 1000),
            inputs_summary=inputs_summary,
            judgment={"override_checks": [], "prescriptive_checks": [],
                      "tension_checks": [], "blocking_decision": {
                          "block": False, "reason": "no checks needed",
                          "suggested_ask": ""}},
            blocking_decision={
                "block": False, "reason": "no overrides/prescriptive/contradicts",
                "suggested_ask": "",
                "uncertain_override_count": 0,
                "uncertain_prescriptive_count": 0,
            },
            raw_llm_text="(skipped — nothing to check)",
        )

    user_prompt = _build_user_prompt(
        user_text=user_text, history=history,
        draft_answer_text=draft_answer_text,
        cited_axioms=cited_axioms,
        prescriptive_axioms=prescriptive_axioms,
        override_edges=override_edges,
        contradicts_edges=contradicts_edges,
        axioms_by_id=axioms_by_id,
    )

    raw = ""
    parsed: dict | None = None
    err = ""
    try:
        raw, parsed = await _llm_judge(STRICT_GATE_SYS, user_prompt)
    except Exception as e:
        err = f"strict gate LLM call failed: {type(e).__name__}: {e}"

    if parsed is None:
        # Treat parse failure as PASS (don't block on infrastructure failure)
        # but report the error for transparency.
        finished = time.time()
        return StrictGateReport(
            started_at=started,
            finished_at=finished,
            elapsed_ms=int((finished - started) * 1000),
            inputs_summary=inputs_summary,
            judgment={"override_checks": [], "prescriptive_checks": [],
                      "tension_checks": [], "blocking_decision": {
                          "block": False, "reason": "judgment unparseable",
                          "suggested_ask": ""}},
            blocking_decision={
                "block": False,
                "reason": err or "strict gate returned unparseable JSON; passing through",
                "suggested_ask": "",
                "uncertain_override_count": 0,
                "uncertain_prescriptive_count": 0,
            },
            raw_llm_text=raw,
            error=err or "unparseable JSON",
        )

    blocking = _decide_blocking(parsed)
    finished = time.time()
    return StrictGateReport(
        started_at=started,
        finished_at=finished,
        elapsed_ms=int((finished - started) * 1000),
        inputs_summary=inputs_summary,
        judgment={
            "override_checks": parsed.get("override_checks") or [],
            "prescriptive_checks": parsed.get("prescriptive_checks") or [],
            "tension_checks": parsed.get("tension_checks") or [],
            "blocking_decision": parsed.get("blocking_decision") or {},
        },
        blocking_decision=blocking,
        raw_llm_text=raw,
    )
