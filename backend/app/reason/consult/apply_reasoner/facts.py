"""Stage 2 — Fact base extraction.

Single LLM call. Returns a list[Fact] keyed F0..Fn for stable referencing
in Stage 5 traces. A failed extraction degrades to an empty fact set
(later stages will UNKNOWN-out and force questions, which is the right
behaviour — better to ask than to hallucinate facts).
"""
from __future__ import annotations

from . import judges
from .types import Fact


async def extract_facts(*, history: list[dict], current_message: str,
                         cache: judges.JudgeCache) -> list[Fact]:
    _raw, parsed = await judges.judge_facts(
        history=history, current_message=current_message, cache=cache,
    )
    if not parsed or "_error" in parsed or "_parse_failed" in parsed:
        return []

    raw_facts = parsed.get("facts") or []
    out: list[Fact] = []
    for i, rf in enumerate(raw_facts):
        if not isinstance(rf, dict):
            continue
        text = (rf.get("text") or "").strip()
        if not text:
            continue
        confidence = (rf.get("confidence") or "MEDIUM").upper()
        if confidence not in {"HIGH", "MEDIUM", "LOW"}:
            confidence = "MEDIUM"
        try:
            src_idx = int(rf.get("source_msg_idx", -1))
        except (TypeError, ValueError):
            src_idx = -1
        out.append(Fact(
            fact_id=f"F{i}",
            text=text[:500],
            source_msg_idx=src_idx,
            confidence=confidence,
            negation=bool(rf.get("negation", False)),
        ))
    return out
