"""Stage 1 — Goal extraction.

Single LLM call. Output is a Goal record consumed by every later stage:
- Stage 5 atomic judges include the goal in their context (so verdicts
  are conditioned on what the founder is actually trying to decide).
- Stage 6 question rendering uses the goal to keep questions relevant.
- Stage 8 answer synthesis cites the goal as the anchor.
"""
from __future__ import annotations

from . import judges
from .types import Goal


async def extract_goal(*, history: list[dict], current_message: str,
                        cache: judges.JudgeCache) -> Goal:
    raw, parsed = await judges.judge_goal(
        history=history, current_message=current_message, cache=cache,
    )
    if not parsed or "_error" in parsed or "_parse_failed" in parsed:
        # Graceful degradation — use the message itself as a soft goal.
        # This keeps the rest of the pipeline running even if Stage 1 fails.
        return Goal(
            natural=current_message.strip()[:280],
            goal_type="explain",
            decision_required="best Paul-Graham response to the founder",
            raw_llm_text=raw,
        )
    return Goal(
        natural=(parsed.get("goal_natural") or "").strip(),
        goal_type=(parsed.get("goal_type") or "explain").strip(),
        decision_required=(parsed.get("decision_required") or "").strip(),
        raw_llm_text=raw,
    )
