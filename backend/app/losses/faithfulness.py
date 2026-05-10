"""Axis 1 — Faithfulness.

For each principle, check that its description is entailed by its anchor
passages. We use Claude as the judge with a structured rubric.
A score of 1.0 means every principle is fully entailed by its anchors.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from .. import llm, llm_cache
from ..config import KG_DB, MAX_OUTPUT_TOKENS
from ..storage import kg as kgs
from ..logbus import get_bus


JUDGE_SYSTEM = """You are a strict NLI judge of whether a candidate principle
is faithful to its source passage. Treat the passage as the ONLY admissible
evidence; outside knowledge of Paul Graham or startups does not count.

CLASSIFY THE PRINCIPLE INTO EXACTLY ONE FAILURE MODE (or "entailed"):

  - "entailed"        — the passage explicitly states the claim or directly
                        implies it; a careful reader of just this passage
                        would agree the claim is supported.
  - "partial"         — the passage supports part of the claim but the claim
                        adds material, conditions, or numbers not in the
                        passage. (e.g., adding "after 8 months" when the
                        passage says nothing about time.)
  - "off_topic"       — the claim is plausibly true but not what the passage
                        is about; the passage is about something else.
  - "overgeneralized" — the passage gives a specific case; the claim states
                        a universal rule the passage doesn't support.
  - "contradicted"    — the passage says the opposite or strongly tensions
                        with the claim.
  - "invented"        — the claim makes assertions absent from the passage
                        entirely (numbers, entities, mechanisms).

Then assign a score:
  - "entailed"        → 1.00
  - "partial"         → 0.70
  - "overgeneralized" → 0.45
  - "off_topic"       → 0.30
  - "contradicted"    → 0.05
  - "invented"        → 0.00

Return strict JSON:
{"failure_mode": "entailed"|"partial"|"off_topic"|"overgeneralized"|"contradicted"|"invented",
 "score": 0..1, "reason": "<<= 25 words pointing at the specific span or omission"}
"""


async def _judge_one(passage_text: str, claim: str) -> dict:
    user = f"PASSAGE:\n{passage_text}\n\nCLAIM:\n{claim}"
    # Cached: same (passage, claim) pair always yields the same verdict.
    return await asyncio.to_thread(
        llm_cache.cached_complete_json,
        system=JUDGE_SYSTEM, user=user,
        max_tokens=MAX_OUTPUT_TOKENS, temperature=0.1,
    )


async def compute(iteration: int, sample_size: int | None = 120) -> dict[str, Any]:
    """Faithfulness scoring.

    sample_size=120 (was 30): with the LLM cache, second-and-later iterations
    only pay for newly-edited principles, so a wider net here gives a much
    cleaner signal without recurring cost. Pass sample_size=None to score
    every principle in the KG.
    """
    bus = get_bus()
    principles = kgs.list_principles(KG_DB)
    if not principles:
        return {"score": 0.0, "n": 0, "details": []}
    sample = principles
    if sample_size and len(principles) > sample_size:
        step = max(1, len(principles) // sample_size)
        sample = principles[::step][:sample_size]
    await bus.emit(level="info", phase="score", iteration=iteration,
                   message=f"faithfulness: judging {len(sample)} principles "
                           f"(of {len(principles)} total)")
    details = []
    sem = asyncio.Semaphore(4)

    async def work(p):
        full = kgs.get_principle_full(KG_DB, p["id"])
        if not full or not full.get("anchors"):
            details.append({"id": p["id"], "score": 0.0, "failure_mode": "no_anchor",
                            "reason": "no anchor"})
            return
        async with sem:
            best_score = 0.0
            best_mode = "invented"
            best_reason = ""
            # Judge against ALL anchors (no [:3] cap). Best score wins so
            # we don't punish a principle that has 1 perfect + 4 weak anchors.
            for a in full["anchors"]:
                try:
                    r = await _judge_one(a["text"], full["description"])
                    s = float(r.get("score", 0.0))
                    if s > best_score:
                        best_score = s
                        best_mode = r.get("failure_mode", "entailed")
                        best_reason = r.get("reason", "")
                except Exception:
                    pass
            details.append({"id": p["id"], "score": best_score,
                            "failure_mode": best_mode, "reason": best_reason,
                            "name": full.get("name", "")})

    await asyncio.gather(*(work(p) for p in sample))
    if not details:
        return {"score": 0.0, "n": 0, "details": []}
    avg = sum(d["score"] for d in details) / len(details)
    worst = sorted(details, key=lambda d: d["score"])[:5]
    await bus.emit(level="metric", phase="score", iteration=iteration,
                   message=f"faithfulness = {avg:.3f} (n={len(details)})",
                   data={"score": avg, "worst": worst})
    return {"score": avg, "n": len(details), "details": details, "worst": worst}
