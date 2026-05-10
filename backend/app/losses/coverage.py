"""Axis 2 — Coverage.

Fraction of training-split paragraphs that have at least one anchored principle.
"""
from __future__ import annotations

from ..config import KG_DB, PASSAGES_DB
from ..storage import passages as ps
from ..storage import kg as kgs
from ..logbus import get_bus


async def compute(iteration: int) -> dict:
    bus = get_bus()
    train_chunks = ps.all_chunks(PASSAGES_DB, split="train")
    if not train_chunks:
        return {"score": 0.0, "covered": 0, "total": 0}
    anchored = kgs.anchored_passage_ids(KG_DB)
    covered = sum(1 for c in train_chunks if c["id"] in anchored)
    score = covered / len(train_chunks)
    by_essay: dict[str, dict] = {}
    for c in train_chunks:
        e = by_essay.setdefault(c["essay_slug"], {"covered": 0, "total": 0})
        e["total"] += 1
        if c["id"] in anchored:
            e["covered"] += 1
    uncovered_essays = sorted(
        [(k, v) for k, v in by_essay.items() if v["covered"] == 0],
        key=lambda x: -x[1]["total"],
    )[:10]
    await bus.emit(level="metric", phase="score", iteration=iteration,
                   message=f"coverage = {score:.3f} ({covered}/{len(train_chunks)} paragraphs)",
                   data={"score": score, "covered": covered, "total": len(train_chunks),
                         "uncovered_essays": uncovered_essays})
    return {"score": score, "covered": covered, "total": len(train_chunks),
            "uncovered_essays": uncovered_essays}
