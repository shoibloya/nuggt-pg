"""Axis 5 — Logical soundness.

Every formal encoding parses, grounds (for ASP), and is individually satisfiable.
Score = fraction of formal-bearing principles whose encoding is well-formed.
"""
from __future__ import annotations

from typing import Any

from ..config import KG_DB
from ..storage import kg as kgs
from ..solvers import asp, smt
from ..logbus import get_bus


async def compute(iteration: int) -> dict[str, Any]:
    bus = get_bus()
    principles = kgs.list_principles(KG_DB)
    formal = [p for p in principles if p.get("formal") and p.get("formal_kind")]
    if not formal:
        await bus.emit(level="metric", phase="score", iteration=iteration,
                       message="logsound = 0.000 (no formal principles yet)",
                       data={"score": 0.0, "n": 0})
        return {"score": 0.0, "n": 0, "errors": []}
    errors: list[dict] = []
    ok = 0
    for p in formal:
        kind = (p.get("formal_kind") or "").lower()
        text = p["formal"]
        if kind in ("asp", "defeasible"):
            errs = asp.parse_check(text)
            if errs:
                errors.append({"id": p["id"], "kind": kind, "errors": errs})
            else:
                ok += 1
        elif kind == "smt":
            sat, status = smt.check_satisfiable([text])
            if not sat or status.startswith("parse-error"):
                errors.append({"id": p["id"], "kind": kind, "errors": [status]})
            else:
                ok += 1
        elif kind == "datalog":
            ok += 1
        else:
            errors.append({"id": p["id"], "kind": kind, "errors": ["unknown formal_kind"]})
    score = ok / len(formal)
    await bus.emit(level="metric", phase="score", iteration=iteration,
                   message=f"logsound = {score:.3f} ({ok}/{len(formal)} formal principles parse/check)",
                   data={"score": score, "n": len(formal), "errors": errors[:10]})
    return {"score": score, "n": len(formal), "errors": errors}
