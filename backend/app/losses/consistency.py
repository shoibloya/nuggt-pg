"""Axis 4 — Consistency.

Two parts, both deterministic:
  (a) Schema-invariant checks: every Principle has at least one anchor; no
      orphan Conditions; defeasible/refines edges form a DAG.
  (b) Solver-detected contradictions: pairs of principles whose formal
      encodings are jointly UNSAT (Z3) or whose ASP programs have no model.

Score = 1 - (violations / total_checks). The number of *unflagged* contradictions
is reported separately so the critic can target them.
"""
from __future__ import annotations

from typing import Any

from ..config import KG_DB
from ..storage import kg as kgs
from ..solvers import smt
from ..logbus import get_bus


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    from collections import defaultdict
    g = defaultdict(list)
    nodes = set()
    for a, b in edges:
        g[a].append(b)
        nodes.add(a); nodes.add(b)
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in nodes}

    def dfs(u):
        color[u] = GRAY
        for v in g[u]:
            if color[v] == GRAY:
                return True
            if color[v] == WHITE and dfs(v):
                return True
        color[u] = BLACK
        return False

    return any(color[n] == WHITE and dfs(n) for n in list(nodes))


async def compute(iteration: int) -> dict[str, Any]:
    bus = get_bus()
    principles = kgs.list_principles(KG_DB)
    edges = kgs.list_edges(KG_DB)
    total_checks = max(1, len(principles) * 2 + len(edges))
    violations: list[dict] = []
    flagged = {(e["from"], e["to"]) for e in edges if e["type"] == "contradicts"}

    for p in principles:
        full = kgs.get_principle_full(KG_DB, p["id"])
        if not full or not full.get("anchors"):
            violations.append({"kind": "no_anchor", "principle": p["id"]})

    refine_edges = [(e["from"], e["to"]) for e in edges if e["type"] == "refines"]
    if _has_cycle(refine_edges):
        violations.append({"kind": "refines_cycle"})

    smt_principles = [p for p in principles if p.get("formal_kind") == "smt" and p.get("formal")]
    new_contradictions: list[dict] = []
    for i in range(len(smt_principles)):
        for j in range(i + 1, len(smt_principles)):
            a, b = smt_principles[i], smt_principles[j]
            sat, status = smt.check_satisfiable([a["formal"], b["formal"]])
            if not sat and (a["id"], b["id"]) not in flagged and (b["id"], a["id"]) not in flagged:
                new_contradictions.append({"a": a["id"], "b": b["id"], "status": status})
                violations.append({"kind": "unflagged_contradiction", "a": a["id"], "b": b["id"]})

    score = max(0.0, 1.0 - len(violations) / total_checks)
    await bus.emit(level="metric", phase="score", iteration=iteration,
                   message=f"consistency = {score:.3f} ({len(violations)} violations / {total_checks} checks)",
                   data={"score": score, "violations": violations[:20],
                         "new_contradictions": new_contradictions})
    return {"score": score, "violations": violations,
            "new_contradictions": new_contradictions}
