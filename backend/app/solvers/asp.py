"""Answer Set Programming via clingo.

Used for principle selection and defeasible reasoning. We compile each
Principle's `formal` field (when `formal_kind=='asp' or 'defeasible'`) into
a clingo program along with the situation facts, and solve.
"""
from __future__ import annotations

from typing import Any

try:
    import clingo  # type: ignore

    HAS_CLINGO = True
except Exception:
    HAS_CLINGO = False


class ASPResult:
    def __init__(self, satisfiable: bool, models: list[list[str]], errors: list[str]):
        self.satisfiable = satisfiable
        self.models = models
        self.errors = errors


def parse_check(rule_text: str) -> list[str]:
    """Return parse errors (empty list if rule parses)."""
    if not HAS_CLINGO or not rule_text or not rule_text.strip():
        return []
    errors: list[str] = []
    try:
        ctl = clingo.Control()
        ctl.add("base", [], rule_text)
        ctl.ground([("base", [])])
    except RuntimeError as e:
        errors.append(str(e))
    return errors


def solve(program: str, n_models: int = 5) -> ASPResult:
    if not HAS_CLINGO:
        return ASPResult(False, [], ["clingo not installed"])
    errors: list[str] = []
    models: list[list[str]] = []
    try:
        ctl = clingo.Control([f"-n {n_models}"])
        ctl.add("base", [], program)
        ctl.ground([("base", [])])

        def on_model(m):
            models.append([str(s) for s in m.symbols(shown=True)])

        result = ctl.solve(on_model=on_model)
        sat = bool(result.satisfiable)
    except RuntimeError as e:
        return ASPResult(False, [], [str(e)])
    return ASPResult(sat, models, errors)
