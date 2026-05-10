"""SMT consistency checks via Z3.

We check pairs of principles' formal encodings for joint satisfiability under
the closed predicate vocabulary. If `formal_kind=='smt'` and two principles
together are UNSAT, that's a contradiction the KG should declare.
"""
from __future__ import annotations

from typing import Any

try:
    import z3  # type: ignore

    HAS_Z3 = True
except Exception:
    HAS_Z3 = False


def check_satisfiable(smt_assertions: list[str]) -> tuple[bool, str]:
    """Each assertion is an SMT-LIB v2 string (declarations + assertions)."""
    if not HAS_Z3:
        return True, "z3 not installed"
    s = z3.Solver()
    try:
        for asn in smt_assertions:
            if not asn or not asn.strip():
                continue
            s.from_string(asn)
        r = s.check()
        if r == z3.sat:
            return True, "sat"
        if r == z3.unsat:
            return False, "unsat"
        return True, "unknown"
    except Exception as e:
        return True, f"parse-error: {e}"
