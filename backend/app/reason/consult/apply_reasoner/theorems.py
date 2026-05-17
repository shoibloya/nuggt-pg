"""Stage 7 — Theorem assembly.

Once Stage 5 has settled all axiom statuses and Stage 6 has decided not
to ask, we assemble the theorems that the answer cites. This is purely
deterministic — every theorem is a direct consequence of the evaluator's
findings and the registered inference rules (R1, R3, R6, R7, R9).

We generate four theorem types:

  T_base (R1)        — for each APPLIED axiom, a "this rule applies in
                        your situation" theorem. This is what the answer
                        directly cites.

  T_chain (R7+R9)    — for each pair of APPLIED axioms connected by an
                        outgoing IMPLIES edge from the first to the
                        second, a chained derivation. Strength composed
                        via R9 (weakest input).

  T_tension (R6)     — for each FIRED tension, a "PG holds two views
                        here" surfacing theorem.

  T_override (R3)    — for each FIRED override on an evaluated axiom,
                        a "the standard advice was set aside" theorem.

Each theorem includes:
  natural:    the conclusion in human prose
  reasoning:  the full NL derivation chain (refers back to premises)
  premises:   list of {kind: 'axiom'|'theorem'|'fact', id?, text?}
  rule_id:    R1 | R3 | R6 | R7
  strength:   composed via R9

The runner persists these via cdb.insert_theorem so they appear in the
consult_theorems table and the graph viz.
"""
from __future__ import annotations

from .evaluator import EvaluationOutput
from .types import (
    AxiomEvaluation, AxiomStatus, Fact, TheoremRecord, Verdict,
)


# Strength composition (R9) — same as backend/app/reason/consult/loop.py
STRENGTH_ORDER = ["near-universal", "strong", "usual", "sometimes", "rare"]


def _strength_or_default(s: str | None) -> str:
    if s and s in STRENGTH_ORDER:
        return s
    return "usual"


def _weakest_strength(strengths: list[str]) -> str:
    if not strengths:
        return "usual"
    indices = [STRENGTH_ORDER.index(s) for s in strengths if s in STRENGTH_ORDER]
    if not indices:
        return "usual"
    return STRENGTH_ORDER[max(indices)]


def assemble_theorems(
    *,
    stage5: EvaluationOutput,
    candidate_axioms: list[dict],
    edges_by_axiom: dict[str, list[dict]],
    facts: list[Fact],
) -> list[TheoremRecord]:
    """Returns all derived theorem records (without canonical T_xxx ids;
    the runner assigns those during persistence)."""
    by_id = {a["id"]: a for a in candidate_axioms}
    facts_by_id = {f.fact_id: f for f in facts}
    out: list[TheoremRecord] = []

    # ------------------------------------------------------------------
    # T_base: R1 direct application for each APPLIED axiom
    # ------------------------------------------------------------------
    for ax_id in stage5.applied_axiom_ids:
        ax = by_id.get(ax_id)
        if ax is None:
            continue
        ev = stage5.by_id[ax_id]
        ax_strength = _strength_or_default(ax.get("strength"))

        # Premises: the axiom itself + any fact ids the applicability used
        premises: list[dict] = [{
            "kind": "axiom", "id": ax_id,
            "text": ax.get("frame") or ax.get("natural", ""),
        }]
        for fid in ev.facts_used:
            if fid in facts_by_id:
                premises.append({
                    "kind": "fact",
                    "text": facts_by_id[fid].text,
                })

        applicability_reason = (ev.applicability and ev.applicability.reasoning) or ""
        natural = (
            f"In your situation, {ax.get('frame') or ax.get('natural','')} applies."
        )
        reasoning = (
            f"R1 (direct application). The axiom's premise holds for the "
            f"facts you've shared: {applicability_reason or 'see applicability check'}. "
            f"No override fires (chain depth: {len(ev.overrides_evaluated)}); "
            f"no contradiction blocks application."
        )
        out.append(TheoremRecord(
            rule_id="R1",
            natural=natural,
            reasoning=reasoning,
            strength=ax_strength,
            premises=premises,
            formal=ax.get("formal"),
            predicate=ax.get("predicate"),
        ))

    # ------------------------------------------------------------------
    # T_chain: R7 compositional chaining over IMPLIES between APPLIED
    # axioms. Strength composed via R9 (weakest input).
    # ------------------------------------------------------------------
    applied_set = set(stage5.applied_axiom_ids)
    chains_seen: set[tuple[str, str]] = set()
    for ax_id in stage5.applied_axiom_ids:
        for e in edges_by_axiom.get(ax_id, []):
            if e.get("type") != "implies":
                continue
            if e.get("from_axiom_id") != ax_id:
                continue
            target = e.get("to_axiom_id")
            if target not in applied_set:
                continue
            if (ax_id, target) in chains_seen:
                continue
            chains_seen.add((ax_id, target))

            ax_a = by_id[ax_id]
            ax_b = by_id[target]
            s_a = _strength_or_default(ax_a.get("strength"))
            s_b = _strength_or_default(ax_b.get("strength"))
            composed = _weakest_strength([s_a, s_b])

            premises = [
                {"kind": "axiom", "id": ax_id,
                 "text": ax_a.get("frame") or ax_a.get("natural", "")},
                {"kind": "axiom", "id": target,
                 "text": ax_b.get("frame") or ax_b.get("natural", "")},
            ]
            natural = (
                f"Chaining {ax_id} into {target}: "
                f"{ax_a.get('frame','')} implies {ax_b.get('frame','')}, "
                f"both apply, so the chain holds."
            )
            reasoning = (
                f"R7 (compositional chaining). {ax_id} (strength {s_a}) "
                f"implies {target} (strength {s_b}); both apply for the "
                f"founder. R9 (strength composition): conclusion strength = "
                f"weakest input = {composed}."
            )
            out.append(TheoremRecord(
                rule_id="R7",
                natural=natural,
                reasoning=reasoning,
                strength=composed,
                premises=premises,
            ))

    # ------------------------------------------------------------------
    # T_tension: R6 contradiction surfacing
    # ------------------------------------------------------------------
    seen_tensions: set[str] = set()
    for tn in stage5.fired_tensions:
        if tn.edge_id in seen_tensions:
            continue
        seen_tensions.add(tn.edge_id)
        ax_a = by_id.get(tn.axiom_a_id)
        ax_b = by_id.get(tn.axiom_b_id)
        s_a = _strength_or_default((ax_a or {}).get("strength"))
        s_b = _strength_or_default((ax_b or {}).get("strength"))
        composed = _weakest_strength([s_a, s_b])

        natural = (
            f"PG holds two views in tension here: "
            f"{(ax_a or {}).get('frame','')} vs "
            f"{(ax_b or {}).get('frame','')} — both apply to your situation."
        )
        reasoning = (
            f"R6 (contradiction surfacing). {tn.axiom_a_id} and "
            f"{tn.axiom_b_id} both fire for the founder; no override or "
            f"specialization resolves them. {tn.judge.reasoning}"
        )
        out.append(TheoremRecord(
            rule_id="R6",
            natural=natural,
            reasoning=reasoning,
            strength=composed,
            premises=[
                {"kind": "axiom", "id": tn.axiom_a_id,
                 "text": (ax_a or {}).get("frame")
                          or (ax_a or {}).get("natural","")},
                {"kind": "axiom", "id": tn.axiom_b_id,
                 "text": (ax_b or {}).get("frame")
                          or (ax_b or {}).get("natural","")},
            ],
        ))

    # ------------------------------------------------------------------
    # T_override: R3 override for each fired override on an OVERRIDDEN
    # axiom (so the answer can explain why standard advice was set aside)
    # ------------------------------------------------------------------
    for ov in stage5.fired_overrides:
        ovrng = by_id.get(ov.overriding_axiom_id)
        ovrdn = by_id.get(ov.overridden_axiom_id)
        s_a = _strength_or_default((ovrng or {}).get("strength"))
        s_b = _strength_or_default((ovrdn or {}).get("strength"))
        composed = _weakest_strength([s_a, s_b])

        natural = (
            f"The default rule {ov.overridden_axiom_id} is set aside in your "
            f"situation: the override {ov.overriding_axiom_id} fires."
        )
        reasoning = (
            f"R3 (override). {ov.overriding_axiom_id} overrides "
            f"{ov.overridden_axiom_id} when its condition holds: "
            f"\"{ov.condition_text}\". The condition is satisfied: "
            f"{ov.judge.reasoning}"
        )
        out.append(TheoremRecord(
            rule_id="R3",
            natural=natural,
            reasoning=reasoning,
            strength=composed,
            premises=[
                {"kind": "axiom", "id": ov.overriding_axiom_id,
                 "text": (ovrng or {}).get("frame") or
                          (ovrng or {}).get("natural","")},
                {"kind": "axiom", "id": ov.overridden_axiom_id,
                 "text": (ovrdn or {}).get("frame") or
                          (ovrdn or {}).get("natural","")},
            ],
        ))

    return out
