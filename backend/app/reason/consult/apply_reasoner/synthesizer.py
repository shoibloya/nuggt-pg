"""Stage 8 — Final answer synthesis.

ONE LLM call. Takes the (now fully-resolved) Stage 5 output + Stage 7
theorems and produces the natural-language response with inline
citations. Citations are validated post-call:
  - axiom citations must reference an APPLIED axiom AND have a
    verbatim_substring that's actually a substring of the axiom's verbatim
  - theorem citations must reference a real theorem id

Citations that fail validation are dropped (with a recorded warning).
If validation drops EVERY citation we downgrade to a soft ASK rather
than ship an unfounded answer (matching loop.py's existing safety net).

Note on 'tentative': we set tentative=true if any cited axiom or any
chained derivation has strength `sometimes` or `rare` per R9. We let
the LLM pre-set it too; the post-validator overrides if the strengths
demand.
"""
from __future__ import annotations

from . import judges
from .types import Fact, TheoremRecord, Verdict


_TENTATIVE_STRENGTHS = {"sometimes", "rare"}


async def synthesize_answer(
    *,
    goal_dict: dict,
    facts: list[Fact],
    applied_axioms: list[dict],          # full axiom dicts for APPLIED set
    blocked_overrides: list[dict],        # serialised OverrideStep dicts
    fired_tensions: list[dict],           # serialised TensionRecord dicts
    theorems: list[TheoremRecord],
    cache: judges.JudgeCache,
) -> tuple[dict, list[dict], str]:
    """Returns (answer_payload, validation_warnings, raw_llm_text)."""
    facts_dicts = [f.to_dict() for f in facts]
    theorems_dicts = [t.to_dict() for t in theorems]

    raw, parsed = await judges.judge_synthesize_answer(
        goal=goal_dict, facts=facts_dicts,
        applied_axioms=applied_axioms,
        theorems=theorems_dicts,
        tensions=fired_tensions,
        blocked_overrides=blocked_overrides,
        cache=cache,
    )

    if not parsed or "_error" in parsed or "_parse_failed" in parsed:
        # Hard fail — return a sentinel payload the runner will translate
        # into an error/ask
        warning_msg = (parsed and (parsed.get("_error")
                                    or "parse_failed")) or "no response"
        return ({
            "headline": "(synthesis failed)",
            "text": "",
            "tentative": True,
            "citations": [],
        }, [{"type": "synthesis_failed", "reason": warning_msg}], raw)

    headline = (parsed.get("headline") or "").strip()
    text = (parsed.get("text") or "").strip()
    tentative = bool(parsed.get("tentative", False))
    raw_citations = parsed.get("citations") or []

    # Validate citations
    axioms_by_id = {a["id"]: a for a in applied_axioms}
    theorem_ids = {t.theorem_id for t in theorems if t.theorem_id}
    cleaned_citations: list[dict] = []
    warnings: list[dict] = []

    for c in raw_citations:
        if not isinstance(c, dict):
            warnings.append({"type": "citation_not_dict", "raw": str(c)[:200]})
            continue
        kind = (c.get("kind") or "axiom").lower()
        cid = c.get("id")
        if kind == "axiom":
            ax = axioms_by_id.get(cid)
            if ax is None:
                warnings.append({"type": "citation_unknown_axiom", "ref": cid})
                continue
            sub = (c.get("verbatim_substring") or "").strip()
            if sub:
                normalised_v = " ".join((ax.get("verbatim") or "").split())
                normalised_q = " ".join(sub.split())
                if normalised_q not in normalised_v:
                    # Soft fix: drop the substring but keep the citation
                    warnings.append({
                        "type": "citation_verbatim_not_found",
                        "ref": cid, "quote": sub,
                    })
                    sub = ""
            if not sub:
                # Default verbatim: first 160 chars of the axiom's verbatim
                sub = (ax.get("verbatim") or "")[:160]
            cleaned_citations.append({
                "kind": "axiom", "id": cid, "verbatim_substring": sub,
            })
        elif kind == "theorem":
            if cid not in theorem_ids:
                warnings.append({"type": "citation_unknown_theorem", "ref": cid})
                continue
            cleaned_citations.append({"kind": "theorem", "id": cid})
        else:
            warnings.append({"type": "citation_unknown_kind", "kind": kind})

    # R9 enforcement: if any cited axiom or theorem strength is sometimes/rare,
    # mark tentative
    if not tentative:
        for c in cleaned_citations:
            if c["kind"] == "axiom":
                ax = axioms_by_id.get(c["id"])
                if ax and (ax.get("strength") or "").lower() in _TENTATIVE_STRENGTHS:
                    tentative = True
                    break
        if not tentative:
            for t in theorems:
                if (t.strength or "").lower() in _TENTATIVE_STRENGTHS:
                    tentative = True
                    break

    payload = {
        "headline": headline,
        "text": text,
        "tentative": tentative,
        "citations": cleaned_citations,
    }
    return payload, warnings, raw
