"""ADJUDICATOR agent — per-axiom tension/exception resolver.

Phase 6 of AGENT_SYSTEM_DESIGN.md. The Adjudicator's contract:

  * INPUT: ONE prescriptive focal axiom + a candidate set of axioms
    that might be exceptions / overrides / contradictions.
  * OUTPUT: zero or more `propose_edge` actions of type
    `overrides` or `contradicts`, each with a crisp `condition`
    string the consultation reasoner can read as a precondition.

WHY THIS IS A SEPARATE AGENT FROM THE LINKER: the Linker sees ALL
edge types and is biased toward `supports` / `equivalent` (the most
common cross-essay relationships). Tensions are rarer and demand a
different judgement: "is this candidate a CARVING-OUT condition or
just a related rule?" The Adjudicator's prompt focuses entirely on
that question and rejects candidates that are merely refinements.

CANDIDATE GENERATION:
  Three pools, deduped:
    1. semantic_neighbors of the focal axiom's natural text, biased
       toward axioms whose modality / scope suggests an exception
       (e.g. axioms with "unless", "except", "but if" in the natural).
    2. predicate_neighbors of the focal predicate (axioms making a
       similar prescriptive claim that may have a hidden carve-out).
    3. graph_neighbors of the focal axiom along `refines` / `supports`
       edges (depth=1) — adjacent axioms are the most likely place
       for exception material to be hiding.
  Then we filter to axioms NOT already linked to the focal by an
  `overrides` or `contradicts` edge (de-dup against existing tension
  partners — no point asking the LLM to re-propose what's there).
"""
from __future__ import annotations

import json
import re

from ..reason import db as reason_db
from . import coordinator as coord
from . import db as adb
from . import llm as agent_llm
from . import prompts
from . import toolkit as tk


_AGENT_ROLE = "adjudicator"

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_LOOSE_JSON = re.compile(r"\{[\s\S]*\}")


def _extract_json(text: str) -> dict | None:
    m = _JSON_BLOCK.search(text)
    raw = m.group(1) if m else None
    if raw is None:
        m2 = _LOOSE_JSON.search(text)
        raw = m2.group(0) if m2 else None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception:
        try:
            return json.loads(raw.rsplit("}", 1)[0] + "}")
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Candidate generation — same pattern as Linker but biased toward tension
# ---------------------------------------------------------------------------

_EXCEPTION_KEYWORDS = (
    "unless", "except", "but if", "however", "but only", "doesn't apply",
    "fails when", "breaks when", "exception", "carve-out", "edge case",
    "rarely", "almost never", "doesn't hold", "contradicts", "overrides",
)


def _existing_tension_partner_ids(axiom_id: str) -> set[str]:
    out: set[str] = set()
    for e in tk.find_tensions_for(axiom_id):
        other = (e["to_axiom_id"] if e["from_axiom_id"] == axiom_id
                  else e["from_axiom_id"])
        out.add(other)
    return out


def pick_candidates(focal: dict, *, k_semantic: int = 18,
                     k_predicate: int = 8, k_graph_seeds: int = 3,
                     final_cap: int = 18) -> list[dict]:
    focal_id = focal["id"]
    by_id: dict[str, dict] = {}
    rank: dict[str, float] = {}

    sem = tk.semantic_neighbors(
        text=f"{focal.get('predicate','')}: {focal.get('natural','')}".strip(),
        k=k_semantic, exclude_axiom_ids=[focal_id],
    )
    for i, ax in enumerate(sem):
        aid = ax["id"]
        score = float(ax.get("cosine", 0.0)) + 0.05 * max(0, 10 - i) / 10.0
        # Bias UP candidates whose natural text contains exception
        # keywords — those are a priori more likely to be tensions.
        nat = (ax.get("natural") or "").lower()
        if any(k in nat for k in _EXCEPTION_KEYWORDS):
            score += 0.10
        by_id[aid] = {**ax, "signals": ["semantic"]}
        rank[aid] = max(rank.get(aid, -1), score)

    pred = tk.predicate_neighbors(
        predicate=focal.get("predicate") or "", k=k_predicate,
    )
    for ax in pred:
        if ax["id"] == focal_id:
            continue
        aid = ax["id"]
        score = 0.55
        if aid in by_id:
            by_id[aid]["signals"].append("predicate")
        else:
            by_id[aid] = {**ax, "signals": ["predicate"]}
        rank[aid] = max(rank.get(aid, -1), score)

    # Graph expansion along refines / supports — the structural
    # neighbourhood where exceptions tend to hide.
    seeds = [s["id"] for s in sem[:k_graph_seeds]]
    for seed_id in seeds:
        for hop in tk.graph_neighbors(
            axiom_id=seed_id, edge_types=["refines", "supports"],
            depth=1, limit=8,
        ):
            ax = hop.get("axiom") or {}
            aid = ax.get("id")
            if not aid or aid == focal_id:
                continue
            score = 0.50
            if aid in by_id:
                by_id[aid]["signals"].append("graph")
            else:
                by_id[aid] = {**ax, "signals": ["graph"],
                                "via_edge": hop.get("via_edge")}
            rank[aid] = max(rank.get(aid, -1), score)

    # Drop candidates already linked by overrides / contradicts.
    drop = _existing_tension_partner_ids(focal_id)
    for aid in list(by_id):
        if aid in drop:
            del by_id[aid]
            rank.pop(aid, None)

    ranked = sorted(by_id.values(),
                     key=lambda a: (-rank.get(a["id"], 0.0), a["id"]))
    return ranked[:final_cap]


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _format_candidate(ax: dict) -> str:
    sig = ",".join(sorted(set(ax.get("signals") or [])))
    score = ax.get("cosine")
    score_tag = f"  [cos={score:.2f}]" if isinstance(score, float) else ""
    return (
        f"- {ax['id']}  predicate={ax['predicate']}  "
        f"strength={ax['strength']}  modality={ax.get('modality','default')}  "
        f"signals={sig}{score_tag}\n"
        f"    essay:    {ax['essay_slug']}#p{ax['paragraph_idx']}\n"
        f"    natural:  {ax['natural']}\n"
        f"    verbatim: \"{(ax.get('verbatim') or '')[:300]}\""
    )


def _build_user(focal: dict, candidates: list[dict]) -> str:
    if not candidates:
        cand_block = ("(no tension candidates surfaced — "
                       "respond with an empty edges list)")
    else:
        cand_block = "\n\n".join(_format_candidate(c) for c in candidates)
    return f"""FOCAL AXIOM (the prescriptive rule we're looking for exceptions to):
  id:        {focal['id']}
  predicate: {focal['predicate']}
  strength:  {focal['strength']}
  modality:  {focal.get('modality','default')}
  scope:     {focal.get('scope','generic')}
  essay:     {focal['essay_slug']}#p{focal['paragraph_idx']}
  natural:   {focal['natural']}
  verbatim:  "{focal.get('verbatim','')}"

══════════════════════════════════════════════════════════════════════
TENSION CANDIDATES (top {len(candidates)} by combined cosine + predicate
+ graph signals; already de-duped against existing override/contradicts
partners).
══════════════════════════════════════════════════════════════════════
{cand_block}

──────────────────────────────────────────────────────────────────────
For each candidate that is a REAL exception (a CONDITION C under which
the focal rule does NOT apply) or a REAL contradiction, emit an edge.
Otherwise emit an empty `edges` list — silence is much better than
noise here. The condition string MUST be short and predicate-style;
the consultation reasoner will use it as a precondition check.

Both `from_axiom_id` and `to_axiom_id` MUST come from the focal id
({focal['id']}) and the candidate ids above."""


# ---------------------------------------------------------------------------
# Single-axiom runner
# ---------------------------------------------------------------------------

async def adjudicate_axiom(*, session_id: str, focal_axiom: dict,
                             auto_apply: bool, stream: bool = False,
                             candidate_cap: int = 18) -> dict:
    candidates = pick_candidates(focal_axiom, final_cap=candidate_cap)
    adb.emit_event(
        session_id=session_id,
        type="adjudicator_axiom_started",
        payload={"axiom_id": focal_axiom["id"],
                  "n_candidates": len(candidates),
                  "candidate_ids": [c["id"] for c in candidates]},
        agent_role=_AGENT_ROLE,
    )

    if not candidates:
        adb.emit_event(
            session_id=session_id,
            type="adjudicator_axiom_done",
            payload={"axiom_id": focal_axiom["id"],
                      "applied_edges": [], "rejected": [],
                      "n_candidates": 0,
                      "skip_reason": "no candidates"},
            agent_role=_AGENT_ROLE,
        )
        adb.increment_session_counters(session_id, steps=1)
        return {"axiom_id": focal_axiom["id"], "applied_edges": [],
                "rejected": [], "decision": "no_candidates",
                "n_candidates": 0,
                "llm": {"input_tokens": 0, "output_tokens": 0,
                          "cost_cents": 0, "elapsed_ms": 0}}

    user_prompt = _build_user(focal_axiom, candidates)

    async def _on_delta(delta: str) -> None:
        adb.emit_event(
            session_id=session_id,
            type="adjudicator_thought_delta",
            payload={"axiom_id": focal_axiom["id"], "text": delta},
            agent_role=_AGENT_ROLE,
        )

    res = await agent_llm.call_llm(
        system=prompts.ADJUDICATOR_SYS,
        user=user_prompt,
        session_id=session_id,
        agent_role=_AGENT_ROLE,
        on_delta=_on_delta if stream else None,
        label=f"adjudicator/{focal_axiom['id']}",
        max_tokens=3_000,
    )

    parsed = _extract_json(res.text)
    if not parsed:
        adb.emit_event(
            session_id=session_id, type="adjudicator_parse_error",
            payload={"axiom_id": focal_axiom["id"],
                      "raw_chars": len(res.text)},
            agent_role=_AGENT_ROLE,
        )
        return {"axiom_id": focal_axiom["id"], "applied_edges": [],
                "rejected": [{"type": "propose_edge",
                                "invariant": "adjudicator.parse_error",
                                "notes": f"raw_chars={len(res.text)}"}],
                "decision": "parse_error",
                "n_candidates": len(candidates),
                "llm": _llm_dict(res)}

    valid_ids = {c["id"] for c in candidates} | {focal_axiom["id"]}
    applied: list[dict] = []
    rejected: list[dict] = []
    for e in parsed.get("edges") or []:
        et = (e.get("type") or "").strip()
        if et not in {"overrides", "contradicts"}:
            rejected.append({"type": "propose_edge",
                              "invariant": "adjudicator.bad_edge_type",
                              "notes": f"type={et!r}"})
            continue
        from_id = (e.get("from_axiom_id") or "").strip()
        to_id = (e.get("to_axiom_id") or "").strip()
        if from_id not in valid_ids or to_id not in valid_ids:
            rejected.append({"type": "propose_edge",
                              "invariant": "adjudicator.ref_off_candidate_set",
                              "notes": f"from={from_id!r} to={to_id!r}"})
            continue
        if from_id == to_id:
            rejected.append({"type": "propose_edge",
                              "invariant": "adjudicator.self_loop",
                              "notes": f"both={from_id}"})
            continue
        if et == "overrides" and not (e.get("condition") or "").strip():
            # Without a condition, an override is just a contradiction
            # without the carve-out — strict mode rejects it.
            rejected.append({"type": "propose_edge",
                              "invariant": "adjudicator.override_no_condition",
                              "notes": "condition is required for overrides"})
            continue
        edge_payload = {
            "from_axiom_id": from_id,
            "to_axiom_id": to_id,
            "type": et,
            "natural": (e.get("natural") or "")[:500],
            "condition": (e.get("condition") or "")[:300],
            "strength": "usual",
            "extractor_reason": (e.get("extractor_reason") or "")[:1000],
            "evidence_focal": (e.get("evidence_focal") or "")[:300],
            "evidence_candidate": (e.get("evidence_candidate") or "")[:300],
            "adjudicator_origin": True,
        }
        action = coord.propose(
            session_id=session_id, agent_role=_AGENT_ROLE,
            type="propose_edge", payload=edge_payload,
            reason=(e.get("extractor_reason") or "")[:1000],
            auto_apply=auto_apply,
        )
        if action["status"] in {"applied", "auto_applied"} and \
           action.get("applied_edge_id"):
            applied.append({
                "id": action["applied_edge_id"],
                "action_id": action["id"],
                "type": et,
                "from_axiom_id": from_id,
                "to_axiom_id": to_id,
                "condition": edge_payload["condition"],
                "evidence_focal": edge_payload["evidence_focal"],
                "evidence_candidate": edge_payload["evidence_candidate"],
            })
        elif action["status"] == "rejected":
            rejected.append({"action_id": action["id"],
                              "type": "propose_edge",
                              "invariant": action.get("rejection_invariant"),
                              "notes": action.get("notes")})

    summary = {
        "axiom_id": focal_axiom["id"],
        "decision": "adjudicated",
        "applied_edges": applied,
        "rejected": rejected,
        "n_candidates": len(candidates),
        "thinking": (parsed.get("thinking") or "")[:1000],
        "raw_response_chars": len(res.text),
        "llm": _llm_dict(res),
    }
    adb.emit_event(session_id=session_id, type="adjudicator_axiom_done",
                    payload=summary, agent_role=_AGENT_ROLE)
    adb.increment_session_counters(session_id, steps=1)
    return summary


# ---------------------------------------------------------------------------
# Batch runner — iterates over prescriptive-without-tension candidates
# ---------------------------------------------------------------------------

async def run_adjudicate_axioms(*, session_id: str, axiom_ids: list[str],
                                  auto_apply: bool, stream: bool = False,
                                  candidate_cap: int = 18) -> dict:
    n_applied = 0
    n_rejected = 0
    n_no_candidates = 0
    n_parse_errors = 0
    per_axiom: list[dict] = []
    for aid in axiom_ids:
        focal = reason_db.get_axiom(aid)
        if not focal:
            adb.emit_event(session_id=session_id,
                            type="adjudicator_axiom_missing",
                            payload={"axiom_id": aid},
                            agent_role=_AGENT_ROLE)
            continue
        try:
            per = await adjudicate_axiom(
                session_id=session_id, focal_axiom=focal,
                auto_apply=auto_apply, stream=stream,
                candidate_cap=candidate_cap,
            )
        except Exception as exc:
            adb.emit_event(session_id=session_id,
                            type="adjudicator_axiom_error",
                            payload={"axiom_id": aid, "error": str(exc)},
                            agent_role=_AGENT_ROLE)
            per_axiom.append({"axiom_id": aid, "decision": "error",
                                "error": str(exc)})
            continue
        per_axiom.append(per)
        n_applied += len(per.get("applied_edges", []))
        n_rejected += len(per.get("rejected", []))
        if per.get("decision") == "no_candidates":
            n_no_candidates += 1
        elif per.get("decision") == "parse_error":
            n_parse_errors += 1

    return {
        "n_axioms": len(axiom_ids),
        "n_axioms_no_candidates": n_no_candidates,
        "n_axioms_parse_errors": n_parse_errors,
        "n_edges_applied": n_applied,
        "n_rejected": n_rejected,
        "per_axiom": per_axiom,
    }


def _llm_dict(res: agent_llm.LLMResult) -> dict:
    return {"input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_cents": res.cost_cents,
            "elapsed_ms": res.elapsed_ms}
