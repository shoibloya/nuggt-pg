"""Consultation Stage 2: concept-aware axiom retriever.

Given the planner's output (selected concepts + bridge concepts +
query type), pull the axioms that go in front of the reasoner.

Pipeline:
  1. Resolve each selected concept to its members (with confidence).
  2. For PRIMARY concepts: include all members with confidence ≥ 0.85
     (concept representatives) and members 0.60-0.85 if the concept
     is in the top-3 selected.
  3. For BRIDGE concepts: include only confidence ≥ 0.85 members
     (representatives only — bridges are diversification, not depth).
  4. SOURCE-DIVERSITY CAP within each concept: at most 50% of a
     concept's contributed axioms can come from a single essay. This
     is the WITHIN-CONCEPT cap. We do NOT impose a global per-essay
     cap — concept selection is the primary diversity mechanism.
  5. IMPORTANCE BOOST: rank within each concept by axiom importance
     (computed from in-degree of refines/implies edges) so pivotal
     axioms beat peripheral ones when capacity is tight.
  6. DEFEASIBILITY-AWARE EXPANSION: for every selected axiom, force-
     include axioms it has an `overrides` or `contradicts` edge to.
     Without this, the reasoner can't apply R3 (override) or R6
     (contradiction surfacing) — so we always pull the partner.
  7. FALLBACK: if planner returned no selected concepts (catalogue
     empty or no fit), call the legacy `_two_stage_retrieve` so the
     loop never returns nothing.

Returns the same shape as the legacy retriever:
    (list[(axiom, query_cosine_score)], debug_info_dict)

The debug_info_dict is a superset of the legacy one and adds:
    selected_concept_ids, bridge_concept_ids, query_type,
    contributions_by_concept (concept_id -> [axiom_ids]),
    defeasibility_added (count), importance_boost (count).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Callable

from ... import embeddings as emb
from .. import db as base_db
from . import db as cdb
from . import planner as cplanner


# Soft cap on within-concept axiom contributions per essay slug.
# 50% mirrors the legacy retriever's per-essay fraction, but applied
# WITHIN a concept rather than globally — which is what the design
# calls for (concept selection is the primary diversity mechanism).
WITHIN_CONCEPT_PER_ESSAY_FRACTION = 0.5

# Per-concept axiom budget. PRIMARY concepts get the full budget,
# bridge concepts get a fraction. Sized so 6 primary + 3 bridge
# concepts × ~5 axioms each ≈ 30-45 axioms in the prompt — same
# ballpark as the legacy TOP_K_AXIOMS=30.
PRIMARY_PER_CONCEPT_BUDGET = 6
BRIDGE_PER_CONCEPT_BUDGET = 3

# Confidence cutoffs (curator-rule #4).
HIGH_CONFIDENCE = 0.85
MID_CONFIDENCE = 0.60

# Importance boost weights (used to break ties within a concept).
_IMPORTANCE_WEIGHT = {
    "pivotal": 1.0,
    "strong":  0.7,
    "useful":  0.4,
    "peripheral": 0.1,
}


def _axiom_embed_text(a: dict) -> str:
    return f"{a.get('predicate','')}: {a.get('natural','')}".strip()


# ---------------------------------------------------------------------------
# Importance computation (cached per call)
# ---------------------------------------------------------------------------

def compute_axiom_importance(edges: list[dict]) -> dict[str, float]:
    """Importance ≈ how load-bearing an axiom is in the deductive graph.

    Computed as in-degree of the axiom on `refines` / `implies` edges
    — i.e. how many axioms point AT it via these structural edges.
    `supports` is excluded because it's the residual catch-all.
    `equivalent` is excluded because it's a paraphrase relation (not
    load-bearing). `overrides` and `contradicts` are excluded because
    being on the receiving end of those reduces, not increases, an
    axiom's stand-alone authority.

    Normalised to [0, 1] by the corpus max so the score is comparable
    across runs.
    """
    in_degree: Counter[str] = Counter()
    for e in edges:
        if e.get("type") in ("refines", "implies"):
            t = e.get("to_axiom_id")
            if t:
                in_degree[t] += 1
    if not in_degree:
        return {}
    mx = max(in_degree.values())
    return {aid: n / mx for aid, n in in_degree.items()}


# ---------------------------------------------------------------------------
# Membership-aware axiom selection per concept
# ---------------------------------------------------------------------------

def _members_for_retrieval(concept_id: str, *, allow_mid_confidence: bool,
                            ) -> list[dict]:
    """Return memberships eligible for retrieval given the cutoff rules:
      * High-confidence (≥ 0.85): always eligible.
      * Mid-confidence (0.60-0.85): eligible only when allow_mid_confidence.
      * Low (< 0.60): never eligible (they exist as audit-only data).
    """
    members = cdb.list_memberships_for_concept(concept_id)
    out: list[dict] = []
    for m in members:
        c = float(m["confidence"])
        if c >= HIGH_CONFIDENCE:
            out.append(m)
        elif allow_mid_confidence and c >= MID_CONFIDENCE:
            out.append(m)
    return out


def _within_concept_cap(member_count: int) -> int:
    """Per-essay cap inside a concept's contributions."""
    return max(1, int(round(member_count * WITHIN_CONCEPT_PER_ESSAY_FRACTION)))


def _select_axioms_for_concept(
    *,
    concept_id: str,
    is_primary: bool,
    rank_in_selection: int,
    axioms_by_id: dict[str, dict],
    importance: dict[str, float],
    cos_to_query: dict[str, float],
    budget: int,
    seen_axiom_ids: set[str],
) -> tuple[list[str], dict[str, float]]:
    """Pick up to `budget` axioms from one concept.

    Score = 0.55 * cosine(query, axiom) + 0.30 * confidence + 0.15 * importance.
    Tie-break by axiom_id for determinism. Within-concept per-essay cap
    is applied as a soft cap (relaxed if it would leave the budget
    underfilled).
    """
    members = _members_for_retrieval(
        concept_id,
        allow_mid_confidence=(is_primary and rank_in_selection < 3),
    )
    if not members:
        return [], {}

    # Score each member.
    scored: list[tuple[float, dict]] = []
    for m in members:
        aid = m["axiom_id"]
        if aid not in axioms_by_id:
            continue
        a = axioms_by_id[aid]
        cos = float(cos_to_query.get(aid, 0.0))
        conf = float(m["confidence"])
        imp_label = "useful"
        # Importance comes from the axiom-edge in-degree map (purely
        # structural, computed once per turn).
        imp = float(importance.get(aid, 0.0))
        score = 0.55 * cos + 0.30 * conf + 0.15 * imp
        scored.append((score, m))
    scored.sort(key=lambda t: (-t[0], t[1]["axiom_id"]))

    cap = _within_concept_cap(len(scored))
    chosen: list[str] = []
    score_by_id: dict[str, float] = {}
    essay_count: Counter[str] = Counter()

    for score, m in scored:
        if len(chosen) >= budget:
            break
        aid = m["axiom_id"]
        if aid in seen_axiom_ids:
            continue
        a = axioms_by_id[aid]
        essay = a.get("essay_slug") or "_unknown"
        if essay_count[essay] >= cap:
            # Skip on the first pass — we'll relax the cap below if the
            # budget is still underfilled.
            continue
        chosen.append(aid)
        score_by_id[aid] = score
        essay_count[essay] += 1

    if len(chosen) < budget:
        # Relax the cap: fill the remaining budget from leftover scored
        # members ignoring per-essay limits.
        for score, m in scored:
            if len(chosen) >= budget:
                break
            aid = m["axiom_id"]
            if aid in chosen or aid in seen_axiom_ids:
                continue
            chosen.append(aid)
            score_by_id[aid] = score

    return chosen, score_by_id


# ---------------------------------------------------------------------------
# Defeasibility-aware expansion
# ---------------------------------------------------------------------------

def _expand_defeasibility_partners(selected: set[str], edges: list[dict],
                                     *, axioms_by_id: dict[str, dict],
                                     ) -> tuple[set[str], list[str]]:
    """For every selected axiom, force-include any axiom it has an
    `overrides` or `contradicts` edge with — in either direction. The
    reasoner needs both ends of these edges to apply R3/R6.
    """
    added: list[str] = []
    for e in edges:
        if e.get("status") != "approved":
            continue
        if e.get("type") not in ("overrides", "contradicts"):
            continue
        f, t = e.get("from_axiom_id"), e.get("to_axiom_id")
        if f in selected and t not in selected and t in axioms_by_id:
            selected.add(t); added.append(t)
        elif t in selected and f not in selected and f in axioms_by_id:
            selected.add(f); added.append(f)
    return selected, added


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

async def concept_aware_retrieve(
    *,
    user_message: str,
    history: list[dict],
    axioms: list[dict],
    edges: list[dict],
    fallback: Callable[[], tuple[list[tuple[dict, float]], dict]],
) -> tuple[list[tuple[dict, float]], dict]:
    """Run Stages 1 + 2.

    `fallback` is the legacy flat-cosine / MMR retriever. We invoke it
    when the concept catalogue is empty or the planner says no fit. The
    fallback is responsible for its own debug payload.
    """
    debug: dict[str, Any] = {
        "selected_concept_ids": [],
        "bridge_concept_ids": [],
        "query_type": "uncategorized",
        "contributions_by_concept": {},
        "defeasibility_added": 0,
        "fallback_reason": None,
    }

    concepts = cdb.list_concepts(limit=2000)
    concept_edges = cdb.list_concept_edges(limit=10_000)
    if not concepts:
        debug["fallback_reason"] = "concept_catalogue_empty"
        out, fdbg = fallback()
        return out, {**debug, **fdbg}

    plan = await cplanner.plan_retrieval(
        user_message=user_message, history=history,
        concepts=concepts, concept_edges=concept_edges,
    )
    debug["query_type"] = plan["query_type"]
    debug["selected_concept_ids"] = list(plan["selected_concept_ids"])
    debug["bridge_concept_ids"] = list(plan["bridge_concept_ids"])
    debug["planner_rationale"] = plan.get("rationale", "")
    debug["planner_fallback"] = bool(plan.get("fallback"))

    if plan.get("fallback") or not plan["selected_concept_ids"]:
        debug["fallback_reason"] = "planner_no_concepts"
        out, fdbg = fallback()
        return out, {**debug, **fdbg}

    # Embed the corpus once for cosine scoring (cache-warm).
    axioms_by_id = {a["id"]: a for a in axioms}
    try:
        all_texts = [user_message] + [_axiom_embed_text(a) for a in axioms]
        vecs = emb.embed_batch(all_texts)
        q_vec = vecs[0]
        cos_to_query = {axioms[i]["id"]: emb.cosine(q_vec, vecs[i + 1])
                         for i in range(len(axioms))}
    except Exception:
        # Embedding outage — fall back to the legacy retriever which
        # also handles the same outage gracefully (returns flat order).
        debug["fallback_reason"] = "embedding_outage"
        out, fdbg = fallback()
        return out, {**debug, **fdbg}

    importance = compute_axiom_importance(edges)

    # Selected concepts.
    selected_axioms: list[str] = []
    score_by_id: dict[str, float] = {}
    contributions: dict[str, list[str]] = {}
    seen: set[str] = set()

    for rank, cid in enumerate(plan["selected_concept_ids"]):
        chosen, scores = _select_axioms_for_concept(
            concept_id=cid, is_primary=True, rank_in_selection=rank,
            axioms_by_id=axioms_by_id, importance=importance,
            cos_to_query=cos_to_query,
            budget=PRIMARY_PER_CONCEPT_BUDGET,
            seen_axiom_ids=seen,
        )
        if chosen:
            contributions[cid] = chosen
            for aid in chosen:
                if aid not in seen:
                    selected_axioms.append(aid)
                    seen.add(aid)
                    score_by_id[aid] = scores[aid]

    # Bridge concepts (high-confidence members only).
    for cid in plan["bridge_concept_ids"]:
        chosen, scores = _select_axioms_for_concept(
            concept_id=cid, is_primary=False, rank_in_selection=0,
            axioms_by_id=axioms_by_id, importance=importance,
            cos_to_query=cos_to_query,
            budget=BRIDGE_PER_CONCEPT_BUDGET,
            seen_axiom_ids=seen,
        )
        if chosen:
            contributions[cid] = chosen
            for aid in chosen:
                if aid not in seen:
                    selected_axioms.append(aid)
                    seen.add(aid)
                    score_by_id[aid] = scores[aid]

    # Defeasibility expansion.
    selected_set, def_added = _expand_defeasibility_partners(
        set(selected_axioms), edges, axioms_by_id=axioms_by_id,
    )
    debug["defeasibility_added"] = len(def_added)
    for aid in def_added:
        if aid not in selected_axioms:
            selected_axioms.append(aid)
            score_by_id[aid] = 0.55 * float(cos_to_query.get(aid, 0.0))

    debug["contributions_by_concept"] = contributions
    debug["n_selected"] = len(selected_axioms)
    debug["n_concept_contributed"] = sum(len(v) for v in contributions.values())

    # Order final selection by per-axiom score descending so the prompt
    # foregrounds the most relevant axioms (loop format helpers honour
    # this order).
    selected_axioms.sort(key=lambda aid: -float(score_by_id.get(aid, 0.0)))

    # Safety floor: if concept routing returned absurdly few axioms
    # (< 5), we still want enough material for the reasoner to compose.
    # Top up from cosine until we hit the legacy floor. This is the
    # same kind of "graceful when sparse" behaviour the legacy
    # retriever applies.
    SAFETY_FLOOR = 8
    if len(selected_axioms) < SAFETY_FLOOR:
        for aid, _ in sorted(cos_to_query.items(),
                              key=lambda kv: -kv[1]):
            if aid in seen:
                continue
            selected_axioms.append(aid)
            score_by_id[aid] = float(cos_to_query[aid])
            seen.add(aid)
            if len(selected_axioms) >= SAFETY_FLOOR:
                break
        debug["safety_floor_used"] = True
    else:
        debug["safety_floor_used"] = False

    out = [(axioms_by_id[aid], float(cos_to_query.get(aid, 0.0)))
            for aid in selected_axioms if aid in axioms_by_id]
    return out, debug
