"""Stage 3 + 4 — Retrieval and candidate graph expansion.

Stage 3 (retrieval): we REUSE the existing two-stage retriever from
`consult.loop` so the apply mode and the default mode see the same
seeds for fair comparison. The function `loop._retrieve` already does
cosine + MMR + graph walk + per-essay cap.

Stage 4 (graph expansion for evaluation): we build a richer 1-hop
candidate set per the apply-reasoner contract:
   * keep `overrides` edges (both directions, full chain — see overrides.py)
   * keep `contradicts` edges (both directions)
   * keep `refines` edges (both directions, 1 hop)
   * keep `implies` edges (outgoing, 1 hop)
   * collapse `equivalent` neighbours into the original (de-dup)
   * DROP `supports` (filler per the design doc)

The graph expansion is purely deterministic — no LLM. Output is a
candidate axiom list (deduplicated, ordered: seeds first, then their
neighbours by edge-type priority) plus an edge-by-axiom index used
in Stage 5 to fetch overrides / contradicts / refines / implies for
each axiom in O(1).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable


# Edge types we keep in the apply reasoner's evaluation context.
_KEEP_EDGE_TYPES = {"overrides", "contradicts", "refines", "implies",
                     "equivalent"}

# Drop this — it's mostly amplification noise and bloats context.
_DROP_EDGE_TYPES = {"supports"}


def expand_candidates(
    *,
    seed_axioms: list[dict],
    all_axioms_by_id: dict[str, dict],
    all_edges: list[dict],
    max_candidates: int = 60,
) -> tuple[list[dict], dict[str, list[dict]], list[dict]]:
    """Expand seeds into the apply-reasoner candidate set.

    Returns:
      candidates: list of axiom dicts (seeds first, then 1-hop neighbours)
      edges_by_axiom: dict axiom_id -> list of edges relevant to that axiom
                      (only the kept edge types, both incoming + outgoing)
      kept_edges: deduplicated list of all edges that touch a candidate
    """
    seed_ids = [s["id"] for s in seed_axioms]
    seed_id_set = set(seed_ids)

    # 1) Index all kept edges by axiom (both endpoints)
    edge_by_endpoint: dict[str, list[dict]] = defaultdict(list)
    for e in all_edges:
        et = e.get("type")
        if et in _DROP_EDGE_TYPES:
            continue
        if et not in _KEEP_EDGE_TYPES:
            continue
        f, t = e.get("from_axiom_id"), e.get("to_axiom_id")
        if not f or not t:
            continue
        edge_by_endpoint[f].append(e)
        edge_by_endpoint[t].append(e)

    # 2) Collect 1-hop neighbour ids by walking from seeds
    neighbour_ids: list[str] = []
    seen_for_neighbour = set(seed_id_set)
    for sid in seed_ids:
        for e in edge_by_endpoint.get(sid, []):
            other = e["to_axiom_id"] if e["from_axiom_id"] == sid else e["from_axiom_id"]
            if other in seen_for_neighbour:
                continue
            if other not in all_axioms_by_id:
                continue
            seen_for_neighbour.add(other)
            neighbour_ids.append(other)

    # 3) Equivalent collapse — if A is equivalent to B and both are in the
    #    candidate set, keep the seed (or the alphabetically lower id when
    #    neither is a seed) and drop the other. Edges to the dropped one
    #    re-route to the keeper.
    equiv_map: dict[str, str] = {}
    for e in all_edges:
        if e.get("type") != "equivalent":
            continue
        f, t = e.get("from_axiom_id"), e.get("to_axiom_id")
        if not f or not t:
            continue
        # Resolve current canonical for both
        cf = _canonical(equiv_map, f)
        ct = _canonical(equiv_map, t)
        if cf == ct:
            continue
        # Prefer to keep a seed
        if cf in seed_id_set and ct not in seed_id_set:
            equiv_map[ct] = cf
        elif ct in seed_id_set and cf not in seed_id_set:
            equiv_map[cf] = ct
        else:
            # Neither / both seeds — keep alphabetically lower
            keep, drop = sorted([cf, ct])
            equiv_map[drop] = keep

    def _resolve(aid: str) -> str:
        return _canonical(equiv_map, aid)

    # 4) Build the deduplicated candidate list (seeds first, then neighbours)
    candidate_id_order: list[str] = []
    seen = set()
    for sid in seed_ids:
        rsid = _resolve(sid)
        if rsid in seen:
            continue
        if rsid not in all_axioms_by_id:
            continue
        seen.add(rsid)
        candidate_id_order.append(rsid)
    for nid in neighbour_ids:
        rnid = _resolve(nid)
        if rnid in seen:
            continue
        if rnid not in all_axioms_by_id:
            continue
        seen.add(rnid)
        candidate_id_order.append(rnid)
        if len(candidate_id_order) >= max_candidates:
            break

    candidates = [all_axioms_by_id[aid] for aid in candidate_id_order]

    # 5) Build edges_by_axiom for the evaluator: re-route via equiv_map and
    #    deduplicate.
    edges_by_axiom: dict[str, list[dict]] = defaultdict(list)
    seen_edge_ids: set[str] = set()
    kept_edges: list[dict] = []
    for aid in candidate_id_order:
        # Look at edges for both this axiom AND any axioms collapsed into it
        equiv_sources = [k for k, v in equiv_map.items() if v == aid] + [aid]
        seen_for_axiom: set[str] = set()
        for src in equiv_sources:
            for e in edge_by_endpoint.get(src, []):
                # Re-route endpoints via equiv map
                f, t = _resolve(e["from_axiom_id"]), _resolve(e["to_axiom_id"])
                if f == t:
                    continue   # self-loop after collapse — skip
                eid = e["id"]
                if eid in seen_for_axiom:
                    continue
                seen_for_axiom.add(eid)
                edges_by_axiom[aid].append(e)
                if eid not in seen_edge_ids:
                    seen_edge_ids.add(eid)
                    kept_edges.append(e)

    return candidates, dict(edges_by_axiom), kept_edges


def _canonical(equiv_map: dict[str, str], aid: str) -> str:
    """Path-compressed lookup of the canonical id for an axiom."""
    seen: list[str] = []
    cur = aid
    while cur in equiv_map and equiv_map[cur] != cur:
        seen.append(cur)
        cur = equiv_map[cur]
    for s in seen:
        equiv_map[s] = cur
    return cur


# ---------------------------------------------------------------------------
# Edge-type slicers used by Stage 5
# ---------------------------------------------------------------------------

def overrides_targeting(axiom_id: str,
                         edges_by_axiom: dict[str, list[dict]]) -> list[dict]:
    """Edges where THIS axiom is the OVERRIDDEN one
    (i.e. another axiom points at it via type='overrides')."""
    return [e for e in edges_by_axiom.get(axiom_id, [])
            if e.get("type") == "overrides"
            and e.get("to_axiom_id") == axiom_id]


def contradicts_involving(axiom_id: str,
                            edges_by_axiom: dict[str, list[dict]]) -> list[dict]:
    return [e for e in edges_by_axiom.get(axiom_id, [])
            if e.get("type") == "contradicts"]


def refines_where_parent(axiom_id: str,
                          edges_by_axiom: dict[str, list[dict]]) -> list[dict]:
    """Edges where THIS axiom is the PARENT (more general) — i.e. a refines
    edge from a child INTO this axiom (`refines` is read as "child refines
    parent" → from=child, to=parent in our schema based on Reader output)."""
    # Schema convention from inference_rules.py edge type:
    #   'refines': "A is a more specific case of B"
    # In edges, by convention: from=A (specific), to=B (general). So this
    # axiom is the parent when it's the `to` end.
    return [e for e in edges_by_axiom.get(axiom_id, [])
            if e.get("type") == "refines"
            and e.get("to_axiom_id") == axiom_id]


def implies_outgoing(axiom_id: str,
                      edges_by_axiom: dict[str, list[dict]]) -> list[dict]:
    """Edges where THIS axiom IMPLIES another — for forward chaining."""
    return [e for e in edges_by_axiom.get(axiom_id, [])
            if e.get("type") == "implies"
            and e.get("from_axiom_id") == axiom_id]
