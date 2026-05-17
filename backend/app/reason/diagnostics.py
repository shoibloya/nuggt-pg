"""Retrieval diagnostics.

Runs the EXACT SAME retrieval pipeline as the consultation loop's per-turn
`_retrieve(...)` step, but stops short of any LLM reasoning. Returns the
retrieved axioms plus the full connected-component subgraph each one belongs
to, so a user can SEE what would actually be put in front of the reasoner
and what's structurally connected to it.

Use case: testing/debugging which axioms a query actually pulls in,
inspecting the connectivity around them, before committing to a real
consultation chat.

Contract: byte-for-byte the same retrieval as `loop.run_turn` would use
on a fresh chat. We deliberately delegate to `consult.loop._retrieve` so
the two paths cannot drift.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from . import db as base_db
from .consult import loop as consult_loop


def _load_corpus(snapshot_id: str | None) -> tuple[list[dict], list[dict], str]:
    """Load axioms + edges, snapshot-aware. Mirrors the corpus half of
    `consult.loop._gather_base_context` but does not need a chat row."""
    if snapshot_id:
        snap = base_db.get_snapshot(snapshot_id)
        if snap is None:
            return (
                base_db.list_axioms(limit=5000),
                base_db.list_edges(limit=20000),
                "live (snapshot missing)",
            )
        axioms = [a for a in (snap.get("axioms") or [])
                  if a.get("status") == "approved"]
        edges = [e for e in (snap.get("edges") or [])
                 if e.get("status") == "approved"]
        return axioms, edges, f"snapshot {snapshot_id}"
    return (
        base_db.list_axioms(limit=5000),
        base_db.list_edges(limit=20000),
        "live",
    )


def _bfs_neighborhood(seeds: set[str], adj: dict[str, set[str]],
                        depth: int) -> set[str]:
    """BFS up to `depth` hops from `seeds` over undirected adjacency.
    Returns the set of all reachable axiom ids (including the seeds)."""
    visited: set[str] = set(seeds)
    frontier: set[str] = set(seeds)
    for _ in range(max(0, depth)):
        next_frontier: set[str] = set()
        for n in frontier:
            for nb in adj.get(n, ()):
                if nb not in visited:
                    visited.add(nb)
                    next_frontier.add(nb)
        if not next_frontier:
            break
        frontier = next_frontier
    return visited


def _components_within(node_ids: set[str],
                        adj: dict[str, set[str]]) -> dict[str, str]:
    """Union-find over the subgraph induced by `node_ids`. Returns map
    node_id → component root id (canonical per cluster)."""
    parent: dict[str, str] = {n: n for n in node_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for n in node_ids:
        for nb in adj.get(n, ()):
            if nb in parent:
                union(n, nb)
    return {n: find(n) for n in node_ids}


async def run_retrieval_diagnostics(
    *,
    user_message: str,
    base_snapshot_id: str | None,
    history_messages: list[dict] | None = None,
    neighbor_depth: int = 2,
) -> dict:
    """Run retrieval and return retrieved axioms + their N-hop neighborhood
    grouped into connected sub-clusters. Does NOT call the reasoner LLM.

    For each retrieved axiom, we expand BFS up to `neighbor_depth` hops
    over the full edge set, then partition the union of all expansions
    into connected components. This focuses the visualization on what's
    structurally near the retrieval seeds (instead of dumping the whole
    KG when it happens to be one giant component).
    """
    all_axioms, all_edges, graph_source = _load_corpus(base_snapshot_id)

    base = {
        "all_axioms": all_axioms,
        "all_edges": all_edges,
        "live_theorems": [],
        "history": history_messages or [],
        "graph_source": graph_source,
    }

    # Identical retrieval call to the one in `loop.run_turn` — we delegate
    # so the two paths cannot drift.
    relevant_axioms, _relevant_edges_subset, ranking_scores, retrieval_debug = \
        await consult_loop._retrieve(user_message, base)

    retrieved_ids = {a["id"] for a in relevant_axioms}

    # Build undirected adjacency from the FULL approved edge set.
    adj: dict[str, set[str]] = defaultdict(set)
    for e in all_edges:
        a = e.get("from_axiom_id")
        b = e.get("to_axiom_id")
        if a and b:
            adj[a].add(b)
            adj[b].add(a)

    # Expand each seed up to N hops; union the results to get the
    # in-play node set.
    in_play = _bfs_neighborhood(retrieved_ids, adj, depth=neighbor_depth)

    # Partition the in-play nodes into connected sub-clusters.
    sub_root = _components_within(in_play, adj)

    # Group axioms by sub-cluster, only keep clusters containing a seed.
    comp_to_nodes: dict[str, set[str]] = defaultdict(set)
    for nid, root in sub_root.items():
        comp_to_nodes[root].add(nid)

    relevant_components: list[dict] = []
    for root, node_ids in comp_to_nodes.items():
        seeds = node_ids & retrieved_ids
        if not seeds:
            continue
        seed_score_sum = sum(ranking_scores.get(s, 0.0) or 0.0 for s in seeds)
        relevant_components.append({
            "component_id": root,
            "n_nodes": len(node_ids),
            "n_retrieved": len(seeds),
            "retrieved_ids": sorted(seeds),
            "node_ids": sorted(node_ids),
            "seed_score_sum": seed_score_sum,
        })

    relevant_components.sort(
        key=lambda c: (-c["n_retrieved"], -c["seed_score_sum"], -c["n_nodes"])
    )

    axioms_by_id = {a["id"]: a for a in all_axioms}

    nodes_payload: list[dict] = []
    for nid in in_play:
        a = axioms_by_id.get(nid)
        if not a:
            continue
        nodes_payload.append({
            "id": nid,
            "predicate": a.get("predicate"),
            "natural": a.get("natural"),
            "verbatim": a.get("verbatim"),
            "essay_slug": a.get("essay_slug"),
            "modality": a.get("modality"),
            "scope": a.get("scope"),
            "strength": a.get("strength"),
            "is_retrieved": nid in retrieved_ids,
            "score": ranking_scores.get(nid),
            "component_id": sub_root.get(nid),
        })

    edges_payload: list[dict] = []
    for e in all_edges:
        a = e.get("from_axiom_id")
        b = e.get("to_axiom_id")
        if a in in_play and b in in_play:
            edges_payload.append({
                "id": e["id"],
                "type": e.get("type"),
                "from": a,
                "to": b,
                "natural": e.get("natural"),
                "condition": e.get("condition"),
                "approved_by": e.get("approved_by"),
                "component_id": sub_root.get(a),
            })

    return {
        "graph_source": graph_source,
        "neighbor_depth": neighbor_depth,
        "n_axioms_total": len(all_axioms),
        "n_edges_total": len(all_edges),
        "n_in_play_nodes": len(in_play),
        "n_in_play_edges": len(edges_payload),
        "retrieved_axioms": [
            {
                "id": a["id"],
                "predicate": a.get("predicate"),
                "natural": a.get("natural"),
                "essay_slug": a.get("essay_slug"),
                "modality": a.get("modality"),
                "score": ranking_scores.get(a["id"]),
                "component_id": sub_root.get(a["id"]),
            }
            for a in relevant_axioms
        ],
        "retrieval_debug": retrieval_debug,
        "components": relevant_components,
        "subgraph": {
            "nodes": nodes_payload,
            "edges": edges_payload,
        },
    }
