"""Deterministic candidate-cluster generation.

The curator LLM never sees raw axioms unfiltered. Instead, we
pre-cluster axioms using a cheap, deterministic algorithm that
combines:

  * embedding similarity (predicate + natural form);
  * axiom-edge connectivity (refines/implies/equivalent are stronger
    structural signals than supports);
  * predicate co-occurrence (axioms sharing a predicate get a small
    bonus).

The output is a list of CANDIDATE CLUSTERS — typically 50-150 of them
on a 400-axiom graph — each annotated with the signal strength that
formed it. The curator then evaluates each cluster:
  - accept (write a concept with label + pattern sentence + definition)
  - reject (cluster is incoherent)
  - split (cluster contains two or more distinct concepts)

We deliberately keep the algorithm simple and inspectable. Two
properties matter for downstream behaviour:

  1. ESSAY-BLIND. We never use essay slug as a clustering feature.
     A concept that lives in only one essay is a concept; a concept
     that spans many essays is also a concept. The curator decides.

  2. STABLE. Same axioms + same edges = same clusters. This is what
     lets bootstrap and incremental modes share principles cleanly:
     incremental processes a candidate set built the same way as
     bootstrap, just over a smaller scope.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

from .. import db as base_db
from ... import embeddings as emb


# Edge-type weights used when constructing the similarity-augmented
# axiom graph. Higher = stronger pull into the same candidate cluster.
# Tuned to match the cheat-sheet semantics in extractor/refiner: refines
# and equivalent are the strongest structural ties; supports is the
# residual catch-all and gets the smallest weight.
_EDGE_WEIGHTS = {
    "equivalent": 1.0,
    "refines": 0.85,
    "implies": 0.75,
    "supports": 0.30,
    "overrides": 0.15,    # tension — lighter pull (curator may still
    "contradicts": 0.10,  # group them, but should think twice)
}

# Cosine similarity threshold below which we don't link axioms in the
# similarity graph at all. Empirically anything under ~0.62 on the
# predicate+natural form is conceptually too far apart to cluster.
_SIM_FLOOR = 0.62

# Predicate-share bonus added to the edge weight when two axioms share
# the same predicate. Captures "the extractor already named these the
# same kind of claim".
_PREDICATE_BONUS = 0.20

# Cluster expansion bounds. Below MIN — we drop the cluster (singletons
# survive only in the tail pass for unassigned axioms). Above MAX — we
# bisect by max-distance anchors so the curator never sees a 30-axiom
# blob. The MAX is set conservatively because the curator's
# create_concept rule targets ~3-5 axioms per concept on average — a
# candidate larger than 8 almost always needs split / partial-skip work.
MIN_CLUSTER_SIZE = 2
MAX_CLUSTER_SIZE = 8

# When proposing a merge, the resulting cluster's mean pairwise cosine
# (over predicate+natural embeddings) must stay above this floor.
# Without this, a single high-weight axiom-edge can pull in low-cosine
# axioms and dilute coherence — which forces the curator to split.
MERGE_COHERENCE_FLOOR = 0.66


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_candidate_clusters(*, axiom_ids: list[str] | None = None,
                                  edges: list[dict] | None = None,
                                  ) -> list[dict]:
    """Build candidate clusters over the given axiom set.

    `axiom_ids=None` (the default) means "all approved axioms". Passing
    a subset is how INCREMENTAL mode restricts the search to new
    axioms — but with `edges=None` we still pull the FULL edge set so
    incremental clusters can pull in existing axioms as anchors when
    they're directly connected. (The curator decides whether the
    pulled-in anchor justifies extending the cluster's concept or
    whether the new axioms form a new concept of their own.)

    Returns a list of dicts:
      {
        "candidate_id": "cand_<short>",
        "axiom_ids": [str, ...],         # 2..MAX_CLUSTER_SIZE
        "scaffold_predicates": [str],    # most common predicates in the cluster
        "internal_edges": [edge_id],     # axiom-edges entirely inside the cluster
        "external_edges": [edge_id],     # axiom-edges leaving the cluster
        "avg_pairwise_sim": float,       # mean cosine on predicate+natural
        "essay_slugs": [str],            # for UI only — NEVER used in clustering
      }
    """
    all_axioms = base_db.list_axioms(limit=10_000)
    by_id = {a["id"]: a for a in all_axioms}
    if axiom_ids is None:
        target_ids = [a["id"] for a in all_axioms]
    else:
        target_ids = [aid for aid in axiom_ids if aid in by_id]
    if len(target_ids) < MIN_CLUSTER_SIZE:
        return []

    if edges is None:
        edges = base_db.list_edges(limit=20_000)

    # Embed the union of (target axioms + immediate edge neighbours) so
    # we can pull in anchor axioms with just one cosine check. This
    # keeps incremental clusters cohesive when a new axiom slots into
    # an existing concept's cluster.
    neighbour_ids: set[str] = set(target_ids)
    for e in edges:
        if e["from_axiom_id"] in target_ids:
            neighbour_ids.add(e["to_axiom_id"])
        if e["to_axiom_id"] in target_ids:
            neighbour_ids.add(e["from_axiom_id"])
    embed_ids = [aid for aid in neighbour_ids if aid in by_id]
    embed_ids.sort()  # deterministic order — same embeddings each run
    if not embed_ids:
        return []

    texts = [_axiom_embed_text(by_id[aid]) for aid in embed_ids]
    try:
        vecs = emb.embed_batch(texts)
    except Exception:
        return []
    vec_by_id = {aid: vecs[i] for i, aid in enumerate(embed_ids)}

    # Build the weighted adjacency: edge weight + predicate bonus +
    # cosine boost (when ≥ floor). We cap at 1.0 so a single very
    # strong axiom-edge doesn't drown out all other signal.
    adj: dict[str, dict[str, float]] = defaultdict(dict)
    for e in edges:
        f, t = e["from_axiom_id"], e["to_axiom_id"]
        if f not in vec_by_id or t not in vec_by_id:
            continue
        if f == t:
            continue
        w = _EDGE_WEIGHTS.get(e["type"], 0.0)
        if by_id[f]["predicate"] == by_id[t]["predicate"]:
            w += _PREDICATE_BONUS
        try:
            sim = emb.cosine(vec_by_id[f], vec_by_id[t])
            if sim >= _SIM_FLOOR:
                w += (sim - _SIM_FLOOR) * 0.8
        except Exception:
            pass
        if w <= 0:
            continue
        prev = adj[f].get(t, 0.0)
        adj[f][t] = max(prev, min(1.0, w))
        adj[t][f] = adj[f][t]

    # Add purely-similarity edges between axioms that share no axiom-edge
    # but are very close in embedding space (≥ 0.78). Captures cross-essay
    # near-paraphrases the extractor missed. We don't add the bonus here
    # because shared predicate would already have triggered an edge above
    # if the extractor connected them.
    target_set = set(target_ids)
    for i, a in enumerate(target_ids):
        if a not in vec_by_id:
            continue
        for b in target_ids[i + 1:]:
            if b not in vec_by_id:
                continue
            if a in adj and b in adj[a]:
                continue
            try:
                sim = emb.cosine(vec_by_id[a], vec_by_id[b])
            except Exception:
                continue
            if sim < 0.78:
                continue
            w = (sim - _SIM_FLOOR) * 0.9
            if by_id[a]["predicate"] == by_id[b]["predicate"]:
                w += _PREDICATE_BONUS
            w = min(1.0, w)
            adj[a][b] = w
            adj[b][a] = w

    # Greedy modularity-ish community detection. Start each axiom in its
    # own component, then iteratively merge the highest-weight pair of
    # components subject to size cap. Deterministic: ties broken by
    # lexicographic id order. Equivalent in spirit to a single-link
    # hierarchical clustering with a max-size cut, which is much faster
    # on a few-hundred-axiom graph than running a full Louvain.
    components: dict[str, list[str]] = {aid: [aid] for aid in target_ids}
    parent: dict[str, str] = {aid: aid for aid in target_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Smaller into larger for shallow trees (also keeps id-order
        # deterministic when sizes are equal).
        if len(components[ra]) < len(components[rb]) or \
                (len(components[ra]) == len(components[rb]) and rb < ra):
            ra, rb = rb, ra
        parent[rb] = ra
        components[ra].extend(components[rb])
        del components[rb]

    # Pre-rank candidate merges by edge weight (descending).
    pair_weights: list[tuple[float, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for a, neighbours in adj.items():
        if a not in target_set:
            continue
        for b, w in neighbours.items():
            if b not in target_set:
                continue
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            pair_weights.append((w, key[0], key[1]))
    pair_weights.sort(key=lambda t: (-t[0], t[1], t[2]))

    for w, a, b in pair_weights:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        # Size cap: never merge if combined size would exceed MAX. We
        # bisect oversized clusters in a separate post-step rather than
        # blocking growth here, but blocking the merge is the cheap
        # path that keeps most clusters in range.
        if len(components[ra]) + len(components[rb]) > MAX_CLUSTER_SIZE:
            continue
        # Coherence gate: don't merge if it would drag the cluster's
        # mean pairwise cosine below the floor. Cheap O(k²) check on a
        # tiny k. This is the "don't dilute" guard.
        merged = components[ra] + components[rb]
        if len(merged) >= 3:
            sims: list[float] = []
            for i, x in enumerate(merged):
                if x not in vec_by_id:
                    continue
                for y in merged[i + 1:]:
                    if y not in vec_by_id:
                        continue
                    try:
                        sims.append(emb.cosine(vec_by_id[x], vec_by_id[y]))
                    except Exception:
                        pass
            if sims and (sum(sims) / len(sims)) < MERGE_COHERENCE_FLOOR:
                continue
        union(a, b)

    # Bisect any cluster that still exceeds MAX (rare but possible if
    # transitively linked through several merges). Bisection: split by
    # vector distance to the two most-distant members.
    final_clusters: list[list[str]] = []
    for members in components.values():
        if len(members) <= MAX_CLUSTER_SIZE:
            final_clusters.append(members)
            continue
        final_clusters.extend(_bisect_oversized(members, vec_by_id))

    # Filter to MIN..MAX range; smaller groups are deferred to the
    # "tail pass" handled by the curator's incremental membership
    # assignment phase.
    out: list[dict] = []
    for members in final_clusters:
        if len(members) < MIN_CLUSTER_SIZE:
            continue
        members = sorted(members)  # deterministic id order in payload
        # Compute cluster scaffold. We surface predicates ranked by
        # frequency and the internal edges so the curator can see the
        # structure that formed the cluster (this is what justifies a
        # concept label).
        pred_counts: dict[str, int] = defaultdict(int)
        for aid in members:
            pred_counts[by_id[aid]["predicate"]] += 1
        scaffold = sorted(pred_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        member_set = set(members)
        internal_edges: list[str] = []
        external_edges: list[str] = []
        for e in edges:
            f, t = e["from_axiom_id"], e["to_axiom_id"]
            if f in member_set and t in member_set:
                internal_edges.append(e["id"])
            elif f in member_set or t in member_set:
                external_edges.append(e["id"])

        # avg_pairwise_sim — a quick coherence number the curator can
        # eyeball ("clusters with avg < 0.7 deserve extra scrutiny").
        sims: list[float] = []
        for i, a in enumerate(members):
            if a not in vec_by_id:
                continue
            for b in members[i + 1:]:
                if b not in vec_by_id:
                    continue
                try:
                    sims.append(emb.cosine(vec_by_id[a], vec_by_id[b]))
                except Exception:
                    pass
        avg_sim = (sum(sims) / len(sims)) if sims else 0.0
        essays = sorted({by_id[aid]["essay_slug"] for aid in members})

        out.append({
            "candidate_id": _candidate_id(members),
            "axiom_ids": members,
            "scaffold_predicates": [p for p, _ in scaffold[:4]],
            "internal_edges": internal_edges[:20],
            "external_edges": external_edges[:20],
            "avg_pairwise_sim": round(float(avg_sim), 3),
            "essay_slugs": essays,
        })

    # Stable order: largest cohesive clusters first (size desc, then
    # avg_sim desc, then candidate_id for tiebreak).
    out.sort(key=lambda c: (-len(c["axiom_ids"]),
                              -c["avg_pairwise_sim"],
                              c["candidate_id"]))
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _axiom_embed_text(a: dict) -> str:
    return f"{a.get('predicate','')}: {a.get('natural','')}".strip()


def _bisect_oversized(members: list[str],
                       vec_by_id: dict[str, list[float]]) -> list[list[str]]:
    """Recursively split an oversized cluster around the two most-distant
    members until every leaf is ≤ MAX_CLUSTER_SIZE. Deterministic."""
    if len(members) <= MAX_CLUSTER_SIZE:
        return [members]
    valid = [m for m in members if m in vec_by_id]
    if len(valid) < 2:
        return [members]
    # Find the two most-distant members.
    best: tuple[float, str, str] = (1.0, valid[0], valid[1])
    for i, a in enumerate(valid):
        for b in valid[i + 1:]:
            try:
                sim = emb.cosine(vec_by_id[a], vec_by_id[b])
            except Exception:
                continue
            if sim < best[0]:
                best = (sim, a, b)
    _, anchor_a, anchor_b = best
    bucket_a: list[str] = []
    bucket_b: list[str] = []
    for m in members:
        if m not in vec_by_id:
            bucket_a.append(m); continue
        try:
            sim_a = emb.cosine(vec_by_id[m], vec_by_id[anchor_a])
            sim_b = emb.cosine(vec_by_id[m], vec_by_id[anchor_b])
        except Exception:
            bucket_a.append(m); continue
        (bucket_a if sim_a >= sim_b else bucket_b).append(m)
    out: list[list[str]] = []
    for bucket in (bucket_a, bucket_b):
        if not bucket:
            continue
        out.extend(_bisect_oversized(bucket, vec_by_id))
    return out


def _candidate_id(members: list[str]) -> str:
    """Deterministic candidate id derived from sorted member ids — a
    stable hash so the same cluster gets the same id across runs of
    bootstrap + incremental + rebalance."""
    import hashlib
    h = hashlib.sha1(",".join(sorted(members)).encode()).hexdigest()[:10]
    return f"cand_{h}"


# ---------------------------------------------------------------------------
# Cross-cluster bridge candidates (for concept-edge proposal phase)
# ---------------------------------------------------------------------------

def cross_cluster_bridge_candidates(*, clusters: list[dict],
                                      edges: list[dict],
                                      min_axiom_edges: int = 2,
                                      ) -> list[dict]:
    """Identify candidate concept-edge bridges between clusters.

    A bridge is justified when there are ≥ min_axiom_edges (default 2)
    distinct axiom-edges crossing between the two clusters. This is the
    structural anti-inflation rule: concept edges are NEVER proposed
    without ≥ 2 supporting axiom-edge instances.

    Returns: [{from_candidate_id, to_candidate_id, axiom_edge_ids,
                edge_type_counts}]
    Sorted by axiom_edge count desc.
    """
    cluster_of: dict[str, str] = {}
    for c in clusters:
        for aid in c["axiom_ids"]:
            cluster_of[aid] = c["candidate_id"]
    bridges: dict[tuple[str, str], dict] = {}
    for e in edges:
        f, t = e["from_axiom_id"], e["to_axiom_id"]
        cf = cluster_of.get(f)
        ct = cluster_of.get(t)
        if not cf or not ct or cf == ct:
            continue
        key = (cf, ct) if cf < ct else (ct, cf)
        b = bridges.setdefault(key, {
            "from_candidate_id": key[0],
            "to_candidate_id": key[1],
            "axiom_edge_ids": [],
            "edge_type_counts": defaultdict(int),
        })
        b["axiom_edge_ids"].append(e["id"])
        b["edge_type_counts"][e["type"]] += 1
    out = []
    for b in bridges.values():
        if len(b["axiom_edge_ids"]) < min_axiom_edges:
            continue
        b["edge_type_counts"] = dict(b["edge_type_counts"])
        out.append(b)
    out.sort(key=lambda d: (-len(d["axiom_edge_ids"]),
                              d["from_candidate_id"]))
    return out
