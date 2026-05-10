"""Print a structured report of the current /reason graph state.

Designed to be run BEFORE and AFTER a refine pass so the deltas tell
us whether the refiner improved the graph or just churned it. Keeps
output deterministic so a diff between two runs is meaningful.

Metrics captured (chosen because each one moves in a known direction
when refinement adds value):

  Counts            — axioms / edges / predicates totals
  Per-essay         — axioms, paragraph coverage, verbatim chars
  Edge type mix     — which relationships exist and how many of each
  Cross-essay       — edges that span essays (refiner's main lever)
  Predicate reuse   — predicates used by ≥2 essays (refiner should grow this)
  Strength mix      — distribution across the strength ladder
  Connectivity      — undirected components, biggest component size
  Suspicious        — predicates that look like near-duplicates by name
  Status counts     — approved vs superseded vs rejected (post-refine
                      should still have status='approved' as the bulk)
"""
from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict


def main():
    os.environ.setdefault("DATA_DIR", "/Users/chloeseah/Desktop/paul-kg/backend/data")
    os.environ.setdefault("ESSAYS_DIR", "/Users/chloeseah/Desktop/paul-kg/pg_essays/text")
    sys.path.insert(0, "/Users/chloeseah/Desktop/paul-kg/backend")
    from app.reason import db
    db.init_db()

    # Pull every approved row directly via SQL so we get the same view
    # the refiner sees (status='approved' only).
    with db.conn() as c:
        all_axioms = [dict(r) for r in c.execute(
            "SELECT * FROM axioms WHERE status='approved'"
        ).fetchall()]
        all_edges = [dict(r) for r in c.execute(
            "SELECT * FROM edges WHERE status='approved'"
        ).fetchall()]
        all_predicates = [dict(r) for r in c.execute(
            "SELECT * FROM predicates"
        ).fetchall()]
        # Status sweep — refine should leave approved-count roughly intact
        # while growing superseded for merged/modified items.
        status_axioms = dict(c.execute(
            "SELECT status, COUNT(*) AS n FROM axioms GROUP BY status"
        ).fetchall())
        status_edges = dict(c.execute(
            "SELECT status, COUNT(*) AS n FROM edges GROUP BY status"
        ).fetchall())

    # Index axioms by id for edge lookups.
    aid = {a["id"]: a for a in all_axioms}

    # Group axioms by essay.
    by_essay = defaultdict(list)
    for a in all_axioms:
        by_essay[a["essay_slug"]].append(a)

    # Edge-type distribution.
    edge_types = Counter(e["type"] for e in all_edges)

    # Cross-essay edges: from-axiom and to-axiom belong to different essays.
    cross_edges = []
    same_edges = []
    orphan_edges = []  # endpoints not in current approved-axiom set
    for e in all_edges:
        f = aid.get(e["from_axiom_id"])
        t = aid.get(e["to_axiom_id"])
        if not f or not t:
            orphan_edges.append(e)
            continue
        if f["essay_slug"] != t["essay_slug"]:
            cross_edges.append(e)
        else:
            same_edges.append(e)

    # Predicate reuse — predicates whose axioms span ≥2 essays.
    pred_to_essays = defaultdict(set)
    for a in all_axioms:
        pred_to_essays[a["predicate"]].add(a["essay_slug"])
    pred_per_count = Counter(len(v) for v in pred_to_essays.values())
    shared_predicates = sorted(
        [(p, list(e)) for p, e in pred_to_essays.items() if len(e) >= 2],
        key=lambda t: t[0],
    )

    # Strength distribution.
    strength_dist = Counter(a["strength"] for a in all_axioms)

    # Modality + scope distribution (one-liner each).
    modality_dist = Counter(a["modality"] for a in all_axioms)
    scope_dist = Counter(a["scope"] for a in all_axioms)

    # Connectivity (undirected). Used to detect disconnected clusters.
    parent = {a["id"]: a["id"] for a in all_axioms}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for e in all_edges:
        if e["from_axiom_id"] in parent and e["to_axiom_id"] in parent:
            union(e["from_axiom_id"], e["to_axiom_id"])
    components = Counter(find(a["id"]) for a in all_axioms)
    component_sizes = sorted(components.values(), reverse=True)

    # Suspicious near-duplicate predicates: substrings, shared 3+ token
    # overlap. Cheap heuristic to flag the obvious ones (the user said
    # they don't want to merge by hand right now, but it's still useful
    # to compare counts before/after refine).
    pred_names = list(pred_to_essays.keys())
    suspicious_pairs = []
    for i, p1 in enumerate(pred_names):
        for p2 in pred_names[i+1:]:
            if p1 in p2 or p2 in p1:
                suspicious_pairs.append((p1, p2))
            else:
                t1 = set(p1.split("_"))
                t2 = set(p2.split("_"))
                # Drop common words from the overlap calc.
                common_drops = {"is", "of", "the", "a", "to", "and", "for"}
                t1 -= common_drops
                t2 -= common_drops
                shared = t1 & t2
                if len(shared) >= 3:
                    suspicious_pairs.append((p1, p2))

    # ----- Print -----
    print("=" * 70)
    print("GRAPH SNAPSHOT REPORT")
    print("=" * 70)

    print(f"\nTOTALS")
    print(f"  axioms (approved):    {len(all_axioms)}")
    print(f"  edges (approved):     {len(all_edges)}")
    print(f"  predicates:           {len(all_predicates)}")

    print(f"\nSTATUS SWEEP (axioms)")
    for k, v in sorted(status_axioms.items()):
        print(f"  {k:14s} {v}")
    print(f"\nSTATUS SWEEP (edges)")
    for k, v in sorted(status_edges.items()):
        print(f"  {k:14s} {v}")

    print(f"\nPER-ESSAY")
    for slug, axs in sorted(by_essay.items()):
        paras = {a["paragraph_idx"] for a in axs}
        verb_chars = sum(len(a["verbatim"]) for a in axs)
        own_edges = sum(1 for e in same_edges
                         if aid.get(e["from_axiom_id"], {}).get("essay_slug") == slug)
        print(f"  {slug:16s}  axioms={len(axs):3d}  paragraphs={len(paras):3d}  "
              f"verbatim_chars={verb_chars:5d}  intra_essay_edges={own_edges}")

    print(f"\nEDGE TYPES")
    for t, n in edge_types.most_common():
        print(f"  {t:14s} {n}")

    print(f"\nCROSS-ESSAY CONNECTIVITY")
    total = len(cross_edges) + len(same_edges)
    cross_pct = (100.0 * len(cross_edges) / total) if total else 0.0
    print(f"  same-essay edges:   {len(same_edges)}")
    print(f"  cross-essay edges:  {len(cross_edges)}  ({cross_pct:.1f}% of all edges)")
    print(f"  orphan edges:       {len(orphan_edges)}  (endpoint not in approved-axiom set)")

    print(f"\nPREDICATE REUSE (across essays)")
    for n_essays, count in sorted(pred_per_count.items()):
        print(f"  used by {n_essays} essay(s):  {count} predicates")
    print(f"  shared predicates ({len(shared_predicates)} total):")
    for name, essays in shared_predicates[:30]:
        print(f"    {name}  →  {','.join(sorted(essays))}")
    if len(shared_predicates) > 30:
        print(f"    ... and {len(shared_predicates) - 30} more")

    print(f"\nSTRENGTH DISTRIBUTION")
    ladder = ["near-universal", "strong", "usual", "sometimes", "rare"]
    for s in ladder:
        n = strength_dist.get(s, 0)
        bar = "█" * n
        print(f"  {s:16s} {n:3d}  {bar}")
    other = sum(v for k, v in strength_dist.items() if k not in ladder)
    if other:
        print(f"  (other)          {other}")

    print(f"\nMODALITY")
    for m, n in modality_dist.most_common():
        print(f"  {m:14s} {n}")
    print(f"\nSCOPE")
    for s, n in scope_dist.most_common():
        print(f"  {s:14s} {n}")

    print(f"\nCONNECTIVITY (undirected components)")
    print(f"  total components:   {len(component_sizes)}")
    print(f"  biggest component:  {component_sizes[0] if component_sizes else 0}")
    print(f"  isolated axioms:    {sum(1 for s in component_sizes if s == 1)}")
    print(f"  size distribution:  {component_sizes[:10]}{'...' if len(component_sizes) > 10 else ''}")

    print(f"\nSUSPICIOUS NEAR-DUPLICATE PREDICATES (heuristic)")
    if not suspicious_pairs:
        print("  (none detected)")
    for p1, p2 in suspicious_pairs[:20]:
        n1 = sum(1 for a in all_axioms if a["predicate"] == p1)
        n2 = sum(1 for a in all_axioms if a["predicate"] == p2)
        print(f"  {p1} ({n1})  ⟷  {p2} ({n2})")
    if len(suspicious_pairs) > 20:
        print(f"  ... and {len(suspicious_pairs) - 20} more")

    print(f"\nINVARIANTS (matches the refiner's gate)")
    inv = db.compute_invariants()
    for k, v in inv.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in sorted(v.items()):
                print(f"    {kk}: {vv}")
        else:
            print(f"  {k}: {v}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
