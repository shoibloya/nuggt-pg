"""Topic-stratified train/test split.

WHY THIS EXISTS
  The application metric scores the consultant on held-out test essays. If
  the random split happens to put PG's only essay on, say, "taste" into the
  test set, the system has no chance — the underlying heuristic doesn't
  exist anywhere in the train split. The metric then measures topic
  coverage of the random split, NOT the quality of the KG, and the critic
  starts chasing a phantom gradient.

  The fix: cluster all essays by mean paragraph embedding, then take ~20%
  of EACH cluster as the test split. Both train and test mirror the
  topic distribution of the whole corpus, so an iter-to-iter score delta
  reflects KG changes, not split luck.

  We also surface, for every test essay, its distance to the nearest train
  essay in its own cluster. Application's worst-list passes that to the
  critic so it can tell "this sample failed because the KG misses the
  topic" apart from "this sample failed because the principle is bad."

API
  cluster_essays(passages_db, k=8, seed=13) -> ClusterResult
    .essay_clusters: {slug: cluster_id}
    .train_slugs / .test_slugs (stratified, ~20% test)
    .essay_means: {slug: list[float]}      # L2-normalized
    .train_centroids: list[list[float]]    # one per cluster, L2-normalized
    .test_ood_distance: {slug: float}      # 1 - cosine to nearest train essay in same cluster
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .storage import passages as ps


@dataclass
class ClusterResult:
    k: int
    seed: int
    test_fraction: float
    essay_clusters: dict[str, int] = field(default_factory=dict)
    train_slugs: list[str] = field(default_factory=list)
    test_slugs: list[str] = field(default_factory=list)
    essay_means: dict[str, list[float]] = field(default_factory=dict)
    train_centroids: list[list[float]] = field(default_factory=list)
    test_ood_distance: dict[str, float] = field(default_factory=dict)
    cluster_train_counts: dict[int, int] = field(default_factory=dict)
    cluster_test_counts: dict[int, int] = field(default_factory=dict)


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def _kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """K-means++ seeding under cosine (X is L2-normalized so dot=cosine)."""
    n = X.shape[0]
    first = int(rng.integers(n))
    centers = [X[first]]
    for _ in range(k - 1):
        sims = np.max(np.stack([X @ c for c in centers], axis=0), axis=0)
        dists = np.clip(1.0 - sims, 0.0, None)
        s = dists.sum()
        if s <= 0:
            idx = int(rng.integers(n))
        else:
            probs = dists / s
            idx = int(rng.choice(n, p=probs))
        centers.append(X[idx])
    return np.stack(centers)


def _spherical_kmeans(X: np.ndarray, k: int, *, n_iters: int = 30, n_restarts: int = 5,
                      seed: int = 13) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (labels, centroids, inertia). Uses cosine via L2-normalized vectors."""
    best = None
    rng = np.random.default_rng(seed)
    for restart in range(n_restarts):
        sub_rng = np.random.default_rng(seed + restart * 100003)
        centroids = _kmeans_pp_init(X, k, sub_rng)
        prev_labels = None
        for _ in range(n_iters):
            sims = X @ centroids.T
            labels = sims.argmax(axis=1)
            new_centroids = np.zeros_like(centroids)
            for j in range(k):
                mask = labels == j
                if mask.any():
                    new_centroids[j] = X[mask].mean(axis=0)
                else:
                    new_centroids[j] = X[int(sub_rng.integers(X.shape[0]))]
            new_centroids = _l2_normalize(new_centroids)
            if prev_labels is not None and np.array_equal(prev_labels, labels):
                centroids = new_centroids
                break
            prev_labels = labels
            centroids = new_centroids
        sims = X @ centroids.T
        labels = sims.argmax(axis=1)
        # Sum of (1 - max similarity) = sum of cosine distances to assigned centroid.
        inertia = float(np.sum(1.0 - sims.max(axis=1)))
        if best is None or inertia < best[2]:
            best = (labels, centroids, inertia)
    assert best is not None
    return best


def cluster_essays(
    passages_db: Path,
    *,
    k: int = 8,
    seed: int = 13,
    test_fraction: float = 0.20,
) -> ClusterResult:
    """One-shot: read embeddings, cluster, stratified-split."""
    chunk_emb = ps.all_chunk_embeddings(passages_db)
    chunk_to_slug = ps.chunk_to_essay(passages_db)
    if not chunk_emb:
        raise RuntimeError("No chunk embeddings found; ingest with embeddings first.")

    # Per-essay mean embedding (L2-normalized).
    by_essay: dict[str, list[np.ndarray]] = {}
    for cid, vec in chunk_emb.items():
        slug = chunk_to_slug.get(cid)
        if not slug:
            continue
        by_essay.setdefault(slug, []).append(np.asarray(vec, dtype=np.float32))
    slugs = sorted(by_essay.keys())
    means = np.stack([np.mean(np.stack(by_essay[s], axis=0), axis=0) for s in slugs])
    means = _l2_normalize(means)

    # Cluster.
    labels, centroids, _ = _spherical_kmeans(
        means, k=min(k, len(slugs)), seed=seed
    )

    essay_clusters = {slug: int(c) for slug, c in zip(slugs, labels)}

    # Stratified split: take ceil(test_fraction * cluster_size) per cluster.
    rng = np.random.default_rng(seed + 7)
    train_set: list[str] = []
    test_set: list[str] = []
    for c in sorted(set(essay_clusters.values())):
        members = [s for s in slugs if essay_clusters[s] == c]
        rng.shuffle(members)
        n_test = max(1, math.ceil(test_fraction * len(members)))
        # Don't take MORE than half the cluster as test — small clusters
        # would otherwise leave ≤1 train essay and the cluster would be
        # untestable (no neighbor for OOD distance).
        n_test = min(n_test, max(1, len(members) // 2))
        test_set.extend(sorted(members[:n_test]))
        train_set.extend(sorted(members[n_test:]))
    train_set = sorted(train_set)
    test_set = sorted(test_set)

    # Train centroids per cluster (mean of the train members' essay-means).
    train_centroids: list[list[float]] = []
    for c in range(centroids.shape[0]):
        members = [s for s in train_set if essay_clusters[s] == c]
        if not members:
            train_centroids.append(centroids[c].tolist())
            continue
        idx = [slugs.index(s) for s in members]
        cv = means[idx].mean(axis=0)
        cv = cv / (np.linalg.norm(cv) or 1.0)
        train_centroids.append(cv.tolist())

    # Per-test-essay OOD distance: 1 - cosine to nearest train essay in same cluster.
    train_idx_by_cluster: dict[int, list[int]] = {}
    for s in train_set:
        train_idx_by_cluster.setdefault(essay_clusters[s], []).append(slugs.index(s))
    test_ood: dict[str, float] = {}
    for s in test_set:
        c = essay_clusters[s]
        candidates = train_idx_by_cluster.get(c, [])
        if not candidates:
            test_ood[s] = 1.0
            continue
        v = means[slugs.index(s)]
        sims = means[candidates] @ v
        test_ood[s] = float(1.0 - sims.max())

    cluster_train_counts = {
        c: sum(1 for s in train_set if essay_clusters[s] == c)
        for c in range(centroids.shape[0])
    }
    cluster_test_counts = {
        c: sum(1 for s in test_set if essay_clusters[s] == c)
        for c in range(centroids.shape[0])
    }

    return ClusterResult(
        k=int(centroids.shape[0]),
        seed=seed,
        test_fraction=test_fraction,
        essay_clusters=essay_clusters,
        train_slugs=train_set,
        test_slugs=test_set,
        essay_means={s: means[i].tolist() for i, s in enumerate(slugs)},
        train_centroids=train_centroids,
        test_ood_distance=test_ood,
        cluster_train_counts={int(k): int(v) for k, v in cluster_train_counts.items()},
        cluster_test_counts={int(k): int(v) for k, v in cluster_test_counts.items()},
    )
