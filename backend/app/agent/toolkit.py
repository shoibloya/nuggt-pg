"""Graph-walk toolkit — the shared API every agent uses to pull
context on demand.

Design principle: agents never receive a corpus dump. They start with
a small per-turn user prompt and call into this module to expand
context as needed. Each call's payload is small; total context grows
linearly with the agent's tool-call budget, not with the corpus size.

Three categories:
  1. Read-only operations (list/get/search) — what every agent uses
     to inspect the current graph
  2. Invariant probes (cheap, deterministic) — what the coordinator
     uses to validate proposed actions before any DB write
  3. Diagnostic computations — Auditor uses these to identify
     deficits and emit work tickets

This module is pure-function-friendly. Every call is a fresh DB read;
results don't pin connections. Embeddings hit the existing on-disk
cache (`backend/app/embeddings.py`) so repeated calls are cheap.

We deliberately re-implement structural metrics here even though
similar logic exists elsewhere (e.g. graph_snapshot_report.py). The
reason: the agent-side definitions of synthesis_density and
tension_coverage are the canonical ones tied to the eval rubric and
need to be fast (called many times per session). Centralising them
here keeps the metric-computation code one source of truth.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from typing import Any

from .. import embeddings as emb
from ..reason import db as reason_db


# ---------------------------------------------------------------------------
# Small caches scoped to a single Python process. Cleared when the FastAPI
# worker restarts (which is when the graph could meaningfully change between
# uses anyway). Keeps repeated tool calls within a single agent turn cheap.
# ---------------------------------------------------------------------------
_AXIOM_INDEX_CACHE: dict[str, Any] = {}


def _invalidate_caches() -> None:
    _AXIOM_INDEX_CACHE.clear()


def _cached_axiom_index() -> dict[str, Any]:
    """Return a cached snapshot of approved axioms keyed by id, plus a
    parallel embedding matrix for cosine queries.

    The cache key is the count of approved axioms — when the count
    changes, we know we need a refresh. This is cheap (one COUNT(*))
    and avoids embedding-recompute storms when the graph has been
    sitting still.

    Important: we never serve `apply` operations from this cache. It's
    read-only context. Apply operations always go through reason_db
    directly.
    """
    with reason_db.conn() as c:
        n = c.execute("SELECT COUNT(*) AS n FROM axioms WHERE status='approved'") \
              .fetchone()["n"]
    if _AXIOM_INDEX_CACHE.get("n") == n and "axioms" in _AXIOM_INDEX_CACHE:
        return _AXIOM_INDEX_CACHE
    axs = reason_db.list_axioms(limit=20000)
    by_id = {a["id"]: a for a in axs}
    # Embed each axiom's `natural` text. Use the cached embed function;
    # this is bulk on cold cache (~412 axioms × ~50ms each on first run)
    # and free on warm cache.
    texts = [a["natural"] for a in axs]
    if texts:
        vecs = emb.embed_batch(texts)
    else:
        vecs = []
    _AXIOM_INDEX_CACHE.clear()
    _AXIOM_INDEX_CACHE["n"] = n
    _AXIOM_INDEX_CACHE["axioms"] = axs
    _AXIOM_INDEX_CACHE["by_id"] = by_id
    _AXIOM_INDEX_CACHE["vecs"] = vecs
    return _AXIOM_INDEX_CACHE


# ---------------------------------------------------------------------------
# 1. READ-ONLY OPERATIONS
# ---------------------------------------------------------------------------

def get_axiom(axiom_id: str) -> dict | None:
    """Single-axiom fetch by ID. Returns the full row (predicate,
    natural, verbatim, essay_slug, paragraph_idx, strength, modality,
    scope, frame, extractor_reason, status, ...)."""
    return reason_db.get_axiom(axiom_id)


def get_edge(edge_id: str) -> dict | None:
    with reason_db.conn() as c:
        row = c.execute("SELECT * FROM edges WHERE id=?", (edge_id,)).fetchone()
    return dict(row) if row else None


def list_axioms(*, essay_slug: str | None = None, limit: int = 1000) -> list[dict]:
    return reason_db.list_axioms(essay_slug=essay_slug, limit=limit)


def list_edges(*, limit: int = 5000) -> list[dict]:
    return reason_db.list_edges(limit=limit)


def edges_for_axiom(axiom_id: str, *, edge_types: list[str] | None = None,
                     direction: str = "both") -> list[dict]:
    """All approved edges touching this axiom. `direction` is one of
    'out' | 'in' | 'both'. `edge_types` filters by edge type if given."""
    sql = "SELECT * FROM edges WHERE status='approved'"
    args: list[Any] = []
    if direction == "out":
        sql += " AND from_axiom_id=?"; args.append(axiom_id)
    elif direction == "in":
        sql += " AND to_axiom_id=?"; args.append(axiom_id)
    else:
        sql += " AND (from_axiom_id=? OR to_axiom_id=?)"
        args.extend([axiom_id, axiom_id])
    if edge_types:
        placeholders = ",".join(["?"] * len(edge_types))
        sql += f" AND type IN ({placeholders})"
        args.extend(edge_types)
    with reason_db.conn() as c:
        rows = c.execute(sql, args).fetchall()
    return [dict(r) for r in rows]


def semantic_neighbors(text: str, *, k: int = 20,
                        essay_filter: list[str] | None = None,
                        exclude_axiom_ids: list[str] | None = None,
                        exclude_essay: str | None = None) -> list[dict]:
    """Top-k cosine neighbours by `natural`-text similarity.

    Returns a list of dicts each containing the axiom row plus a
    `cosine` field. Useful for both the Linker (per-axiom semantic
    candidates) and the Auditor (find pairs that should be linked but
    aren't). `exclude_essay` is the convenience knob for "give me
    cross-essay candidates only."
    """
    if not text or k <= 0:
        return []
    idx = _cached_axiom_index()
    by_id = idx["by_id"]
    axs = idx["axioms"]
    vecs = idx["vecs"]
    if not axs:
        return []
    qv = emb.embed_one(text)
    excludes = set(exclude_axiom_ids or [])
    out: list[dict] = []
    for a, v in zip(axs, vecs):
        if a["id"] in excludes:
            continue
        if exclude_essay and a["essay_slug"] == exclude_essay:
            continue
        if essay_filter and a["essay_slug"] not in essay_filter:
            continue
        c = emb.cosine(qv, v)
        out.append({**a, "cosine": float(c)})
    out.sort(key=lambda r: r["cosine"], reverse=True)
    return out[:k]


def predicate_neighbors(predicate: str, *, k: int = 10) -> list[dict]:
    """Axioms sharing the exact same predicate, plus near-matches by
    string similarity. Cheap fallback when the LINKER wants to check
    whether existing vocabulary already covers the new axiom."""
    if not predicate:
        return []
    with reason_db.conn() as c:
        rows = c.execute(
            "SELECT * FROM axioms WHERE status='approved' AND predicate=? "
            "ORDER BY created_at DESC LIMIT ?",
            (predicate, k),
        ).fetchall()
    out = [dict(r) for r in rows]
    if len(out) >= k:
        return out
    # Fall back to substring-overlap heuristic on remaining slots.
    needed = k - len(out)
    seen_ids = {r["id"] for r in out}
    pred_norm = predicate.lower().replace("_", " ")
    pred_tokens = set(t for t in pred_norm.split() if len(t) > 2)
    if not pred_tokens:
        return out
    with reason_db.conn() as c:
        all_rows = c.execute(
            "SELECT * FROM axioms WHERE status='approved'"
        ).fetchall()
    candidates: list[tuple[float, dict]] = []
    for r in all_rows:
        if r["id"] in seen_ids:
            continue
        p = (r["predicate"] or "").lower().replace("_", " ")
        toks = set(t for t in p.split() if len(t) > 2)
        if not toks:
            continue
        overlap = len(pred_tokens & toks) / max(len(pred_tokens | toks), 1)
        if overlap > 0.0:
            candidates.append((overlap, dict(r)))
    candidates.sort(key=lambda x: x[0], reverse=True)
    out.extend([c for _, c in candidates[:needed]])
    return out


def graph_neighbors(axiom_id: str, *,
                     edge_types: list[str] | None = None,
                     depth: int = 1, limit: int = 25) -> list[dict]:
    """BFS from an axiom up to `depth` hops, optionally filtered by edge
    type. Each result includes the axiom plus `via_edge` (the edge that
    brought it in) and `hops`. Useful for the LINKER ("walk from the
    closest cosine seed to find structural neighbours")."""
    if not axiom_id or depth < 1:
        return []
    visited: set[str] = {axiom_id}
    queue: deque = deque([(axiom_id, 0)])
    out: list[dict] = []
    while queue and len(out) < limit:
        current, hops = queue.popleft()
        if hops >= depth:
            continue
        edges = edges_for_axiom(current, edge_types=edge_types)
        for e in edges:
            other = e["to_axiom_id"] if e["from_axiom_id"] == current \
                else e["from_axiom_id"]
            if other in visited:
                continue
            visited.add(other)
            ax = get_axiom(other)
            if not ax or ax.get("status") != "approved":
                continue
            out.append({"axiom": ax, "via_edge": e, "hops": hops + 1})
            if len(out) >= limit:
                break
            queue.append((other, hops + 1))
    return out


def find_tensions_for(axiom_id: str) -> list[dict]:
    """All `overrides` and `contradicts` edges touching this axiom.
    These are the most diagnostic edges for the consultation layer
    (they tell the reasoner "this rule has an exception")."""
    return edges_for_axiom(axiom_id,
                            edge_types=["overrides", "contradicts"])


def get_paragraph_for_axiom(axiom_id: str) -> dict | None:
    """Look up the source-essay paragraph this axiom was extracted
    from. Returns {essay_slug, paragraph_idx, text} or None.

    The paragraph text is reconstructed by reading the essay file from
    `ESSAYS_DIR` and chunking it the same way the ingestion did. We
    cannot rely on `passages.sqlite` here because /reason can run on
    essays that were never put through the legacy ingestion path.
    """
    a = get_axiom(axiom_id)
    if not a:
        return None
    return _read_paragraph(a["essay_slug"], int(a["paragraph_idx"]))


_PARAGRAPH_CACHE: dict[str, list[str]] = {}


def _read_paragraph(essay_slug: str, paragraph_idx: int) -> dict | None:
    """Return paragraph text from disk, using the same chunking rules
    as the ingestion pipeline so paragraph_idx matches what the
    extractor stamped on each axiom.

    We deliberately import `parse_essay` and `chunk_essay` rather than
    re-implementing the splitter — the chunker's behaviour (header
    stripping, inline-link cleanup, skip-tiny-paragraph rule) is
    non-trivial and silently diverges from a naive `split('\\n\\n')`.
    Caches per-essay so repeated lookups within a session are fast.
    """
    from ..config import ESSAYS_DIR
    from ..ingest import parse_essay, chunk_essay
    if essay_slug not in _PARAGRAPH_CACHE:
        path = ESSAYS_DIR / f"{essay_slug}.txt"
        if not path.exists():
            return None
        try:
            essay = parse_essay(path)
            chunks = chunk_essay(essay)
        except Exception:
            return None
        _PARAGRAPH_CACHE[essay_slug] = [c.text for c in chunks]
    paras = _PARAGRAPH_CACHE[essay_slug]
    if 0 <= paragraph_idx < len(paras):
        return {"essay_slug": essay_slug,
                "paragraph_idx": paragraph_idx,
                "text": paras[paragraph_idx]}
    return None


def essay_axioms(essay_slug: str, *, criterion: str = "importance",
                  n: int = 20) -> list[dict]:
    """Top-N axioms from a given essay by chosen criterion.

    Criteria:
      * 'importance' — proxy: in-degree on refines/implies/equivalent
        (the "load-bearing" axioms downstream of this one)
      * 'centrality' — total in-degree across all edge types
      * 'recent' — most recently created
    """
    axs = reason_db.list_axioms(essay_slug=essay_slug, limit=10000)
    if not axs:
        return []
    if criterion == "recent":
        axs.sort(key=lambda a: a.get("created_at", 0), reverse=True)
        return axs[:n]
    edges = list_edges(limit=20000)
    if criterion == "importance":
        wanted = {"refines", "implies", "equivalent"}
        deg: Counter = Counter()
        for e in edges:
            if e["type"] in wanted:
                deg[e["to_axiom_id"]] += 1
                deg[e["from_axiom_id"]] += 1
        axs.sort(key=lambda a: deg.get(a["id"], 0), reverse=True)
        return axs[:n]
    if criterion == "centrality":
        deg = Counter()
        for e in edges:
            deg[e["to_axiom_id"]] += 1
            deg[e["from_axiom_id"]] += 1
        axs.sort(key=lambda a: deg.get(a["id"], 0), reverse=True)
        return axs[:n]
    raise ValueError(f"unknown criterion: {criterion}")


def cross_essay_edge_density(essay_a: str, essay_b: str) -> float:
    """Edge density between two essays = (edges between them) /
    (n_axioms_a × n_axioms_b). Used by the AUDITOR to spot essay pairs
    that should be more connected than they are."""
    if essay_a == essay_b:
        return 0.0
    axs = list_axioms(limit=20000)
    by_essay = defaultdict(list)
    for a in axs:
        by_essay[a["essay_slug"]].append(a["id"])
    a_ids = set(by_essay.get(essay_a, []))
    b_ids = set(by_essay.get(essay_b, []))
    if not a_ids or not b_ids:
        return 0.0
    n = 0
    for e in list_edges(limit=20000):
        fr, to = e["from_axiom_id"], e["to_axiom_id"]
        if (fr in a_ids and to in b_ids) or (fr in b_ids and to in a_ids):
            n += 1
    return n / (len(a_ids) * len(b_ids))


# ---------------------------------------------------------------------------
# 2. INVARIANT PROBES (cheap, deterministic; coordinator uses these)
# ---------------------------------------------------------------------------

def paragraph_coverage() -> dict:
    """The "no-orphan-paragraph" invariant.

    Defined as: the set of (essay_slug, paragraph_idx) pairs that have
    at least one approved axiom RIGHT NOW. By construction this set's
    fraction is 1.0 (we cannot have an axiom anchored to a non-existent
    paragraph). The semantic value is the COUNT — it tracks how many
    distinct paragraphs the corpus is anchored to.

    The actual structural invariant is: a delete/merge action that
    would drop a paragraph from this set is rejected by the coordinator.
    Since the agent system is overwhelmingly additive, the count grows
    monotonically.
    """
    axs = list_axioms(limit=20000)
    if not axs:
        return {"covered": 0, "total": 0, "fraction": 1.0}
    covered = {(a["essay_slug"], int(a["paragraph_idx"])) for a in axs}
    return {"covered": len(covered), "total": len(covered),
            "fraction": 1.0}


def paragraph_coverage_strict(essays_seen: list[str] | None = None) -> dict:
    """Diagnostic (NOT an invariant): of all paragraphs in essays we've
    extracted from, what fraction has ≥1 approved axiom?

    Uses the canonical chunker (matches the extractor's paragraph
    indexing). Numbers materially below 1.0 are EXPECTED — many
    paragraphs are narrative connectives without distinct claims to
    extract. Useful for the rubric report, not as a stop condition.
    """
    from ..ingest import parse_essay, chunk_essay
    axs = list_axioms(limit=20000)
    by_essay: dict[str, set[int]] = defaultdict(set)
    for a in axs:
        by_essay[a["essay_slug"]].add(int(a["paragraph_idx"]))
    if essays_seen is None:
        essays_seen = list(by_essay.keys())
    from ..config import ESSAYS_DIR
    total = 0
    covered = 0
    for slug in essays_seen:
        path = ESSAYS_DIR / f"{slug}.txt"
        if not path.exists():
            continue
        try:
            essay = parse_essay(path)
            chunks = chunk_essay(essay)
        except Exception:
            continue
        n = len(chunks)
        total += n
        covered += len([i for i in by_essay.get(slug, set()) if 0 <= i < n])
    fraction = covered / total if total else 1.0
    return {"covered": covered, "total": total, "fraction": fraction}


def verbatim_diversity() -> dict:
    """Distinct verbatims / total approved axioms. Tolerated to drop
    by 10% of the prior session's value (existing /reason convention)."""
    axs = list_axioms(limit=20000)
    if not axs:
        return {"distinct": 0, "n_axioms": 0, "ratio": 1.0}
    verbs = {a["verbatim"] for a in axs}
    return {"distinct": len(verbs), "n_axioms": len(axs),
            "ratio": len(verbs) / len(axs)}


def synthesis_density() -> dict:
    """Fraction of axioms with ≥1 edge to an axiom in a DIFFERENT
    essay. Target ≥ 0.70 per the rubric."""
    axs = list_axioms(limit=20000)
    if not axs:
        return {"with_cross_essay_edge": 0, "n_axioms": 0, "fraction": 0.0}
    by_id = {a["id"]: a for a in axs}
    edges = list_edges(limit=40000)
    has_cross: set[str] = set()
    for e in edges:
        fa = by_id.get(e["from_axiom_id"])
        ta = by_id.get(e["to_axiom_id"])
        if not fa or not ta:
            continue
        if fa["essay_slug"] != ta["essay_slug"]:
            has_cross.add(fa["id"])
            has_cross.add(ta["id"])
    return {"with_cross_essay_edge": len(has_cross),
            "n_axioms": len(axs),
            "fraction": len(has_cross) / len(axs)}


_PRESCRIPTIVE_MODALITIES = {"prescribed", "required", "must", "should"}
_PRESCRIPTIVE_PRED_TOKENS = {"must", "should", "requires", "needs",
                              "prescribed", "required", "mandate",
                              "mandates", "imperative"}
_PRESCRIPTIVE_NATURAL_PREFIXES = (
    "founders must", "founders should", "founders need", "founders ought",
    "startups must", "startups should", "startups need", "startups ought",
    "you must", "you should", "you need", "you ought",
    "the founder must", "the founder should",
)
_TENSION_EDGE_TYPES = {"overrides", "contradicts", "refines"}


def _is_prescriptive(a: dict) -> bool:
    """Heuristic: does this axiom express a prescription (a should-do
    rule rather than a descriptive observation)? Used by tension_coverage
    and the AUDITOR to identify rules that need exception handling."""
    mod = (a.get("modality") or "").lower()
    if mod in _PRESCRIPTIVE_MODALITIES:
        return True
    pred = (a.get("predicate") or "").lower()
    pred_tokens = {t for t in pred.replace("_", " ").split() if t}
    if pred_tokens & _PRESCRIPTIVE_PRED_TOKENS:
        return True
    nat = (a.get("natural") or "").lower()
    return any(nat.startswith(p) for p in _PRESCRIPTIVE_NATURAL_PREFIXES)


def tension_coverage() -> dict:
    """Fraction of prescriptive axioms with ≥1 tension partner
    (overrides / contradicts / refines edge). Target ≥ 0.80 per the
    rubric."""
    axs = list_axioms(limit=20000)
    prescr = [a for a in axs if _is_prescriptive(a)]
    if not prescr:
        return {"prescriptive": 0, "with_tension": 0, "fraction": 0.0}
    edges = list_edges(limit=40000)
    has_tension: set[str] = set()
    for e in edges:
        if e["type"] in _TENSION_EDGE_TYPES:
            has_tension.add(e["from_axiom_id"])
            has_tension.add(e["to_axiom_id"])
    n = sum(1 for a in prescr if a["id"] in has_tension)
    return {"prescriptive": len(prescr), "with_tension": n,
            "fraction": n / len(prescr)}


# ---------------------------------------------------------------------------
# 3. DIAGNOSTIC COMPUTATIONS (heavier; AUDITOR uses these)
# ---------------------------------------------------------------------------

def cross_essay_edge_matrix() -> dict:
    """Per-essay-pair edge counts. Returns
        {essay_a: {essay_b: count}, ...}
    Useful for spotting essay pairs with low or zero connection density."""
    axs = list_axioms(limit=20000)
    by_id = {a["id"]: a["essay_slug"] for a in axs}
    matrix: dict[str, Counter] = defaultdict(Counter)
    for e in list_edges(limit=40000):
        sa = by_id.get(e["from_axiom_id"])
        sb = by_id.get(e["to_axiom_id"])
        if not sa or not sb:
            continue
        matrix[sa][sb] += 1
        if sa != sb:
            matrix[sb][sa] += 1
    return {a: dict(c) for a, c in matrix.items()}


def prescriptive_tension_map() -> dict:
    """For each prescriptive axiom, list the IDs of its tension
    partners (or empty list). Returns
        {axiom_id: {axiom_natural, essay_slug, tensions: [...]}}
    """
    axs = list_axioms(limit=20000)
    prescr = [a for a in axs if _is_prescriptive(a)]
    edges = list_edges(limit=40000)
    by_axiom: dict[str, list[dict]] = defaultdict(list)
    for e in edges:
        if e["type"] not in _TENSION_EDGE_TYPES:
            continue
        by_axiom[e["from_axiom_id"]].append(e)
        by_axiom[e["to_axiom_id"]].append(e)
    out: dict[str, dict] = {}
    for a in prescr:
        out[a["id"]] = {
            "axiom_natural": a["natural"],
            "essay_slug": a["essay_slug"],
            "tensions": by_axiom.get(a["id"], []),
        }
    return out


def island_axioms() -> list[dict]:
    """Approved axioms with ZERO cross-essay edges. The Linker's
    primary work queue."""
    axs = list_axioms(limit=20000)
    by_id = {a["id"]: a for a in axs}
    cross_edges_by_axiom: dict[str, int] = defaultdict(int)
    for e in list_edges(limit=40000):
        fa = by_id.get(e["from_axiom_id"])
        ta = by_id.get(e["to_axiom_id"])
        if not fa or not ta:
            continue
        if fa["essay_slug"] != ta["essay_slug"]:
            cross_edges_by_axiom[fa["id"]] += 1
            cross_edges_by_axiom[ta["id"]] += 1
    return [a for a in axs if cross_edges_by_axiom.get(a["id"], 0) == 0]


def predicate_concentration() -> dict:
    """Top predicates by usage + a Herfindahl-style concentration
    score. High concentration = vocabulary collapse; low = vocabulary
    fragmentation. Both are bad in extremes."""
    axs = list_axioms(limit=20000)
    if not axs:
        return {"top": [], "n_predicates": 0, "herfindahl": 0.0}
    counts = Counter(a["predicate"] for a in axs)
    total = sum(counts.values())
    fractions = [n / total for n in counts.values()]
    herfindahl = sum(f * f for f in fractions)
    top = counts.most_common(10)
    return {"top": [{"predicate": p, "n": n} for p, n in top],
            "n_predicates": len(counts),
            "herfindahl": herfindahl}


def corpus_stats() -> dict:
    """Single-call summary used by the AUDITOR and by the agent UI's
    live status bar. All five metrics + a few diagnostics.

    Reports both paragraph_coverage flavours:
      * `paragraph_coverage` — the no-orphan invariant (always 1.0 by
        construction; the count is what matters across passes)
      * `paragraph_coverage_strict` — diagnostic: fraction of source
        paragraphs that produced any axiom. Below 1.0 is normal.
    """
    pc = paragraph_coverage()
    pc_strict = paragraph_coverage_strict()
    vd = verbatim_diversity()
    sd = synthesis_density()
    tc = tension_coverage()
    pred = predicate_concentration()
    edges = list_edges(limit=40000)
    edge_type_counts = Counter(e["type"] for e in edges)
    return {
        "paragraph_coverage": pc,
        "paragraph_coverage_strict": pc_strict,
        "verbatim_diversity": vd,
        "synthesis_density": sd,
        "tension_coverage": tc,
        "predicate_concentration": pred,
        "n_axioms": vd["n_axioms"],
        "n_edges": len(edges),
        "edge_type_counts": dict(edge_type_counts),
    }


# ---------------------------------------------------------------------------
# Helpers for the coordinator's invariant gate
# ---------------------------------------------------------------------------

def verbatim_is_substring(verbatim: str, paragraph_text: str) -> bool:
    """The Reader/Linker invariant: every proposed axiom's `verbatim`
    must be a contiguous substring of its source paragraph (after
    whitespace normalisation). This catches LLM hallucinations at
    apply-time.

    Strict per-paragraph check. New agent proposals MUST satisfy this.
    """
    if not verbatim or not paragraph_text:
        return False
    norm_v = " ".join(verbatim.split())
    norm_p = " ".join(paragraph_text.split())
    return norm_v in norm_p


def verbatim_is_in_essay(verbatim: str, essay_slug: str) -> bool:
    """Looser fallback: the verbatim is a substring of the FULL essay
    text (with paragraphs concatenated). Used when validating legacy
    axioms whose verbatims may span paragraph boundaries — the
    existing /reason extractor allowed this.

    The agent system never PRODUCES legacy-style multi-paragraph
    verbatims (the strict check above blocks them) but it must be able
    to read them.
    """
    if not verbatim:
        return False
    from ..config import ESSAYS_DIR
    from ..ingest import parse_essay, chunk_essay
    path = ESSAYS_DIR / f"{essay_slug}.txt"
    if not path.exists():
        return False
    try:
        essay = parse_essay(path)
        chunks = chunk_essay(essay)
    except Exception:
        return False
    full = " ".join(" ".join(c.text.split()) for c in chunks)
    return " ".join(verbatim.split()) in full


def edge_creates_cycle(from_id: str, to_id: str, edge_type: str) -> bool:
    """For directional inference edges (`refines`, `implies`), reject
    edges that would create a cycle in the existing dependency graph.

    Why: cycles like A refines B refines A are semantically incoherent
    (they assert each axiom is the more-specific version of the other).
    `supports`, `equivalent`, `overrides`, `contradicts` are not
    direction-restricted so we don't apply this gate to them.
    """
    if edge_type not in {"refines", "implies"}:
        return False
    if from_id == to_id:
        return True
    # BFS from `to_id` along outgoing edges of the same type; if we
    # ever reach `from_id`, a cycle would form.
    visited: set[str] = {to_id}
    queue: deque = deque([to_id])
    while queue:
        cur = queue.popleft()
        with reason_db.conn() as c:
            rows = c.execute(
                "SELECT to_axiom_id FROM edges WHERE status='approved' "
                "AND type=? AND from_axiom_id=?",
                (edge_type, cur),
            ).fetchall()
        for r in rows:
            tgt = r["to_axiom_id"]
            if tgt == from_id:
                return True
            if tgt in visited:
                continue
            visited.add(tgt)
            queue.append(tgt)
    return False


def edge_already_exists(from_id: str, to_id: str, edge_type: str) -> bool:
    """Idempotency guard: an edge of the same type between the same
    pair already exists. We never auto-merge directionality variations
    here — `A supports B` and `B supports A` are technically different
    rows; the LLM can propose either."""
    with reason_db.conn() as c:
        row = c.execute(
            """SELECT 1 FROM edges
               WHERE status='approved' AND type=?
                 AND from_axiom_id=? AND to_axiom_id=? LIMIT 1""",
            (edge_type, from_id, to_id),
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Cache management for callers that just mutated the graph
# ---------------------------------------------------------------------------

def invalidate() -> None:
    """Force the cached axiom index to refresh on next access. Called
    by the coordinator after any successful apply."""
    _invalidate_caches()
