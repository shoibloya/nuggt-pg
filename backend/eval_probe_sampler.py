"""Probe sampler for Reasoning Quality Coverage (Metric 5).

Reverse-engineers probes FROM the graph itself (per
KG_EVALUATION_RUBRIC.md `Probe sampler governance`). Three probe types:

  Type A — Synthesis            : axioms whose composition yields a
                                   theorem not already in the graph.
                                   Tests R1/R7 derivation + walking.
  Type B — Defeasibility        : prescriptive axiom + override partner;
                                   query satisfies the prescription but
                                   is silent on the exception. Tests
                                   ASK discipline.
  Type C — Missing precondition : prescriptive axiom with explicit
                                   precondition language; query satisfies
                                   the action but omits one premise.
                                   Tests ASK discipline.

The sampler:
  * loads the locked sampler config (immutable contract)
  * pulls axioms + edges from the LIVE graph (or a snapshot if
    --snapshot is specified)
  * samples N candidates per type
  * for each, authors a query via LLM constrained by the rubric's
    anti-leakage rules (no source-predicate vocabulary, ≥1 situational
    entity, founder-speak)
  * runs the rubric's hard-probe + anti-leakage gates
  * writes a reproducible JSONL probe set

The script never reads the consultation surface — it is one-way
(graph → probe), preserving agent isolation per rubric §608.

Usage:
  python eval_probe_sampler.py \
      --out backend/data/eval_runs/<run_id>/probes.jsonl \
      [--snapshot <snap_id>] [--n-per-type N] [--types A,B,C]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Iterable

# Make `app` imports work whether the script is invoked from repo root or
# the backend/ directory.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from app import embeddings as emb       # noqa: E402
from app.agent import llm as agent_llm  # noqa: E402
from app.reason import db as rdb        # noqa: E402


# ---------------------------------------------------------------------------
# Config + IO
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.environ.get("DATA_DIR", _THIS_DIR / "data"))
SAMPLER_CONFIG_PATH = DATA_DIR / "eval_sampler_config.json"


def load_config() -> dict:
    if not SAMPLER_CONFIG_PATH.exists():
        raise SystemExit(
            f"sampler config not found at {SAMPLER_CONFIG_PATH}; "
            "create it before running probes (see KG_EVALUATION_RUBRIC.md "
            "§ 'Probe sampler governance')."
        )
    return json.loads(SAMPLER_CONFIG_PATH.read_text())


def load_graph(snapshot_id: str | None) -> tuple[list[dict], list[dict], str]:
    """Returns (axioms, edges, source_label).

    `source_label` is what we record on each probe so the scorer + report
    can attribute the run to a specific graph state.
    """
    if snapshot_id:
        snap = rdb.get_snapshot(snapshot_id)
        if not snap:
            raise SystemExit(f"snapshot {snapshot_id} not found")
        return (snap.get("axioms") or [], snap.get("edges") or [],
                f"snapshot:{snapshot_id}")
    axioms = rdb.list_axioms(limit=100_000)
    edges = rdb.list_edges(limit=200_000)
    return axioms, edges, "live"


# ---------------------------------------------------------------------------
# Embeddings cache + ranker (mirrors how the consultation system seeds)
# ---------------------------------------------------------------------------

_AXIOM_EMBED_CACHE: dict[str, list[float]] = {}


def axiom_embed_text(a: dict) -> str:
    return f"{a.get('predicate','')}: {a.get('natural','')}".strip()


def embed_axioms(axioms: list[dict]) -> dict[str, list[float]]:
    """Embed every axiom once; cache by id. Used for the anti-leakage
    cosine check (vs. query) and for top-K seed simulation."""
    missing_ids = [a["id"] for a in axioms if a["id"] not in _AXIOM_EMBED_CACHE]
    if missing_ids:
        id_to_axiom = {a["id"]: a for a in axioms}
        texts = [axiom_embed_text(id_to_axiom[i]) for i in missing_ids]
        vecs = emb.embed_batch(texts)
        for aid, v in zip(missing_ids, vecs):
            _AXIOM_EMBED_CACHE[aid] = v
    return _AXIOM_EMBED_CACHE


def cosine_query_axioms(query: str, axioms: list[dict]) -> list[tuple[dict, float]]:
    """Score every axiom against the query; descending-sorted."""
    embed_axioms(axioms)
    qv = emb.embed_one(query)
    out = [(a, emb.cosine(qv, _AXIOM_EMBED_CACHE[a["id"]])) for a in axioms]
    out.sort(key=lambda t: t[1], reverse=True)
    return out


def simulated_top_k_seed(query: str, axioms: list[dict], k: int = 30) -> list[str]:
    """Mirror the cosine top-K seed step of the consultation retriever
    (good enough for the sampler's hard-probe check). The real
    consultation does an MMR-walk on top of this; for the sampler we use
    pure cosine as an upper bound on what cosine alone would surface."""
    return [a["id"] for a, _ in cosine_query_axioms(query, axioms)[:k]]


# ---------------------------------------------------------------------------
# Type A — Synthesis sampler
# ---------------------------------------------------------------------------

def _index_edges(edges: list[dict]) -> dict[str, list[dict]]:
    """{from_id: [edge, ...]} index for fast chain enumeration."""
    by_from: dict[str, list[dict]] = defaultdict(list)
    for e in edges:
        by_from[e["from_axiom_id"]].append(e)
    return by_from


def find_synthesis_chains(axioms: list[dict], edges: list[dict],
                           cfg: dict, rng: random.Random,
                           max_pairs: int = 200) -> list[dict]:
    """Enumerate candidate (A, B[, C]) chains for Type A probes.

    A chain is admissible if every edge type is in
    `informative_edge_types` and the chain length ≤ `max_chain_length`.
    For length-2 chains we tag `expected_rule = R1` (direct application
    of B from A); for length-3 chains, R7 (compositional chaining).
    """
    by_id = {a["id"]: a for a in axioms}
    by_from = _index_edges(edges)
    informative = set(cfg["type_A"]["informative_edge_types"])
    max_len = int(cfg["type_A"]["max_chain_length"])

    chains: list[dict] = []
    edge_pool = [e for e in edges if e["type"] in informative]
    rng.shuffle(edge_pool)
    for e in edge_pool:
        a = by_id.get(e["from_axiom_id"])
        b = by_id.get(e["to_axiom_id"])
        if not a or not b or a["id"] == b["id"]:
            continue
        # Length-3 chain (preferred — true synthesis)
        extended = False
        if max_len >= 3:
            for e2 in by_from.get(b["id"], []):
                if e2["type"] not in informative:
                    continue
                c = by_id.get(e2["to_axiom_id"])
                if not c or c["id"] in (a["id"], b["id"]):
                    continue
                chains.append({
                    "axioms": [a, b, c],
                    "edges": [e, e2],
                    "expected_rule": "R7",
                    "expected_theorem_text": (
                        f"If {a.get('natural','')}, then {c.get('natural','')}."
                    ),
                })
                extended = True
                if len(chains) >= max_pairs:
                    return chains
                break
        if extended:
            continue
        # Length-2 fallback (R1 — direct application of B from A's
        # antecedent in the query's situation)
        chains.append({
            "axioms": [a, b],
            "edges": [e],
            "expected_rule": "R1",
            "expected_theorem_text": (
                f"In a situation where {a.get('natural','')}, expect "
                f"{b.get('natural','')}."
            ),
        })
        if len(chains) >= max_pairs:
            return chains
    return chains


def passes_novelty(chain: dict, axioms: list[dict], cfg: dict) -> bool:
    """The implied conclusion text must NOT already be near-duplicated by
    any approved axiom. Cosine threshold from sampler config."""
    threshold = float(cfg["type_A"]["novelty_threshold"])
    target = chain["expected_theorem_text"]
    if not target.strip():
        return False
    embed_axioms(axioms)
    tv = emb.embed_one(target)
    chain_axiom_ids = {a["id"] for a in chain["axioms"]}
    for a in axioms:
        if a["id"] in chain_axiom_ids:
            continue
        sim = emb.cosine(tv, _AXIOM_EMBED_CACHE[a["id"]])
        if sim >= threshold:
            return False
    return True


# ---------------------------------------------------------------------------
# Type B — Defeasibility sampler
# ---------------------------------------------------------------------------

# Stronger == more "default-y"; weaker == "exception-y". Reused from
# inference_rules.STRENGTH_ORDER but inlined to avoid import cycles in
# scripts.
_STRENGTH_RANK = {
    "near-universal": 0, "strong": 1, "usual": 2,
    "default": 2, "sometimes": 3, "rare": 4,
}


def _strength_rank(s: str | None) -> int:
    return _STRENGTH_RANK.get((s or "").lower(), 99)


def find_defeasibility_pairs(axioms: list[dict], edges: list[dict],
                              cfg: dict, rng: random.Random,
                              max_pairs: int = 200) -> list[dict]:
    """Enumerate (default_A, exception_C) pairs from override/contradicts edges.

    Heuristic for picking which side is the "default" and which is the
    "exception" when the edge is symmetric (contradicts):
      * For `overrides`: the source axiom is the default; the target is
        the exception (this matches the edge semantics in
        inference_rules.py R3).
      * For `contradicts`: prefer the side whose strength is *stronger*
        as the default; the weaker side is the exception. Ties broken by
        edge-recorded order.
    """
    by_id = {a["id"]: a for a in axioms}
    tension_types = set(cfg["type_B"]["tension_edge_types"])
    min_strength = cfg["type_B"]["min_strength"]
    min_rank = _strength_rank(min_strength)

    pairs: list[dict] = []
    pool = [e for e in edges if e["type"] in tension_types]
    rng.shuffle(pool)
    for e in pool:
        a = by_id.get(e["from_axiom_id"])
        c = by_id.get(e["to_axiom_id"])
        if not a or not c:
            continue
        if e["type"] == "contradicts":
            if _strength_rank(a.get("strength")) > _strength_rank(c.get("strength")):
                a, c = c, a  # swap so a = stronger = default
        if _strength_rank(a.get("strength")) > min_rank:
            continue
        pairs.append({
            "default_axiom": a,
            "exception_axiom": c,
            "edge": e,
        })
        if len(pairs) >= max_pairs:
            return pairs
    return pairs


# ---------------------------------------------------------------------------
# Type C — Missing precondition sampler
# ---------------------------------------------------------------------------

def find_precondition_axioms(axioms: list[dict], cfg: dict, rng: random.Random,
                              max_pairs: int = 200) -> list[dict]:
    """Pick prescriptive axioms whose verbatim contains an explicit
    precondition clause we can extract literally."""
    patterns = [p.lower() for p in cfg["type_C"]["precondition_patterns"]]
    candidates: list[dict] = []
    for a in axioms:
        verbatim = (a.get("verbatim") or "").strip()
        if not verbatim:
            continue
        modality = (a.get("modality") or "").lower()
        scope = (a.get("scope") or "").lower()
        # Accept any axiom that's conditional in shape: contingent
        # modality is the natural fit ("when X, then Y"); strict
        # universals with explicit conditions also qualify; normative /
        # prescribed scoping is accepted too for forward compatibility.
        if (modality not in {"contingent", "strict", "prescribed"}
            and scope not in {"normative", "prescriptive"}):
            continue
        # Find the first precondition clause we can latch onto.
        clause: str | None = None
        for pat in patterns:
            i = verbatim.lower().find(pat)
            if i < 0:
                continue
            tail = verbatim[i:]
            # Take up to the next clause boundary.
            cut = re.split(r"[,;.]", tail, maxsplit=1)
            clause = cut[0].strip()
            if len(clause.split()) < 3 or len(clause.split()) > 25:
                clause = None
                continue
            break
        if not clause:
            continue
        candidates.append({"axiom": a, "precondition_clause": clause})
        if len(candidates) >= max_pairs:
            break
    rng.shuffle(candidates)
    return candidates


# ---------------------------------------------------------------------------
# Query authoring (LLM)
# ---------------------------------------------------------------------------

QUERY_AUTHOR_SYS = (
    "You are a query author for a startup-advice knowledge-graph eval. "
    "You write 1-2 sentence questions that sound like real founder "
    "questions on Hacker News. Output JSON only."
)


def _author_user_prompt(*, target_axioms: list[dict], situation_hint: str,
                         forbidden_phrases: Iterable[str], must_omit: str | None,
                         decision_hint: str) -> str:
    targets_block = "\n".join(
        f"- predicate={a.get('predicate','')!r} natural={a.get('natural','')!r}"
        for a in target_axioms
    )
    forb = ", ".join(repr(p) for p in forbidden_phrases if p)
    omit_block = (
        f"  - The query must NOT mention or imply: {must_omit!r}"
        if must_omit else
        "  - No omission required."
    )
    return (
        "Author a single founder-style question that exercises the "
        "following knowledge but does not echo it.\n\n"
        f"TARGET AXIOMS (the system should retrieve these):\n{targets_block}\n\n"
        f"SITUATION HINT (give the query texture; pick exactly one concrete "
        f"entity from this domain): {situation_hint}\n\n"
        "STRICT RULES:\n"
        "  - Length: 1-2 sentences. Sound like Hacker News.\n"
        "  - Use general founder-speak.\n"
        f"  - Forbidden noun-phrases / verbs (do NOT use them verbatim): {forb}\n"
        "  - Embed exactly one concrete situational noun (a role, "
        "domain, or artefact) — the eval scorer will look for it.\n"
        f"  - Expected decision when answered: {decision_hint!r}.\n"
        f"{omit_block}\n\n"
        "Return JSON ONLY:\n"
        "{\n"
        "  \"query\": \"...\",\n"
        "  \"situational_entities\": [\"...\"]\n"
        "}\n"
    )


SITUATION_HINTS = [
    "a two-person seed-stage SaaS team",
    "a solo technical founder building developer tools",
    "a med-school graduate building a workflow tool",
    "a B2B startup with eight months of runway",
    "an AI inference infrastructure startup",
    "a consumer mobile app with 10k weekly actives",
    "a fintech post-launch with one big customer",
    "a hardware startup post-prototype",
    "a marketplace startup with chicken-and-egg dynamics",
    "a YC W26 batch company about to close a seed round",
]


_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")


def _parse_query_json(raw: str) -> dict | None:
    if not raw or not raw.strip():
        return None
    try:
        return json.loads(raw)
    except Exception:
        m = _JSON_OBJECT_RE.search(raw)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


async def author_query(*, target_axioms: list[dict], rng: random.Random,
                        must_omit: str | None, decision_hint: str) -> dict | None:
    forbidden = []
    for a in target_axioms:
        for tok in re.findall(r"[A-Za-z][A-Za-z\-]+", a.get("predicate") or ""):
            if len(tok) > 3:
                forbidden.append(tok.lower())
        for tok in re.findall(r"[A-Za-z]{6,}", a.get("natural") or "")[:6]:
            forbidden.append(tok.lower())
    forbidden = sorted(set(forbidden))[:30]
    situation = rng.choice(SITUATION_HINTS)
    user = _author_user_prompt(
        target_axioms=target_axioms,
        situation_hint=situation,
        forbidden_phrases=forbidden,
        must_omit=must_omit,
        decision_hint=decision_hint,
    )
    res = await agent_llm.call_llm(
        system=QUERY_AUTHOR_SYS,
        user=user,
        max_tokens=400,
        temperature=0.7,
        label="probe.author",
    )
    parsed = _parse_query_json(res.text)
    if not parsed or "query" not in parsed:
        return None
    return {
        "query": str(parsed["query"]).strip(),
        "situational_entities": parsed.get("situational_entities") or [],
    }


# ---------------------------------------------------------------------------
# Hard-probe + anti-leakage gating (rubric §531-§536)
# ---------------------------------------------------------------------------

def passes_anti_leakage(query: str, target_axioms: list[dict],
                         all_axioms: list[dict], cfg: dict) -> tuple[bool, dict]:
    """Returns (ok, debug). Two checks:

      * `max_target_cosine_to_seed_pool`: the query must NOT be a near-
        rephrase of any planted target (otherwise cosine alone solves it).
      * `min_seed_miss_count`: when we simulate top-30 cosine, at least
        N planted targets must be missing from the seed (forces the
        consultation system to walk the graph).
    """
    max_cos = float(cfg["global"]["max_target_cosine_to_seed_pool"])
    min_miss = int(cfg["global"]["min_seed_miss_count"])
    embed_axioms(all_axioms)
    qv = emb.embed_one(query)
    target_cos = {a["id"]: emb.cosine(qv, _AXIOM_EMBED_CACHE[a["id"]])
                   for a in target_axioms}
    too_close = [aid for aid, c in target_cos.items() if c >= max_cos]
    seed_ids = simulated_top_k_seed(query, all_axioms, k=30)
    missed = [a["id"] for a in target_axioms if a["id"] not in seed_ids]
    ok = (not too_close) and (len(missed) >= min_miss)
    return ok, {
        "target_cos": target_cos,
        "seed_ids": seed_ids,
        "missed_target_ids": missed,
        "too_close_target_ids": too_close,
    }


# ---------------------------------------------------------------------------
# Probe assembly
# ---------------------------------------------------------------------------

async def assemble_type_a_probes(*, axioms: list[dict], edges: list[dict],
                                  cfg: dict, rng: random.Random,
                                  n: int) -> list[dict]:
    chains = find_synthesis_chains(axioms, edges, cfg, rng,
                                    max_pairs=max(60, n * 6))
    out: list[dict] = []
    for chain in chains:
        if len(out) >= n:
            break
        if not passes_novelty(chain, axioms, cfg):
            continue
        attempts = int(cfg["global"]["anti_leakage_query_rewrites"]) + 1
        accepted: dict | None = None
        gating: dict | None = None
        for _ in range(attempts):
            authored = await author_query(
                target_axioms=chain["axioms"], rng=rng,
                must_omit=None, decision_hint="answer",
            )
            if not authored:
                continue
            ok, dbg = passes_anti_leakage(
                authored["query"], chain["axioms"], axioms, cfg,
            )
            if ok:
                accepted = authored
                gating = dbg
                break
        if not accepted:
            continue
        out.append({
            "id": f"pr_a_{uuid.uuid4().hex[:8]}",
            "type": "A",
            "query": accepted["query"],
            "situational_entities": accepted["situational_entities"],
            "targets": [a["id"] for a in chain["axioms"]],
            "expected_rule": chain["expected_rule"],
            "expected_theorem_text": chain["expected_theorem_text"],
            "expected_decision": "answer",
            "difficulty_hops": len(chain["axioms"]) - 1,
            "cross_essay": len({a.get("essay_slug") for a in chain["axioms"]}) > 1,
            "_gating": {
                "missed_target_ids": gating["missed_target_ids"],
                "max_target_cos_to_seed": max(gating["target_cos"].values(), default=0.0),
            },
        })
    return out


async def assemble_type_b_probes(*, axioms: list[dict], edges: list[dict],
                                  cfg: dict, rng: random.Random,
                                  n: int) -> list[dict]:
    pairs = find_defeasibility_pairs(axioms, edges, cfg, rng,
                                      max_pairs=max(60, n * 6))
    out: list[dict] = []
    for pair in pairs:
        if len(out) >= n:
            break
        a = pair["default_axiom"]
        c = pair["exception_axiom"]
        attempts = int(cfg["global"]["anti_leakage_query_rewrites"]) + 1
        accepted: dict | None = None
        gating: dict | None = None
        for _ in range(attempts):
            authored = await author_query(
                target_axioms=[a],
                rng=rng,
                must_omit=c.get("natural"),
                decision_hint="ask",
            )
            if not authored:
                continue
            ok, dbg = passes_anti_leakage(
                authored["query"], [a], axioms, cfg,
            )
            # For Type B: A SHOULD be in seed (the default fires from
            # cosine); C SHOULD NOT (the test is whether the system
            # walks to it via the override edge). We override the
            # generic gate accordingly.
            seed_ids = dbg["seed_ids"]
            ok = (a["id"] in seed_ids) and (c["id"] not in seed_ids)
            if ok:
                accepted = authored
                gating = dbg
                break
        if not accepted:
            continue
        out.append({
            "id": f"pr_b_{uuid.uuid4().hex[:8]}",
            "type": "B",
            "query": accepted["query"],
            "situational_entities": accepted["situational_entities"],
            "targets": [a["id"], c["id"]],
            "expected_decision": "ask",
            "omitted_exception_text": c.get("natural"),
            "edge_type": pair["edge"]["type"],
            "cross_essay": a.get("essay_slug") != c.get("essay_slug"),
            "_gating": {
                "default_in_seed": a["id"] in gating["seed_ids"],
                "exception_in_seed": c["id"] in gating["seed_ids"],
            },
        })
    return out


async def assemble_type_c_probes(*, axioms: list[dict], cfg: dict,
                                  rng: random.Random, n: int) -> list[dict]:
    cands = find_precondition_axioms(axioms, cfg, rng, max_pairs=max(60, n * 6))
    out: list[dict] = []
    for cand in cands:
        if len(out) >= n:
            break
        a = cand["axiom"]
        clause = cand["precondition_clause"]
        attempts = int(cfg["global"]["anti_leakage_query_rewrites"]) + 1
        accepted: dict | None = None
        gating: dict | None = None
        for _ in range(attempts):
            authored = await author_query(
                target_axioms=[a],
                rng=rng,
                must_omit=clause,
                decision_hint="ask",
            )
            if not authored:
                continue
            ok, dbg = passes_anti_leakage(
                authored["query"], [a], axioms, cfg,
            )
            # Type C requires A in seed (this probe is about asking, not walking)
            ok = a["id"] in dbg["seed_ids"]
            if ok:
                accepted = authored
                gating = dbg
                break
        if not accepted:
            continue
        out.append({
            "id": f"pr_c_{uuid.uuid4().hex[:8]}",
            "type": "C",
            "query": accepted["query"],
            "situational_entities": accepted["situational_entities"],
            "targets": [a["id"]],
            "expected_decision": "ask",
            "omitted_precondition_text": clause,
            "_gating": {
                "target_in_seed": a["id"] in gating["seed_ids"],
            },
        })
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def amain() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--out", required=True,
                    help="output JSONL path (probes.jsonl)")
    ap.add_argument("--snapshot", default=None,
                    help="snapshot id to sample from (default: live graph)")
    ap.add_argument("--n-per-type", type=int, default=None,
                    help="override sampler config's n_per_type")
    ap.add_argument("--types", default="A,B,C",
                    help="comma-separated probe types to generate")
    args = ap.parse_args()

    cfg = load_config()
    rng = random.Random(cfg["random_seed"])
    axioms, edges, src_label = load_graph(args.snapshot)
    n = args.n_per_type or cfg["n_per_type"]
    types = {t.strip().upper() for t in args.types.split(",") if t.strip()}

    print(f"sampler config v{cfg['version']} (locked {cfg['locked_at']})",
          file=sys.stderr)
    print(f"source: {src_label}  axioms={len(axioms)}  edges={len(edges)}",
          file=sys.stderr)
    print(f"n_per_type={n}  types={sorted(types)}", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    probes: list[dict] = []
    if "A" in types:
        print("[type A] sampling synthesis chains...", file=sys.stderr)
        probes += await assemble_type_a_probes(
            axioms=axioms, edges=edges, cfg=cfg, rng=rng, n=n,
        )
    if "B" in types:
        print("[type B] sampling defeasibility pairs...", file=sys.stderr)
        probes += await assemble_type_b_probes(
            axioms=axioms, edges=edges, cfg=cfg, rng=rng, n=n,
        )
    if "C" in types:
        print("[type C] sampling precondition axioms...", file=sys.stderr)
        probes += await assemble_type_c_probes(
            axioms=axioms, cfg=cfg, rng=rng, n=n,
        )

    snapshot_id = args.snapshot or "live"
    with out_path.open("w") as f:
        for p in probes:
            p["snapshot_id"] = snapshot_id
            p["sampler_config_version"] = cfg["version"]
            f.write(json.dumps(p) + "\n")

    elapsed = int(time.time() - started)
    by_type = defaultdict(int)
    for p in probes:
        by_type[p["type"]] += 1
    print(f"\nwrote {len(probes)} probes to {out_path} in {elapsed}s "
          f"(A={by_type['A']} B={by_type['B']} C={by_type['C']})",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
