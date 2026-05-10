"""Axis 6 — Application (the headline metric).

For each held-out essay, we synthesize a "situation prompt" implicit in a
representative paragraph, then ask the system to produce PG-style advice
using ONLY the KG (principles + their anchors). We compare against the
held-out paragraph using:
  (a) embedding similarity to the held-out passage,
  (b) Claude-as-judge rubric: "would PG plausibly say this?"

The two are averaged.
"""
from __future__ import annotations

import asyncio
import random
from typing import Any

from .. import llm, llm_cache, embeddings as emb, state as st
from ..config import KG_DB, PASSAGES_DB, MAX_OUTPUT_TOKENS
from ..storage import passages as ps
from ..storage import kg as kgs
from ..logbus import get_bus


SITUATION_SYS = """Convert a Paul Graham essay paragraph into the most natural
first-person founder situation whose answer would be exactly that paragraph.

Constraints:
  - Speak as the founder ("I" / "we"). 2-4 sentences.
  - Make the situation CONCRETE: stage, traction (rough numbers), team size,
    funding state, or whichever 2-3 facts are needed for the paragraph's
    advice to apply unambiguously. Invent reasonable specifics if the
    paragraph is general.
  - End with a clear question.
  - If the paragraph is not advice (anecdote, definition, transition),
    return situation="" and set is_advice=false.

Return strict JSON:
{"is_advice": true|false,
 "situation": "...",
 "expected_topic": "<2-4 words>"}"""


CONSULTANT_SYS = """You are a Paul Graham-style startup consultant who
reasons over a STRUCTURED KG of principles (not just descriptions).

HARD RULES
  - Use ONLY the principles supplied below. No outside PG knowledge.
  - Every retrieved principle is shown with its STRUCTURE:
        * applies_when : conditions that must hold for it to fire
        * fails_when   : exceptions that block it
        * formal       : optional ASP/SMT encoding
  - Edges between principles are also shown:
        * defeasible_default A→B except_when X  (B overrides A when X)
        * refines           A→B                  (A is more specific)
        * contradicts       A↔B under predicate  (explicit tension)
  - APPLY the principles, don't just paraphrase them. For each principle
    decide if it FIRES given the founder's specifics; when several fire,
    use the edges to pick a winner. Plug concrete numbers (revenue,
    runway, headcount, MoM growth) into each principle's logic and show
    the result.
  - Cite each load-bearing claim using the principle's bracketed id,
    e.g. "[P_default_alive]". Place the citation IMMEDIATELY after the
    clause it supports — never cluster at end of paragraph.
  - Don't hedge with "it depends." Use "if X, then Y; if not, Z" only
    when the situation truly underdetermines the answer.

OUTPUT
  - 2-5 short paragraphs in PG's voice (plain, declarative, no jargon).
  - End with a one-sentence recommendation.

Return strict JSON:
{"advice": "...",
 "principles_used": ["P_x", "P_y", ...],
 "recommendation": "<= 1 sentence",
 "tensions_noted": ["<short note>", ...]}"""


JUDGE_SYS = """Compare two answers to a founder's situation. The first is the
held-out PG paragraph (the gold answer). The second is from an automated
consultant.

Score the consultant on FOUR dimensions, each 0..1:

  same_principle      — does the consultant apply the same underlying heuristic
                        as PG? (Not the same words; the same idea.)
  pg_voice            — does it sound like PG: plain, declarative, vivid,
                        free of jargon and hedging?
  concrete_to_situation — does it plug the situation's specifics into the
                        principle (numbers, stage, team), or does it stay
                        generic and platitudinous?
  actionable          — would a founder reading this know what to do
                        differently tomorrow morning?

Return strict JSON:
{"same_principle": 0..1,
 "pg_voice": 0..1,
 "concrete_to_situation": 0..1,
 "actionable": 0..1,
 "reason": "<<= 35 words pointing at the strongest gap>"}"""


async def _build_situation(passage_text: str) -> dict:
    """Returns {is_advice, situation, expected_topic}. Falls back on error.
    Cached: same passage → same situation across iterations."""
    try:
        r = await asyncio.to_thread(
            llm_cache.cached_complete_json,
            system=SITUATION_SYS, user=passage_text,
            max_tokens=MAX_OUTPUT_TOKENS, temperature=0.1,
        )
        if not isinstance(r, dict):
            r = {}
        return {
            "is_advice": bool(r.get("is_advice", True)),
            "situation": (r.get("situation") or "")[:800],
            "expected_topic": (r.get("expected_topic") or "")[:80],
        }
    except Exception:
        return {"is_advice": True, "situation": passage_text[:300], "expected_topic": ""}


def _format_principle_for_apply(p: dict) -> str:
    """Render a principle with its FULL structure (conditions, exceptions,
    formal encoding, concepts) — exactly what the LLM needs to APPLY it
    rather than paraphrase the description."""
    conds = p.get("conditions") or []
    excs = p.get("exceptions") or []
    cond_str = (
        "\n      ".join(f"- {c.get('description','')}"
                        + (f"  [formal: {c.get('formal','')}]" if c.get("formal") else "")
                        for c in conds)
        if conds else "(none — unconditional)"
    )
    exc_str = (
        "\n      ".join(f"- {e.get('description','')}"
                        + (f"  [formal: {e.get('formal','')}]" if e.get("formal") else "")
                        for e in excs)
        if excs else "(none)"
    )
    formal = (p.get("formal") or "").strip()
    formal_kind = (p.get("formal_kind") or "").strip()
    concepts = p.get("concepts") or []
    return (
        f"[{p['id']}] {p.get('name','')}\n"
        f"    description : {p.get('description','')}\n"
        f"    applies_when:\n      {cond_str}\n"
        f"    fails_when  :\n      {exc_str}"
        + (f"\n    formal ({formal_kind or 'asp'}): {formal}" if formal else "")
        + (f"\n    concepts    : {', '.join(concepts)}" if concepts else "")
    )


def _format_edges_for_apply(edges: list[dict]) -> str:
    if not edges:
        return "(no structural edges between the retrieved principles)"
    lines = []
    for e in edges:
        et = e["type"]
        a = e["from"]; b = e["to"]
        props = e.get("props", {})
        if et == "defeasible_default":
            ew = (props.get("except_when") or "").strip()
            lines.append(
                f"  [{a}] defeasible_default→ [{b}]"
                + (f"   except_when: {ew}" if ew else "")
                + f"   ([{a}] is the default; [{b}] overrides when except_when holds)"
            )
        elif et == "refines":
            kind = (props.get("kind") or "specialization").strip()
            lines.append(f"  [{a}] refines→ [{b}]   ({kind}; [{a}] wins where it fires)")
        elif et == "contradicts":
            under = (props.get("under") or "").strip()
            lines.append(
                f"  [{a}] contradicts ↔ [{b}]"
                + (f"   under: {under}" if under else "")
                + "   (explicit tension — pick the side better fit by the situation, "
                "or note in tensions_noted)"
            )
    return "\n".join(lines)


async def _consult(situation: str, principles: list[dict],
                   edges: list[dict] | None = None) -> dict:
    """Score a single situation by APPLYING (not paraphrasing) the
    retrieved principles. The prompt now includes each principle's full
    structure (conditions, exceptions, formal) and the edges between
    them, so the LLM has the material it needs to actually exercise the
    KG. Without this, the application loss measured "can the LLM write
    PG-style prose given some bullet points?" rather than "is the KG's
    structural reasoning useful?".
    """
    if not principles:
        return {"advice": "", "principles_used": []}
    edges = edges or []
    pmd = "\n\n".join(_format_principle_for_apply(p) for p in principles)
    edge_section = _format_edges_for_apply(edges)
    user = (
        f"PRINCIPLES (apply each — does it fire? is it blocked?):\n{pmd}\n\n"
        f"EDGES (use to resolve when several principles fire):\n{edge_section}\n\n"
        f"SITUATION:\n{situation}"
    )
    try:
        r = await asyncio.to_thread(
            llm_cache.cached_complete_json,
            system=CONSULTANT_SYS, user=user,
            max_tokens=MAX_OUTPUT_TOKENS, temperature=0.2,
        )
        return r if isinstance(r, dict) else {"advice": "", "principles_used": []}
    except Exception:
        return {"advice": "", "principles_used": []}


async def _judge(situation: str, gold: str, candidate: str) -> dict:
    user = f"SITUATION:\n{situation}\n\nPG (held-out):\n{gold}\n\nCONSULTANT:\n{candidate}"
    try:
        return await asyncio.to_thread(
            llm_cache.cached_complete_json,
            system=JUDGE_SYS, user=user,
            max_tokens=MAX_OUTPUT_TOKENS, temperature=0.0,
        )
    except Exception:
        return {"same_principle": 0.0, "pg_voice": 0.0,
                "concrete_to_situation": 0.0, "actionable": 0.0}


async def compute(iteration: int, sample_size: int = 12, seed: int = 7) -> dict[str, Any]:
    """Headline metric. Stratification + OOD-aware:
      * Test chunks come from a topic-stratified split (each cluster
        contributes proportionally), so sample variance no longer reflects
        "did we get lucky with the split?"
      * Per-sample we tag the cluster + ood_distance to the nearest
        train essay in the same cluster. The critic sees this so it can
        tell "this sample failed because the topic isn't in the KG"
        from "this sample failed because the principle is wrong."
      * If retrieval finds zero anchored principles, we DO NOT fall back
        to "first-N alphabetical" (which used to inject pure noise).
        Instead we record score=0 with reason='no_principles_retrieved'
        and skip the consultant + judge LLM calls — saving tokens AND
        producing a clean coverage signal.
    """
    bus = get_bus()
    cluster_meta = st.load_cluster_meta()
    essay_clusters: dict[str, int] = cluster_meta.get("essay_clusters") or {}
    test_ood: dict[str, float] = cluster_meta.get("test_ood_distance") or {}

    test_chunks = ps.all_chunks(PASSAGES_DB, split="test")
    test_chunks = [c for c in test_chunks if len(c["text"]) > 200]
    if not test_chunks:
        await bus.emit(level="warn", phase="score", iteration=iteration,
                       message="application: no test chunks available")
        return {"score": 0.0, "n": 0}
    rng = random.Random(seed + iteration)
    sample = rng.sample(test_chunks, k=min(sample_size, len(test_chunks)))

    all_principles = kgs.list_principles(KG_DB)
    if not all_principles:
        await bus.emit(level="metric", phase="score", iteration=iteration,
                       message="application = 0.000 (KG empty)",
                       data={"score": 0.0, "n": 0})
        return {"score": 0.0, "n": 0}

    # Sanity-log the per-sample cluster distribution so the critic + UI can
    # tell at a glance whether the sample was representative.
    cluster_dist: dict[int, int] = {}
    for c in sample:
        cl = essay_clusters.get(c["essay_slug"], -1)
        cluster_dist[cl] = cluster_dist.get(cl, 0) + 1
    await bus.emit(
        level="info", phase="score", iteration=iteration,
        message=f"application: testing on {len(sample)} held-out paragraphs "
                f"(clusters: {cluster_dist})",
        data={"sample_n": len(sample), "cluster_distribution": cluster_dist},
    )

    sem = asyncio.Semaphore(3)
    results: list[dict] = []
    no_principles: list[dict] = []

    async def work(c: dict):
        async with sem:
            essay_slug = c["essay_slug"]
            cluster_id = essay_clusters.get(essay_slug, -1)
            ood_distance = float(test_ood.get(essay_slug, 0.0))
            sit_obj = await _build_situation(c["text"])
            if not sit_obj["is_advice"]:
                return  # don't penalize the system for paragraphs that aren't advice
            situation = sit_obj["situation"]
            try:
                qvec = await asyncio.to_thread(emb.embed_one, situation)
                hits = ps.search_vector(PASSAGES_DB, qvec, k=10)
            except Exception:
                hits = []
            relevant_pids: set[str] = set()
            from ..storage.kg import _conn as kuzu_conn
            kc = kuzu_conn(KG_DB)
            for h in hits:
                try:
                    res = kc.execute(
                        "MATCH (p:Principle)-[:ANCHORED_IN]->(pa:Passage {id:$pid}) RETURN p.id",
                        {"pid": h["id"]},
                    )
                    while res.has_next():
                        relevant_pids.add(res.get_next()[0])
                except Exception:
                    pass
            relevant = []
            for pid in list(relevant_pids)[:10]:
                full = kgs.get_principle_full(KG_DB, pid)
                if full:
                    relevant.append(full)
            relevant_edges = kgs.get_edges_between(KG_DB, [p["id"] for p in relevant])

            if not relevant:
                # Coverage gap, NOT a quality failure. Score 0, no LLM calls.
                # The critic gets a dedicated `no_principles_retrieved` list
                # so it can act on coverage rather than chase phantom
                # principle quality issues.
                rec = {
                    "chunk_id": c["id"], "essay_slug": essay_slug,
                    "cluster": cluster_id, "ood_distance": ood_distance,
                    "score": 0.0, "sim": 0.0,
                    "same_principle": 0.0, "pg_voice": 0.0,
                    "concrete_to_situation": 0.0, "actionable": 0.0,
                    "principles_used": [],
                    "tensions_noted": [],
                    "reason": "no_principles_retrieved",
                    "no_principles_retrieved": True,
                    "n_vector_hits": len(hits),
                    "expected_topic": sit_obj.get("expected_topic", ""),
                }
                results.append(rec)
                no_principles.append({
                    "chunk_id": c["id"], "essay_slug": essay_slug,
                    "cluster": cluster_id, "ood_distance": ood_distance,
                    "expected_topic": sit_obj.get("expected_topic", ""),
                    "n_vector_hits": len(hits),
                })
                return

            consult = await _consult(situation, relevant, relevant_edges)
            advice = consult.get("advice", "")
            try:
                vecs = await asyncio.to_thread(emb.embed_batch, [c["text"], advice or " "])
                sim = (emb.cosine(vecs[0], vecs[1]) + 1) / 2
            except Exception:
                sim = 0.0
            j = await _judge(situation, c["text"], advice or "(no advice produced)")
            sp = float(j.get("same_principle", 0))
            voice = float(j.get("pg_voice", 0))
            concrete = float(j.get("concrete_to_situation", 0))
            actionable = float(j.get("actionable", 0))
            # weighted: same_principle is the most important signal that the KG retrieved/applied
            # the right idea; concrete + actionable measure consultant quality; voice is style.
            judge_score = 0.40 * sp + 0.25 * concrete + 0.20 * actionable + 0.15 * voice
            # 70% judge, 30% embedding similarity. Embedding sim alone is too soft.
            score = 0.70 * judge_score + 0.30 * sim
            results.append({
                "chunk_id": c["id"], "essay_slug": essay_slug,
                "cluster": cluster_id, "ood_distance": ood_distance,
                "score": score, "sim": sim,
                "same_principle": sp, "pg_voice": voice,
                "concrete_to_situation": concrete, "actionable": actionable,
                "principles_used": consult.get("principles_used", []),
                "tensions_noted": consult.get("tensions_noted", []),
                "reason": j.get("reason", ""),
                "no_principles_retrieved": False,
                "n_relevant_principles": len(relevant),
            })

    await asyncio.gather(*(work(c) for c in sample))
    if not results:
        return {"score": 0.0, "n": 0}
    avg = sum(r["score"] for r in results) / len(results)
    # Two slices for the critic: worst overall AND worst-with-coverage-only,
    # so it can distinguish "principle quality is bad here" from
    # "we have no principle for this topic at all."
    worst_overall = sorted(results, key=lambda r: r["score"])[:5]
    worst_with_principles = sorted(
        [r for r in results if not r["no_principles_retrieved"]],
        key=lambda r: r["score"],
    )[:5]

    n_no_principles = len(no_principles)
    coverage_gap_pct = n_no_principles / max(1, len(results))

    await bus.emit(
        level="metric", phase="score", iteration=iteration,
        message=(
            f"application = {avg:.3f} (n={len(results)}) — HEADLINE METRIC "
            f"| coverage gap: {n_no_principles}/{len(results)} "
            f"({coverage_gap_pct:.0%}) had no principles retrieved"
        ),
        data={
            "score": avg,
            "samples": results,
            "worst": worst_overall,
            "worst_with_principles": worst_with_principles,
            "no_principles_retrieved": no_principles,
            "n_no_principles": n_no_principles,
            "coverage_gap_pct": coverage_gap_pct,
            "cluster_distribution": cluster_dist,
        },
    )
    return {
        "score": avg,
        "n": len(results),
        "samples": results,
        "worst": worst_overall,
        "worst_with_principles": worst_with_principles,
        "no_principles_retrieved": no_principles,
        "n_no_principles": n_no_principles,
        "coverage_gap_pct": coverage_gap_pct,
        "cluster_distribution": cluster_dist,
    }
