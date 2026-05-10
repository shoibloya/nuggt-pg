"""Axis 7 — Invariance.

Sample N training paragraphs, paraphrase them with Claude, ask the extractor
to emit principles for the paraphrase, then compare the resulting principle
*names + concepts* against the principles already anchored in those passages.

Score = Jaccard similarity of name-concept fingerprints. High = the extractor
is matching meaning, not surface form.
"""
from __future__ import annotations

import asyncio
import json
import random
from typing import Any

from .. import llm, llm_cache
from ..config import (
    KG_DB,
    PASSAGES_DB,
    EXTRACTION_PROMPT_PATH,
    PREDICATE_VOCAB_PATH,
    MAX_OUTPUT_TOKENS,
)
from ..schema import load_extraction_prompt, load_predicate_vocab, active_predicates
from ..storage import passages as ps
from ..storage import kg as kgs
from ..logbus import get_bus


PARAPHRASE_SYS = """Paraphrase the paragraph below to test the extractor's
robustness to surface form. Goal: preserve ALL meaning while varying surface
phrasing as much as possible.

REQUIREMENTS
  - Preserve every claim, every condition, every causal link, every named
    concept (you may rename "default alive" to "still solvent under projection"
    if you preserve the meaning, but do not invent new claims).
  - Vary sentence structure significantly (combine, split, reorder).
  - Replace metaphors with paraphrases of the metaphor (e.g. "fatal pinch"
    → "the spiral where each month makes you less raisable").
  - Same length, +/- 25%.
  - Do NOT use rare words the original avoided. PG writes plainly.

Return strict JSON: {"paraphrase": "..."}"""


def _fingerprint(principles: list[dict]) -> set[str]:
    out = set()
    for p in principles:
        nm = p.get("name", "").lower().strip()
        if nm:
            out.add("name::" + nm[:60])
        for c in p.get("concepts", []) or []:
            out.add("concept::" + c.lower().strip())
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


async def compute(iteration: int, sample_size: int = 12, seed: int = 11) -> dict[str, Any]:
    bus = get_bus()
    train_chunks = ps.all_chunks(PASSAGES_DB, split="train")
    train_chunks = [c for c in train_chunks if len(c["text"]) > 200]
    if not train_chunks:
        return {"score": 1.0, "n": 0}
    rng = random.Random(seed + iteration)
    candidates = []
    anchored = kgs.anchored_passage_ids(KG_DB)
    for c in train_chunks:
        if c["id"] in anchored:
            candidates.append(c)
    if not candidates:
        await bus.emit(level="warn", phase="score", iteration=iteration,
                       message="invariance: no anchored chunks yet, skipping (score=1.0)")
        return {"score": 1.0, "n": 0}
    sample = rng.sample(candidates, k=min(sample_size, len(candidates)))
    extraction_prompt = load_extraction_prompt(EXTRACTION_PROMPT_PATH)
    vocab = load_predicate_vocab(PREDICATE_VOCAB_PATH)
    visible_vocab = {**vocab, "predicates": active_predicates(vocab)}
    await bus.emit(level="info", phase="score", iteration=iteration,
                   message=f"invariance: paraphrasing & re-extracting {len(sample)} passages")

    sem = asyncio.Semaphore(3)
    results = []

    async def work(c: dict):
        async with sem:
            try:
                pp = await asyncio.to_thread(
                    llm_cache.cached_complete_json,
                    system=PARAPHRASE_SYS, user=c["text"],
                    max_tokens=MAX_OUTPUT_TOKENS, temperature=0.3,
                )
                paraphrase = pp.get("paraphrase", "")
            except Exception:
                results.append({"chunk_id": c["id"], "score": 0.5, "error": "paraphrase failed"})
                return
            user = (
                f"ESSAY: {c['title']} ({c['date']})\n"
                f"PREDICATE VOCABULARY:\n```json\n{json.dumps(visible_vocab)}\n```\n\n"
                f"PASSAGES:\n[{c['id']}_para] (p{c['paragraph_idx']}) {paraphrase}\n"
            )
            try:
                rep = await asyncio.to_thread(
                    llm_cache.cached_complete_json,
                    system=extraction_prompt, user=user,
                    max_tokens=MAX_OUTPUT_TOKENS, temperature=0.2,
                    cache_system=True,
                )
                new_principles = rep.get("principles", []) if isinstance(rep, dict) else []
            except Exception:
                new_principles = []
            from ..storage.kg import _conn as kuzu_conn
            kc = kuzu_conn(KG_DB)
            old: list[dict] = []
            res = kc.execute(
                "MATCH (p:Principle)-[:ANCHORED_IN]->(pa:Passage {id:$id}) RETURN p.id",
                {"id": c["id"]},
            )
            while res.has_next():
                full = kgs.get_principle_full(KG_DB, res.get_next()[0])
                if full:
                    old.append(full)
            score = _jaccard(_fingerprint(old), _fingerprint(new_principles))
            results.append({"chunk_id": c["id"], "score": score})

    await asyncio.gather(*(work(c) for c in sample))
    if not results:
        return {"score": 1.0, "n": 0}
    avg = sum(r["score"] for r in results) / len(results)
    await bus.emit(level="metric", phase="score", iteration=iteration,
                   message=f"invariance = {avg:.3f} (n={len(results)})",
                   data={"score": avg, "samples": results})
    return {"score": avg, "n": len(results), "samples": results}
