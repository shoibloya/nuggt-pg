"""Axis 3 — Compression (MDL proxy).

Hide N training paragraphs. Ask Claude to reconstruct the *argument* of each
held-out paragraph given (essay title + date + the principles relevant to it
from the KG). Score reconstruction by embedding cosine similarity with the
original paragraph.

A high score means the KG compresses the corpus well — its principles let you
regenerate the corpus's content with fidelity.
"""
from __future__ import annotations

import asyncio
import random
from typing import Any

from .. import llm, llm_cache, embeddings as emb
from ..config import KG_DB, PASSAGES_DB, MAX_OUTPUT_TOKENS
from ..storage import passages as ps
from ..storage import kg as kgs
from ..logbus import get_bus


SYS = """You are reconstructing a hidden paragraph from a Paul Graham essay,
using ONLY the principles extracted from the surrounding context. This is a
test of how well the principles compress the essay's argument.

You are given:
  - essay title and date (for stylistic context only)
  - paragraph position within the essay
  - a list of principles (with conditions/exceptions/concepts) the system
    extracted from OTHER paragraphs of this same essay

YOUR TASK
  - Predict what argument the hidden paragraph most likely makes.
  - Write 3-5 sentences in PG's plain, declarative voice.
  - Use any of the supplied principles that fit; you may compose them.
  - DO NOT invent specific facts (numbers, named entities, anecdotes) that
    aren't implied by the principles. Stay at the principle's level of
    abstraction.
  - DO NOT hedge ("the paragraph might..."); write as if you were PG.

If the supplied principles are insufficient to support a reconstruction,
return a brief reconstruction stating the most likely topic only.

Return strict JSON: {"reconstruction": "..."}"""


async def _principles_for_essay(slug: str) -> list[dict]:
    pids: list[str] = []
    chunks = ps.all_chunks(PASSAGES_DB)
    chunk_ids = [c["id"] for c in chunks if c["essay_slug"] == slug]

    from ..storage.kg import _conn as kuzu_conn
    c = kuzu_conn(KG_DB)
    if not chunk_ids:
        return []
    in_clause = ",".join([f"'{cid}'" for cid in chunk_ids])
    res = c.execute(
        f"MATCH (p:Principle)-[:ANCHORED_IN]->(pa:Passage) WHERE pa.id IN [{in_clause}] "
        f"RETURN DISTINCT p.id"
    )
    while res.has_next():
        pids.append(res.get_next()[0])
    out = []
    for pid in pids:
        full = kgs.get_principle_full(KG_DB, pid)
        if full:
            out.append(full)
    return out


async def compute(iteration: int, sample_size: int = 12, seed: int = 42) -> dict[str, Any]:
    bus = get_bus()
    train_chunks = ps.all_chunks(PASSAGES_DB, split="train")
    if not train_chunks:
        return {"score": 0.0, "n": 0}
    rng = random.Random(seed + iteration)
    sample = rng.sample(train_chunks, k=min(sample_size, len(train_chunks)))

    await bus.emit(level="info", phase="score", iteration=iteration,
                   message=f"compression: regenerating {len(sample)} held-out paragraphs from KG")

    sem = asyncio.Semaphore(3)
    results: list[dict] = []

    async def work(c: dict):
        async with sem:
            principles = await _principles_for_essay(c["essay_slug"])
            principles = [p for p in principles if c["id"] not in {a["passage_id"] for a in p.get("anchors", [])}]
            principles = principles[:8]
            principles_md = "\n".join(
                f"- {p['name']}: {p['description']}" for p in principles
            ) or "(no principles in KG for this essay yet)"
            user = (
                f"ESSAY TITLE: {c['title']}\n"
                f"DATE: {c['date']}\n"
                f"PARAGRAPH POSITION: paragraph {c['paragraph_idx']} of essay {c['essay_slug']}\n\n"
                f"PRINCIPLES FROM KG:\n{principles_md}"
            )
            try:
                rep = await asyncio.to_thread(
                    llm_cache.cached_complete_json,
                    system=SYS, user=user,
                    max_tokens=MAX_OUTPUT_TOKENS, temperature=0.1,
                )
                recon = rep.get("reconstruction", "")
            except Exception as e:
                results.append({"chunk_id": c["id"], "score": 0.0, "error": str(e)})
                return
            try:
                vecs = await asyncio.to_thread(emb.embed_batch, [c["text"], recon])
                sim = emb.cosine(vecs[0], vecs[1])
            except Exception:
                sim = 0.0
            results.append({"chunk_id": c["id"], "score": (sim + 1) / 2})

    await asyncio.gather(*(work(c) for c in sample))
    if not results:
        return {"score": 0.0, "n": 0}
    avg = sum(r["score"] for r in results) / len(results)
    await bus.emit(level="metric", phase="score", iteration=iteration,
                   message=f"compression = {avg:.3f} (n={len(results)})",
                   data={"score": avg, "samples": results})
    return {"score": avg, "n": len(results), "samples": results}
