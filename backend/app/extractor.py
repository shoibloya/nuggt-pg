"""LLM-driven principle extraction.

Operates per-essay: feeds the full essay text (chunked by paragraph) plus the
current predicate vocabulary, asks Claude to emit principles + edges, then
validates anchors and merges into the KG.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from . import llm, llm_cache, state
from .config import (
    KG_DB,
    EXTRACTION_PROMPT_PATH,
    PREDICATE_VOCAB_PATH,
    PASSAGES_DB,
    MAX_OUTPUT_TOKENS,
)
from .schema import load_extraction_prompt, load_predicate_vocab, active_predicates
from .storage import passages as ps
from .storage import kg as kgs
from .logbus import get_bus


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return base[:48] or hashlib.md5(name.encode()).hexdigest()[:10]


def _validate_and_normalize_anchor(anchor: dict, chunks_by_id: dict[str, dict]) -> dict | None:
    pid = anchor.get("passage_id")
    quote = (anchor.get("quote") or "").strip()
    if not pid or not quote:
        return None
    chunk = chunks_by_id.get(pid)
    if not chunk:
        return None
    text = chunk["text"]
    if quote in text:
        return {"passage_id": pid, "quote": quote, "confidence": 1.0}
    norm_quote = re.sub(r"\s+", " ", quote)
    norm_text = re.sub(r"\s+", " ", text)
    if norm_quote in norm_text:
        return {"passage_id": pid, "quote": quote, "confidence": 0.9}
    return None


async def extract_for_essay(
    *,
    essay_slug: str,
    iteration: int,
) -> dict[str, Any]:
    bus = get_bus()
    chunks = ps.all_chunks(PASSAGES_DB)
    chunks = [c for c in chunks if c["essay_slug"] == essay_slug]
    if not chunks:
        await bus.emit(level="warn", phase="extract", iteration=iteration,
                       message=f"no chunks for essay {essay_slug}")
        return {"essay_slug": essay_slug, "principles": 0, "edges": 0}

    chunks_by_id = {c["id"]: c for c in chunks}
    title = chunks[0]["title"]
    date = chunks[0]["date"]

    extraction_prompt = load_extraction_prompt(EXTRACTION_PROMPT_PATH)
    vocab = load_predicate_vocab(PREDICATE_VOCAB_PATH)
    visible_vocab = {**vocab, "predicates": active_predicates(vocab)}

    passages_md = "\n\n".join(
        f"[{c['id']}] (p{c['paragraph_idx']}) {c['text']}" for c in chunks
    )

    user = (
        f"ESSAY: {title} ({date})\n"
        f"SLUG: {essay_slug}\n\n"
        f"PREDICATE VOCABULARY (closed for this iteration; emit `formal: null` "
        f"for principles outside it; deprecated predicates are hidden):\n"
        f"```json\n{json.dumps(visible_vocab, indent=2)}\n```\n\n"
        f"PASSAGES (cite passage_id when anchoring):\n{passages_md}\n"
    )

    await bus.emit(level="info", phase="extract", iteration=iteration,
                   message=f"calling LLM for essay {essay_slug}",
                   data={"essay_slug": essay_slug, "n_passages": len(chunks)})

    try:
        # cache_system=True: 184 essays share the same ~12k-token extraction
        # prompt this iteration; Anthropic ephemeral caching cuts ~90% of the
        # system tokens. Local file cache makes re-runs of this iteration free.
        result = await asyncio.to_thread(
            llm_cache.cached_complete_json,
            system=extraction_prompt,
            user=user,
            # No silent output truncation. config.MAX_OUTPUT_TOKENS pins this
            # to the model's published ceiling (Sonnet 4.6 = 64k). Long
            # essays like greatwork / fr / guidetoinvestors used to truncate
            # at 8192 and silently lose all their principles.
            max_tokens=MAX_OUTPUT_TOKENS,
            temperature=0.2,
            cache_system=True,
        )
    except Exception as e:
        await bus.emit(level="error", phase="extract", iteration=iteration,
                       message=f"LLM error on {essay_slug}: {e}")
        return {"essay_slug": essay_slug, "principles": 0, "edges": 0, "error": str(e)}

    raw_principles = result.get("principles", []) if isinstance(result, dict) else []
    raw_edges = result.get("edges", []) if isinstance(result, dict) else []

    n_p = 0
    n_a = 0
    accepted_pids: set[str] = set()

    for p in raw_principles:
        if not isinstance(p, dict):
            continue
        pid = p.get("id") or f"P_{_slugify(p.get('name', ''))}"
        if not pid.startswith("P_"):
            pid = "P_" + _slugify(pid)
        anchors = []
        for a in p.get("anchors", []) or []:
            v = _validate_and_normalize_anchor(a, chunks_by_id)
            if v:
                anchors.append(v)
        if not anchors:
            await bus.emit(level="warn", phase="extract", iteration=iteration,
                           message=f"dropped principle {pid} (no valid anchor)",
                           data={"name": p.get("name", ""), "essay_slug": essay_slug})
            continue
        p_clean = {
            "id": pid,
            "name": p.get("name", "")[:200],
            # No silent description cap — keep the model's full output. If
            # principles get genuinely long, the user wants to see why.
            "description": p.get("description", ""),
            "abstraction": p.get("abstraction", "tactical"),
            "formal": p.get("formal"),
            "formal_kind": p.get("formal_kind"),
            "anchors": anchors,
            "conditions": p.get("conditions", []) or [],
            "exceptions": p.get("exceptions", []) or [],
            "concepts": p.get("concepts", []) or [],
        }
        await asyncio.to_thread(kgs.upsert_principle, KG_DB, p_clean, iteration)
        n_p += 1
        n_a += len(anchors)
        accepted_pids.add(pid)
        await bus.emit(level="info", phase="extract", iteration=iteration,
                       message=f"+ principle {pid} :: {p_clean['name']}",
                       data={
                           "essay_slug": essay_slug,
                           "principle_id": pid,
                           "name": p_clean["name"],
                           "anchors": [a["passage_id"] for a in anchors],
                           "has_formal": bool(p_clean.get("formal")),
                       })

    n_e = 0
    for e in raw_edges:
        if not isinstance(e, dict):
            continue
        if e.get("from") in accepted_pids and e.get("to") in accepted_pids:
            await asyncio.to_thread(kgs.add_edge, KG_DB, e)
            n_e += 1
            await bus.emit(level="info", phase="extract", iteration=iteration,
                           message=f"+ edge {e.get('type')} {e['from']} -> {e['to']}",
                           data={"essay_slug": essay_slug, **e})

    await bus.emit(level="info", phase="extract", iteration=iteration,
                   message=f"essay {essay_slug} done: {n_p} principles, {n_a} anchors, {n_e} edges",
                   data={"essay_slug": essay_slug, "principles": n_p, "anchors": n_a, "edges": n_e})

    return {"essay_slug": essay_slug, "principles": n_p, "edges": n_e, "anchors": n_a}


async def extract_corpus(*, iteration: int, slugs: list[str], concurrency: int = 4) -> dict[str, Any]:
    """Run extraction over a set of essays with bounded concurrency. Updates
    runtime progress after each essay completes so the UI can render
    "extract · essay 47/184 · ETA 8m 12s"."""
    bus = get_bus()
    sem = asyncio.Semaphore(concurrency)
    totals = {"principles": 0, "anchors": 0, "edges": 0, "essays": 0, "errors": 0}
    total_n = len(slugs)
    state.set_runtime(phase="extract", iteration=iteration, current=0, total=total_n,
                      label=f"essay 0/{total_n}")

    async def work(slug: str):
        async with sem:
            r = await extract_for_essay(essay_slug=slug, iteration=iteration)
            if "error" in r:
                totals["errors"] += 1
            totals["principles"] += r.get("principles", 0)
            totals["anchors"] += r.get("anchors", 0)
            totals["edges"] += r.get("edges", 0)
            totals["essays"] += 1
            state.set_runtime(
                phase="extract", iteration=iteration,
                current=totals["essays"], total=total_n,
                label=f"essay {totals['essays']}/{total_n}",
            )
            await bus.emit(level="info", phase="extract", iteration=iteration,
                           message=f"progress {totals['essays']}/{total_n} essays "
                                   f"(P={totals['principles']} A={totals['anchors']} E={totals['edges']})",
                           data={"current": totals["essays"], "total": total_n,
                                 **totals})

    await bus.emit(level="phase", phase="extract", iteration=iteration,
                   message=f"BEGIN extraction over {total_n} essays (concurrency={concurrency})")
    await asyncio.gather(*(work(s) for s in slugs))
    await bus.emit(level="phase", phase="extract", iteration=iteration,
                   message=f"END extraction: {totals}", data=totals)
    return totals
