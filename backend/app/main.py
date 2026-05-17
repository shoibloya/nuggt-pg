"""FastAPI app: ingestion, iteration, KG inspection, log streaming."""
from __future__ import annotations

import asyncio
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from . import state, loop, llm, embeddings as emb, consult as consult_mod
from .reason import db as reason_db
from .reason.routes import router as reason_router
from .reason.consult import db as consult_db
from .reason.consult.routes import router as consult_router
from .reason.concepts import db as concepts_db
from .reason.concepts.routes import router as concepts_router
from .reason.diagnostics_routes import router as diagnostics_router
from .agent import db as agent_db
from .agent.routes import router as agent_router
from .config import (
    PASSAGES_DB, KG_DB, ESSAYS_DIR, EXTRACTION_PROMPT_PATH, DATA_DIR,
    PREDICATE_VOCAB_PATH, LOSS_WEIGHTS, ANTHROPIC_MODEL, OPENAI_EMBEDDING_MODEL,
    MODEL_PROVIDERS, DEFAULT_PROVIDER,
)
from .ingest import iter_essays, chunk_essay, parse_essay
from .schema import write_initial_artifacts, load_extraction_prompt, load_predicate_vocab
from .storage import passages as ps
from .storage import kg as kgs
from .logbus import get_bus


app = FastAPI(title="paul-kg backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


_run_lock = asyncio.Lock()
_background_tasks: set[asyncio.Task] = set()


def _spawn(coro, *, label: str) -> asyncio.Task:
    """Schedule a background task, hold its reference (so the GC doesn't drop it),
    and emit any uncaught exception to the log bus.
    """
    bus = get_bus()

    async def wrapper():
        try:
            await coro
        except Exception as e:
            import traceback
            await bus.emit(level="error", phase=label,
                           message=f"background task crashed: {e}",
                           data={"trace": traceback.format_exc()[-2000:]})

    task = asyncio.create_task(wrapper())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


@app.on_event("startup")
async def _startup():
    write_initial_artifacts(EXTRACTION_PROMPT_PATH, PREDICATE_VOCAB_PATH)
    ps.init_db(PASSAGES_DB)
    kgs.init_kg(KG_DB)
    reason_db.init_db()
    consult_db.init_db()
    concepts_db.init_db()
    agent_db.init_db()


app.include_router(reason_router)
app.include_router(consult_router)
app.include_router(concepts_router)
app.include_router(diagnostics_router)
app.include_router(agent_router)


@app.on_event("shutdown")
async def _shutdown():
    """CRITICAL: Kuzu's .wal is only flushed when the Database is closed.
    Without this hook, every uvicorn --reload (and every Ctrl-C) silently
    discards everything written since the last CHECKPOINT.
    """
    try:
        await get_bus().emit(level="info", phase="shutdown",
                             message="closing Kuzu (flushing WAL to disk)")
    except Exception:
        pass
    try:
        kgs.close_kg(KG_DB)
    except Exception:
        pass


@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "model": ANTHROPIC_MODEL,
        "embedding_model": OPENAI_EMBEDDING_MODEL,
        "loss_weights": LOSS_WEIGHTS,
        "essays_dir": str(ESSAYS_DIR),
    }


@app.get("/api/state")
async def get_state():
    s = state.load()
    # Drop heavy cluster_meta from state — UI only needs the small summary
    # (the full per-essay vectors live in cluster_meta.json and only the
    # backend reads them inside the application loss).
    s.pop("cluster_meta", None)
    s["cluster_summary"] = state.cluster_summary()
    s["passage_stats"] = ps.stats(PASSAGES_DB)
    try:
        s["kg_stats"] = kgs.kg_stats(KG_DB)
    except Exception:
        s["kg_stats"] = {}
    s["runtime"] = state.get_runtime()

    # Provider info for the UI: which provider this iteration chain is
    # locked to (or null if no run yet), what the default would be on a
    # fresh start, and the catalog so the dropdown can render.
    active_provider = s.get("model_provider")
    s["active_provider"] = active_provider
    s["active_provider_meta"] = (
        MODEL_PROVIDERS[active_provider] if active_provider in MODEL_PROVIDERS else None
    )
    s["default_provider"] = DEFAULT_PROVIDER
    # `can_choose_provider` is True only when there is no live iteration
    # chain in progress (no history). The UI uses this to enable/disable
    # the model selector.
    s["can_choose_provider"] = not bool(s.get("history"))
    return s


@app.get("/api/providers")
async def get_providers():
    """Catalog of available providers for the UI dropdown. Each entry
    advertises a label, notes, and whether its API key is configured."""
    out = []
    for key, meta in MODEL_PROVIDERS.items():
        out.append({
            "key": key,
            "model_name": meta["model_name"],
            "label": meta["label"],
            "notes": meta["notes"],
            "max_output_tokens": meta["max_output_tokens"],
            "supports_prompt_cache": meta["supports_prompt_cache"],
            "supports_json_schema": meta["supports_json_schema"],
            "supports_json_object": meta["supports_json_object"],
            "env_key": meta.get("env_key"),
            "env_key_present": bool(__import__("os").environ.get(meta.get("env_key", ""))),
        })
    return {"providers": out, "default": DEFAULT_PROVIDER}


class IngestReq(BaseModel):
    test_fraction: float = 0.20
    seed: int = 13
    force: bool = False


@app.post("/api/ingest")
async def ingest(req: IngestReq):
    bus = get_bus()
    s = state.load()
    if s.get("ingested") and not req.force:
        await bus.emit(level="info", phase="ingest",
                       message="already ingested; pass force=true to re-ingest",
                       data=ps.stats(PASSAGES_DB))
        return {"already_ingested": True, "stats": ps.stats(PASSAGES_DB)}
    await bus.emit(level="info", phase="ingest",
                   message="ingestion request received; starting background task")
    _spawn(_ingest_runner(req), label="ingest")
    return {"started": True}


async def _ingest_runner(req: IngestReq):
    bus = get_bus()
    state.set_runtime(phase="ingest", current=0, total=0, label="enumerating essays")
    await bus.emit(level="phase", phase="ingest", message=f"BEGIN ingestion from {ESSAYS_DIR}")
    files = sorted(Path(ESSAYS_DIR).glob("*.txt"))
    await bus.emit(level="info", phase="ingest", message=f"found {len(files)} essay files")
    if not files:
        await bus.emit(level="error", phase="ingest",
                       message=f"no .txt essays found in {ESSAYS_DIR}")
        state.clear_runtime()
        return
    rng = random.Random(req.seed)
    slugs = [p.stem for p in files]
    rng.shuffle(slugs)
    n_test = max(1, int(len(slugs) * req.test_fraction))
    test_set = set(slugs[:n_test])
    train_set = set(slugs[n_test:])
    await bus.emit(level="info", phase="ingest",
                   message=f"split: {len(train_set)} train / {len(test_set)} test "
                           f"(seed={req.seed}, frac={req.test_fraction})")

    n_chunks = 0
    state.set_runtime(phase="ingest", current=0, total=len(files),
                      label=f"parsing 0/{len(files)} essays")
    for i, path in enumerate(files, start=1):
        try:
            essay = parse_essay(path)
        except Exception as e:
            await bus.emit(level="warn", phase="ingest", message=f"skip {path.name}: {e}")
            state.set_runtime(phase="ingest", current=i, total=len(files),
                              label=f"parsing {i}/{len(files)} essays")
            continue
        chunks = chunk_essay(essay)
        split = "test" if essay.slug in test_set else "train"
        ps.upsert_essay(PASSAGES_DB, essay.slug, essay.title, essay.date,
                        essay.url, essay.body, len(chunks), split)
        ps.upsert_chunks(PASSAGES_DB, chunks)
        n_chunks += len(chunks)
        state.set_runtime(phase="ingest", current=i, total=len(files),
                          label=f"parsing {i}/{len(files)} essays")
        await bus.emit(level="info", phase="ingest",
                       message=f"+ {essay.slug} [{split}] :: {len(chunks)} chunks ({i}/{len(files)})",
                       data={"slug": essay.slug, "split": split,
                             "n_chunks": len(chunks), "title": essay.title,
                             "current": i, "total": len(files)})

    await bus.emit(level="phase", phase="ingest",
                   message=f"essays parsed: {len(files)} files, {n_chunks} chunks total")

    pending = ps.chunks_missing_embeddings(PASSAGES_DB)
    total_embed = len(pending)
    await bus.emit(level="phase", phase="embed",
                   message=f"BEGIN embeddings for {total_embed} chunks")
    BATCH = 64
    done = 0
    state.set_runtime(phase="embed", current=0, total=total_embed,
                      label=f"embedded 0/{total_embed} chunks")
    while pending:
        batch_ids = pending[:BATCH]
        pending = pending[BATCH:]
        rows = ps.get_chunks(PASSAGES_DB, batch_ids)
        try:
            vecs = await asyncio.to_thread(emb.embed_batch, [r["text"] for r in rows])
            ps.upsert_embeddings(PASSAGES_DB, list(zip(batch_ids, vecs)))
            done += len(batch_ids)
            state.set_runtime(phase="embed", current=done, total=total_embed,
                              label=f"embedded {done}/{total_embed} chunks")
            await bus.emit(level="info", phase="embed",
                           message=f"embedded {done} / {total_embed} chunks",
                           data={"current": done, "total": total_embed})
        except Exception as e:
            await bus.emit(level="error", phase="embed",
                           message=f"embedding batch failed: {e}; retrying smaller")
            for cid, txt in zip(batch_ids, [r["text"] for r in rows]):
                try:
                    v = await asyncio.to_thread(emb.embed_one, txt)
                    ps.upsert_embeddings(PASSAGES_DB, [(cid, v)])
                    done += 1
                    state.set_runtime(phase="embed", current=done, total=total_embed,
                                      label=f"embedded {done}/{total_embed} chunks")
                except Exception as e2:
                    await bus.emit(level="warn", phase="embed",
                                   message=f"  skip chunk {cid}: {e2}")

    await bus.emit(level="phase", phase="embed",
                   message=f"END embeddings: {done} chunks vectorized")

    s = state.load()
    s["ingested"] = True
    s["split"] = {"train": sorted(train_set), "test": sorted(test_set)}
    state.save(s)
    state.clear_runtime()
    await bus.emit(level="phase", phase="ingest", message="END ingestion complete",
                   data=ps.stats(PASSAGES_DB))


class IterReq(BaseModel):
    fresh_extract: bool = True
    concurrency: int = 4
    # Provider key: 'anthropic' or 'cerebras'. Honored only on the FIRST
    # iteration of a chain (i.e. when there's no history). Subsequent
    # incremental iterations always use whatever provider the chain was
    # locked to. UI sends this only for fresh-extract clicks.
    provider: str | None = None


@app.post("/api/iterate")
async def iterate(req: IterReq):
    """Start an iteration.

    Provider selection rules:
      * If `req.provider` is omitted, the chain stays on whatever provider is
        currently active (or the default if none is set).
      * If `req.provider` is supplied AND it differs from what's active, we
        treat this as a *model switch*. The KG and the full iteration
        history are preserved, but `best_application` / `best_iteration`
        are reset so the next iteration's promote/revert decision doesn't
        compare scores from two different judges (an apples-to-oranges
        comparison that would silently corrupt the loop's gradient).
      * The new active provider is then persisted and used by every LLM
        call for the rest of this chain (until switched again).

    This works on BOTH `fresh_extract=true` and `fresh_extract=false`, so
    you can e.g. bootstrap with cheap+fast Cerebras and then switch to
    Sonnet for higher-quality critic edits on subsequent iterations.
    """
    if _run_lock.locked():
        raise HTTPException(409, "another iteration is already running")
    s = state.load()
    if not s.get("ingested"):
        raise HTTPException(400, "corpus not ingested yet")
    history = s.get("history") or []
    next_iter = (history[-1]["iteration"] + 1) if history else 0
    bus = get_bus()

    current_provider = s.get("model_provider")
    requested_provider = req.provider

    # Resolve which provider this iteration will use.
    if requested_provider is not None:
        if requested_provider not in MODEL_PROVIDERS:
            raise HTTPException(400, f"unknown provider: {requested_provider}")
        chosen_provider = requested_provider
    elif current_provider:
        chosen_provider = current_provider
    else:
        chosen_provider = DEFAULT_PROVIDER

    # API-key gate (for whichever provider we end up running).
    meta = MODEL_PROVIDERS[chosen_provider]
    env_key = meta.get("env_key")
    if env_key and not __import__("os").environ.get(env_key):
        raise HTTPException(
            400,
            f"{env_key} is not set in backend/.env — required for provider "
            f"{chosen_provider!r} ({meta['label']})",
        )

    # Detect mid-chain switch. We compare against `current_provider`, not
    # against the request — i.e. an explicit `provider="anthropic"` while
    # already locked to "anthropic" is a no-op.
    is_first_run = not history
    is_switch = bool(current_provider) and current_provider != chosen_provider

    if is_switch:
        # Fair-comparison reset: subsequent iterations promote/revert by
        # comparing application scores. After a model swap those scores
        # are produced by a different judge (gpt-oss vs claude), so the
        # raw numbers aren't directly comparable. We zero out the
        # baseline so the first post-switch iteration is treated as a
        # fresh comparison anchor; subsequent iterations within the new
        # model compare against IT, not against the pre-switch best.
        prev_meta = MODEL_PROVIDERS.get(current_provider, {})
        s["model_provider"] = chosen_provider
        s["model_name"] = meta["model_name"]
        s["best_iteration"] = -1
        s["best_application"] = -1.0
        state.save(s)
        await bus.emit(
            level="phase", phase="iteration",
            message=(
                f"MODEL SWITCH · {current_provider} ({prev_meta.get('model_name','?')}) → "
                f"{chosen_provider} ({meta['model_name']}) · KG preserved · "
                f"comparison baseline reset (next iteration will be the new anchor)"
            ),
            data={
                "from_provider": current_provider,
                "from_model": prev_meta.get("model_name"),
                "to_provider": chosen_provider,
                "to_model": meta["model_name"],
                "preserved": ["kg", "history", "split", "ingestion"],
                "reset": ["best_application", "best_iteration"],
            },
        )
    elif is_first_run or current_provider is None:
        # First iteration of the chain — just persist the choice.
        state.set_active_provider(chosen_provider)
        await bus.emit(
            level="info", phase="iteration",
            message=f"locked iteration chain to provider={chosen_provider} "
                    f"({meta['model_name']})",
            data={"provider": chosen_provider, "model": meta["model_name"]},
        )
    # else: same provider as already locked — no log, no state change.

    _spawn(_iter_runner(next_iter, req.fresh_extract, req.concurrency,
                        chosen_provider, switched=is_switch),
           label="iteration")
    return {"started": True, "iteration": next_iter,
            "provider": chosen_provider, "switched": is_switch}


async def _iter_runner(iteration: int, fresh: bool, concurrency: int,
                       provider: str, switched: bool = False):
    bus = get_bus()
    if not _run_lock.locked():
        await _run_lock.acquire()
    try:
        state.set_runtime(phase="iteration", iteration=iteration, current=0, total=1,
                          label=f"starting iteration {iteration}")
        switch_tag = " · POST-SWITCH" if switched else ""
        await bus.emit(level="phase", phase="iteration", iteration=iteration,
                       message=(f"BEGIN iteration {iteration}{switch_tag} "
                                f"(fresh_extract={fresh}, concurrency={concurrency}, "
                                f"provider={provider}/{MODEL_PROVIDERS[provider]['model_name']})"))
        await loop.run_iteration(iteration, fresh_extract=fresh,
                                 concurrency=concurrency, switched=switched)
    except Exception as e:
        import traceback
        await bus.emit(level="error", phase="iteration", iteration=iteration,
                       message=f"iteration crashed: {e}",
                       data={"trace": traceback.format_exc()[-2000:]})
        s = state.load()
        s["phase"] = "idle"
        state.save(s)
    finally:
        state.clear_runtime()
        if _run_lock.locked():
            _run_lock.release()


@app.get("/api/snapshots")
async def list_snapshots():
    """List every KG snapshot on disk plus 'live' (the current working KG).

    Each entry is enriched with whatever we know from `state.history[N]`:
    the model that judged it, app score, n_principles, promoted/reverted,
    and post_switch flag. UI uses this to render an informative dropdown
    so the user can pick which snapshot to consult against (and compare
    pre-switch cerebras vs post-switch sonnet without context-switching).
    """
    snap_dir = DATA_DIR / "snapshots"
    s = state.load()
    history = s.get("history") or []
    by_iter = {h["iteration"]: h for h in history}

    items: list[dict] = []
    items.append({
        "id": "live",
        "label": "Live KG (current)",
        "iteration": int(s.get("iteration") or -1),
        "kind": "live",
        "path": str(KG_DB),
        "model_provider": s.get("model_provider"),
        "model_name": s.get("model_name"),
        "best_iteration": s.get("best_iteration"),
        "best_application": s.get("best_application"),
    })
    if snap_dir.exists():
        snaps = []
        for p in snap_dir.iterdir():
            name = p.name
            if not name.startswith("kg-iter"):
                continue
            try:
                n = int(name.removeprefix("kg-iter"))
            except ValueError:
                continue
            snaps.append((n, p))
        snaps.sort(key=lambda x: x[0])
        for n, p in snaps:
            h = by_iter.get(n) or {}
            axes = h.get("axes") or {}
            items.append({
                "id": f"snapshot:{n}",
                "label": f"Iteration {n}",
                "iteration": n,
                "kind": "snapshot",
                "path": str(p),
                "model_provider": h.get("model_provider"),
                "model_name": h.get("model_name"),
                "post_switch": bool(h.get("post_switch", False)),
                "promoted": h.get("promoted"),
                "decision": h.get("decision"),
                "n_principles": h.get("n_principles"),
                "composite_loss": h.get("composite_loss"),
                "application": axes.get("application"),
                "is_best": (n == s.get("best_iteration")),
            })
    return {"items": items}


class ConsultMsg(BaseModel):
    role: str  # 'user' | 'assistant'
    content: str


class ConsultReq(BaseModel):
    snapshot: str  # 'live' or 'snapshot:N'
    reply_provider: str  # 'anthropic' | 'cerebras'
    # New chat-style API. `messages` is the full conversation. The
    # backend decides per-turn whether to ASK for a missing fact or to
    # ANSWER, based on which retrieved principles' applies_when
    # conditions are satisfied by the founder's stated facts.
    messages: list[ConsultMsg] | None = None
    # Back-compat: a single `query` is treated as a one-message
    # conversation. Lets curl smoke tests + old clients keep working.
    query: str | None = None
    k_passages: int | None = 12
    k_principles: int | None = 8


def _resolve_snapshot(snap_id: str) -> tuple[Path, str]:
    """Map a snapshot id from the API to (path, human label)."""
    if snap_id == "live":
        return KG_DB, "Live KG"
    if snap_id.startswith("snapshot:"):
        try:
            n = int(snap_id.split(":", 1)[1])
        except ValueError:
            raise HTTPException(400, f"bad snapshot id: {snap_id}")
        path = DATA_DIR / "snapshots" / f"kg-iter{n}"
        if not path.exists():
            raise HTTPException(404, f"snapshot not found: {snap_id}")
        return path, f"Iteration {n}"
    raise HTTPException(400, f"unknown snapshot id: {snap_id}")


@app.post("/api/consult")
async def consult_route(req: ConsultReq):
    """Answer a single founder question against a chosen KG snapshot
    using the chosen reply model. Returns a fully-cited answer; every
    verbatim quote is server-validated against its source passage so
    the UI can warn on hallucinations.
    """
    if req.reply_provider not in MODEL_PROVIDERS:
        raise HTTPException(400, f"unknown provider: {req.reply_provider}")
    meta = MODEL_PROVIDERS[req.reply_provider]
    env_key = meta.get("env_key")
    if env_key and not __import__("os").environ.get(env_key):
        raise HTTPException(
            400,
            f"{env_key} is not set in backend/.env — required for provider "
            f"{req.reply_provider!r} ({meta['label']})",
        )
    # Resolve `messages` from either the new field or the back-compat
    # `query` shortcut. We require at least one user-role message with
    # non-empty content.
    msgs: list[dict]
    if req.messages:
        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    elif req.query and req.query.strip():
        msgs = [{"role": "user", "content": req.query.strip()}]
    else:
        raise HTTPException(400, "must supply `messages` or `query`")
    if not any(m["role"] == "user" and (m["content"] or "").strip() for m in msgs):
        raise HTTPException(400, "messages must contain at least one user turn")

    snap_path, snap_label = _resolve_snapshot(req.snapshot)
    try:
        result = await consult_mod.consult(
            snapshot_path=snap_path,
            snapshot_label=snap_label,
            messages=msgs,
            reply_provider=req.reply_provider,
            k_passages=int(req.k_passages or 12),
            k_principles=int(req.k_principles or 8),
        )
    except Exception as e:
        import traceback
        raise HTTPException(500, f"consult failed: {e}\n{traceback.format_exc()[-500:]}")
    finally:
        # Don't leave the snapshot's mmap pinned indefinitely — the live
        # KG is the only thing the iteration loop needs hot. The cache
        # entry will be re-opened on the next consult against the same
        # snapshot (cheap, bounded by # snapshots).
        if snap_path != KG_DB:
            try:
                kgs.close_snapshot(snap_path)
            except Exception:
                pass
    return result


@app.get("/api/principles")
async def list_principles_route(limit: int = 200):
    items = kgs.list_principles(KG_DB)[:limit]
    return {"items": items, "total": len(items)}


@app.get("/api/principles/{pid}")
async def get_principle(pid: str):
    full = kgs.get_principle_full(KG_DB, pid)
    if not full:
        raise HTTPException(404, "not found")
    return full


@app.get("/api/edges")
async def list_edges_route():
    return {"items": kgs.list_edges(KG_DB)}


@app.get("/api/extraction-prompt")
async def get_prompt():
    return {"prompt": load_extraction_prompt(EXTRACTION_PROMPT_PATH)}


@app.get("/api/predicate-vocab")
async def get_vocab():
    return load_predicate_vocab(PREDICATE_VOCAB_PATH)


@app.get("/api/logs/stream")
async def stream_logs():
    bus = get_bus()

    async def event_gen():
        # Send a primer immediately so EventSource fires `onopen` and the
        # browser stops trying to reconnect during the initial handshake.
        yield {"event": "ping", "data": json.dumps({"ts": __import__("time").time()})}
        last_ping = __import__("time").time()
        async for ev in bus.subscribe():
            yield {"event": "log", "data": json.dumps(asdict(ev))}
            now = __import__("time").time()
            if now - last_ping > 15:
                # Periodic comment-style keepalive so proxies / Next.js dev
                # rewrites don't kill the stream during quiet stretches.
                yield {"event": "ping", "data": json.dumps({"ts": now})}
                last_ping = now

    return EventSourceResponse(
        event_gen(),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/logs/recent")
async def recent_logs(since: int = 0, limit: int = 1000):
    """Polling fallback for the SSE stream.

    Returns events with `seq > since`, capped at `limit`. The UI uses this
    when SSE is down or when the rewrite proxy buffers the stream.
    """
    history = get_bus().history()
    items = [asdict(e) for e in history if e.seq > since]
    if limit > 0:
        items = items[:limit]
    last_seq = history[-1].seq if history else since
    return {"items": items, "last_seq": last_seq}
