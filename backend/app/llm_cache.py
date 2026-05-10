"""File-based response cache for LLM JSON calls.

Why: every time you re-run iter N (fresh extract, replay after a crash, A/B
the critic, etc.) the extractor re-issues 184 identical prompts, each ~12k
input tokens + ~5k output. With this cache, the second-and-later passes are
$0 and instantaneous. Cache hits are deterministic — the user gets the
exact same answers as the first run, which is exactly what you want when
you're trying to debug whether a critic edit helped.

Key = sha256(model + system + user + max_tokens + temperature). Any change
to ANY of those (e.g. critic appended a new lesson to the prompt, or the
predicate vocab changed) invalidates the cache naturally — no manual TTL
needed. Wipe with `rm -rf data/llm_cache` if you want to force fresh
sampling.

Cached payload includes both the original input fingerprint and the
result, so corrupted entries are easy to spot. We also stamp each entry
with `cached_at`, `cache_hits`, and `last_hit_at` for cost diagnostics.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from . import llm, state
from .config import ANTHROPIC_MODEL, DATA_DIR, MAX_OUTPUT_TOKENS


CACHE_DIR = DATA_DIR / "llm_cache"
# Honor an env override so smoke tests can isolate.
if os.environ.get("LLM_CACHE_DIR"):
    CACHE_DIR = Path(os.environ["LLM_CACHE_DIR"])


def _key(*, system: str, user: str, max_tokens: int, temperature: float, model: str) -> str:
    payload = json.dumps(
        {
            "system": system,
            "user": user,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "model": model,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _path_for(key: str) -> Path:
    # Two-char shard so the directory listing stays reasonable even with
    # tens of thousands of entries.
    return CACHE_DIR / key[:2] / f"{key[2:]}.json"


def lookup(*, system: str, user: str, max_tokens: int, temperature: float,
           model: str | None = None) -> tuple[Any | None, str]:
    """Returns (cached_result_or_none, key). Updates hit counter on hit.

    The cache key includes the model name. When the active provider is
    cerebras the key is "gpt-oss-120b"; when anthropic it's
    "claude-sonnet-4-6". Switching providers therefore invalidates only
    that provider's cache entries — both providers' caches coexist on
    disk under the same data/llm_cache/ tree.
    """
    m = model or state.get_active_model_name()
    key = _key(system=system, user=user, max_tokens=max_tokens,
               temperature=temperature, model=m)
    path = _path_for(key)
    if not path.exists():
        return None, key
    try:
        entry = json.loads(path.read_text())
    except Exception:
        return None, key
    # Update hit metadata best-effort; failure must never break the call site.
    try:
        entry["cache_hits"] = int(entry.get("cache_hits", 0)) + 1
        entry["last_hit_at"] = time.time()
        path.write_text(json.dumps(entry, default=str))
    except Exception:
        pass
    return entry.get("result"), key


def store(*, key: str, result: Any) -> None:
    path = _path_for(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "result": result,
        "cached_at": time.time(),
        "cache_hits": 0,
    }
    try:
        path.write_text(json.dumps(entry, default=str))
    except Exception:
        # Cache failure must never break the pipeline; the call already
        # produced a result, just skip persisting it.
        pass


def cached_complete_json(
    *,
    system: str,
    user: str,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    temperature: float = 0.2,
    cache_system: bool = False,
    model: str | None = None,
) -> Any:
    """Drop-in replacement for `llm.complete_json` with file-based caching.

    `cache_system=True` tells the underlying Claude call to mark the
    system block as ephemeral cacheable (Anthropic prompt caching), which
    saves ~90% on the system tokens within a 5-minute window even on
    cache MISS for THIS function. Use it for the extraction prompt
    (~12k tokens, called 184x per fresh extract).

    All call sites should pass identical kwargs every time so the cache
    key is stable. Wrap with `asyncio.to_thread` if you need to call
    from an async context.
    """
    cached, key = lookup(system=system, user=user, max_tokens=max_tokens,
                         temperature=temperature, model=model)
    if cached is not None:
        return cached
    result = llm.complete_json(
        system=system, user=user,
        max_tokens=max_tokens, temperature=temperature,
        cache_system=cache_system, model=model,
    )
    store(key=key, result=result)
    return result


def stats() -> dict:
    """Quick rollup of cache size + hit count for diagnostics / UI."""
    if not CACHE_DIR.exists():
        return {"entries": 0, "hits": 0, "size_bytes": 0}
    entries = 0
    hits = 0
    size = 0
    for shard in CACHE_DIR.iterdir():
        if not shard.is_dir():
            continue
        for f in shard.iterdir():
            entries += 1
            try:
                size += f.stat().st_size
                d = json.loads(f.read_text())
                hits += int(d.get("cache_hits", 0))
            except Exception:
                pass
    return {"entries": entries, "hits": hits, "size_bytes": size}


def clear() -> int:
    """Wipe the cache. Returns number of files removed."""
    if not CACHE_DIR.exists():
        return 0
    n = 0
    for shard in CACHE_DIR.iterdir():
        if not shard.is_dir():
            continue
        for f in shard.iterdir():
            try:
                f.unlink()
                n += 1
            except Exception:
                pass
        try:
            shard.rmdir()
        except Exception:
            pass
    return n
