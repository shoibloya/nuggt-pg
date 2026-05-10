"""OpenAI embedding client with file-backed cache.

The big corpus embeddings live in `passages.sqlite` (one-time cost during
ingest). This cache is for the smaller-but-frequent calls made during
scoring: situation embeddings, advice embeddings, paraphrase embeddings.
Across iterations the same test paragraph keeps producing the same
situation, so the embedding cache saves dozens of OpenAI calls per run.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Iterable

import openai
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .config import OPENAI_EMBEDDING_MODEL, DATA_DIR


_client: openai.OpenAI | None = None


def client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI()
    return _client


_CACHE_DIR = DATA_DIR / "embed_cache"
if os.environ.get("EMBED_CACHE_DIR"):
    _CACHE_DIR = Path(os.environ["EMBED_CACHE_DIR"])

# Tiny in-memory tier so a single iteration doesn't hit disk for repeats.
_MEM: dict[str, list[float]] = {}


def _key(text: str) -> str:
    return hashlib.sha256(
        (OPENAI_EMBEDDING_MODEL + "::" + text).encode("utf-8")
    ).hexdigest()


def _path(key: str) -> Path:
    return _CACHE_DIR / key[:2] / f"{key[2:]}.bin"


def _load(key: str) -> list[float] | None:
    if key in _MEM:
        return _MEM[key]
    p = _path(key)
    if not p.exists():
        return None
    try:
        raw = p.read_bytes()
        n = len(raw) // 4
        vec = list(struct.unpack(f"{n}f", raw))
        _MEM[key] = vec
        return vec
    except Exception:
        return None


def _save(key: str, vec: list[float]) -> None:
    _MEM[key] = vec
    p = _path(key)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.write_bytes(struct.pack(f"{len(vec)}f", *vec))
    except Exception:
        pass


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((openai.APIError, openai.APIConnectionError, openai.RateLimitError)),
)
def _embed_uncached(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    resp = client().embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Cache-aware batch embed: only requests texts not already cached."""
    if not texts:
        return []
    keys = [_key(t) for t in texts]
    out: list[list[float] | None] = [_load(k) for k in keys]
    miss_idx = [i for i, v in enumerate(out) if v is None]
    if miss_idx:
        miss_texts = [texts[i] for i in miss_idx]
        fresh = _embed_uncached(miss_texts)
        for i, v in zip(miss_idx, fresh):
            out[i] = v
            _save(keys[i], v)
    return [v for v in out if v is not None]  # type: ignore[return-value]


def embed_one(text: str) -> list[float]:
    return embed_batch([text])[0]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
