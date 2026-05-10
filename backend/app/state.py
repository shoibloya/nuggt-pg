"""Persisted state (iteration history, best scores, ingestion flag) +
in-memory runtime progress tracker (phase / current / total / ETA).

The persisted JSON survives restarts; the runtime block is volatile and
exposed via /api/state so the UI can render a live progress strip.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from .config import RUNTIME_STATE, CLUSTER_META_PATH, MODEL_PROVIDERS, DEFAULT_PROVIDER


def load() -> dict:
    if not RUNTIME_STATE.exists():
        return {
            "iteration": 0,
            "phase": "idle",
            "history": [],
            "best_iteration": -1,
            "best_application": -1.0,
            "ingested": False,
            "split": {"train": [], "test": []},
            "model_provider": None,
            "model_name": None,
        }
    return json.loads(RUNTIME_STATE.read_text())


def save(s: dict) -> None:
    RUNTIME_STATE.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_STATE.write_text(json.dumps(s, indent=2, default=str))


# -------------------------------------------------------------------------
# Model provider helpers
# -------------------------------------------------------------------------
# An iteration chain is locked to ONE provider, chosen on the first fresh
# extract. These helpers centralize "what is the LLM client supposed to be
# right now?" so every llm.* call routes consistently and the LLM cache key
# stays stable across calls within a chain.

def get_active_provider() -> str:
    """Returns the provider key (e.g. 'anthropic' or 'cerebras') that the
    current iteration chain is locked to. Falls back to DEFAULT_PROVIDER
    when state has no provider set yet (e.g. before any iteration has run).
    """
    s = load()
    p = s.get("model_provider")
    if p in MODEL_PROVIDERS:
        return p
    return DEFAULT_PROVIDER


def get_active_provider_meta() -> dict:
    return MODEL_PROVIDERS[get_active_provider()]


def get_active_model_name() -> str:
    """The exact model identifier for the currently locked provider.
    Used as part of the LLM cache key."""
    return get_active_provider_meta()["model_name"]


def set_active_provider(provider: str) -> None:
    """Persist the provider for this iteration chain. Called once on fresh
    extract; subsequent incremental iterations read from state."""
    if provider not in MODEL_PROVIDERS:
        raise ValueError(f"unknown provider: {provider!r}; "
                         f"valid: {sorted(MODEL_PROVIDERS)}")
    s = load()
    s["model_provider"] = provider
    s["model_name"] = MODEL_PROVIDERS[provider]["model_name"]
    save(s)


# -------------------------------------------------------------------------
# Cluster metadata is large (≈300 KB of float vectors) and only used inside
# the application loss + critic. We persist it in its own file so the
# /api/state polling response stays small and the UI stays snappy.
# -------------------------------------------------------------------------

def load_cluster_meta() -> dict:
    if not CLUSTER_META_PATH.exists():
        return {}
    try:
        return json.loads(CLUSTER_META_PATH.read_text())
    except Exception:
        return {}


def save_cluster_meta(meta: dict) -> None:
    CLUSTER_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLUSTER_META_PATH.write_text(json.dumps(meta, indent=2, default=str))


def cluster_summary() -> dict:
    """Compact, UI-safe rollup. Strips the per-essay vectors so the
    /api/state payload doesn't carry 300 KB of float data on every poll.
    """
    meta = load_cluster_meta()
    if not meta:
        return {}
    return {
        "k": meta.get("k"),
        "seed": meta.get("seed"),
        "test_fraction": meta.get("test_fraction"),
        "cluster_train_counts": meta.get("cluster_train_counts", {}),
        "cluster_test_counts": meta.get("cluster_test_counts", {}),
        "computed_at": meta.get("computed_at"),
    }


# -------------------------------------------------------------------------
# In-memory runtime progress (NOT persisted). Updated from every long phase
# (ingest, embed, extract, score, critic, update) so the UI can render a
# live "▶ EXTRACTING · iter 1 · essay 47/184 · ETA 8m 12s" strip without
# needing to parse logs.
# -------------------------------------------------------------------------

_RUNTIME: dict[str, Any] = {
    "phase": "idle",          # idle | ingest | embed | extract | score | critic | update | iteration
    "iteration": -1,
    "current": 0,
    "total": 0,
    "label": "",              # human-readable, e.g. "essay 47/184"
    "started_at": 0.0,
}
_RT_LOCK = threading.Lock()


def get_runtime() -> dict:
    with _RT_LOCK:
        rt = dict(_RUNTIME)
    elapsed = max(0.0, time.time() - rt["started_at"]) if rt["started_at"] else 0.0
    rt["elapsed_s"] = round(elapsed, 1)
    rate = (rt["current"] / elapsed) if (elapsed > 0 and rt["current"] > 0) else 0.0
    if rate > 0 and rt["total"] > rt["current"]:
        rt["eta_s"] = round((rt["total"] - rt["current"]) / rate, 1)
    else:
        rt["eta_s"] = None
    return rt


def set_runtime(
    *,
    phase: str,
    iteration: int = -1,
    current: int = 0,
    total: int = 0,
    label: str = "",
) -> None:
    """Atomic update of the runtime block. Resets the elapsed clock when the
    (phase, iteration) pair changes so ETA math stays sensible across phases.
    """
    with _RT_LOCK:
        phase_changed = (
            _RUNTIME["phase"] != phase or _RUNTIME["iteration"] != iteration
        )
        if phase_changed:
            _RUNTIME["started_at"] = time.time()
        _RUNTIME["phase"] = phase
        _RUNTIME["iteration"] = iteration
        _RUNTIME["current"] = current
        _RUNTIME["total"] = total
        _RUNTIME["label"] = label


def clear_runtime() -> None:
    with _RT_LOCK:
        _RUNTIME["phase"] = "idle"
        _RUNTIME["iteration"] = -1
        _RUNTIME["current"] = 0
        _RUNTIME["total"] = 0
        _RUNTIME["label"] = ""
        _RUNTIME["started_at"] = 0.0
