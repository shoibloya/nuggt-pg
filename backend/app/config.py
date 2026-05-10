"""Runtime configuration."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def env(name: str, default: str | None = None) -> str:
    val = os.environ.get(name, default)
    if val is None:
        raise RuntimeError(f"Missing env var: {name}")
    return val


DATA_DIR = Path(os.environ.get("DATA_DIR", "./data")).resolve()
ESSAYS_DIR = Path(os.environ.get("ESSAYS_DIR", "../pg_essays/text")).resolve()

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
OPENAI_EMBEDDING_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
EMBEDDING_DIM = 3072  # text-embedding-3-large default

# Anthropic requires `max_tokens` on every call, so we can't literally remove
# it. We pin it to the model's published ceiling so nothing in this codebase
# silently truncates an LLM output. Sonnet 4.6 caps output at 64,000 tokens;
# bump this single constant if you switch to a model with a higher ceiling
# (e.g. Opus 4.7 supports 128,000). Output is billed per token actually used,
# so setting the ceiling does not increase cost — it only removes a hidden
# truncation that was previously biasing extraction, judging, and the critic.
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", 64000))


# ---------------------------------------------------------------------------
# Model providers
# ---------------------------------------------------------------------------
# Every iteration chain is locked to ONE provider, chosen at fresh-extract
# time. The provider is persisted in state.json so subsequent incremental
# iterations stick with it. The LLM cache key includes the model name, so
# switching providers naturally segregates cache entries.
#
# Each entry advertises the model's:
#   * `model_name`             — the API-side identifier
#   * `max_output_tokens`      — hard ceiling for max_tokens
#   * `supports_prompt_cache`  — Anthropic ephemeral cache (True) vs none (False)
#   * `supports_json_schema`   — OpenAI-style response_format json_schema
#   * `supports_json_object`   — OpenAI-style response_format json_object
#   * `temperature_clamp`      — (lo, hi) — gpt-oss is more brittle than Claude
#                                 so we clamp temperature into a safer band
#   * `label`                  — human-readable, shown in the UI
#   * `notes`                  — short blurb for the UI
CEREBRAS_BASE_URL = os.environ.get("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")

MODEL_PROVIDERS = {
    "anthropic": {
        "model_name": ANTHROPIC_MODEL,
        "max_output_tokens": 64_000,
        "supports_prompt_cache": True,
        "supports_json_schema": False,
        "supports_json_object": False,
        "temperature_clamp": (0.0, 1.0),
        "label": "Claude Sonnet 4.6",
        "notes": "Smartest. Slowest. Has prompt caching.",
        "env_key": "ANTHROPIC_API_KEY",
    },
    "cerebras": {
        "model_name": os.environ.get("CEREBRAS_MODEL", "gpt-oss-120b"),
        "max_output_tokens": 64_000,  # Cerebras supports up to 131k; 64k is safe and matches anthropic
        "supports_prompt_cache": False,
        "supports_json_schema": True,
        "supports_json_object": True,
        "temperature_clamp": (0.0, 0.5),  # gpt-oss gets noisy above ~0.5
        "label": "GPT-OSS 120B (Cerebras)",
        "notes": "10x faster, much cheaper, MUCH less smart. Tighter prompts + structured outputs compensate.",
        "env_key": "CEREBRAS_API_KEY",
    },
}
DEFAULT_PROVIDER = "anthropic"

PASSAGES_DB = DATA_DIR / "passages.sqlite"
KG_DB = DATA_DIR / "kg.kuzu"
RUNTIME_STATE = DATA_DIR / "state.json"
CLUSTER_META_PATH = DATA_DIR / "cluster_meta.json"
EXTRACTION_PROMPT_PATH = DATA_DIR / "extraction_prompt.md"
PREDICATE_VOCAB_PATH = DATA_DIR / "predicate_vocab.json"
LOSS_WEIGHTS = {
    "faithfulness": 0.20,
    "coverage": 0.15,
    "compression": 0.15,
    "consistency": 0.10,
    "logsound": 0.10,
    "application": 0.25,
    "invariance": 0.05,
}

DATA_DIR.mkdir(parents=True, exist_ok=True)
