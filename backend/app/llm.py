"""LLM dispatcher.

Public surface: `complete()` and `complete_json()`. Both look up the active
provider (anthropic | cerebras) from `state.get_active_provider()` and
delegate to the right backend. Call sites do NOT need to change when the
user switches providers — same kwargs work for both.

Why this lives here (and not as separate modules called by the loop):
  - Every loss/extractor/critic call already uses `llm.complete_json` (often
    via `llm_cache.cached_complete_json`). Routing inside this module means
    we don't have to touch any of those call sites.
  - The LLM cache key includes the model name, so cache entries are
    naturally segregated per provider.
"""
from __future__ import annotations

import json
import re
from typing import Any

import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from . import state
from .config import ANTHROPIC_MODEL, MAX_OUTPUT_TOKENS, MODEL_PROVIDERS


_anthropic_client: anthropic.Anthropic | None = None


def _ac() -> anthropic.Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic()
    return _anthropic_client


def _resolve_provider(override: str | None = None) -> str:
    """Provider for this call.

    `override` lets one-off endpoints (e.g. /api/consult on the test page)
    pick a model independent of the iteration chain's locked provider.
    When omitted, falls back to the chain's active provider (set on
    fresh-extract / model-switch by the iteration runner).
    """
    if override:
        if override not in MODEL_PROVIDERS:
            raise ValueError(f"unknown provider override: {override}")
        return override
    return state.get_active_provider()


def _clamp_temperature(temperature: float, provider: str) -> float:
    lo, hi = MODEL_PROVIDERS[provider].get("temperature_clamp", (0.0, 1.0))
    return max(lo, min(hi, temperature))


def _resolve_max_tokens(max_tokens: int, provider: str) -> int:
    cap = MODEL_PROVIDERS[provider].get("max_output_tokens", MAX_OUTPUT_TOKENS)
    return min(max_tokens, cap)


# ---------------------------------------------------------------------------
# Anthropic backend (streaming, prompt-caching aware)
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((anthropic.APIError, anthropic.APIConnectionError, anthropic.RateLimitError)),
)
def _anthropic_complete(
    *,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    model: str | None,
    cache_system: bool,
) -> str:
    """Streaming Claude call. Streaming is mandatory: with our high
    `max_tokens` ceiling the SDK refuses non-streaming requests on the
    grounds the response could exceed a 10-minute timeout."""
    if cache_system:
        system_param: Any = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
    else:
        system_param = system

    parts: list[str] = []
    with _ac().messages.stream(
        model=model or ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_param,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        for chunk in stream.text_stream:
            parts.append(chunk)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Public dispatchers
# ---------------------------------------------------------------------------

def complete(
    *,
    system: str,
    user: str,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    temperature: float = 0.2,
    model: str | None = None,
    cache_system: bool = False,
    provider: str | None = None,
) -> str:
    """Provider-agnostic raw text completion.

    `cache_system` is honored only by anthropic (Cerebras has no prompt
    caching as of 2026). For cerebras it's silently ignored.

    `provider` overrides the iteration chain's active provider for this
    single call. Used by the consult/test endpoint where the user picks
    a reply model per-pane.
    """
    provider = _resolve_provider(provider)
    max_tokens = _resolve_max_tokens(max_tokens, provider)
    temperature = _clamp_temperature(temperature, provider)

    if provider == "cerebras":
        from . import llm_cerebras
        return llm_cerebras.complete(
            system=system, user=user,
            max_tokens=max_tokens, temperature=temperature, model=model,
        )

    return _anthropic_complete(
        system=system, user=user,
        max_tokens=max_tokens, temperature=temperature,
        model=model, cache_system=cache_system,
    )


def complete_json(
    *,
    system: str,
    user: str,
    max_tokens: int = MAX_OUTPUT_TOKENS,
    temperature: float = 0.1,
    model: str | None = None,
    cache_system: bool = False,
    json_schema: dict | None = None,
    provider: str | None = None,
) -> Any:
    """Provider-agnostic JSON completion.

    On cerebras: uses response_format=json_object (or json_schema if you
    supply one) so the server enforces well-formed JSON. The system prompt
    is also augmented with an explicit "OUTPUT CONTRACT" reminder because
    gpt-oss-120b is much less reliable at JSON-from-prose than Claude.

    On anthropic: same prompt-based JSON parsing as before.

    `provider` overrides the iteration chain's active provider for this
    single call.
    """
    provider = _resolve_provider(provider)
    max_tokens = _resolve_max_tokens(max_tokens, provider)
    temperature = _clamp_temperature(temperature, provider)

    if provider == "cerebras":
        from . import llm_cerebras
        return llm_cerebras.complete_json(
            system=system, user=user,
            max_tokens=max_tokens, temperature=temperature,
            model=model, json_schema=json_schema,
        )

    # anthropic: prompt-based JSON. The trailing instruction has worked
    # reliably with Claude for years.
    txt = _anthropic_complete(
        system=system + "\n\nRespond with ONLY a JSON object/array. No prose, no code fences.",
        user=user,
        max_tokens=max_tokens,
        temperature=temperature,
        model=model,
        cache_system=cache_system,
    )
    return _extract_json(txt)


def _extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n", "", text)
        text = re.sub(r"\n```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start_obj = text.find("{")
    start_arr = text.find("[")
    candidates = [s for s in [start_obj, start_arr] if s >= 0]
    if not candidates:
        raise ValueError(f"No JSON found in model output: {text[:200]}")
    start = min(candidates)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : i + 1])
    raise ValueError(f"Unbalanced JSON in output: {text[:200]}")
