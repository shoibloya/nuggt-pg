"""Cerebras inference client (gpt-oss-120b et al).

Cerebras exposes an OpenAI-compatible REST surface at https://api.cerebras.ai/v1
so we use the official `openai` Python SDK with a pinned `base_url`. Every call
is streamed (matches our anthropic client) so we never trip the SDK's
non-streaming long-request guard, and so the UI feels responsive.

Why a separate module:
  - Anthropic's API has a slightly different message envelope (system as a
    top-level param vs OpenAI's developer/system role).
  - gpt-oss-120b is *significantly* less smart than Sonnet 4.6, so we
    aggressively use response_format json_object to force valid JSON output
    on every JSON-mode call.
  - We add a JSON-extraction repair pass on top of that, in case the model
    still wraps output in fences or prose.
  - We clamp temperature into the model's well-behaved band — gpt-oss tends
    to derail above ~0.5.

External callers should NOT use this module directly; route through
`llm.complete` / `llm.complete_json` which dispatches on the active provider.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from openai import OpenAI
from openai import APIError as OpenAIAPIError, APIConnectionError as OpenAIConnError, RateLimitError as OpenAIRateLimit
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .config import MODEL_PROVIDERS, CEREBRAS_BASE_URL


_client: OpenAI | None = None


def client() -> OpenAI:
    """Lazy singleton. Reads CEREBRAS_API_KEY at first use; raises a
    friendly error if it's missing so the user knows exactly what's
    needed before they kick off a run."""
    global _client
    if _client is not None:
        return _client
    api_key = os.environ.get("CEREBRAS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "CEREBRAS_API_KEY is not set. Add it to backend/.env "
            "(get a key at https://cloud.cerebras.ai), or switch the "
            "active provider back to 'anthropic'."
        )
    _client = OpenAI(api_key=api_key, base_url=CEREBRAS_BASE_URL)
    return _client


def _meta() -> dict:
    return MODEL_PROVIDERS["cerebras"]


def _clamp_temperature(t: float) -> float:
    lo, hi = _meta().get("temperature_clamp", (0.0, 1.0))
    return max(lo, min(hi, t))


def _resolve_model(model: str | None) -> str:
    return model or _meta()["model_name"]


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((OpenAIAPIError, OpenAIConnError, OpenAIRateLimit)),
)
def complete(
    *,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float = 0.2,
    model: str | None = None,
) -> str:
    """Streaming chat completion. Returns the assembled assistant text.

    Identical contract to `llm.complete` so the dispatcher in `llm.py`
    can swap implementations without touching call sites.
    """
    parts: list[str] = []
    stream = client().chat.completions.create(
        model=_resolve_model(model),
        max_tokens=max_tokens,
        temperature=_clamp_temperature(temperature),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        stream=True,
    )
    for chunk in stream:
        # Defensive: the OpenAI SDK occasionally yields chunks with no
        # content (e.g. role-only deltas or finish-reason-only). Skip them.
        try:
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                parts.append(piece)
        except (AttributeError, IndexError):
            continue
    return "".join(parts)


# ---------------------------------------------------------------------------
# JSON helpers — gpt-oss-120b is much less reliable than Claude at producing
# valid JSON from prose alone, so we layer three defenses:
#
#   1. response_format={"type": "json_object"} — forces the model to emit
#      a syntactically-valid JSON object (server-side enforcement).
#   2. A reminder appended to the system prompt repeating the output
#      contract in plain English.
#   3. _extract_json fallback in case the model still ignores instructions.
# ---------------------------------------------------------------------------

JSON_REMINDER = (
    "\n\nOUTPUT CONTRACT:\n"
    "Respond with EXACTLY ONE valid JSON object that matches the schema "
    "described above. NO prose, NO code fences, NO trailing commentary. "
    "Begin your response with `{` and end with `}`. If a field is unknown, "
    "use null or [] but do not omit it."
)


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((OpenAIAPIError, OpenAIConnError, OpenAIRateLimit)),
)
def complete_json(
    *,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float = 0.1,
    model: str | None = None,
    json_schema: dict | None = None,
) -> Any:
    """Streaming JSON-mode call. Returns parsed Python object.

    If `json_schema` is provided we use OpenAI's strict json_schema
    response_format (server-side validates every key). Otherwise we use
    plain json_object mode (server-side validates well-formedness only).

    On parse failure we fall back to extracting the first balanced JSON
    span from the streamed text — same logic as `llm._extract_json`.
    """
    if json_schema is not None:
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": json_schema.get("name", "response"),
                "schema": json_schema.get("schema", json_schema),
                "strict": bool(json_schema.get("strict", True)),
            },
        }
    else:
        response_format = {"type": "json_object"}

    augmented_system = system + JSON_REMINDER
    parts: list[str] = []
    stream = client().chat.completions.create(
        model=_resolve_model(model),
        max_tokens=max_tokens,
        temperature=_clamp_temperature(temperature),
        messages=[
            {"role": "system", "content": augmented_system},
            {"role": "user", "content": user},
        ],
        response_format=response_format,
        stream=True,
    )
    for chunk in stream:
        try:
            delta = chunk.choices[0].delta
            piece = getattr(delta, "content", None)
            if piece:
                parts.append(piece)
        except (AttributeError, IndexError):
            continue
    text = "".join(parts)
    return _extract_json(text)


def _extract_json(text: str) -> Any:
    """Same balanced-brace extractor as llm._extract_json, duplicated here
    to avoid a circular import. Tolerates code fences and leading/trailing
    prose even though response_format=json_object should already prevent
    those."""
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
        raise ValueError(f"No JSON found in cerebras output: {text[:200]}")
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
    raise ValueError(f"Unbalanced JSON in cerebras output: {text[:200]}")
