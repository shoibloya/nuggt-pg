"""LLM call wrapper for the /agent system.

One thin module that all agents (Reader, Linker, Synthesizer,
Adjudicator, Auditor) call into. Centralising it gives us:

  * One place to plug in cost accounting (token counts → USD cents)
  * One place to wire the streaming-delta callback that the UI's SSE
    surface listens to
  * One place to stamp every call with the (session_id, agent_role,
    action_id?) context so the event log can attribute LLM cost to the
    right session, agent, and action
  * One place to add retries, prompt caching, model overrides, etc.

We use Anthropic Sonnet 4.6 only — same model the existing /reason
extractor + refiner use. No provider switching here. If we want
provider switching later it's a small additive change.

Streaming-delta semantics: the caller passes `on_delta` callable. As
each text fragment arrives we both (a) accumulate it into the final
return string and (b) call `on_delta(text_chunk)`. Streaming is OFF
by default for tests and for short turns; ON for the user-facing
session runs.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

import anthropic

from ..config import ANTHROPIC_MODEL
from . import db as adb


# ---------------------------------------------------------------------------
# Cost accounting (in USD cents). Sonnet 4.6 published rates as of build
# time — keep updated when Anthropic changes the schedule. The constant
# lives here (single source of truth) so we don't sprinkle pricing
# arithmetic across every agent.
# ---------------------------------------------------------------------------
_USD_CENTS_PER_INPUT_MTOK = 300              # $3.00  / Mtok regular input
_USD_CENTS_PER_OUTPUT_MTOK = 1500            # $15.00 / Mtok output
_USD_CENTS_PER_CACHE_WRITE_MTOK = 375        # $3.75  / Mtok ephemeral cache write (1.25x base)
_USD_CENTS_PER_CACHE_READ_MTOK = 30          # $0.30  / Mtok ephemeral cache read  (0.10x base)


def _usd_cents(input_tokens: int, output_tokens: int,
                cache_write_tokens: int = 0, cache_read_tokens: int = 0) -> int:
    """Round-up integer cents.

    Anthropic's billing for ephemeral prompt caching:
      * Cache WRITE (first call that creates the cache entry): 1.25x
        base input rate.
      * Cache READ (subsequent hits within ~5 min TTL): 0.10x base
        input rate.
      * `input_tokens` is "everything except cached portion" — already
        billed at base.
    Output tokens billed at the usual rate regardless.
    """
    cents = (
        input_tokens * _USD_CENTS_PER_INPUT_MTOK
        + output_tokens * _USD_CENTS_PER_OUTPUT_MTOK
        + cache_write_tokens * _USD_CENTS_PER_CACHE_WRITE_MTOK
        + cache_read_tokens * _USD_CENTS_PER_CACHE_READ_MTOK
    ) / 1_000_000
    return int(cents + 0.999)


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_cents: int
    elapsed_ms: int
    stop_reason: str | None
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0


# ---------------------------------------------------------------------------
# Anthropic client (lazy)
# ---------------------------------------------------------------------------

_anthropic: anthropic.Anthropic | None = None


def _ac() -> anthropic.Anthropic:
    global _anthropic
    if _anthropic is None:
        _anthropic = anthropic.Anthropic()
    return _anthropic


# ---------------------------------------------------------------------------
# Public call API
# ---------------------------------------------------------------------------

DeltaSink = Callable[[str], Awaitable[None]] | Callable[[str], None] | None


async def call_llm(
    *,
    system: str,
    user: str,
    session_id: str | None = None,
    agent_role: str | None = None,
    action_id: str | None = None,
    max_tokens: int = 16_000,
    temperature: float = 0.2,
    on_delta: DeltaSink = None,
    label: str = "llm_call",
) -> LLMResult:
    """Run one Sonnet call.

    Behaviour:
      * If `on_delta` is provided, we use the streaming API and call
        on_delta(text_fragment) for every text chunk that arrives.
        Async-callable on_delta is awaited; sync is invoked directly.
      * If `on_delta` is None, we use the non-streaming API (cheaper
        wall-clock for short calls; matches what tests want).
      * Always emits two `tool_call`-style events to the agent event
        log if session_id is provided: one at start (`llm_start`) and
        one at end (`llm_end`) with token counts and cost. This makes
        per-action LLM accounting reconstructible from the event log.

    Returns LLMResult; the caller never sees the raw Anthropic types.
    """
    started_at = time.time()
    if session_id:
        adb.emit_event(
            session_id=session_id,
            type="llm_start",
            payload={"label": label, "model": ANTHROPIC_MODEL,
                     "max_tokens": max_tokens, "temperature": temperature,
                     "user_prompt_chars": len(user)},
            agent_role=agent_role,
            action_id=action_id,
        )

    # Capture the running event loop NOW (we're in async context). The
    # worker thread cannot call asyncio.get_event_loop() — Python 3.10+
    # deprecated it for non-loop threads, 3.12+ raises RuntimeError. We
    # need the loop only to schedule async on_delta callbacks back onto
    # the caller's loop via run_coroutine_threadsafe.
    caller_loop = asyncio.get_running_loop() if on_delta is not None else None

    text, in_tok, out_tok, stop_reason, cw_tok, cr_tok = await asyncio.to_thread(
        _do_call, system, user, max_tokens, temperature, on_delta, caller_loop,
    )
    elapsed = int((time.time() - started_at) * 1000)
    cost = _usd_cents(in_tok, out_tok,
                       cache_write_tokens=cw_tok, cache_read_tokens=cr_tok)

    if session_id:
        adb.emit_event(
            session_id=session_id,
            type="llm_end",
            payload={"label": label, "input_tokens": in_tok,
                     "output_tokens": out_tok, "cost_cents": cost,
                     "cache_write_tokens": cw_tok,
                     "cache_read_tokens": cr_tok,
                     "elapsed_ms": elapsed, "stop_reason": stop_reason},
            agent_role=agent_role,
            action_id=action_id,
        )
        adb.increment_session_counters(
            session_id, llm_calls=1, llm_cost_cents=cost,
        )

    return LLMResult(text=text, input_tokens=in_tok, output_tokens=out_tok,
                      cost_cents=cost, elapsed_ms=elapsed,
                      cache_write_tokens=cw_tok, cache_read_tokens=cr_tok,
                      stop_reason=stop_reason)


def _do_call(system: str, user: str, max_tokens: int, temperature: float,
              on_delta: DeltaSink,
              caller_loop: asyncio.AbstractEventLoop | None,
              ) -> tuple[str, int, int, str | None, int, int]:
    """Synchronous worker (runs on a thread). Wraps both the streaming
    and non-streaming Anthropic paths.

    Why a thread instead of pure async: the Anthropic SDK's streaming
    API is sync. We could use the async client but the sync-in-thread
    pattern matches what /reason already does and keeps our concurrency
    model uniform.

    System-prompt caching: agent system prompts (READER_SYS, LINKER_SYS,
    ADJUDICATOR_SYS, SYNTHESIZER_SYS) are long and invariant across
    long batches (every paragraph for Reader, every axiom for Linker).
    Marking the system block as ephemeral lets Anthropic prefill-cache
    it; repeat input tokens are billed at ~10% of base. Mirrors the
    pattern already used by `app/llm.py` for the legacy extractor.
    """
    system_param = [
        {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
    ]

    if on_delta is None:
        msg = _ac().messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_param,
            messages=[{"role": "user", "content": user}],
        )
        text_parts: list[str] = []
        for block in msg.content or []:
            if getattr(block, "type", None) == "text":
                text_parts.append(getattr(block, "text", "") or "")
        in_tok = int(getattr(msg.usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(msg.usage, "output_tokens", 0) or 0)
        cw_tok = int(getattr(msg.usage, "cache_creation_input_tokens", 0) or 0)
        cr_tok = int(getattr(msg.usage, "cache_read_input_tokens", 0) or 0)
        stop = getattr(msg, "stop_reason", None)
        return "".join(text_parts), in_tok, out_tok, stop, cw_tok, cr_tok

    # Streaming path. We accumulate text and forward each delta to the
    # caller's sink. If the sink is async, we schedule it onto the
    # caller's event loop (captured by call_llm before to_thread). The
    # legacy `asyncio.get_event_loop()` lookup from inside this thread
    # raises on Python 3.12+; the caller_loop arg replaces it.
    text_parts = []

    def _emit(delta: str) -> None:
        if on_delta is None or not delta:
            return
        try:
            res = on_delta(delta)
            if asyncio.iscoroutine(res):
                if caller_loop is not None:
                    asyncio.run_coroutine_threadsafe(res, caller_loop)
                else:
                    res.close()  # async sink given without a loop — drop quietly
        except RuntimeError:
            # No running loop on the caller side (test) — drop deltas silently.
            pass

    in_tok = 0
    out_tok = 0
    stop: str | None = None
    with _ac().messages.stream(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_param,
        messages=[{"role": "user", "content": user}],
    ) as stream:
        for delta in stream.text_stream:
            text_parts.append(delta)
            _emit(delta)
        final = stream.get_final_message()
        in_tok = int(getattr(final.usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(final.usage, "output_tokens", 0) or 0)
        cw_tok = int(getattr(final.usage, "cache_creation_input_tokens", 0) or 0)
        cr_tok = int(getattr(final.usage, "cache_read_input_tokens", 0) or 0)
        stop = getattr(final, "stop_reason", None)
    return "".join(text_parts), in_tok, out_tok, stop, cw_tok, cr_tok
