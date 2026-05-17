"""Atomic LLM judge infrastructure for the apply reasoner.

Every Stage-5 atomic decision goes through one of the judge functions
here. They are:

  * single-shot, non-streaming (we don't need token-level UI for these)
  * temperature 0.0 (determinism)
  * structured-output JSON in a fenced block (with one retry on parse fail)
  * per-turn cached by (prompt-key) so identical sub-calls during R4
    counterfactual branching reuse results
  * batched where possible (multiple axioms or conditions in one call)

Cost model — per turn, with batching:
  goal extractor          : 1 call
  facts extractor         : 1 call
  applicability (batched) : ~1-3 calls (8 axioms per batch)
  condition (batched)     : ~1-2 calls (8 conditions per batch)
  contradiction (batched) : 0-1 calls
  specialization (batched): 0-1 calls
  question render         : 0-1 calls (only if asking)
  answer synthesis        : 1 call
                          ~5-10 LLM calls per turn

The cache keys hash (system_prompt, user_prompt) so even a re-evaluation
under R4 branching with the same facts re-uses cached verdicts.

Failure handling:
  * malformed JSON → one retry with RETRY_WRAPPER prompt
  * still malformed → returns a sentinel UNKNOWN-style result with the
    raw text in `raw_llm_text` for debugging
  * any LLM exception → returns a sentinel result with `error` recorded
    so the runner can degrade gracefully (e.g. block on an axiom rather
    than crash)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from dataclasses import dataclass

import anthropic

from ....config import ANTHROPIC_MODEL
from . import prompts


# ---------------------------------------------------------------------------
# Anthropic async client
# ---------------------------------------------------------------------------

_anthropic_async: anthropic.AsyncAnthropic | None = None


def _ac() -> anthropic.AsyncAnthropic:
    global _anthropic_async
    if _anthropic_async is None:
        _anthropic_async = anthropic.AsyncAnthropic()
    return _anthropic_async


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_JSON_FALLBACK = re.compile(r"(\{.*\})", re.DOTALL)


def parse_json(raw: str) -> dict | None:
    if not raw:
        return None
    m = _JSON_BLOCK.search(raw)
    blob = m.group(1) if m else None
    if blob is None:
        m = _JSON_FALLBACK.search(raw)
        if not m:
            return None
        blob = m.group(1)
    try:
        return json.loads(blob)
    except Exception:
        # Try to recover by dropping a stray trailing comma or partial tail
        try:
            stripped = blob.rsplit("}", 1)[0] + "}"
            return json.loads(stripped)
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Cache + telemetry container — owned by the per-turn runner
# ---------------------------------------------------------------------------

@dataclass
class JudgeCache:
    """Per-turn cache + counters. The runner instantiates one and passes
    it to every judge call so we get free de-duplication between Stage 5
    and any R4 counterfactual branches that re-evaluate."""
    hits: int = 0
    misses: int = 0
    calls: int = 0   # total LLM calls (misses, including retries)

    def __post_init__(self) -> None:
        self._store: dict[str, tuple[str, dict | None]] = {}

    def key(self, system: str, user: str) -> str:
        h = hashlib.sha256()
        h.update(system.encode("utf-8"))
        h.update(b"\x00\xff\x00")
        h.update(user.encode("utf-8"))
        return h.hexdigest()

    def get(self, k: str) -> tuple[str, dict | None] | None:
        v = self._store.get(k)
        if v is not None:
            self.hits += 1
            return v
        self.misses += 1
        return None

    def put(self, k: str, raw: str, parsed: dict | None) -> None:
        self._store[k] = (raw, parsed)


# ---------------------------------------------------------------------------
# Core LLM call (one-shot with retry on bad JSON)
# ---------------------------------------------------------------------------

_DEFAULT_MAX_TOKENS = 4000
_RETRY_MAX_TOKENS = 4000


async def _call_once(*, system: str, user: str,
                      max_tokens: int = _DEFAULT_MAX_TOKENS) -> str:
    """One non-streaming Sonnet call. Returns raw text."""
    msg = await _ac().messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        temperature=0.0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")


async def llm_call_json(*, system: str, user: str,
                         cache: JudgeCache,
                         max_tokens: int = _DEFAULT_MAX_TOKENS) -> tuple[str, dict | None]:
    """Cached, retry-on-bad-JSON LLM call.

    Returns (raw_text, parsed_dict_or_none). Caller is responsible for
    interpreting `None` (we never raise on parse failure — the schema
    of `None` is the structured signal).
    """
    k = cache.key(system, user)
    cached = cache.get(k)
    if cached is not None:
        return cached

    cache.calls += 1
    try:
        raw = await _call_once(system=system, user=user, max_tokens=max_tokens)
    except Exception as exc:
        # Persist the failure so the runner can degrade
        result = ("", {"_error": str(exc)})
        cache.put(k, *result)
        return result

    parsed = parse_json(raw)
    if parsed is not None:
        cache.put(k, raw, parsed)
        return raw, parsed

    # Retry once with the strict wrapper
    cache.calls += 1
    try:
        retry_prompt = prompts.RETRY_WRAPPER.format(previous=raw[-1500:])
        raw2 = await _call_once(system=system, user=retry_prompt,
                                 max_tokens=_RETRY_MAX_TOKENS)
        parsed2 = parse_json(raw2)
    except Exception as exc:
        cache.put(k, raw, {"_error": f"retry failed: {exc}"})
        return raw, {"_error": f"retry failed: {exc}"}

    if parsed2 is not None:
        # Use the retry's parsed JSON but keep the original raw for audit
        merged_raw = raw + "\n\n--- RETRY ---\n\n" + raw2
        cache.put(k, merged_raw, parsed2)
        return merged_raw, parsed2

    # Both attempts failed; cache the failure
    merged_raw = raw + "\n\n--- RETRY ---\n\n" + raw2
    cache.put(k, merged_raw, {"_parse_failed": True})
    return merged_raw, {"_parse_failed": True}


# ---------------------------------------------------------------------------
# Batched judge wrappers
# ---------------------------------------------------------------------------

# Stage 1 — single-shot

async def judge_goal(*, history: list[dict], current_message: str,
                      cache: JudgeCache) -> tuple[str, dict | None]:
    return await llm_call_json(
        system=prompts.GOAL_SYS,
        user=prompts.goal_user(history=history, current_message=current_message),
        cache=cache, max_tokens=800,
    )


# Stage 2 — single-shot

async def judge_facts(*, history: list[dict], current_message: str,
                       cache: JudgeCache) -> tuple[str, dict | None]:
    return await llm_call_json(
        system=prompts.FACTS_SYS,
        user=prompts.facts_user(history=history, current_message=current_message),
        cache=cache, max_tokens=2400,
    )


# Stage 5 Step A — applicability (batched, parallel batches)

_APPLICABILITY_BATCH = 6


async def judge_applicability_batch(*, goal: dict, facts: list[dict],
                                      axioms: list[dict],
                                      cache: JudgeCache) -> list[dict]:
    """Returns a flat list of verdict dicts in axiom-order (preserves order
    from `axioms`). Splits into parallel batches of `_APPLICABILITY_BATCH`.
    """
    if not axioms:
        return []

    chunks = [axioms[i:i + _APPLICABILITY_BATCH]
              for i in range(0, len(axioms), _APPLICABILITY_BATCH)]

    async def _run(chunk: list[dict]) -> list[dict]:
        _, parsed = await llm_call_json(
            system=prompts.APPLICABILITY_SYS,
            user=prompts.applicability_user(goal=goal, facts=facts, axioms=chunk),
            cache=cache, max_tokens=2400,
        )
        return _normalise_verdict_list(parsed, key="axiom_id",
                                        default_ids=[a["id"] for a in chunk])

    results = await asyncio.gather(*[_run(c) for c in chunks])
    flat: list[dict] = []
    for r in results:
        flat.extend(r)
    return flat


# Stage 5 Step B — override condition (batched)

_CONDITION_BATCH = 6


async def judge_conditions_batch(*, goal: dict, facts: list[dict],
                                   conditions: list[dict],
                                   cache: JudgeCache) -> list[dict]:
    if not conditions:
        return []

    chunks = [conditions[i:i + _CONDITION_BATCH]
              for i in range(0, len(conditions), _CONDITION_BATCH)]

    async def _run(chunk: list[dict]) -> list[dict]:
        _, parsed = await llm_call_json(
            system=prompts.CONDITION_SYS,
            user=prompts.condition_user(goal=goal, facts=facts,
                                         conditions=chunk),
            cache=cache, max_tokens=2400,
        )
        return _normalise_verdict_list(parsed, key="edge_id",
                                        default_ids=[c["edge_id"] for c in chunk])

    results = await asyncio.gather(*[_run(c) for c in chunks])
    flat: list[dict] = []
    for r in results:
        flat.extend(r)
    return flat


# Stage 5 Step C — contradiction firing (batched)

async def judge_contradictions_batch(*, goal: dict, facts: list[dict],
                                       pairs: list[dict],
                                       cache: JudgeCache) -> list[dict]:
    if not pairs:
        return []

    chunks = [pairs[i:i + _CONDITION_BATCH]
              for i in range(0, len(pairs), _CONDITION_BATCH)]

    async def _run(chunk: list[dict]) -> list[dict]:
        _, parsed = await llm_call_json(
            system=prompts.CONTRADICTION_SYS,
            user=prompts.contradiction_user(goal=goal, facts=facts,
                                              pairs=chunk),
            cache=cache, max_tokens=2000,
        )
        return _normalise_verdict_list(parsed, key="edge_id",
                                        default_ids=[c["edge_id"] for c in chunk])

    results = await asyncio.gather(*[_run(c) for c in chunks])
    flat: list[dict] = []
    for r in results:
        flat.extend(r)
    return flat


# Stage 5 Step D — specialization (batched)

async def judge_specializations_batch(*, goal: dict, facts: list[dict],
                                        pairs: list[dict],
                                        cache: JudgeCache) -> list[dict]:
    if not pairs:
        return []

    chunks = [pairs[i:i + _CONDITION_BATCH]
              for i in range(0, len(pairs), _CONDITION_BATCH)]

    async def _run(chunk: list[dict]) -> list[dict]:
        _, parsed = await llm_call_json(
            system=prompts.SPECIALIZATION_SYS,
            user=prompts.specialization_user(goal=goal, facts=facts,
                                               pairs=chunk),
            cache=cache, max_tokens=2400,
        )
        return _normalise_verdict_list(parsed, key="refines_edge_id",
                                        default_ids=[p["refines_edge_id"] for p in chunk])

    results = await asyncio.gather(*[_run(c) for c in chunks])
    flat: list[dict] = []
    for r in results:
        flat.extend(r)
    return flat


# Stage 6 — render question

async def judge_render_question(*, missing_fact: str,
                                 blocking_axiom_naturals: list[str],
                                 goal_natural: str,
                                 cache: JudgeCache) -> tuple[str, dict | None]:
    return await llm_call_json(
        system=prompts.QUESTION_RENDER_SYS,
        user=prompts.question_render_user(
            missing_fact=missing_fact,
            blocking_axiom_naturals=blocking_axiom_naturals,
            goal_natural=goal_natural,
        ),
        cache=cache, max_tokens=400,
    )


# Stage 8 — synthesize answer

async def judge_synthesize_answer(*, goal: dict, facts: list[dict],
                                    applied_axioms: list[dict],
                                    theorems: list[dict],
                                    tensions: list[dict],
                                    blocked_overrides: list[dict],
                                    cache: JudgeCache) -> tuple[str, dict | None]:
    return await llm_call_json(
        system=prompts.ANSWER_SYS,
        user=prompts.answer_user(
            goal=goal, facts=facts,
            applied_axioms=applied_axioms,
            theorems=theorems,
            tensions=tensions,
            blocked_overrides=blocked_overrides,
        ),
        cache=cache, max_tokens=4000,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise_verdict_list(parsed: dict | None, *, key: str,
                              default_ids: list[str]) -> list[dict]:
    """Return verdicts in the order of default_ids; fill with UNKNOWN
    sentinels for any that the LLM missed.
    """
    if not parsed or "_error" in parsed or "_parse_failed" in parsed:
        return [
            {key: did, "verdict": "UNKNOWN",
             "reasoning": ("LLM judgment failed: " +
                           (parsed and parsed.get("_error", "")
                            or "could not parse JSON")),
             "missing_fact": ""}
            for did in default_ids
        ]

    raw_verdicts = parsed.get("verdicts") or []
    by_id = {}
    for v in raw_verdicts:
        if isinstance(v, dict) and v.get(key):
            by_id[v[key]] = v

    out: list[dict] = []
    for did in default_ids:
        v = by_id.get(did)
        if v is None:
            out.append({
                key: did, "verdict": "UNKNOWN",
                "reasoning": "no verdict returned by LLM for this id",
                "missing_fact": "",
            })
        else:
            out.append({
                key: did,
                "verdict": (v.get("verdict") or "UNKNOWN").upper(),
                "reasoning": v.get("reasoning") or "",
                "missing_fact": v.get("missing_fact") or "",
            })
    return out
