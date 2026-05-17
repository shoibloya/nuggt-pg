"""Apply Reasoner — defeasible forward-chaining with atomic semantic judgments.

This package implements the third reasoner mode for /reason-test
("apply"), alongside `default` (LLM follows prompt) and `strict`
(retroactive guard layer).

Architecture:

    Stage 1 GOAL extraction         (1 LLM call)
    Stage 2 FACT base extraction    (1 LLM call)
    Stage 3 RETRIEVAL               (deterministic, cosine + MMR)
    Stage 4 GRAPH expansion         (deterministic, edge-type filtered)
    Stage 5 EVALUATION loop         (deterministic control + atomic LLM judges)
              Step A applicability check       per axiom
              Step B override chain resolution recursive
              Step C contradiction check       per active pair
              Step D specialization preference per refines edge
              Step E mark APPLIED with full trace
    Stage 6 QUESTION gating         (deterministic + R4 counterfactual branch)
    Stage 7 THEOREM assembly        (deterministic, R1/R3/R6/R7/R9)
    Stage 8 ANSWER synthesis        (1 LLM call with citation enforcement)

The architectural commitment: rigor lives in code (control flow,
override traversal, question gating, strength composition); semantic
flexibility lives in atomic LLM calls (each one a single yes/no/unknown
judgment with structured output). The LLM is never the orchestrator.

Per-turn cost: ~5-10 LLM calls when batched (~$0.05-0.15 at Sonnet
pricing). Per-turn latency: ~10-25s with parallelization.

Public entry:
    runner.run_apply_turn(chat_id, user_message_id, user_text, base, ...)

Returns the persisted assistant message dict and streams every stage
to the chat event bus so the UI can render the full inner workings.
"""
from __future__ import annotations
