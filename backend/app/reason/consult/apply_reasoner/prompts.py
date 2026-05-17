"""All prompts for the apply reasoner.

Every prompt is a STRICT contract. The judge functions parse JSON-fenced
output; if the LLM deviates it gets one retry with a stricter wrapper
prompt. Temperature is always 0.0 for determinism.

Convention: SYS = system prompt, _USER = user-prompt builder.
"""
from __future__ import annotations

import json
from typing import Any

# ---------------------------------------------------------------------------
# Stage 1 — Goal extraction
# ---------------------------------------------------------------------------

GOAL_SYS = """You distill a founder's question into a single GOAL that a
Paul-Graham reasoner will then try to answer.

Output JSON in a fenced block:

```json
{
  "goal_natural": "<the proposition the answer must decide, in 1-2 sentences>",
  "goal_type": "recommend | explain | diagnose | decide",
  "decision_required": "<the binary or short-answer the response must contain>"
}
```

Rules:
- Be faithful: rephrase the founder's question, do not add new questions.
- "decision_required" is what the founder is implicitly asking for.
  E.g. "should I raise?" → decision_required="raise vs don't raise".
  E.g. "why is my growth slow?" → decision_required="diagnosis of growth slowdown".
- If the founder asked multiple things, pick the dominant one and say so
  in goal_natural.
"""

def goal_user(*, history: list[dict], current_message: str) -> str:
    parts = ["CHAT HISTORY (most recent last; may be empty):",
             "----------------------------------------"]
    if not history:
        parts.append("(no prior turns)")
    else:
        for m in history[-12:]:
            role = m.get("role", "?")
            text = (m.get("text") or "").strip()
            if not text or text == "(processing decision...)":
                continue
            parts.append(f"[{role}] {text[:600]}")
    parts += ["",
              "CURRENT FOUNDER MESSAGE:",
              "------------------------",
              current_message.strip(),
              "",
              "Distill this into the goal JSON now."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 2 — Fact extraction
# ---------------------------------------------------------------------------

FACTS_SYS = """You extract STRUCTURED FACTS from a founder's chat history.

A fact is a concrete assertion the founder has made about their
situation: their startup, their team, their stage, their numbers,
their constraints, their preferences. Facts must be grounded in what
the founder actually said — DO NOT infer or speculate.

Output JSON:

```json
{
  "facts": [
    {
      "text": "<one concrete assertion in plain English, ≤25 words>",
      "source_msg_idx": <0-based index into the history shown below>,
      "confidence": "HIGH | MEDIUM | LOW",
      "negation": false
    }
  ]
}
```

Rules:
- Each fact is ONE atomic claim. "I am solo and pre-revenue" → two facts.
- Use HIGH for direct verbatim assertions.
- Use MEDIUM for clear paraphrases the founder implies.
- Use LOW for likely-but-not-stated assumptions; prefer omitting them
  unless they are decision-critical.
- negation=true if the fact is a negative claim ("we have no co-founder").
- Skip filler ("I'm wondering about ...", "thanks for ..."). Only extract
  substantive situational facts.
- If the history contains nothing factual, return {"facts": []}.
"""

def facts_user(*, history: list[dict], current_message: str) -> str:
    parts = ["CHAT HISTORY (each turn shown with its 0-based index):",
             "------------------------------------------------------"]
    rendered = []
    idx = 0
    for m in history:
        role = m.get("role", "?")
        text = (m.get("text") or "").strip()
        if not text or text == "(processing decision...)":
            continue
        rendered.append(f"[{idx}] [{role}] {text[:800]}")
        idx += 1
    # Ensure the current message gets a stable index too
    rendered.append(f"[{idx}] [user] {current_message.strip()[:800]}")
    parts.extend(rendered)
    parts += ["",
              "Extract structured facts now. Return only the JSON block."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 5 Step A — Applicability check (BATCHED)
# ---------------------------------------------------------------------------

APPLICABILITY_SYS = """You judge whether each Paul-Graham AXIOM applies
to a founder's situation given the FACTS they've shared.

For each axiom you receive, return one of:
  HOLDS         — the axiom's premise is satisfied by the facts
  DOES_NOT_HOLD — the facts contradict the premise (axiom doesn't apply)
  UNKNOWN       — the facts are insufficient to decide; if you'd need a
                   specific missing fact to settle it, name it precisely

Output JSON:

```json
{
  "verdicts": [
    {
      "axiom_id": "A_xxx",
      "verdict": "HOLDS | DOES_NOT_HOLD | UNKNOWN",
      "reasoning": "<one sentence on why>",
      "missing_fact": "<empty string OR the precise fact needed if UNKNOWN>"
    }
  ]
}
```

Rules:
- "UNKNOWN" is a real verdict. If you do not have enough facts, do not
  guess — say UNKNOWN with a `missing_fact` you'd need.
- The axiom's premise is the situation it describes (its left-hand side
  or implicit antecedent), not its conclusion.
- Use the axiom's `natural` text and `frame` for meaning, not the
  predicate name. The predicate name is just a symbol.
- Be calibrated. Most axioms in retrieval are tangentially relevant;
  only HOLDS the ones whose premise truly fits the situation.
"""

def applicability_user(*, goal: dict, facts: list[dict],
                        axioms: list[dict]) -> str:
    parts = ["GOAL:",
             "----",
             goal.get("goal_natural", ""),
             "",
             "FACTS:",
             "------"]
    if facts:
        for f in facts:
            neg = "¬ " if f.get("negation") else ""
            parts.append(f"  [{f['fact_id']}] ({f['confidence']}) {neg}{f['text']}")
    else:
        parts.append("  (no facts extracted)")

    parts += ["",
              "AXIOMS TO JUDGE:",
              "----------------"]
    for a in axioms:
        parts.append(f"\n[{a['id']}]  modality={a.get('modality')}  scope={a.get('scope')}")
        parts.append(f"  frame: {a.get('frame') or '(no frame)'}")
        parts.append(f"  natural: {a.get('natural', '')}")
        if a.get("formal"):
            parts.append(f"  formal: {a['formal']}")

    parts += ["",
              "Return verdicts for ALL axioms above, in the same order, "
              "as a single JSON block."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 5 Step B — Override condition check (BATCHED)
# ---------------------------------------------------------------------------

CONDITION_SYS = """You judge whether each CONDITION holds given the
founder's FACTS.

Each condition came from an OVERRIDE edge in the knowledge graph.
The condition might be expressed in formal predicate notation
(e.g. `default_alive(S) ∧ has_pmf(S)`) or in natural English
(e.g. "when the founder considers raising specifically to avoid
overhiring risk"). Treat both as semantic content — judge whether the
underlying claim is true given the facts.

For each condition return one of:
  HOLDS         — facts confirm the condition is true for this founder
  DOES_NOT_HOLD — facts confirm the condition is false
  UNKNOWN       — facts are insufficient to decide

Output JSON:

```json
{
  "verdicts": [
    {
      "edge_id": "E_xxx",
      "verdict": "HOLDS | DOES_NOT_HOLD | UNKNOWN",
      "reasoning": "<one sentence>",
      "missing_fact": "<empty OR precise fact needed if UNKNOWN>"
    }
  ]
}
```

Rules:
- UNKNOWN is the right answer when the founder simply hasn't said.
  Don't infer from "the founder asked about X" that some related fact
  must be true.
- For multi-clause conditions (`A ∧ B`), the condition only HOLDS if
  ALL clauses hold; UNKNOWN if any clause is UNKNOWN; DOES_NOT_HOLD if
  at least one clause definitively doesn't hold.
- The `missing_fact` should be the SINGLE most decision-relevant fact
  needed; if multiple, pick the one that would flip the verdict.
"""

def condition_user(*, goal: dict, facts: list[dict],
                    conditions: list[dict]) -> str:
    """conditions: list of {edge_id, condition_text, override_natural,
                              overriding_axiom_natural,
                              overridden_axiom_natural}"""
    parts = ["GOAL:", "----", goal.get("goal_natural", ""),
             "", "FACTS:", "------"]
    if facts:
        for f in facts:
            neg = "¬ " if f.get("negation") else ""
            parts.append(f"  [{f['fact_id']}] ({f['confidence']}) {neg}{f['text']}")
    else:
        parts.append("  (no facts extracted)")

    parts += ["",
              "OVERRIDE CONDITIONS TO JUDGE:",
              "-----------------------------"]
    for c in conditions:
        parts.append(f"\n[{c['edge_id']}]")
        parts.append(f"  condition: {c['condition_text']}")
        if c.get("override_natural"):
            parts.append(f"  override description: {c['override_natural']}")
        parts.append(f"  overriding axiom: {c.get('overriding_axiom_natural','')}")
        parts.append(f"  overridden axiom: {c.get('overridden_axiom_natural','')}")

    parts += ["",
              "Return verdicts for ALL conditions above as a single "
              "JSON block."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 5 Step C — Contradiction firing check (BATCHED)
# ---------------------------------------------------------------------------

CONTRADICTION_SYS = """You judge whether each pair of contradicting
Paul-Graham axioms is GENUINELY in conflict for this founder's
situation, given the facts.

Two axioms might be marked as `contradicts` in the graph, but only
fire as a real tension when both apply under the founder's situation.
If one axiom doesn't apply (its premise doesn't hold) the contradiction
is dormant.

For each pair return:
  FIRES       — both axioms apply under the facts; this is a real tension
  DOES_NOT_FIRE — at least one side is dormant; no live tension
  UNKNOWN     — can't tell from the facts

Output JSON:

```json
{
  "verdicts": [
    {
      "edge_id": "E_xxx",
      "verdict": "FIRES | DOES_NOT_FIRE | UNKNOWN",
      "reasoning": "<one sentence>"
    }
  ]
}
```
"""

def contradiction_user(*, goal: dict, facts: list[dict],
                        pairs: list[dict]) -> str:
    """pairs: list of {edge_id, condition_text, axiom_a_natural,
                        axiom_b_natural, edge_natural}"""
    parts = ["GOAL:", "----", goal.get("goal_natural", ""),
             "", "FACTS:", "------"]
    if facts:
        for f in facts:
            neg = "¬ " if f.get("negation") else ""
            parts.append(f"  [{f['fact_id']}] {neg}{f['text']}")
    else:
        parts.append("  (no facts extracted)")

    parts += ["",
              "CONTRADICTION PAIRS TO JUDGE:",
              "-----------------------------"]
    for c in pairs:
        parts.append(f"\n[{c['edge_id']}]")
        parts.append(f"  axiom A: {c.get('axiom_a_natural','')}")
        parts.append(f"  axiom B: {c.get('axiom_b_natural','')}")
        parts.append(f"  edge note: {c.get('edge_natural','')}")
        if c.get("condition_text"):
            parts.append(f"  condition: {c['condition_text']}")

    parts += ["",
              "Return verdicts as a single JSON block."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 5 Step D — Specialization check (BATCHED)
# ---------------------------------------------------------------------------

SPECIALIZATION_SYS = """You judge whether each REFINEMENT applies — that is,
whether a more specific axiom's extra premise holds given the facts.

A refinement looks like: parent says "in general X". Child says "in
the more specific case where Y also holds, X' (sharper)". When Y holds,
prefer the child over the parent.

For each pair return:
  HOLDS         — child's extra premise is satisfied; child should win
  DOES_NOT_HOLD — child's extra premise fails; parent applies
  UNKNOWN       — facts insufficient to tell

Output JSON:

```json
{
  "verdicts": [
    {
      "refines_edge_id": "E_xxx",
      "verdict": "HOLDS | DOES_NOT_HOLD | UNKNOWN",
      "reasoning": "<one sentence>",
      "missing_fact": "<empty OR precise fact needed>"
    }
  ]
}
```
"""

def specialization_user(*, goal: dict, facts: list[dict],
                         pairs: list[dict]) -> str:
    parts = ["GOAL:", "----", goal.get("goal_natural", ""),
             "", "FACTS:", "------"]
    if facts:
        for f in facts:
            neg = "¬ " if f.get("negation") else ""
            parts.append(f"  [{f['fact_id']}] {neg}{f['text']}")
    else:
        parts.append("  (no facts extracted)")

    parts += ["",
              "REFINEMENT PAIRS TO JUDGE:",
              "--------------------------"]
    for p in pairs:
        parts.append(f"\n[{p['refines_edge_id']}]")
        parts.append(f"  parent (general): {p.get('parent_natural','')}")
        parts.append(f"  child (specific): {p.get('child_natural','')}")
        if p.get("edge_natural"):
            parts.append(f"  edge note: {p['edge_natural']}")

    parts += ["",
              "Return verdicts as a single JSON block."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 6 — Question rendering
# ---------------------------------------------------------------------------

QUESTION_RENDER_SYS = """You translate a structured "missing fact" into
ONE natural conversational question to ask a founder.

The question must be:
- Short (≤25 words)
- Conversational (Paul-Graham voice — direct, not corporate)
- Answerable in one sentence
- Specific enough that the answer disambiguates the missing fact

Output JSON:

```json
{
  "question": "<the question to ask>",
  "why_it_matters": "<≤20 words on why this gates the answer>"
}
```
"""

def question_render_user(*, missing_fact: str, blocking_axiom_naturals: list[str],
                          goal_natural: str) -> str:
    parts = ["GOAL THE FOUNDER ASKED ABOUT:",
             goal_natural,
             "",
             "MISSING FACT WE NEED:",
             missing_fact,
             "",
             "AXIOMS THAT WILL UNBLOCK ONCE WE KNOW THIS FACT:"]
    for n in blocking_axiom_naturals[:5]:
        parts.append(f"  - {n}")
    parts += ["",
              "Render the single question now."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Stage 8 — Final answer synthesis
# ---------------------------------------------------------------------------

ANSWER_SYS = """You write the final answer for a founder, in Paul Graham's
voice, GROUNDED in a fixed set of derived theorems and applicable axioms.

You will receive:
- The GOAL the founder asked about
- The FACTS they shared
- A list of APPLIED AXIOMS (with their `frame` and `natural` text)
- A list of DERIVED THEOREMS (each citing premises and an inference rule)
- A list of TENSIONS (R6) — competing axioms BOTH active under the facts
- A list of OVERRIDES THAT BLOCKED other axioms (R3) — explanations for
  why some PG advice was set aside

CRITICAL CONSTRAINTS:

(1) Every claim in your answer must be grounded in either an APPLIED
    AXIOM (cite by id) or a DERIVED THEOREM (cite by id). Do not
    introduce new claims.

(2) When axioms in TENSIONS are present, surface BOTH sides explicitly.
    Don't cherry-pick. Use language like "PG holds two views here:
    one that says X, another that says Y. Under your situation both
    apply."

(3) When OVERRIDES BLOCKED an axiom, briefly mention why the standard
    advice was set aside (e.g. "the usual advice would be to raise hard,
    but it's overridden here because you're already default-alive").

(4) Use axiom `frame` (the punchy headline) as the primary expression
    of each axiom, not the formal predicate names.

(5) If any cited axiom has a `tentative` strength (sometimes/rare),
    set the `tentative` flag on the answer to true.

(6) Be direct. Don't pad with disclaimers. Don't add "I hope this helps".

Output JSON:

```json
{
  "headline": "<one-line summary of the answer, ≤15 words>",
  "text": "<the full answer in conversational PG voice, 100-300 words>",
  "tentative": false,
  "citations": [
    {"kind": "axiom", "id": "A_xxx", "verbatim_substring": "<short snippet from the axiom's verbatim>"},
    {"kind": "theorem", "id": "T_xxx"}
  ]
}
```

`verbatim_substring` for axiom citations MUST be a substring of the
axiom's `verbatim` field — use the most decision-relevant ~10-30 words
from PG's actual quote.
"""

def answer_user(*, goal: dict, facts: list[dict],
                 applied_axioms: list[dict],
                 theorems: list[dict],
                 tensions: list[dict],
                 blocked_overrides: list[dict]) -> str:
    parts = ["GOAL:", "----", goal.get("goal_natural", ""), "",
             "DECISION REQUIRED:", goal.get("decision_required", ""), "",
             "FACTS:", "------"]
    if facts:
        for f in facts:
            neg = "¬ " if f.get("negation") else ""
            parts.append(f"  [{f['fact_id']}] {neg}{f['text']}")
    else:
        parts.append("  (none)")

    parts += ["", "APPLIED AXIOMS (cite these by id):",
              "-----------------------------------"]
    if applied_axioms:
        for a in applied_axioms:
            parts.append(f"\n[{a['id']}]  strength={a.get('strength')}  modality={a.get('modality')}")
            if a.get("frame"):
                parts.append(f"  frame: {a['frame']}")
            parts.append(f"  natural: {a.get('natural','')}")
            if a.get("verbatim"):
                parts.append(f"  verbatim: \"{a['verbatim'][:300]}\"")
    else:
        parts.append("  (no axioms applied — answer must say so)")

    parts += ["", "DERIVED THEOREMS (cite these by id):",
              "-------------------------------------"]
    if theorems:
        for t in theorems:
            parts.append(f"\n[{t['theorem_id']}]  rule={t['rule_id']}  strength={t['strength']}")
            parts.append(f"  natural: {t['natural']}")
            parts.append(f"  derivation: {t['reasoning']}")
    else:
        parts.append("  (no theorems derived this turn)")

    if tensions:
        parts += ["", "TENSIONS (R6) — surface both sides:",
                  "------------------------------------"]
        for t in tensions:
            parts.append(f"  axiom A {t['axiom_a_id']} ↔ axiom B {t['axiom_b_id']}: {t.get('reasoning','')}")

    if blocked_overrides:
        parts += ["", "OVERRIDES THAT BLOCKED OTHER ADVICE (R3) — explain why:",
                  "---------------------------------------------------------"]
        for o in blocked_overrides:
            parts.append(f"  axiom {o['overridden_axiom_id']} blocked by {o['overriding_axiom_id']}: {o.get('chain_summary','')}")

    parts += ["", "TASK:",
              "-----",
              "Write the answer JSON now. Cite every claim. Surface tensions."]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Retry wrapper — used by the LLM judges if first-pass JSON parse fails
# ---------------------------------------------------------------------------

RETRY_WRAPPER = """Your previous response could not be parsed as JSON.

Re-emit ONLY the JSON object inside a single ```json fenced block.
No prose, no explanations, no extra text. The JSON must match the
schema you were originally given.

Your previous response was:
---
{previous}
---

Now emit only the JSON.
"""
