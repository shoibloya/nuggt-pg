# Phase 9 — Reasoning Quality baseline (run id: `baseline_20260513_1358`)

First end-to-end run of the eval pipeline against the live agent-built
graph (412 axioms, 1058 edges).

## What ran

- 30 auto-generated probes (10 Type A synthesis, 10 Type B
  defeasibility, 10 Type C missing-precondition).
- Sampled with config v1 (`backend/data/eval_sampler_config.json`,
  thresholds `T_theorem=0.80`, `T_ask=0.65` — defaults, not yet
  calibrated).
- Each probe routed through `/api/reason/consult` (live graph) at
  concurrency=3.
- Wall: 13 minutes consultation + 4 minutes sampling. ≈$3 LLM cost
  (rough; sampling = 30 short authoring calls + scorer = embeddings
  only).

## Headline numbers

```
composite                    0%
walk_recall (any type)      73%
theorem_derivation (A)       0%
rule_validity (A)           80%
application_specificity (A) 20%
ask_specificity (B/C)        0%
```

Per-type: A=0%, B=0%, C=0% pass.

## What this tells us

The pipeline is healthy — every sub-score is computed and the failure
mapping in `report.md` lines up with concrete behaviour:

1. **`walk_recall = 73%`** — graph walking is mostly working. The
   reasoner finds 0.5+ of the planted targets in roughly three quarters
   of probes. Type A (which by sampler design forces ≥1 target to miss
   naive cosine) is where misses concentrate.

2. **`rule_validity = 80%`** — when the reasoner emits theorems, the
   declared inference rule's premise structure is right 80% of the time.
   The R10 case in the rule mix is also correctly typed (single-premise
   termination). **All 10 Type A probes had at least one theorem using
   the expected rule.** The reasoner is composing.

3. **`theorem_derivation = 0%`** is *not* a failure of derivation; it's
   a cosine-match failure. The expected-theorem text the sampler
   constructs ("If `<A.natural>`, then `<C.natural>`.") is verbose
   template-prose, while the system's persisted theorem texts are
   tighter, applied conclusions. Cosine vs. the verbose template
   reliably falls below 0.80. **This is the textbook case for
   calibration — see `eval_calibrate.py`.** Run the prepare/judge
   protocol and lock `T_theorem` empirically before treating this
   sub-score as authoritative.

4. **`ask_specificity = 0%` is the real, actionable signal**. Two
   contributing factors:

   * **Decision distribution:** of the 20 probes that *should* ask
     (Type B + C combined), the system asked 4 and answered 16. The
     reasoner is consistently choosing to give an opinion rather than
     surface the missing premise. This is exactly the "asking
     discipline" risk the consult-prompt update was supposed to guard
     against, and confirms the user's earlier intuition (the
     starred-pre-concepts graph asked better questions than the
     concept-augmented one).

   * **When the system DID ask**, the question was usually reasonable
     but on a different angle than the planted exception (cosine
     range 0.09 – 0.27). Some Type B probes are unrealistic — the
     planted exception isn't actually decision-relevant given the
     query — so the answered cases aren't all bugs. Better signal
     will come once the sampler over-prunes Type B candidates whose
     planted exception doesn't change the prescribed action.

5. **`application_specificity = 20%`** — the system *is* reciting
   axiom natural-text verbatim much of the time (substring overlap ≥
   60% of the axiom's `natural`). This was a tail risk the rubric
   flagged and the eval surfaced. Decision: prompt-tuning candidate
   for next consultation-prompt iteration; not a graph problem.

## Decisions captured

| metric | decision |
|---|---|
| `walk_recall` | trust as authoritative; 0.5 threshold is the right bar |
| `theorem_derivation` | run calibration before trusting; T_theorem too strict for template-style expected text |
| `rule_validity` | trust as authoritative |
| `application_specificity` | trust as authoritative; 20% is a real diagnostic about reciting |
| `ask_specificity` | partial trust — the 0% reflects both real ask-discipline gap AND probe-realism issues; calibrate T_ask, then re-evaluate |

## What to do next

1. **Calibrate thresholds** before re-treating Metric 5 as a number you
   can compare runs against:
   ```bash
   python backend/eval_calibrate.py prepare \
     --probes  backend/data/eval_runs/baseline_20260513_1358/probes.jsonl \
     --results backend/data/eval_runs/baseline_20260513_1358/results.jsonl \
     --out     backend/data/eval_runs/baseline_20260513_1358/calibration_pairs.json
   # Hand-judge each row's `match: true|false` (read both texts,
   # ignore the cosine value).
   python backend/eval_calibrate.py judge \
     --workbook backend/data/eval_runs/baseline_20260513_1358/calibration_pairs.json \
     --out      backend/data/eval_runs/baseline_20260513_1358/calibration_2026-05-13.md
   # Edit eval_sampler_config.json with the new T_*, bump version.
   ```

2. **Decision-discipline signal stands without calibration.** The
   16/20 answer-when-should-ask is the actionable finding. Likely
   levers (in order of cheap → expensive):
   * Tighten the "Asking discipline" section in
     `app/reason/consult/prompts.py` with a stronger negative example.
   * Audit the consultation prompt for cases where the LLM treats an
     `overrides`/`contradicts` edge as a tension to **explain** rather
     than a tension to **probe**.
   * Consider adding an Auditor-style structural check inside the
     consult loop: if any retrieved axiom has an outgoing
     `overrides` edge whose condition is unverified, force an ASK
     instead of allowing an ANSWER.

3. **Spot-check probe set** (`backend/data/eval_spot_checks_v1.json`)
   has not yet been run — the same scorer applies once you point it
   at a hand-authored probes file. Useful as a divergence signal once
   the auto-probe trend starts moving.

## Files

- `probes.jsonl` — 30 generated probes (reproducible from sampler
  config v1 + random_seed 42 + the live graph as of 2026-05-13).
- `results.jsonl` — full assistant message + persisted theorems per
  probe.
- `scores.jsonl` — per-probe sub-scores + pass flag.
- `report.md` — rubric-shaped headline report.
