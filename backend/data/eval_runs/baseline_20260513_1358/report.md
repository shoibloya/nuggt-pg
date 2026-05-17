## Reasoning Quality Coverage Report — 2026-05-13 06:16 UTC

### Header
- Source: live
- Probes: `data/eval_runs/baseline_20260513_1358/probes.jsonl`
- Results: `data/eval_runs/baseline_20260513_1358/results.jsonl`
- Sample size: 30 probes (A=10, B=10, C=10)
- Thresholds: `T_theorem=0.8`, `T_ask=0.65` (calibration: see eval_calibrate.py)
- Run health: 0 timed out, 0 errored

### Headline
composite = 0%  (target ≥ 0.80 composite, no per-type pass < 0.70)

| metric | pass rate |
|---|---|
| **Composite (Reasoning Quality Coverage)** | **0%** |
| Type A (Synthesis) | 0% |
| Type B (Defeasibility) | 0% |
| Type C (Missing precondition) | 0% |
| `walk_recall` (≥ 0.5 of targets in focus or context) | 73% |
| `theorem_derivation` (A only; cosine ≥ T_theorem) | 0% |
| `rule_validity` (A only; rule structure check) | 80% |
| `application_specificity` (A only; entity + low overlap) | 20% |
| `ask_specificity` (B/C only; cosine ≥ T_ask) | 0% |

### Diagnostics
**Type A — Synthesis** (10 probes)
- Pass: 0%
- Walk recall: 70%
- Theorem derivation: 0%
- Rule validity: 80%
- Application specificity: 20%

**Type B — Defeasibility** (10 probes)
- Pass: 0%
- Walk recall: 70%
- Ask specificity: 0%

**Type C — Missing precondition** (10 probes)
- Pass: 0%
- Walk recall: 80%
- Ask specificity: 0%

### Failures (top 25)
  - `pr_a_124fa9fe` (type A) failed: theorem_derivation, rule_validity, application_specificity
  - `pr_a_0b732eac` (type A) failed: walk_recall, theorem_derivation
  - `pr_a_020085e4` (type A) failed: theorem_derivation
  - `pr_a_f8391786` (type A) failed: theorem_derivation, application_specificity
  - `pr_a_8640f7f9` (type A) failed: walk_recall, theorem_derivation, rule_validity, application_specificity
  - `pr_a_8818e4c9` (type A) failed: theorem_derivation, application_specificity
  - `pr_a_2f23085d` (type A) failed: theorem_derivation, application_specificity
  - `pr_a_aca3f3cc` (type A) failed: walk_recall, theorem_derivation, application_specificity
  - `pr_a_9b0843e0` (type A) failed: theorem_derivation, application_specificity
  - `pr_a_b6380ac3` (type A) failed: theorem_derivation, application_specificity
  - `pr_b_549ea73c` (type B) failed: ask_specificity
  - `pr_b_56183c7b` (type B) failed: ask_specificity
  - `pr_b_f24636de` (type B) failed: walk_recall, ask_specificity
  - `pr_b_9afe3a7b` (type B) failed: walk_recall, ask_specificity
  - `pr_b_a0654c28` (type B) failed: ask_specificity
  - `pr_b_8c6c00de` (type B) failed: ask_specificity
  - `pr_b_8c541dbf` (type B) failed: ask_specificity
  - `pr_b_e4585db0` (type B) failed: ask_specificity
  - `pr_b_b10530bd` (type B) failed: ask_specificity
  - `pr_b_61293e73` (type B) failed: walk_recall, ask_specificity
  - `pr_c_22b99386` (type C) failed: ask_specificity
  - `pr_c_b220b0c4` (type C) failed: walk_recall, ask_specificity
  - `pr_c_ad1e3a91` (type C) failed: ask_specificity
  - `pr_c_962739e8` (type C) failed: ask_specificity
  - `pr_c_b98b34f5` (type C) failed: walk_recall, ask_specificity

### Verdict
- FAIL against the ≥ 0.80 composite, no per-type pass < 0.70.
- See per-probe sub-scores in `scores.jsonl` for drill-down.
- Failure-mode mapping (per KG_EVALUATION_RUBRIC.md §351):
  * `walk_recall` low → retrieval is essay-trapped (Synthesis Density problem expressing itself at query time).
  * `theorem_derivation` low while `walk_recall` is high → reasoner treats axioms as a list to summarise instead of premises to compose. Reasoner prompt issue, not graph issue.
  * `rule_validity` low → LLM is naming rules incorrectly; tighten rule examples in the consultation prompt.
  * `application_specificity` low → system is reciting axioms instead of applying them.
  * `ask_specificity` low on B/C → system asks generic questions instead of probing the specific missing premise.
