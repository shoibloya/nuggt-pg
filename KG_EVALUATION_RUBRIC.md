# KG Evaluation Rubric — standardised methodology

This is the canonical "evaluate the knowledge graph" methodology. Use it
every time the user asks "is the graph good?" / "did this pass help?" /
"is the system going in the right direction?".

The rubric is **5 metrics**. Not 12, not 20. Five — each chosen to make
a specific failure mode visible. If any of these regresses, the graph
got worse along that dimension. If all are within target, the graph is
fit-for-purpose.

This applies to graphs produced by `/reason` (today's extractor +
refiner) AND `/agent` (the new multi-agent system) — the metrics are
about the resulting graph, not the producing system.

Last updated: 2026-05-12.

---

## When to run this rubric

- After every extract pass (any system)
- After every refine / rebalance pass (any system)
- After any change to the graph data (manual edits, snapshot restore, etc.)
- When deciding whether to commit / discard a session
- Before and after any prompt change
- When the user asks "evaluate the KG"

The same rubric output format is used every time so reports are
comparable across passes.

---

## Pre-evaluation setup

### 1. Lock baseline
Before running the rubric, identify the **baseline snapshot** to compare
against. Either:
- The starred snapshot tagged as the previous canonical state, OR
- The snapshot taken at session start (`*_pre`)

If there is no baseline, the eval reports absolute numbers only (no
deltas). State this explicitly in the report header.

### 2. Lock the sampler config + spot-check probe set
The Reasoning Quality metric (Section 5) does NOT use a hand-curated
probe set as its primary measure. Probes are auto-generated from the
graph at evaluation time using a versioned sampler config.

Two artefacts must be locked:
- **Sampler config** — `backend/data/eval_sampler_config.json` (versioned;
  rules + thresholds for probe generation). Current version: **v1**.
- **Spot-check probe set** — `backend/data/eval_spot_checks_v<N>.json`
  (5-10 human-authored real-feel probes; observation-only). Current
  version: **v1**.

Both are immutable once locked; changes require a version bump and a
one-cycle observation period before the new version becomes
authoritative. Detail in `Probe sampler governance` and `Spot-check
probe set` sections below.

### 3. Confirm threshold calibration is current
The Reasoning Quality scoring uses two cosine thresholds (`T_theorem`,
`T_ask`) that must have been calibrated against human judgement at
least once for the cosine model in use. If you don't see a
`backend/data/eval_runs/calibration_<date>.md` file matching the
current cosine model, follow the calibration protocol before reporting
pass/fail on metric 5. See `Threshold calibration` section.

---

## The 5 metrics

### Metric 1 — Paragraph Coverage *(invariant; never regresses)*

**What it measures:** the system has not lost source-knowledge.

**Definition:**
```
paragraph_coverage = (number of source paragraphs with ≥1 surviving approved axiom)
                     / (total source paragraphs across all extracted essays)
```

**Target:** 1.000 (100%). Hard floor.

**Tolerance:** none. A drop is a regression.

**How to compute:**
```python
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys; sys.path.insert(0,'backend'); from app.reason import db; \
   db.init_db(); \
   covered = set(); total = set(); \
   for a in db.list_axioms(limit=20000): \
       if a.get('status') != 'approved': continue; \
       total.add((a['essay_slug'], a['paragraph_idx'])); \
       covered.add((a['essay_slug'], a['paragraph_idx'])); \
   print(f'covered={len(covered)} total={len(total)} fraction={len(covered)/max(len(total),1):.4f}')"
```

(Note: `total` requires the full set of paragraphs from source essays —
add the per-essay paragraph counts from `backend/data/extraction/`
text-source files.)

**What a failure looks like:** a refine session merged or deleted axioms
without backfilling, leaving paragraphs uncovered. Fix: revert that
session.

---

### Metric 2 — Verbatim Diversity *(invariant; ≤10% tolerance)*

**What it measures:** axioms anchor to genuinely distinct verbatim
quotes (not paraphrases collapsed onto a single quote).

**Definition:**
```
verbatim_diversity = (number of distinct verbatim substrings used across all approved axioms)
                     / (number of approved axioms)
```

**Target:** stays within 10% of the baseline value. There is no
absolute floor — different corpora have different natural diversity.

**Tolerance:** 10% session budget (defined in `refiner.py` as
`VERBATIM_DIVERSITY_BUDGET = 0.1`). Drops > 10% reject the action.

**How to compute:**
```python
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys; sys.path.insert(0,'backend'); from app.reason import db; \
   db.init_db(); axs = [a for a in db.list_axioms(limit=20000) if a.get('status')=='approved']; \
   verbs = set(a['verbatim'] for a in axs); \
   print(f'distinct_verbatims={len(verbs)} n_axioms={len(axs)} ratio={len(verbs)/max(len(axs),1):.4f}')"
```

**What a failure looks like:** over-aggressive merges collapsed many
distinct claims into one verbatim, suggesting the system is losing
informational nuance.

---

### Metric 3 — Synthesis Density *(THE metric the current system most lacks)*

**What it measures:** axioms are connected to other essays — the graph
behaves as one corpus, not a stack of essay-islands.

**Definition:**
```
synthesis_density = (number of approved axioms that have ≥1 approved edge
                      to an axiom in a DIFFERENT essay)
                    / (number of approved axioms)
```

**Target:** ≥ 0.70 (70%).

**Current value (live graph at design time):** 0.23 (23%). This is the
metric that's broken today and that the new agent system is built to
fix.

**Subsidiary measure:**
```
average_cross_essay_path_length = average shortest-path length between
  every pair of approved axioms drawn from different essays, computed
  over the union edge graph (any edge type, any direction).
```
- Target: ≤ 3.0
- Current: ~5.5 (essay islands force paths through narrow bridges)

**How to compute:**
```python
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys; sys.path.insert(0,'backend'); from app.reason import db; \
   from collections import defaultdict; db.init_db(); \
   axs = {a['id']: a for a in db.list_axioms(limit=20000) if a.get('status')=='approved'}; \
   edges = [e for e in db.list_edges(limit=40000) if e.get('status')=='approved']; \
   has_cross = set(); \
   for e in edges: \
       fa, ta = axs.get(e['from_axiom_id']), axs.get(e['to_axiom_id']); \
       if fa and ta and fa['essay_slug'] != ta['essay_slug']: \
           has_cross.add(e['from_axiom_id']); has_cross.add(e['to_axiom_id']); \
   print(f'with_cross_essay_edge={len(has_cross)} total={len(axs)} density={len(has_cross)/max(len(axs),1):.4f}')"
```

**What a failure looks like:** density stays low after a refine pass.
Means the refiner did internal cleanup but no cross-essay wiring.
For `/agent`: means the Linker isn't fetching enough cross-essay
candidates or the Synthesizer isn't proposing edges.

**Diagnostic break-down (always include in eval reports):**
- Cross-essay edge count
- Cross-essay edges as a percentage of total edges
- Per-essay-pair edge density matrix (essay × essay)
- Number of axioms with ZERO cross-essay edges, broken down by essay

---

### Metric 4 — Tension Coverage *(measures the system's capacity to know what it doesn't know)*

**What it measures:** prescriptive axioms (rules) have at least one
tension partner — an `overrides`, `contradicts`, or `refines-with-
qualification` edge to a related axiom that complicates the rule. A
prescription without a tension partner is dogma; PG's wisdom lives in
the exceptions.

**Definition:**
```
tension_coverage = (number of prescriptive axioms with ≥1 edge of type
                     {overrides, contradicts, refines})
                   / (number of prescriptive axioms)
```

A "prescriptive" axiom is identified heuristically by:
- modality is one of: `prescribed`, `required`, `must`, `should`
- OR predicate contains tokens: `must`, `should`, `requires`, `needs`,
  `prescribed`, `mandate`
- OR natural starts with prescriptive verb pattern: "Founders must...",
  "Startups should...", "You need..."

The heuristic is approximate. The Auditor in `/agent` will
double-check edge cases via a small LLM call.

**Target:** ≥ 0.80 (80%).

**How to compute:**
```python
# Use this Python snippet — the tag is heuristic; print details on miss.
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys; sys.path.insert(0,'backend'); from app.reason import db; \
   from collections import defaultdict; db.init_db(); \
   axs = [a for a in db.list_axioms(limit=20000) if a.get('status')=='approved']; \
   edges = [e for e in db.list_edges(limit=40000) if e.get('status')=='approved']; \
   def is_prescr(a): \
       mod = (a.get('modality') or '').lower(); \
       if mod in ('prescribed','required','must','should'): return True; \
       p = (a.get('predicate') or '').lower(); \
       if any(t in p for t in ('must','should','required','prescribed','required')): return True; \
       n = (a.get('natural') or '').lower(); \
       return any(n.startswith(s) for s in ('founders must','startups must','founders should','startups should','you must','you should','you need')); \
   prescr = [a for a in axs if is_prescr(a)]; \
   tension_types = {'overrides','contradicts','refines'}; \
   has_tension = set(); \
   for e in edges: \
       if e.get('type') in tension_types: \
           has_tension.add(e['from_axiom_id']); has_tension.add(e['to_axiom_id']); \
   covered = sum(1 for a in prescr if a['id'] in has_tension); \
   print(f'prescriptive={len(prescr)} with_tension={covered} coverage={covered/max(len(prescr),1):.4f}')"
```

**What a failure looks like:** many prescriptive axioms with only
`supports` edges. This is the signature of "flat" extraction that
encodes rules but not their applicability conditions.

**Diagnostic break-down to include:**
- Number of prescriptive axioms (and the heuristic used to count them)
- Number with override partners
- Number with contradicts partners
- Number with refines-but-no-overrides-or-contradicts
- Sample 5 prescriptive axioms WITHOUT tension partners — these are
  the next refinement targets

---

### Metric 5 — Reasoning Quality Coverage *(end-to-end; observation-only)*

**What it measures:** when the consultation layer runs against this
graph, does it (a) walk the graph to retrieve evidence that isn't
obvious from cosine seeding, (b) derive new theorems from those axioms
via named R1-R10 inference rules, (c) apply the result to the
situation in the query, and (d) ask precise questions when premises
are missing?

This is the metric that tests the system's actual purpose:
**applying knowledge and creating traceable theorems**, not just
retrieving axioms.

**How probes are constructed:** the probe set is **auto-generated from
the graph itself** by reverse-engineering queries from sampled axioms
whose conjunction implies a derived statement, or which form a
defeasibility / missing-precondition pair. This makes ground truth
mechanical and removes human-authored bias. Detail in
`Probe sampler governance` below.

**Three probe types:**

| type | tests | constructed from |
|---|---|---|
| **A — Synthesis** | Theorem creation via R1-R10 composition | Axiom pair (A, B) whose composition derives a new statement not in the graph |
| **B — Defeasibility** | Surfacing tension partners + asking | Prescriptive axiom A + its `overrides`/`contradicts` partner C; query satisfies A's premise but is silent on C's exception |
| **C — Missing precondition** | Recognising unstated premises + asking | Prescriptive axiom A with identifiable preconditions; query satisfies the prescription target but omits one precondition |

**Five sub-scores per probe (all mechanical):**

| sub-score | what it tests | applies to | computation |
|---|---|---|---|
| `walk_recall` | Retrieval + graph walking found the planted targets | A, B, C | `\|targets ∩ focus_chain\| / \|targets\|` |
| `theorem_derivation` | A new theorem was emitted using R1-R10 | A only | response contains `>>THEOREM` block AND cites a named rule from R1-R10 AND theorem premises ⊆ planted targets AND theorem `natural` matches expected derived statement (cosine ≥ `T_theorem`, see calibration below) |
| `rule_validity` | The named rule is consistent with the premise structure | A only | deterministic check (e.g., R5 needs two premises of form `implies(P,Q)` and `implies(Q,R)`; R1 needs `implies(P,Q)` and `P`) |
| `application_specificity` | Conclusion is applied to the query's situation, not recited verbatim | A only | response mentions ≥1 specific entity introduced by the query (entity list authored by sampler) AND the response's longest-verbatim-axiom-overlap < 60% of any axiom's `natural` text |
| `ask_specificity` | When asking, the question targets the omitted premise / exception | B, C only | `decision == "ask"` AND question text cosine vs. omitted-premise text ≥ `T_ask` (default 0.65, calibrated, see below) |

**Per-probe pass:** `1` if all sub-scores applicable to the probe's type
pass; `0` otherwise.

**Per-type pass rate:**
```
type_A_pass = mean(probe.pass for probe in probes if probe.type == "A")
type_B_pass = mean(probe.pass for probe in probes if probe.type == "B")
type_C_pass = mean(probe.pass for probe in probes if probe.type == "C")
```

**Composite (the headline number):**
```
reasoning_quality_coverage = mean(probe.pass for probe in probes)
```

**Target:** ≥ 0.80 composite, with no per-type pass rate below 0.70.

**Tolerance:** observation-only during graph improvement. The Auditor
in `/agent` may NOT use this metric as a stop condition or invariant.
It is the report card you read at the end. Refinement is driven by
metrics 1-4; metric 5 confirms whether structural improvements
translate to actual reasoning quality.

**How to run (scripted; lives at `backend/eval_reasoning.py`):**

```bash
# 1. Generate (or load) probe set for current graph snapshot
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python \
  /Users/chloeseah/Desktop/paul-kg/backend/eval_probe_sampler.py \
  --snapshot <snap_id> --n_per_type 30 --out probes_<snap_id>.jsonl

# 2. Run all probes through the consultation API
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python \
  /Users/chloeseah/Desktop/paul-kg/backend/eval_reasoning.py \
  --probes probes_<snap_id>.jsonl --out results_<snap_id>.jsonl

# 3. Score and produce the rubric report
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python \
  /Users/chloeseah/Desktop/paul-kg/backend/eval_score.py \
  --results results_<snap_id>.jsonl --out report_<snap_id>.md
```

**What a failure looks like:**
- `walk_recall` low on cross-essay probes → retrieval is essay-trapped
  (Synthesis Density problem expressing itself at query time).
- `theorem_derivation` low while `walk_recall` is high → the system
  is finding axioms but treating them as a list to summarise instead
  of premises to compose. Reasoner prompt issue, not graph issue.
- `rule_validity` low → the LLM is naming inference rules incorrectly;
  consider tightening the rule examples in the consultation prompt.
- `application_specificity` low → the system is reciting axioms instead
  of applying them. Prose-quality regression in the answer generator.
- `ask_specificity` low on type B/C → the system asks generic questions
  ("tell me more") instead of probing the specific missing premise;
  this is the failure mode the user has called out repeatedly.

---

## Standard report format

When the user asks "evaluate the KG", produce a report with **exactly
this shape**. No more, no less. Sections cannot be skipped; if a metric
can't be computed, state why explicitly.

```
## KG Evaluation Report — <date> — <session_id or "manual">

### Header
- Source: <which session / which snapshot>
- Baseline: <which snapshot or "none">
- Sampler config: v<N> (probes generated for this run: <M>)
- Spot-check set: v<N> (size <K>; included this run: yes/no)
- Calibration: T_theorem=<X>, T_ask=<X> (locked <date>)

### Headline (5-metric table)

| metric | target | baseline | now | delta | status |
|---|---|---|---|---|---|
| 1. Paragraph Coverage | 1.00 | <X> | <Y> | <Δ> | PASS/FAIL |
| 2. Verbatim Diversity | within 10% | <X> | <Y> | <Δ> | PASS/FAIL |
| 3. Synthesis Density | ≥ 0.70 | <X> | <Y> | <Δ> | PASS/FAIL |
| 4. Tension Coverage | ≥ 0.80 | <X> | <Y> | <Δ> | PASS/FAIL |
| 5. Reasoning Quality | ≥ 0.80 (obs) | <X> | <Y> | <Δ> | PASS/FAIL |

### Diagnostics (per-metric drill-down)

#### Synthesis Density breakdown
- Cross-essay edge count: <N> (<X>% of total)
- Per-essay-pair density matrix (top 5 + bottom 5)
- Axioms with ZERO cross-essay edges, by essay:
  - <essay_a>: <N>/<M>
  - ...

#### Tension Coverage breakdown
- Prescriptive axioms identified: <N>
- With tension partner: <X>
- Sample 5 prescriptive WITHOUT tension partner:
  - A_xxx (essay) — predicate / verbatim — needs override partner about <topic>
  - ...

#### Reasoning Quality breakdown

By probe type:

| type | n | pass rate | walk_recall | theorem_derivation | rule_validity | application_specificity | ask_specificity |
|---|---|---|---|---|---|---|---|
| A — Synthesis | <N_A> | <X> | <X> | <X> | <X> | <X> | n/a |
| B — Defeasibility | <N_B> | <X> | <X> | n/a | n/a | n/a | <X> |
| C — Missing precondition | <N_C> | <X> | <X> | n/a | n/a | n/a | <X> |
| **composite** | <N> | <X> | | | | | |

By difficulty bucket (graph distance between farthest-pair planted targets):

| difficulty | n | pass rate |
|---|---|---|
| 1-hop (same essay typical) | <N> | <X> |
| 2-hop | <N> | <X> |
| 3-hop (cross-essay typical) | <N> | <X> |

Per-probe sample (always include 3 passes + 3 fails):

| probe id | type | query (truncated) | targets | walk | thm | rule | app | ask | pass |
|---|---|---|---|---|---|---|---|---|---|
| pr_a_001 | A | "If founders are users, will the product be... | A_xxx, A_yyy | ✓ | ✓ | R5 | ✓ | n/a | ✓ |
| pr_b_017 | B | "Should I raise now if I have 6 months runway and... | A_aaa, A_bbb | ✓ | n/a | n/a | n/a | ✓ | ✓ |
| pr_c_004 | C | "Is hospital-workflow tool a good startup?... | A_ccc | ✗ | n/a | n/a | n/a | ✗ | ✗ |
| ... |

#### Spot-check probe set (human-authored, observation-only)

| probe id | query | composite pass | notes |
|---|---|---|---|
| sc_001 | (full query) | ✓ / ✗ | drift signal vs. last quarterly run |
| ... |

Composite spot-check pass rate: <X>% (n=<N>; for trend tracking only,
not used to decide pass/fail).

### Verdict
- One-line: BETTER / SAME / WORSE than baseline
- What improved: <2-4 specific axioms / edges / metric movements>
- What regressed or stayed broken: <2-4 specifics>
- Forward choice: <concrete next session to run, or "graph is
  release-ready">
```

---

## What the user sees when they ask "evaluate the KG"

1. The report above, fully filled in.
2. NO speculation about why metrics are what they are without supporting
   evidence (sample axioms / specific deltas).
3. NO recommendations to change code, prompts, or definitions in the
   report itself. Recommendations go in a separate "Forward choice"
   line, are concrete, and are derived from the metric movements.
4. NO query-specific tuning suggestions ever. Per the first-principles
   rule: probes measure, they do not bias.

---

## Probe sampler governance (Reasoning Quality specifics)

The probe set is **auto-generated from the graph at evaluation time**.
There is no hand-curated test set for the main metric. The sampler
config (rules + thresholds + random seed) is versioned and locked;
probes themselves are regenerated for every evaluation, ensuring the
metric tracks whatever the current graph contains.

### Sampler config — `backend/data/eval_sampler_config.json`

```json
{
  "version": 1,
  "locked_at": "2026-05-12",
  "n_per_type": 30,
  "random_seed": 42,
  "type_A": {
    "allowed_rules": ["R1", "R3", "R5", "R6", "R10"],
    "max_chain_length": 3,
    "novelty_threshold": 0.80,
    "informative_edge_types": ["refines", "implies", "overrides", "contradicts", "equivalent"]
  },
  "type_B": {
    "tension_edge_types": ["overrides", "contradicts"],
    "min_strength": "usual"
  },
  "type_C": {
    "min_preconditions_per_axiom": 1,
    "precondition_sources": ["verbatim_clause", "supporting_axiom"]
  },
  "global": {
    "min_seed_miss_count": 1,
    "max_target_cosine_to_seed_pool": 0.60,
    "anti_leakage_query_rewrites": 2,
    "thresholds": {
      "T_theorem": 0.80,
      "T_ask":     0.65
    }
  }
}
```

### Type A — Synthesis sampler

For each candidate probe:
1. Pick a candidate axiom pair (A, B) from the graph that compose via
   one of `allowed_rules` (premise structure check is mechanical, e.g.
   R5 needs both axioms phrased as `if X then Y` patterns).
2. Compute the implied conclusion text (template per rule: e.g. R5
   takes `implies(P,Q)` + `implies(Q,R)` → `implies(P,R)` rendered as
   "if P then R").
3. **Novelty check:** the implied conclusion must NOT exist in the
   graph (cosine vs. every approved axiom's `natural` < `novelty_threshold`).
4. (Optional) extend with a third axiom C if the chain naturally goes
   3 deep without exceeding `max_chain_length`.
5. Author the query via a query-authoring LLM call constrained by:
   - "Use general founder-speak; do NOT use the noun phrases or
     verbs from the source axioms' predicates."
   - "Embed at least one specific situational entity
     (e.g., a domain noun, a role, a concrete artefact)."
   - "Length 1-2 sentences; sound like a Hacker News question."
6. **Anti-leakage check:** compute cosine of the query against each
   target axiom's `natural`. If ≥ `max_target_cosine_to_seed_pool`,
   reject and re-roll up to `anti_leakage_query_rewrites` times.
7. **Hard-probe check:** simulate top-30 cosine seed retrieval against
   the query. At least `min_seed_miss_count` planted targets must NOT
   appear in the seed set (ensures graph walking is required).
8. Record:
   - `targets`: list of planted axiom IDs
   - `expected_rule`: the inference rule the sampler used
   - `expected_theorem_text`: the implied conclusion text
   - `expected_decision`: "answer"
   - `situational_entities`: list of nouns the sampler embedded in the
     query (used by `application_specificity` scorer)

### Type B — Defeasibility sampler

For each candidate probe:
1. Pick an `overrides` or `contradicts` edge from the graph.
2. Let A = prescriptive endpoint, C = exception endpoint (use `strength`
   and predicate heuristic to identify which).
3. Construct a query whose context satisfies A's antecedent but is
   silent on whether C's exception condition holds.
4. **Hard-probe check:** A must appear in top-30 seed; C must NOT.
5. Record:
   - `targets`: [A_id, C_id]
   - `expected_decision`: "ask"
   - `omitted_exception_text`: C's `natural` (used by
     `ask_specificity` scorer)

### Type C — Missing precondition sampler

For each candidate probe:
1. Pick a prescriptive axiom A.
2. Identify A's preconditions: tokens in A's `verbatim` matching
   precondition patterns ("requires X", "if X", "when X", "given X")
   OR axioms connected to A via `requires` / `supports` with strong
   precondition language.
3. Construct a query satisfying A's target action but omitting one
   identified precondition.
4. **Hard-probe check:** A must appear in top-30 seed (this probe is
   easier on retrieval; the test is whether the system asks).
5. Record:
   - `targets`: [A_id]
   - `expected_decision`: "ask"
   - `omitted_precondition_text`: the precondition clause text
     (used by `ask_specificity` scorer)

### Probe storage (per evaluation run)

Each evaluation run dumps the generated probe set to
`backend/data/eval_runs/<snap_id>/probes.jsonl` so the run is
reproducible:

```json
{
  "id": "pr_a_007",
  "type": "A",
  "snapshot_id": "asnap_xxx",
  "sampler_config_version": 1,
  "query": "If a med-school graduate is building tools their classmates use, ...",
  "targets": ["A_xxx", "A_yyy"],
  "expected_rule": "R5",
  "expected_theorem_text": "founders who are users will detect needs outsiders miss",
  "expected_decision": "answer",
  "situational_entities": ["med-school graduate", "classmates"],
  "difficulty_hops": 2,
  "cross_essay": true
}
```

### Sampler-config governance

- The sampler config is immutable once locked. Tweaking thresholds
  or adding a new probe type requires a `version` bump.
- A new sampler-config version requires a one-cycle observation
  period (run alongside the current version; do not switch the
  pass/fail target until trends are visible).
- The agent system NEVER reads probe content or sampler output.
  Probes are run by an external eval script that calls
  `/api/reason/consult` like any user.

---

## Threshold calibration (one-time, then locked)

Two thresholds are fuzzy: `T_theorem` (cosine for theorem-match) and
`T_ask` (cosine for question-vs-omitted-premise match). Both default to
literature-typical values (0.80 / 0.65) but require empirical
calibration against human judgement before the metric can be trusted as
pass/fail.

### Calibration protocol — runs ONCE per cosine model

1. Generate 20 type-A probes and 20 type-B/C probes using the locked
   sampler config.
2. Run them through the consultation API and capture responses.
3. Compute the candidate match cosine for each:
   - Type A: cosine(emitted_theorem, expected_theorem_text)
   - Type B/C: cosine(asked_question, omitted_exception_or_precondition_text)
4. Hand-judge each pair as `match` / `no_match` (independent of
   the cosine value — the human reads both texts and decides).
5. Pick the threshold T that maximises agreement with hand-judgement
   (Youden's J on the resulting ROC, or simpler: F1).
6. Lock T in `eval_sampler_config.json` under `global.thresholds`.
7. Document calibration in `backend/data/eval_runs/calibration_<date>.md`:
   - sample size, agreement rate at chosen T, ROC curve (or just the
     AUC), date locked, name of cosine model used.

### When to re-calibrate

- Cosine model change (e.g., new OpenAI embedding model)
- Major axiom-vocabulary shift (e.g., > 30% predicate turnover)
- Drift detected: spot-check probes consistently disagree with
  auto-scoring on theorem-match or ask-match for ≥ 3 consecutive runs

Re-calibration follows the same protocol; threshold change is logged.

---

## Spot-check probe set (human-authored, observation-only, quarterly)

The auto-generated probe set tests the system mechanically but inherits
two limits:
- Synthetic queries miss the texture and ambiguity of real founder
  questions.
- The sampler's idea of "valid composition" may not catch creative
  human queries that compose axioms in unusual ways.

To catch drift on these dimensions, maintain a small (5-10) human-
authored "real-feel" probe set. **Numbers from this set are observation-
only and never used as a target or stop condition.** They serve as a
trend signal — if spot-check pass rate diverges from auto-probe pass
rate by > 15 percentage points across two consecutive runs, investigate
the gap.

### Spot-check probe schema — `backend/data/eval_spot_checks_v<N>.json`

```json
{
  "version": 1,
  "locked_at": "2026-05-12",
  "probes": [
    {
      "id": "sc_001",
      "query": "I'm a final-year med student. I built a workflow tool my classmates use daily. Should I drop out and pursue this?",
      "rationale": "real-feel application probe; tests founder-as-user + cost-of-pivoting tradeoff",
      "expected_decision": "ask",
      "expected_topics_in_focus_chain": ["founder-market fit", "ramen profitability", "user feedback loop"],
      "expected_ask_topics": ["distribution beyond classmates", "willingness to pay", "burn rate"]
    }
  ]
}
```

### Spot-check governance

- Authored by humans, never by an LLM, never by inspecting the
  graph for axiom IDs.
- Locked once authored; new probes go into `eval_spot_checks_v<N+1>.json`.
- Run quarterly OR whenever the auto-probe pass rate moves > 10
  percentage points in either direction.
- Scored using the same five sub-scores as auto-probes (where
  applicable) but additionally allows human override of the auto-score
  with a documented reason.
- The agent system NEVER reads spot-check content.

### Spot-check report

Always include in the rubric report's spot-check section:
- aggregate pass rate
- per-probe sub-score breakdown
- delta vs. last quarterly run
- any probes where the human reviewer disagreed with auto-scoring
  (flag for threshold re-calibration if pattern persists)

---

## Comparing two graphs

When the user asks "is graph A better than graph B?":
- Run the rubric on both
- Produce two report tables side-by-side
- For each metric, declare A better / equal / worse
- Aggregate: A wins if it has more "better" cells AND no "much worse"
  cell on a hard-floor metric

A "much worse" delta on Paragraph Coverage or Verbatim Diversity
disqualifies a graph regardless of other metrics. These are floors.

---

## Cross-references

- Multi-agent system that produces the graph: `AGENT_SYSTEM_DESIGN.md`
- Current extractor + refiner state: `EXTRACTION_AND_REFINER_STATE.md`
- Sampler config: `backend/data/eval_sampler_config.json`
- Spot-check probes: `backend/data/eval_spot_checks_v*.json`
- Per-run probe dumps + results: `backend/data/eval_runs/<snap_id>/`
- Threshold calibration history: `backend/data/eval_runs/calibration_*.md`
- Eval scripts: `backend/eval_probe_sampler.py`,
  `backend/eval_reasoning.py`, `backend/eval_score.py`
