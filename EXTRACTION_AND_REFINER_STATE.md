# /reason — Extractor + Refiner state and backlog

This is the resume-the-work doc for the `/reason` knowledge graph (FOL
extraction + iterative refinement). Read this first when coming back.
The consultation layer (`/reason-test`) is being built in parallel —
its design lives in the chat history but is **not** in this file.

Last updated: 2026-05-08 (after the `growth` extract+refine pass, v5 prompt).

---

## Where things stand right now

### Graph snapshot (live)

| metric | value |
|---|---|
| essays extracted | 4 (`13sentences`, `die`, `aord`, `growth`) |
| approved axioms | 166 |
| approved edges | 399 |
| predicates | 82 (10 shared across ≥2 essays, 3 shared across all 4) |
| connected components | 1 (all 166 axioms reachable) |
| orphan edges | 0 |
| cross-essay edges | 64 (16.0%) |
| edge mix | supports 174 (44%), refines 129 (32%), implies 74 (19%), equivalent 9, contradicts 7, overrides 6 |
| defeasibility (contradicts + overrides) | 13/399 = 3.3% |
| strength compression | 21 near-universal + 115 strong + 28 usual + 2 sometimes (82% strong+) |
| superseded rows | 4 axioms, 22 edges (audit history intact after the snapshot fix) |

### Verdict

**System architecture is exceptional. Data is good but small.**

- Best-engineered LLM-extracted KG I've seen in code: anchored verbatims,
  audit trail, invariant-gated refiner, fuzzy logic categories, named
  inference rules, snapshot/rollback, predicate vocabulary management.
- Data is honest and traceable, but covers only ~2% of PG's published
  thinking (4 essays of 229 available).
- The graph has **never been queried** — `/reason-test` (consultation
  layer) is the next major piece. Without it, all quality work above is
  theoretical.

---

## Architecture quick reference

### Backend

```
backend/app/reason/
  __init__.py              module entry
  inference_rules.py       10 named inference rules + 6 edge types as data
  db.py                    SQLite store: axioms / edges / predicates /
                           sessions / actions / events / snapshots
                           IMPORTANT: snapshots capture ALL rows (any
                           status), restore_snapshot wipes ALL rows
                           — the symmetry was a bug we fixed
  extractor.py             per-passage extraction loop. apply_action()
                           is shared with the refiner — handles all 7
                           action types (add_axiom, add_edge,
                           modify_axiom, modify_edge, merge_axioms,
                           delete_axiom, delete_edge)
  refiner.py               post-extraction holistic loop. invariant
                           gate (paragraph_coverage strict + verbatim
                           diversity 10% session budget). Heavy prompt
                           engineering — see "Prompt blocks" below
  routes.py                FastAPI surface for /api/reason
```

### Frontend

```
web/app/reason/
  page.tsx                 three-panel UI: passage / action queue /
                           graph viz. Switches to FullEssayPanel +
                           InvariantBar for refine sessions
  GraphCanvas.tsx          react-force-graph-2d wrapper with zoom,
                           pin tooltips, click-to-audit-modal,
                           edge-type filtering
```

### Storage

- `backend/data/reason/graph.db` — SQLite with axioms / edges /
  predicates / sessions / actions / events / snapshots
- Embeddings cached in `backend/data/embeddings_cache/`

---

## Quality-check methodology (run after every extract or refine pass)

Standard rubric for evaluating the graph after a real change. Run all
five sections every time. Don't skip — surface metrics without depth
gives a false read; depth without comparison to baseline misses
regressions.

### Step 0 — capture the session id and snapshot the report

```bash
# Get the report
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python \
  /Users/chloeseah/Desktop/paul-kg/backend/graph_snapshot_report.py

# Get the most recent session id
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys; sys.path.insert(0,'backend'); from app.reason import db; \
   db.init_db(); rows = db.list_sessions(limit=5); \
   [print(r['id'], r['kind'], r['essay_slug'], r['status'], r.get('step_count')) for r in rows]"
```

Save the previous baseline report somewhere — diffing the new report
against it is what makes regressions visible. Star a snapshot if the
state is one you want to keep queryable from `/reason-test`.

### Step 1 — Headline metrics table (breadth)

Compare the latest report's totals against the prior baseline. Required
columns:

| metric | prior | now | delta | flag if |
|---|---|---|---|---|
| approved axioms | | | | regression — should never go down on extract; on refine, only if merges happened |
| approved edges | | | | regression on extract; ≤5% drop on refine is acceptable |
| predicates | | | | balloon (>20% jump per essay) suggests poor reuse |
| connected components | | | | must be 1 |
| orphan edges | | | | must be 0 (B1 is fixed; this is a regression canary) |
| cross-essay edges (%) | | | | should hold or grow per essay added; drop = synthesis weakening |
| edge mix (sup / ref / impl / contradicts / overrides / equivalent) | | | | supports >50% = under-classified; defeasibility (contradicts+overrides) <2% = warning |
| strength compression (% strong+near-universal) | | | | persistent ≥80% = T2a item still biting |
| superseded rows (axioms / edges) | | | | growing = audit trail intact (good); shrinking = B2 reintroduced |

### Step 2 — Per-session action breakdown (depth on what just happened)

For the session(s) that ran in this pass, pull from the `actions` table.
Required:

```bash
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys; sys.path.insert(0,'backend'); from app.reason import db; \
   from collections import Counter; db.init_db(); \
   sid = '<SESSION_ID>'; \
   acts = db.list_actions(session_id=sid, limit=10000); \
   c = Counter((a['type'], a['status']) for a in acts); \
   [print(k, v) for k, v in c.most_common()]"
```

Report shape:

| type | applied | rejected | error | what it means |
|---|---|---|---|---|
| `add_axiom` | | | | extract pass: how productive |
| `add_edge` | | | | how connective; refine: how additive |
| `modify_axiom` | | | | calibration work — refine should be >0 if hedged-strong candidates were surfaced |
| `modify_edge` | | | | reclassification work — refine should be ~1 per ~20 supports edges (MINIMUM CLEANUP FLOOR) |
| `merge_axioms` | | | | dedup work — refine should address every flagged DECISION REQUIRED pair |
| `delete_axiom` / `delete_edge` | | | | rare; only when an axiom is wrong |

Also report **steps used vs. budget** (`step_count / MAX_STEPS`):
- 30/30 = full budget = refiner did the work
- ≤10/30 = early stop = check why (BEFORE-DONE checklist not firing? prompt regression?)

### Step 3 — Concrete examples (the part that's easy to skip but most diagnostic)

Pull and quote 3–6 of the most interesting actions from this pass.
Specifically look for:

1. **Every `contradicts` and `overrides` edge added** in this pass — quote the
   `natural` text and the `extractor_reason`. These are the highest-signal
   changes and should each surface a real PG intellectual fault line.
2. **Every `merge_axioms` action** — quote winner, loser, and refiner's
   justification. A good merge has a one-sentence reason about why the
   two are the same claim seen from different angles.
3. **Every `modify_axiom` action** — quote original strength and new
   strength, and the refiner's reasoning. These are calibration work.
4. **Notable `modify_edge` reclassifications** — `supports → refines`,
   `supports → overrides`, etc. with the linguistic cue the refiner
   spotted.

```bash
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python -c \
  "import sys, json; sys.path.insert(0,'backend'); from app.reason import db; \
   db.init_db(); sid='<SESSION_ID>'; \
   acts = [a for a in db.list_actions(session_id=sid, limit=10000) \
           if a['status']=='applied' and a['type'] in ('add_edge','merge_axioms','modify_axiom','modify_edge')]; \
   for a in acts: print(a['type'], json.dumps(a['payload'])[:300], '/', a['reason'][:200])"
```

The narrative writeup must include AT LEAST 3 named-and-quoted examples.
If you can't find 3 substantive examples, the refiner didn't do real
work — surface that in Step 5 as a flag.

### Step 4 — Cross-session synthesis check (does the new material thread in?)

Required:

- **Predicates newly shared** across essays after this pass. Name them.
  A pass that grew the corpus but added zero shared predicates is a
  synthesis failure even if individual-essay metrics look healthy.
- **Cross-essay edges added** by the refiner — specifically count
  edges where `from.essay_slug != to.essay_slug` introduced in this
  session. A refine pass that added zero cross-essay edges threaded
  nothing in.
- **For a fresh extract**: did the new essay reuse existing predicates
  or invent net-new ones? Reuse fraction = `(reused predicate count) /
  (total predicates referenced in new axioms)`. Target ≥30%; below
  20% means the predicate-vocabulary signal in the prompt isn't
  landing.

### Step 5 — "Minor flags" / what DIDN'T happen

This is the section that catches silent quality regressions. Required:

- **Action types with count = 0 in this pass** — for refine, missing
  `modify_axiom`, `merge_axioms`, or `modify_edge` is a flag (see
  MINIMUM CLEANUP FLOOR in REFINER_SYS).
- **Live diagnostic warnings still present** after the pass —
  defeasibility <5%, supports >50%, strength compression ≥80%,
  hedged-strong axioms. Note which warnings the refiner DIDN'T clear.
- **DECISION REQUIRED pairs not addressed** in the refine pass —
  count of high-similarity pairs the refiner saw but neither merged
  nor wired with an `equivalent` edge nor explicitly justified
  keeping separate.
- **Steps cut short** — if step_count < MAX_STEPS, why?
- **Predicate-share regressions** — any predicate that was shared
  across N essays in the prior baseline and is now shared across
  fewer (e.g., a `modify_axiom` that changed an axiom's predicate
  to something more specific, breaking a previous bridge).

### Step 6 — Verdict + forward choice

End the writeup with:

1. A one-line verdict: *"Better / same / worse than baseline."* No
   waffling.
2. A short list of what specifically improved, naming the concrete
   examples from Step 3.
3. A short list of what specifically regressed or stayed broken,
   referencing Step 5.
4. A forward choice for the user: extend corpus (which essay?) vs.
   deepen quality (which TIER 1/2 backlog item?). Pick concrete
   options, not abstract directions.

---

## Refiner prompt blocks (v5 — current)

The `_build_user_prompt` in `refiner.py` injects these blocks per turn,
and `REFINER_SYS` defines the contract that consumes them. Each block
exists for a specific failure mode we've seen.

| block | what it surfaces | rule that consumes it |
|---|---|---|
| `LIVE GRAPH STATS` | edge-type and strength distributions + diagnostic warnings (supports overuse, strength compression, low defeasibility) | BEFORE-DONE checklist condition (2) |
| `NEAR-DUPLICATE PREDICATE CANDIDATES` | substring-overlap heuristic on predicate names | merge / equivalent edge candidates |
| `DECISION REQUIRED — SAME-PREDICATE HIGH-SIMILARITY PAIRS` | predicate-grouped pairs with cosine ≥ 0.85 on `natural` | MERGE-DECISION DUTY: refiner must address each before `done` (merge OR equivalent edge OR keep+justify) |
| `UNCONNECTED SAME-CLUSTER PAIRS` | same-predicate pairs with no edge yet | TENSION-HUNT DUTY: refiner picks edge type per pair (refines / implies / contradicts / overrides) |
| `HEDGED-LANGUAGE / STRENGTH MISMATCHES` | axioms with hedge words ("often", "usually", etc.) but `strong`/`near-universal` strength | modify_axiom calibration |
| `EDGE TYPE CHEAT-SHEET` (in REFINER_SYS) | natural-language → edge-type mapping (e.g., "is the antidote to" → `overrides` not `supports`) | guides modify_edge reclassifications |
| `BEFORE-DONE CHECKLIST` (in REFINER_SYS) | 3-condition gate: pairs addressed AND no live warnings AND no hedged-strong | makes the refiner finish the job, not stop after one win |
| `MINIMUM CLEANUP FLOOR` (in REFINER_SYS) | "1 modify_edge per ~20 supports edges" + "1 modify_axiom per hedged-strong" | numerical floor to prevent early stopping |

---

## What's working well (verified)

1. **Verbatim anchoring is enforced.** Every axiom must reference a
   contiguous substring of its source paragraph; the system rejects
   hallucinated quotes at apply-time. The refiner cannot invent
   verbatims — `merge_axioms.canonical_verbatim` must equal the longer
   of the two existing verbatims.
2. **Audit trail is end-to-end.** Every action records: type, payload,
   reason, decided_by, timestamps. Every applied action emits an
   `action_applied` event with the result. Snapshots capture full row
   state including non-approved rows.
3. **Invariant gate works.** The refiner has tried merges that would
   orphan paragraphs; the gate rejects, the refiner adapts and tries
   another angle.
4. **Self-correction across passes.**
   - v2 → v3 → v4 progression on edge-type diversity: the cheat-sheet
     and modify_edge prompting moved supports edges into refines /
     implies / contradicts / overrides correctly.
   - v4 modify_axiom downgrades caught real hedged-strong calibration
     bugs (verbatims like "often", "tends to", with strength=strong).
5. **Cross-essay synthesis.** 10 shared predicates across essays;
   3 of them span all 4 essays (`measurement_drives_improvement`,
   `effort_plus_adaptation_sufficient`,
   `ramen_profitability_shifts_investor_leverage`).
6. **Tension surfacing.** v5 (growth refine) added 5 contradicts +
   2 overrides edges, all with substantive reasoning that names both
   sides of real PG intellectual fault lines (market-size paradox,
   optimization-vs-PMF, deliberate-vs-unconscious idea finding).
7. **Single connected component, 0 orphan edges.** Every refine pass
   has held this property (the rebind fix in `apply_action.modify_axiom`
   was the prerequisite — see Bug History below).

---

## Improvement backlog (ordered by leverage)

### TIER 1 — must do (blocking or high-leverage)

#### T1a. Wire the consultation pipeline (`/reason-test`)

**Status:** designed, not built. The plan lives in chat history and is
out of scope for this file.

**Why first:** the graph has never been queried. We have no data on
whether it actually delivers good answers. Until we measure, all
quality work below is theoretical.

#### T1b. Cross-session "already addressed" check for high-similarity pairs

**Problem:** `_addressed_pair_ids(history)` in `refiner.py` only checks
the **current** session's actions. A high-similarity pair the refiner
addressed in session A (e.g., via `add_edge(equivalent)`) gets
re-prompted in session B as an unaddressed DECISION REQUIRED pair.

**Fix:** when checking whether a pair is "addressed", also look at the
live graph for an existing edge between the two axioms (any direction,
type ∈ {`equivalent`, `refines`, `implies`, `contradicts`, `overrides`,
`supports`}). If the supersede chain shows a `merge_axioms` ever ran
between them, count that as addressed too.

**Where:** `backend/app/reason/refiner.py`, the `_addressed_pair_ids`
helper and its callers (used for both DECISION REQUIRED block and the
unconnected-cluster filtering).

**Symptom you'll see today:** the 6 die pairs from the v3 refine pass
are still surfaced in DECISION REQUIRED if you re-refine die.

#### T1c. Filter near-duplicate predicate noise with embedding similarity

**Problem:** `_find_near_duplicate_predicates` in `refiner.py` uses
substring-token-overlap. Two pairs have been flagged in every refine
session for 3+ sessions and the refiner has correctly ignored them every
time:

- `founder_as_user_provides_user_understanding` ⟷ `user_understanding_sustains_founder_morale`
- `founder_determines_startup_success` ⟷ `startup_success_defined_as_founder_wealth`

These share tokens but mean different things. The refiner is right; the
heuristic is wrong. They take up prompt real estate every turn.

**Fix:** when the substring heuristic flags a predicate pair, also
compute embedding cosine similarity between (a) the predicate names
themselves and/or (b) the mean of their axioms' `natural` vectors.
Drop pairs where similarity < 0.7. Keep the rest.

**Where:** `backend/app/reason/refiner.py`,
`_find_near_duplicate_predicates`. Add an `embeddings` filter step
before returning.

### TIER 2 — should do (medium leverage, can land before next essay)

#### T2a. Broader strength-calibration signal

**Problem:** `_find_hedged_strong_axioms` only fires on explicit hedge
words in the axiom's `natural` (`often`, `usually`, etc.). Result on
v5: 0 candidates surfaced despite 82% of axioms being `strong` or
`near-universal`.

**Why this matters:** PG can hedge without those words ("in my
experience", "I think", "this might be wrong but", question marks). The
detector misses these.

**Fix sketch:** check the source paragraph (not just the natural) for:
- 1st-person uncertainty markers ("I think", "maybe", "I'd guess")
- Question marks (PG often poses a tentative claim as a question)
- Modal hedging beyond the current list ("seems", "appears to", "I'd
  say", "my impression is")

If the **paragraph** contains hedging but the axiom is labeled
`strong`/`near-universal`, that's a candidate for downgrade — even if
the axiom's distilled `natural` field is assertive.

**Where:** `backend/app/reason/refiner.py`,
`_find_hedged_strong_axioms`. Loop also needs to read the paragraph
text (currently only sees the axiom row).

#### T2b. Snapshot garbage collection

**Problem:** every refine session creates 1 session-snapshot + N
pre-action snapshots (one per gated action). v5 produced ~30 snapshot
rows. The DB will grow unboundedly.

**Fix:** when a session reaches `done` or `stopped`, keep:
- The session-start snapshot (`pre-refine <slug>`)
- Up to 2 most recent pre-action snapshots
- Drop the rest

The session-start snapshot enables full session rollback (which is the
"undo all refinement" UX). The 2 most-recent pre-action snapshots are
defense-in-depth for inspection. Older intermediates can go.

**Where:** new helper `db.gc_snapshots_for_session(session_id)`,
called from the refiner's terminal-state handler in
`backend/app/reason/refiner.py`.

#### T2c. Pre-compute "supports edges with contrast language" candidates

**Problem:** the prompt already says "look for `supports` edges whose
`natural` says 'but'/'however'/'except' and reclassify to contradicts /
overrides", but doesn't precompute them. The refiner has to scan all
174 supports edges itself, which is unreliable.

**Fix:** new helper `_find_contrast_supports_edges` that scans existing
`supports` edges for contrast words ("but", "however", "except",
"unless", "in tension", "the opposite"). Returns top 5–8 candidates.
Inject as a new prompt block: "SUPPORTS EDGES THAT MAY HIDE A TENSION".

**Why this matters:** would push defeasibility from 3.3% toward the
5% target without needing more contradicts/overrides edges from
scratch — just by reclassifying mislabelled supports.

**Where:** `backend/app/reason/refiner.py`. New helper, new prompt
block in `_build_user_prompt`, brief mention in REFINER_SYS.

### TIER 3 — nice to have (defer until tier 1+2 are done)

- **Nightly cheap calibration sweep tool**: a script that flags the top
  10 most-likely-miscalibrated axioms (high strength + isolated
  paragraph + no supporting edges) for human review.
- **`add_axiom` synthesis encouragement**: the refiner has the option to
  propose synthesized "moral of the argument" axioms but never does.
  Worth a prompt directive once the easier wins are landed.

---

## Bug history (don't re-introduce these)

### B1. `modify_axiom` orphan-edge bug — FIXED

**Symptom:** before the fix, every `modify_axiom` action superseded
the original axiom and inserted a replacement, but never rebound the
edges that pointed at the old id. Result: orphan edges (approved edges
whose endpoint was a `superseded` row).

**Fix:** `apply_action` in `backend/app/reason/extractor.py` —
the `modify_axiom` branch now rebinds both `from_axiom_id` and
`to_axiom_id` from the original to the replacement, with the same
self-loop-drop / dupe-supersede logic as `merge_axioms`.

**Detection:** the `graph_snapshot_report.py` script reports orphan
edges. Should always be 0.

### B2. `restore_snapshot` wiped audit history — FIXED

**Symptom:** `take_snapshot` captured only `WHERE status='approved'`
rows, but `restore_snapshot` did `DELETE FROM` (no WHERE) on every
table before reinserting. Any `superseded` / `rejected` rows present at
snapshot time were silently destroyed.

**Specific instance:** when a refiner action triggered the per-action
snapshot/rollback (because of an invariant veto), 3 axioms that had
been superseded by earlier-in-session `modify_axiom` actions vanished.
We repaired them from the session-start snapshot post-hoc.

**Fix:** `take_snapshot` in `backend/app/reason/db.py` now captures
ALL rows regardless of status. Symmetric with `restore_snapshot`.
Snapshots are bigger but bounded by table size.

### B3. Frontend graph viz tooltip disappearing on hover — FIXED

**Symptom:** the floating "click for audit trail" tooltip vanished as
soon as the mouse left the node, before the user could click it.

**Fix:** node tooltips are now pinnable on first click; second click
opens the audit modal. Tooltip has `pointer-events: auto` so users
can mouse over the box itself.

**Where:** `web/app/reason/GraphCanvas.tsx`.

---

## Open questions / unknowns

These are the things we genuinely don't know yet and can't answer
without doing more work.

1. **Does the graph actually deliver good answers?** This is the entire
   point of `/reason-test` (consultation layer). Until we wire it up
   and ask 5+ hard PG questions, every claim about graph quality is
   architectural, not empirical.
2. **At what corpus size does cross-essay synthesis stop scaling?**
   We've gone from 1 to 4 essays and seen predicate reuse improve
   meaningfully (1 → 3 predicates spanning all essays). Does this keep
   going at 10 essays? 20? Or does the predicate vocabulary balloon
   instead of consolidating?
3. **Is 5% defeasibility actually the right target?** It's a heuristic.
   PG might genuinely contradict himself less than 5% of the time on a
   per-claim basis. We picked the threshold by intuition. After more
   essays + the consultation pipeline tells us where reasoning breaks
   down, we might want to recalibrate.
4. **Does the strength ladder produce useful hedging at consultation
   time?** The 5 levels (`near-universal`, `strong`, `usual`,
   `sometimes`, `rare`) are designed to map to verbal hedges in
   answers. We've never tested this. Could be too coarse or too fine.

---

## Quick reference

### Key commands

```bash
# Full graph health report
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python \
  /Users/chloeseah/Desktop/paul-kg/backend/graph_snapshot_report.py

# Restart dev backend (picks up prompt + helper changes)
cd /Users/chloeseah/Desktop/paul-kg && ./dev.sh

# Smoke test for refine flow
DATA_DIR=/Users/chloeseah/Desktop/paul-kg/backend/data \
  /Users/chloeseah/Desktop/paul-kg/backend/.venv/bin/python \
  /Users/chloeseah/Desktop/paul-kg/backend/refine_smoke.py
```

### Key tables (in `backend/data/reason/graph.db`)

- `axioms` — claims, anchored to verbatims; status ∈ {approved, superseded, rejected}
- `edges` — typed relationships; status as above
- `predicates` — vocabulary
- `sessions` — extract or refine sessions; mode ∈ {manual, auto}
- `actions` — proposed/applied/rejected operations; one per refine step
- `events` — audit log of everything (action_applied, refine_step_start, thought_delta, ...)
- `snapshots` — full graph state captures for rollback

### Key environment

- `DATA_DIR` — must be absolute when running scripts directly
  (`./data` resolves against cwd which is fragile; use the absolute
  path `/Users/chloeseah/Desktop/paul-kg/backend/data`).
- `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` — needed for embeddings and
  Sonnet calls respectively. Loaded from `backend/.env`.
- Sonnet only on `/reason` (no Cerebras). Embeddings via OpenAI
  `text-embedding-3-large`.

### Inference rules (defined in `backend/app/reason/inference_rules.py`)

10 named rules — used by the consultation layer, not currently exercised
by the extractor or refiner:

1. Modus Ponens
2. Specialization
3. Override
4. Counterfactual Branching
5. Default Assumption
6. Contradiction Surfacing
7. Compositional Chaining
8. Predicate Matching
9. Strength Composition
10. Termination

### Edge types (defined alongside)

`implies`, `refines`, `overrides`, `contradicts`, `supports`,
`equivalent` — six types, each with their own semantic and the cheat-
sheet in REFINER_SYS guides reclassification.

---

## How to resume work on extraction/refinement

1. Read this file end to end.
2. Run the graph health report (above) to confirm current state matches
   the snapshot in this doc.
3. Pick the highest-priority TIER 1 / TIER 2 item not yet shipped.
4. For prompt-only changes: edit `backend/app/reason/refiner.py`,
   restart the dev backend, run a refine pass on a fresh essay,
   compare action-mix and graph-health deltas before/after.
5. For schema/code changes: write a smoke test under
   `backend/refine_*_smoke.py` first.
6. Update this file when shipping each item — tick off the backlog,
   add new bug fixes to "Bug history", update the graph snapshot if a
   new essay is extracted.

---

## Concept layer (added 2026-05-11)

The axiom layer above is the SOURCE OF TRUTH. The concept layer is an
internal routing scaffold built on top of it to make consultation
retrieval coherent at corpus scale (>5 essays). It groups axioms that
fire in the same family of situations into ~80-130 named patterns.

### Architecture

```
backend/app/reason/concepts/
  __init__.py        module entry
  db.py              concepts / memberships / concept_edges /
                     concept_versions / concept_sessions /
                     concept_actions / concept_events tables
  clustering.py      deterministic candidate-cluster generation
                     (embeddings + axiom-edge weights + predicate
                     bonus). NO LLM here. Stable: same axioms +
                     same edges → same clusters (so bootstrap and
                     incremental modes process candidates the same
                     way, just over different axiom subsets).
  prompts.py         the SINGLE curator prompt used by every mode —
                     bootstrap, incremental, rebalance. Mode only
                     changes WHAT the curator looks at, never HOW it
                     decides. This is the load-bearing anti-drift
                     guarantee.
  curator.py         the curator loop (3 modes, 1 driver). Per-turn:
                     stream Sonnet → parse JSON action → enqueue →
                     auto-apply or wait for manual approval. Includes
                     the apply layer for all 12 action types.
  planner.py         consultation Stage 1: separate Sonnet call that
                     classifies query type and picks 1-8 concepts to
                     drill into + 0-3 bridge concepts. Concept-only;
                     no axioms in the planner prompt.
  retriever.py       consultation Stage 2: pulls axioms from the
                     planner's selected concepts, with within-concept
                     per-essay cap, importance boost, and
                     defeasibility-aware expansion. Falls back to
                     legacy MMR retriever if catalogue is empty or
                     planner returns no fit.
  routes.py          /api/reason/concepts/{stats, preview, sessions,
                     actions, edge-types, ...} + SSE
                     stream/sessions/{id}/stream

web/app/concepts/page.tsx    minimal UI: mode picker, action queue
                              with approve/reject, concept catalogue
                              with detail modal.
```

### The four grounding constraints (binding)

The concept layer changes WHICH axioms reach the reasoner. The
reasoner itself is unchanged. Specifically:

1. **Concepts are never citable.** Every claim in the answer cites an
   axiom (with verbatim substring) or a derived theorem. The reasoner
   prompt has no concept block.
2. **Theorem derivation is unchanged.** R1-R10, `>> THEOREM` markers,
   strength composition — all intact. Theorems are derived from
   axioms, not concepts.
3. **Two-prompt separation.** Stage 1 (planner) sees concepts, picks
   them. Stage 2 (reasoner) sees axioms+edges+theorems+history,
   identical to pre-concept-layer. The reasoner doesn't know
   concepts exist.
4. **Citations validated against axioms only.** The existing
   `_validate_citation` machinery in `consult/loop.py` is unchanged.
   No concept-citation path.

These constraints are encoded in `consult/loop.py`'s `run_turn`. If
you ever add a concept block to the reasoner prompt, you have broken
the contract — go re-read the user's plan, or this doc.

### Curator principles (single rulebook in `prompts.py:CURATOR_SYS`)

Same in every mode (bootstrap / incremental / rebalance):

1. **Granularity rule.** A concept must pass BOTH:
   (a) it can be stated as a complete pattern sentence (subject + verb
       + qualifier expressing a regularity, ≤ 25 words);
   (b) all member axioms would be useful retrievals for the same
       family of queries.
2. **Essay-blind.** Provenance is citation, not authority.
3. **Multi-membership cap.** Default 3 per axiom; >3 requires
   per-pattern justification.
4. **Confidence ladder.** ≥0.85 = always-eligible representative,
   0.60-0.85 = eligible only when concept in top-3 selected,
   <0.60 = invalid.
5. **Concept edges are situational** (`enables`, `constrains`,
   `precondition_for`, `analogous_to`, `tradeoff_against`,
   `same_situation`). NEVER overlap with axiom-edge types
   (refines/supports/implies/overrides/equivalent/contradicts).
6. **Concept-edge evidence gate.** ≥ 2 supporting axiom-edge
   instances required, validated at apply-time.
7. **Importance** ∈ {pivotal, strong, useful, peripheral}. Default
   useful; pivotal/strong should be ~5-10% / 20-30% of catalogue.
8. **Concepts are never citable.** Pattern sentences are tools, not
   prose for users.

### Consultation pipeline after the cutover

```
user query
  → Planner LLM (sees concepts only)
      query_type ∈ {factual, essay, comparison, application, synthesis}
      selected_concept_ids (1-8, by query type)
      bridge_concept_ids   (0-3)
  → Concept-aware retriever (no LLM)
      pull representative axioms per selected concept
      within-concept per-essay cap (50%)
      importance boost (in-degree on refines/implies)
      defeasibility-aware expansion (force-include
        overrides/contradicts partners)
      safety floor: if < 8 axioms, top up by raw cosine
  → Reasoner LLM (UNCHANGED — sees axioms + edges + theorems + history)
  → Validator (UNCHANGED — verbatim citation check, ground-floor downgrade)
```

If the catalogue is empty, the retriever falls back to the legacy
MMR retriever. The system therefore works during bootstrap (before
any concepts exist).

### Snapshots and the concept layer

The concept layer is **not yet captured in axiom-graph snapshots**.
A consult chat pinned to a snapshot uses the SNAPSHOT'S axioms+edges
plus the LIVE concept catalogue. Memberships referencing axioms
absent from the snapshot are silently dropped at retrieval time.
This is acceptable for now; if it becomes a problem, extend
`db.take_snapshot` / `restore_snapshot` to capture the concept
tables too.

### Operating the curator

* `/concepts` — pick mode (bootstrap / incremental / rebalance),
  pick approval mode (manual / auto), click Start.
* For incremental, pick an essay. The curator sees only that essay's
  unassigned axioms (with edge-anchored neighbours pulled in for
  context) and either extends an existing concept or creates a new
  one. Same decision rules as bootstrap.
* For rebalance, no scope needed. The curator walks the existing
  catalogue looking for merges/splits/relabels.
* Manual mode: the action queue panel shows each proposal with
  approve/reject. Auto mode: actions apply on receipt.
* The catalogue right panel shows the live state ranked by
  importance.

### What this fixes (the structural-bias problem)

Previous setup: extraction + refinement processed essays as units,
then consultation pulled axioms by flat top-K cosine + MMR.
Symptoms:

  * a dense new essay would push axioms from older essays out of
    every retrieval, causing consultation behaviour to shift in
    ways unrelated to graph quality (the AI-avatar query the user
    flagged);
  * predicate vocabulary fragmented because each essay extracted in
    isolation didn't know what to merge with;
  * answers drifted toward whichever essay was densest on the topic.

The concept layer addresses all three: routing is now by SITUATION,
not by raw cosine. A concept gets the same retrieval slot whether
it has 3 axioms across 5 essays or 30 axioms in one — the planner
picks concepts based on pattern fit. Within a concept, the
per-essay cap prevents one source from dominating. Importance
weighting moves pivotal axioms ahead of peripheral ones regardless
of source.
