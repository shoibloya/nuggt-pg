# /prolog — Controlled-vocabulary + Prolog reasoner

This is the design and phased implementation plan for a **new** reasoning
system over the Paul-Graham essays. It runs **in parallel** to the existing
systems — the `/reason` extractor+refiner, the `/agent` multi-agent
extractor, and the `/reason-test` consultation layer (default + apply
reasoners) all stay live and unchanged. The new system gets its own
endpoints (`/prolog` for the build-time pipeline, `/prolog-test` for the
runtime consultation) and its own database files so nothing about the
current setup is at risk.

The first half of this document is the **why**, the architecture, and
instructions on how to audit the current systems so you can compare. The
second half is the **how**: implementation phases with a concrete quality
gate at the end of each phase.

Last updated: 2026-05-17.

---

# Part I — Context

## 1. Why this exists

The current consultation system (default reasoner at `/reason-test`, plus
the apply reasoner) produces good answers about 75% of the time but has
three concrete failures that the controlled-vocabulary + Prolog
architecture is specifically designed to fix.

### Failure 1 — The system retrieves and synthesizes; it does not compose

When a founder's situation requires combining four or five PG principles
into a specific recommendation, the current reasoner gathers relevant
axioms and lets an LLM produce a plausible-sounding answer. There is no
verifiable chain showing those principles actually compose into that
conclusion. It is persuasion, not proof.

Concrete symptom: the apply reasoner's R7 (compositional chaining) only
walks one `implies` edge between two APPLIED axioms. A chain like
`high_growth → fundable → can_ignore_default_dead_warnings` (3 axioms)
cannot be produced today — our chaining is essentially flat.

### Failure 2 — Diagnostic follow-up questions are heuristic, not structural

The most consequential moment in a consultation is the first question the
system asks back. Today that question comes from LLM judgment over fuzzy
prose preconditions. Two runs on the same input can produce different
follow-ups.

With typed predicates and a Prolog engine, the missing facts become a
**deterministic property of the knowledge structure** (Prolog's unproven
subgoals are exactly the facts that would unblock derivation), not an LLM
opinion. The selection of which fact to ask about can be derived from a
documented ranking algorithm.

### Failure 3 — The system cannot produce justified negative claims

"SEO is the wrong tool at pre-PMF" is an LLM opinion today. With Prolog,
the absence of any derivation for `recommend_channel(F, seo) :- pre_pmf(F)`
is a verifiable fact about the knowledge base. Negative claims become
first-class output, not editorial.

### What this is NOT trying to fix

- It is **not** trying to make the system invent PG opinions on topics
  PG never wrote about. When a founder asks about SEO, the system
  identifies underlying principles ("do things that don't scale",
  "target growth rate", "talk to users") and applies them through the
  founder's situation. It does not fabricate PG's opinion on SEO.
- It is **not** trying to be faster than the current system. Symbolic
  derivation plus LLM at the boundary will be slower per turn.
  Acceptable as long as it's not pathological.
- It is **not** trying to replace `/reason-test` on day one. The new
  system runs alongside as a separate mode.

## 2. The honest comparison (walked through the SEO conversation)

To make the difference concrete, consider this gold-standard conversation
the user wrote as the target behaviour:

```
user: Should I spend time on SEO?
ai:   How many users do you have? What's your growth rate?
user: I don't have any users, I just launched.
ai:   In that case it's good to have users with high touch point that
      you can iterate with. Can you manually recruit 10 users?
user: Yeah probably.
ai:   Then you should do that first, until you iterate on the product
      until these 10 users actively love it.
user: Hmm then should I use SEO?
ai:   [Re-frames via growth-rate principle. Suggests SEO is downstream
       of "ask your users how they found you." Branches both outcomes:
       if they searched online → SEO; if not → it won't work.]
```

The current system gets ~75% of the way to this. The new system would
get ~90%. The gap lives almost entirely in **Turn 1** (the diagnostic
question), where the current system has nothing structurally forcing it
to ask the right thing.

### Turn-by-turn comparison

| Turn | Current system | New system |
|---|---|---|
| 1: Should I spend time on SEO? | Generic "talk to users first" + vague follow-up. The LLM's question-gate has no structural reason to ask for user_count specifically. | Sharp diagnostic: "How many users do you have? What's your growth rate?" — Prolog flagged `user_count(F, _)` and `growth_rate(F, _)` as required by 8+ unfired axioms. |
| 2: No users, just launched | Suggests manual recruitment via LLM pattern-match on retrieved early-stage axioms. | Same recommendation, **plus** an explicit negative derivation: "SEO is not derivable at pre-PMF." |
| 3: Yeah probably | Conversational continuity works, suggests iterating to 10 users. | Same outcome with a verifiable proof tree. |
| 4: Hmm then should I use SEO? | LLM re-frames via growth rate, slightly meandering. | Same re-framing, with explicit branch logic from Prolog's counterfactual. |

The win comes from two structural mechanisms unique to the new system:

1. **Forced diagnostic questioning.** When axioms have typed
   preconditions, Prolog tells the question gate exactly which facts
   are needed — no guessing.
2. **Derivable negative claims.** "Not deducible from your situation"
   is a verifiable absence in the new system, only an LLM opinion in
   the current one.

What the new system does **not** fix, honestly: the analogical jump from
"match channel to user behaviour" → "ask if they search online" in
Turn 4. That's still LLM work in both systems. PG never wrote anything
SEO-specific; both systems lean on LLM analogy for the framing.

## 3. The architecture in one picture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      BUILD-TIME (offline, iterative)                │
│                                                                     │
│  Seed vocabulary ──┐                                                │
│  (from 100 CQs)    │                                                │
│                    ▼                                                │
│              ┌──────────┐    constrained                            │
│              │ EXTRACTOR│ ── axioms ──┐                             │
│              │  (LLM-A) │             │                             │
│              └──────────┘             ▼                             │
│                                  ┌─────────┐                        │
│                                  │ PROLOG  │ ── CQ pass rate ────┐  │
│                                  │ runner  │ ── pred density ────┤  │
│                                  └─────────┘                     │  │
│                                       │                          │  │
│                  failure cases        ▼                          │  │
│              ┌──────────┐         ┌──────────┐                   │  │
│              │  CRITIC  │ ←────── │ METRICS  │                   │  │
│              │  (LLM-B) │         └──────────┘                   │  │
│              └──────────┘              │                         │  │
│                    │                   ▼                         │  │
│                    └────► FEEDBACKER (vocab + prompt updates) ◄──┘  │
│                                       │                             │
│                                       ▼                             │
│                          Converged vocab + axioms                   │
│                          → canonical_vocab.yaml                     │
│                          → axioms.pl (Prolog form)                  │
└─────────────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        RUNTIME (per founder turn)                   │
│                                                                     │
│   User message                                                      │
│        │                                                            │
│        ▼                                                            │
│   ┌─────────┐     typed facts using canonical predicates            │
│   │ FACT    │────────────────────────────────────────────┐          │
│   │ EXTRACTOR│                                            ▼          │
│   │  (LLM)  │                                       ┌─────────┐     │
│   └─────────┘                                       │ PROLOG  │     │
│                                                     │ ENGINE  │     │
│                                                     └────┬────┘     │
│                                                          │          │
│                            proof tree OR unproven subgoals          │
│                                                          ▼          │
│                                          ┌──────────────────────┐   │
│                                          │  DETERMINISTIC       │   │
│                                          │  MEDIATOR            │   │
│                                          │  - rank missing facts│   │
│                                          │  - pick top question │   │
│                                          │  - branch when needed│   │
│                                          │  - stop when can ans │   │
│                                          └──────────┬───────────┘   │
│                                                     │               │
│                                                     ▼               │
│                                          ┌──────────────────────┐   │
│                                          │ SYNTHESIZER (LLM)    │   │
│                                          │ - templates per pred │   │
│                                          │ - PG voice           │   │
│                                          │ - cite proof tree    │   │
│                                          └──────────┬───────────┘   │
│                                                     │               │
│                                                     ▼               │
│                                              Response to user       │
└─────────────────────────────────────────────────────────────────────┘
```

State across turns: facts accumulate in a per-chat Prolog working memory.
Each turn re-derives from the full fact set, so multi-turn coherence is
automatic.

## 4. Top requirements (priority-ordered)

### P0 — Non-negotiable

1. **Deterministic diagnostic questioning.** Given the same KB and
   same conversation state, the system asks the same follow-up
   question every time. Selection is derived from Prolog's unproven
   subgoals + a documented ranking algorithm.
2. **Deductive composition over PG's actual principles.** Conclusions
   are derived by chaining axioms, not synthesized. Every
   recommendation has a proof tree citing specific axioms.
3. **Application, not invention.** The system never adds
   domain-specific advice PG didn't write. For uncovered topics it
   identifies the underlying principles that DO apply and applies
   them via the founder's situation.
4. **Multi-turn coherence.** Facts asserted in turn N persist and
   shape derivations in turn N+1. Same conversation through the
   system twice gives the same trajectory.
5. **Anti-gaming structural design for the build-time loop.**
   Generator LLM ≠ critic LLM (different model families). Held-out
   competency-question test set is never shown to the generator.
   Pass/fail of CQs is a structural Prolog query, not an LLM
   judgment.

### P1 — Strongly want

6. **Negative claims as first-class output.** "X is not derivable
   from your situation" is a legitimate, verifiable answer, distinct
   from "I don't know."
7. **Counterfactual branching.** When a decisive fact is unknown but
   the user is asking hypothetically, present both branches with the
   gating fact called out.
8. **Auditable proof trees.** Any conclusion can be inspected: which
   axioms fired, in what order, against which facts. Surfaced in the
   UI for trust-building, not buried.
9. **PG voice preserved at the boundary.** The synthesizer LLM
   produces conversational, PG-toned prose. The Prolog structure
   should not leak into user-facing language.

### P2 — Nice to have

10. **Side-by-side comparison with existing modes.** `/prolog-test`
    should support running the same query through default / apply /
    prolog modes for comparison.
11. **Vocabulary is incrementally extensible.** Adding a new
    predicate or axiom shouldn't require touching unrelated parts
    of the system.
12. **Stopping criterion is tunable.** Maximum follow-ups per
    session, minimum marginal-information-gain threshold should be
    configurable.

### Explicitly NOT prioritized

- **Coverage of every PG essay.** Better to model 5-6 essays deeply
  with a working vocabulary than 229 essays shallowly. Phase plan
  starts with a deliberately small slice.
- **Speed parity with current system.** Symbolic + LLM-at-boundary
  is slower. Acceptable as long as < 30s per turn for typical cases.
- **Production-grade UI.** The `/prolog-test` sandbox is enough until
  the reasoner itself is proven.
- **Replacing the current system on day one.** New mode runs
  alongside. Default and apply modes stay.

---

# Part II — How to audit the current systems

There are three currently-existing systems on top of the shared SQLite
KG at `backend/data/reason/graph.db`. This section is the field guide
for understanding them and evaluating their output, so you can compare
honestly against the new prolog system once it exists.

## 5. The currently-existing surface

| Endpoint | Purpose | Where in code |
|---|---|---|
| `/reason` | Original monolithic extractor + iterative refiner. Builds and refines the KG one essay at a time. | `backend/app/reason/{extractor.py, refiner.py, routes.py}` + `web/app/reason/page.tsx` |
| `/agent` | Newer multi-agent extraction system (Reader / Linker / Adjudicator / Synthesizer / Auditor with a deterministic Coordinator). Produces graph writes via the same DB, attributed to agents. | `backend/app/agent/*.py` + `web/app/agent/page.tsx` |
| `/reason-test` | Consultation layer. Three reasoner modes today: **default** (LLM-as-reasoner, considered the best one), **strict** (gated retrieval with strict invariants), **apply** (the v6 apply reasoner with atomic LLM judges across 8 stages). | `backend/app/reason/consult/*.py` + `web/app/reason-test/page.tsx` |
| `/diagnostics` | Read-only inspector for the KG state. | `backend/app/reason/diagnostics_routes.py` + `web/app/diagnostics/page.tsx` |
| `/concepts` | Concept-level retrieval planner. | `backend/app/reason/concepts/*.py` + `web/app/concepts/page.tsx` |

The graph itself lives in `backend/data/reason/graph.db`. The agent
metadata is in `backend/data/agent.db`. Essay passages are in
`backend/data/passages.sqlite`.

## 6. Auditing the `/reason` system (extractor + refiner)

The canonical methodology is the **KG Evaluation Rubric** in
`KG_EVALUATION_RUBRIC.md`. It defines five metrics that must be run
after any change to the graph, regardless of which producer (`/reason`
or `/agent`) made the change. Read that file once before doing any
audit.

### Quick health check (≤ 5 minutes)

Read `EXTRACTION_AND_REFINER_STATE.md` for the architecture quick
reference and the most recent state-of-graph snapshot, then run:

```bash
cd /Users/chloeseah/Desktop/paul-kg
DATA_DIR=backend/data backend/.venv/bin/python -c "
import sys; sys.path.insert(0, 'backend')
from app.reason import db
db.init_db()
axioms = [a for a in db.list_axioms(limit=20000) if a.get('status') == 'approved']
edges  = [e for e in db.list_edges(limit=20000)  if e.get('status') == 'approved']
predicates = set(a['predicate'] for a in axioms if a.get('predicate'))
print(f'axioms (approved):    {len(axioms)}')
print(f'edges  (approved):    {len(edges)}')
print(f'unique predicates:    {len(predicates)}')
print(f'predicate density:    {len(axioms) / max(len(predicates), 1):.2f}')
print(f'essays represented:   {len(set(a[\"essay_slug\"] for a in axioms))}')
"
```

Interpretation:

- **Predicate density < 1.0** → severe fragmentation (today's state at
  ~0.28 over the full 449-axiom KG). Most predicates are singletons.
- **Predicate density 1.0 — 2.0** → some sharing, still mostly islanded.
- **Predicate density > 3.0** → predicates genuinely composing across axioms.

### Full audit (~ 30 minutes)

Run all five metrics from `KG_EVALUATION_RUBRIC.md`:

1. **Paragraph coverage** — every source paragraph must have ≥1
   surviving approved axiom. Hard floor 100%.
2. **Verbatim diversity** — distinct verbatim quotes / approved
   axioms. Tolerance ≤ 10% drop session-over-session.
3. **Cross-essay connectivity** — % of edges crossing essay
   boundaries. Today ~16%; healthy target ≥ 25%.
4. **Edge-type balance** — supports / refines / implies / equivalent
   / overrides / contradicts ratio. Should not collapse to one type.
5. **Reasoning quality** — auto-generated probes against held-out
   spot-check set. Two cosine thresholds (`T_theorem`, `T_ask`)
   calibrated against human judgment.

Each metric has a documented compute snippet in the rubric file.
Capture the result in `backend/data/eval_runs/<date>.md` for
comparison across sessions.

### What good and bad look like

- **Good**: paragraph coverage = 1.000, density rising session over
  session, cross-essay edges > 25%, edge-types not collapsing to
  `supports`-only, spot-check probes deriving sensible answers.
- **Bad**: paragraph coverage drops (refiner deleted axioms without
  backfill — revert that session), density falls (extractor is
  inventing too many one-off predicates), cross-essay edges < 10%
  (essay islanding).

## 7. Auditing the `/agent` system (multi-agent extractor)

Same five metrics from the rubric, since the rubric is about the
**resulting graph** not the producing system. The differences for
`/agent` are *operational*, not metric.

Read `AGENT_SYSTEM_DESIGN.md` for the agent topology (5 LLM roles +
deterministic Coordinator), the action queue model, and the
invariant gates. Then audit:

### Per-session audit

```bash
cd /Users/chloeseah/Desktop/paul-kg
DATA_DIR=backend/data backend/.venv/bin/python -c "
import sys, json; sys.path.insert(0, 'backend')
from app.agent import db
db.init_db()
sessions = db.list_sessions(limit=10)
for s in sessions:
    print(f'{s[\"id\"][:8]}  mode={s[\"mode\"]:18s} status={s[\"status\"]:8s} '
          f'steps={s[\"step_count\"]:3d} llm_calls={s[\"llm_call_count\"]:3d} '
          f'cost=\${s[\"llm_cost_usd_cents\"]/100:.2f}')
"
```

For any session:

- **Action attribution** — every approved action should have a
  `who` (agent name) and `why` (reason string). No anonymous writes.
- **Invariant violations** — every Coordinator rejection must
  include the failing invariant and the proposed action. Browse the
  events log.
- **Snapshot integrity** — every session creates `pre_snapshot_id`
  and `post_snapshot_id`. Restoring `pre_snapshot_id` must reproduce
  the exact pre-session state.

### Cross-session audit (regression check)

If you ran an `/agent` session expecting to improve cross-essay
connectivity, compare the rubric snapshot at `pre_snapshot_id`
versus `post_snapshot_id`:

- Cross-essay edges should increase.
- Edge-type balance should not degenerate.
- Predicate count should not explode (sign that agents are inventing
  new predicates instead of reusing existing ones).

## 8. Auditing `/reason-test` (the three consultation reasoners)

Three modes live here today. The user's stated assessment: **default
is the best one**. The audit is per-mode.

### Default reasoner

- **What it does**: One LLM call that receives the user's question,
  recent chat history, and a retrieval pack (cosine + MMR + 1-hop
  graph expansion). Produces an answer. The LLM is the reasoner.
- **Audit**:
  1. Run 5 known test conversations (the SEO conversation in §2 is
     a good one). Score each turn against the gold-standard.
  2. Check whether the answer cites real axiom IDs (post-hoc
     citation validation in `consult/loop.py`).
  3. Check follow-up question quality: did it ask a useful
     diagnostic, or did it just provide a generic response?
- **Pass criteria**: ≥ 70% of turns score "good" in human judgment.
  Citations validate to real KG axioms.

### Strict reasoner

- **What it does**: Default reasoner + a gated retrieval pass that
  enforces strict invariants on which axioms can be referenced
  (e.g., must have verbatim anchor, must be approved status, must
  pass cosine threshold).
- **Audit**: Same protocol as default. Additionally check
  `strict_gate.py` rejection log — high rejection rate signals
  retrieval is fighting the gate (regression on either retrieval
  or KG quality).
- **Pass criteria**: Same as default. Rejection rate < 30%.

### Apply reasoner

- **What it does**: 8-stage pipeline. Goal extraction → fact
  extraction → retrieval → applicability judgments (LLM-per-axiom)
  → override resolution → contradiction firing → question gating
  → answer synthesis. Each LLM judgment is atomic with retry and
  graceful UNKNOWN fallback.
- **Audit**:
  1. Run the same 5 test conversations as the other modes.
  2. Inspect the inner-workings panel under each assistant message
     (already rendered in `/reason-test` UI). Check that:
     - Stage timings are reasonable (< 60s typical, < 120s worst).
     - At least 2-3 axioms reach `APPLIED` status per turn (else
       the reasoner is finding nothing applicable).
     - Question gate output, if any, is grounded in `BLOCKED_ON_QUESTION`
       axioms (not invented).
  3. Compare answer quality to default — if apply is consistently
     worse, the override/contradiction resolution is over-firing.
- **Pass criteria**: ≥ 70% turn quality, average ≥ 3 applied axioms
  per turn, no axiom-citation hallucinations.

### Comparing across modes

Open `/reason-test`, create three chats (same query) one per mode,
and compare side-by-side. Today there is no built-in side-by-side
comparison harness; you eyeball it.

The **prolog mode** will be added as a fourth tab in `/prolog-test`,
deliberately separated from `/reason-test` so the existing modes
remain undisturbed.

---

# Part III — The new system architecture

This part is the design spec of the new system. Implementation phases
that produce it are in Part IV.

## 9. The new endpoints and storage

| Endpoint | Purpose |
|---|---|
| `/prolog` | Build-time control plane. Run the vocabulary feedbacker loop, inspect competency questions, view the canonical vocabulary, watch extractions in progress, manage iteration runs and budgets. |
| `/prolog-test` | Runtime consultation interface, analogous to `/reason-test`. Side-by-side comparison mode lets you run the same query through default / apply / **prolog** to see the diff. |

New storage, fully isolated from existing DBs:

```
backend/data/prolog/
  vocab.db           # SQLite — versioned vocabulary, CQ test bank,
                     # iteration logs, judge verdicts
  axioms.pl          # SWI-Prolog file generated from converged extraction
  vocab.yaml         # canonical predicate definitions (typed signatures,
                     # NL glosses, depth tags, cluster tags, question templates)
  cq_training.json   # 50 competency questions shown to the generator LLM
  cq_heldout.json    # 50 competency questions never shown to the generator
  iterations/        # one folder per iteration; full trace of inputs,
                     # extractions, metrics, critic feedback, accept/reject
```

Backend code lives under `backend/app/prolog/`. No file under
`backend/app/reason/` or `backend/app/agent/` is modified.

## 10. Build-time: the vocabulary feedbacker loop

This is the offline pipeline that produces the canonical vocabulary and
the axioms in Prolog form. It runs iteratively until two metrics in
adversarial tension converge.

### Why two metrics, not one

Single-metric iterative refinement with LLMs **reliably gets gamed**.
Pan et al. 2024 ("Spontaneous Reward Hacking in Iterative
Self-Refinement") and the 2026 "LLMs Gaming Verifiers" paper both
showed that when one LLM optimizes against one signal, the signal goes
up while human-judged quality goes flat or down.

The fix is structural: **two metrics in adversarial tension, so gaming
one immediately breaks the other**.

### Primary metric — Competency Question Pass Rate

A hand-crafted test bank of 100 founder questions, stratified across
PG's six essay themes (growth, fundraising, ideation, hiring,
product-market-fit, founder-fit). Split into:

- **50 training CQs** — shown to the generator LLM as part of the
  feedback context.
- **50 held-out CQs** — never shown to the generator; used only to
  score iterations and detect overfitting.

For each iteration's vocabulary V:

1. Re-extract a sample of paragraphs into V's predicates.
2. Build the resulting Prolog KG.
3. Run every CQ as a Prolog query.
4. **Pass criterion (structural, NOT LLM-judged)**: Prolog returns a
   non-empty proof tree citing ≥ 1 real axiom from the KG.

```
cq_pass_rate = (CQs that passed) / (total CQs)
```

This is a hard integer; Prolog either found a derivation or didn't.
The LLM cannot talk its way to a higher number.

### Adversarial guardrail — Predicate Density

```
predicate_density = total_axiom_predicate_uses / unique_predicate_count
```

Today's old KG: ~0.28 (1,602 unique predicates across 449 axioms, mostly
singletons). A healthy KG should be ≥ 3.0 (each predicate used in ≥ 3
axioms on average).

Why this pairs adversarially with CQ pass rate:

- If the LLM gaming CQ coverage invents hyper-specific predicates
  (`answers_question_47(F)`), density craters and the proposal is
  rejected.
- If the LLM gaming density collapses everything into trivial
  predicates (`is_good(X)`), the KG can't actually derive specific
  answers and CQ pass rate craters.
- Both metrics can only rise together when the vocabulary is doing
  the right thing: a small set of predicates that compose into many
  derivable conclusions.

### Composite acceptance rule

```
proposal is acceptable iff
    cq_pass_rate > prev_cq_pass_rate (or within 2% of best so far)
    AND predicate_density > 3.0
    AND predicate_density > prev_predicate_density - 0.5
```

Reject any proposal that improves one at the cost of the other.

### The loop

```python
seed_vocab = []                                  # start empty
training_cqs = load("cq_training.json")          # 50 CQs
held_out_cqs = load("cq_heldout.json")           # 50 CQs, never shown
sample_paragraphs = pick_diverse_paragraphs(n=30)  # cross-essay sample
best = None
feedback_log = []

for iteration in range(20):                      # hard budget
    new_vocab = generator_llm.propose_vocabulary(
        current=seed_vocab,
        feedback=feedback_log,
        training_cqs=training_cqs,
        sample_paragraphs=sample_paragraphs,
    )
    mini_kg = extract_with_vocabulary(sample_paragraphs, new_vocab)
    cq_pass = run_prolog_cq_pass_rate(mini_kg, training_cqs + held_out_cqs)
    density = compute_predicate_density(mini_kg)
    failures = [cq for cq in training_cqs if not cq_pass[cq.id]]
    feedback = critic_llm.diagnose_failures(    # different model family!
        vocab=new_vocab, failures=failures, mini_kg=mini_kg,
    )
    feedback_log.append(feedback)
    if (cq_pass.training > best.cq_pass.training
        and density > 3.0
        and density > best.density - 0.5):
        best = (new_vocab, cq_pass, density)
        seed_vocab = new_vocab
    if held_out_cq_pass plateaus for 3 iterations:
        break
```

### Anti-gaming structural features (all three required)

1. **Generator ≠ Critic.** Generator = Claude Sonnet 4.6; Critic =
   GPT-5 (or Gemini). Different model families have different
   blind spots — same-family judges miss errors a different family
   catches.
2. **Held-out CQ test set never shown to the generator.** If
   held-out pass rate diverges from training pass rate, that's
   overfitting — stop trusting the iteration.
3. **Prolog is the verifier, not the LLM.** Pass/fail of CQs is
   a structural Prolog query, not an LLM judgment. The LLM never
   judges whether its own vocabulary worked.

### Cost and time

Per iteration:

- 30 paragraphs × Reader call ≈ $3
- 100 CQs × fact-extraction LLM call ≈ $1.50
- 1 generator call + 1 critic call ≈ $0.50
- **~$5 per iteration**

For a 20-iteration budget: ~$100, 6-8 hours of clock time (mostly
waiting on extraction calls).

### Known risks and mitigations

| Risk | Mitigation |
|---|---|
| CQ test bank biased toward one theme | Stratify across all 6 essay themes before locking the bank. |
| 30 sample paragraphs don't stress cross-essay chains | Deliberately pick paragraphs spanning all 6 essays + known topic overlaps. After convergence, do 1 full-corpus validation pass before committing. |
| CQ pass rate stalls below 100% | This is an epistemic ceiling of the source material, not a vocab failure. Document it and proceed. |
| Critic LLM hallucinates a diagnosis | For each failure, sanity-check: does any sample paragraph contain the conceptual answer? If no, the CQ is unanswerable — exclude it. |
| 20 iterations not enough | Early-stop handles this — if still improving at iter 20, extend the budget. ~$5 per extra iteration. |
| Density rises but predicates are semantically wrong | CQ pass rate catches this — wrong predicates fail to derive correct answers. |

## 11. Runtime: the Prolog reasoner

### The per-turn pipeline

```
1. Fact extraction (LLM)
   Input:  user message + chat history
   Output: typed facts in canonical vocabulary, e.g.
           user_count(F, 0).
           stage(F, just_launched).
   Constraint: LLM may only emit facts using predicates that exist
               in vocab.yaml. New predicates rejected by validator.

2. Prolog assertion + derivation
   Input:  new facts + existing facts (per-chat working memory)
   Output: derived theorems with proof trees,
           OR unproven subgoals (the typed missing facts)
   Engine: SWI-Prolog, called via subprocess or PySWIP.

3. Deterministic mediator
   Input:  derivation result
   Output: one of
           - "answer with proof tree" (Prolog succeeded)
           - "ask follow-up question" (top-ranked missing fact)
           - "answer + ask follow-up" (have an answer but can refine)
           - "branch counterfactually" (decisive fact unknown,
                                        present both outcomes)
   Algorithm: see §12.

4. Synthesizer (LLM)
   Input:  mediator decision + proof tree + question templates
   Output: PG-voice prose
   Constraint: phrasing only — the content (which axioms, which
               questions) is fully determined by the mediator.
```

Per-chat state: a fact set stored in `backend/data/prolog/chats/<chat_id>.pl`.
Each turn appends new facts and re-runs derivation against the full set.

### Tooling

- **Engine**: SWI-Prolog 9+ (mature, stable). Optionally upgrade to
  s(CASP) for classical negation + native proof-tree output if we
  need first-class negative claims (P1 requirement #6).
- **Python integration**: PySWIP (simpler) or subprocess to
  `swipl --quiet` (more control). Decision in Phase 3.
- **Fact extraction**: Claude with constrained-output prompts that
  validate against `vocab.yaml`.
- **Synthesis**: Claude with question templates + proof tree as
  input.

## 12. The deterministic follow-up algorithm

This is the algorithm that makes diagnostic questioning **deterministic**
(P0 requirement #1). Five phases, fully spec'd.

### Phase 1 — Identify unproven predicates

Run Prolog goal: `?- recommend_action(F, _).` (or whatever the top-level
query is for the conversation context).

Prolog returns the list of unproven subgoals, e.g.:

```
{user_count(F, _), growth_rate(F, _), users_search_online(F, _),
 manual_recruitment_feasible(F, _), pmf_status(F, _)}
```

### Phase 2 — Rank by information gain

For each unproven predicate `P`:

| Score | Definition | Source |
|---|---|---|
| Axiom coverage | count of retrieved axioms with `P` in premise | Static analysis of `axioms.pl` |
| Decision criticality | does the final recommendation flip when `P` takes different values? Run Prolog twice. | Two-pass simulation |
| Hierarchical depth | depth tag from `vocab.yaml` (1 = stage/funding, 2 = user count, 3 = unit economics, 4 = tactics) | Vocab metadata |

```
combined_score(P) = coverage × criticality / depth
```

Ranking is fully deterministic given a fixed KB.

### Phase 3 — Pick top-K with cluster coherence

- Pick top-1 if it's a clear winner.
- Pick top-2 only if both belong to the same conceptual cluster.
  Clusters are defined in `vocab.yaml` (e.g., `user_count` and
  `growth_rate` are both in `scale_facts`; `user_count` and
  `co_founder_status` are not — keep separate).

### Phase 4 — Ask vs answer decision

Stop asking and just answer when **both** conditions hold:

1. A recommendation can be derived from currently-known facts
   (Prolog succeeds on the top-level query), AND
2. The expected marginal change in recommendation from asking one
   more question is below a configurable threshold (default: would
   change the answer in fewer than 20% of branches).

Otherwise, ask the top-ranked question from Phase 3.

This phase has tunable parameters but its inputs are deterministic.

### Phase 5 — Render the question

Each predicate in `vocab.yaml` has a question template:

```yaml
user_count:
  template: "How many users do you have right now?"
  cluster: scale_facts
  depth: 2
growth_rate:
  template: "What's your weekly growth rate?"
  cluster: scale_facts
  depth: 2
users_search_online:
  template: "When you talk to your users, do they tell you they
             searched online before finding you?"
  cluster: channel_signal
  depth: 4
```

The synthesizer LLM combines templates, adds PG voice, and transitions
from the prior turn. The **content** of the question (which fact to ask
about) is fully determined by Phases 1-4.

### What's still not deterministic (honest list)

Three pieces still depend on LLM judgment:

1. **Fact extraction from messy user input.** "Yeah probably" →
   `manual_recruitment_feasible(F, true)` is LLM work. Vocab
   constrains it heavily but not 100%.
2. **Question phrasing tone.** Template gives content; LLM fits to
   PG voice and conversational moment.
3. **The depth threshold in Phase 4.** Tunable parameter, not
   derivation. Reasonable defaults exist (max 3 follow-ups per
   session; ask only if marginal information gain > 20%).

Everything else — which fact to ask, in what order, when to escalate,
when to branch — is deterministic given the vocabulary and a fixed KB.

---

# Part IV — Implementation phases with quality gates

Eight phases, each ending with a concrete pass/fail quality gate. Do not
proceed to phase N+1 until phase N's gate is met. Each phase ends with
a small, demonstrable artifact you can show the user.

The phases assume the build-time pipeline is built first (Phases 0-3),
then the runtime reasoner (Phases 4-6), then the comparison harness
(Phase 7). This ordering is deliberate: the runtime reasoner is useless
without a real vocabulary and real Prolog axioms to chain over.

## Phase 0 — Single-essay vocabulary pilot

**Goal**: De-risk the entire approach. Spend $5 and one day proving
that controlled-vocab extraction works on at least one essay before
committing weeks of work.

**Tasks**:

1. Pick one essay (recommendation: `dowork.txt` or `growth.txt` —
   both already in the existing pipeline).
2. Hand-write 20 competency questions specific to that essay's
   topic.
3. Hand-write a seed vocabulary of ~30 predicates with typed
   signatures, NL glosses, depth tags, cluster tags.
4. Build the smallest possible extractor: prompt the LLM with the
   essay + the vocab + the constraint "use only these predicates;
   if a paragraph doesn't fit, say so." Output axioms in JSON.
5. Convert axioms to `.pl` form by hand or simple script.
6. Run each CQ as a Prolog query, count passes.
7. Compute predicate density.

**Deliverable**: `backend/data/prolog/pilot/` with the vocab YAML,
extracted axioms, Prolog file, CQ test bank, and a one-page
report.

**Quality gate (must pass to proceed)**:

- **CQ pass rate ≥ 30%** on the 20 essay-specific questions.
- **Predicate density ≥ 1.5** (modest, since pilot is small).
- **Coverage ≥ 70%** of essay paragraphs produced at least one
  axiom in the canonical vocab.
- **One full SEO-style conversation** runs end-to-end manually
  (operator drives, no UI yet) and produces sensible follow-up
  questions on at least 2 of the 4 turns.

**Failure decision**: if the pilot fails the gate after 3 vocabulary
revisions, the controlled-vocab approach itself is suspect. Stop and
re-evaluate (e.g., reconsider LLM-as-reasoner + Prolog-as-verifier
hybrid from the original research). Do not proceed to Phase 1.

**Estimated effort**: 1-2 days, ~$5 in API costs.

## Phase 1 — Build the vocabulary feedbacker

**Goal**: Build the iterative feedbacker loop described in §10,
running against 30 paragraphs across multiple essays.

**Tasks**:

1. Create `backend/app/prolog/` package skeleton.
2. Implement `cq_runner.py`: takes a Prolog KB + CQ list, returns
   pass/fail per CQ structurally.
3. Implement `metrics.py`: compute CQ pass rate, predicate density.
4. Implement `extractor.py`: constrained-vocab extraction (Claude).
5. Implement `critic.py`: failure-diagnosis prompt for the critic
   LLM (different model family from extractor).
6. Implement `feedbacker.py`: orchestrates the loop with the
   composite acceptance rule.
7. Build the 100-CQ test bank: 50 training + 50 held-out,
   stratified across 6 essay themes. Time-box this to 3-4 hours
   of curation.
8. Pick 30 paragraphs across all 6 essays with deliberate topical
   overlap.
9. Run the feedbacker for up to 20 iterations.

**Deliverable**: `backend/data/prolog/vocab.yaml` (converged
vocabulary), `backend/data/prolog/iterations/` (full trace), and a
plot of CQ pass rate + predicate density across iterations.

**Quality gate (must pass to proceed)**:

- **Held-out CQ pass rate ≥ 60%**. If it plateaus at 30-50%, that's
  the source-material ceiling and worth documenting — but a 60%
  threshold ensures Prolog reasoning is meaningfully useful before
  we build runtime infrastructure on top.
- **Predicate density ≥ 3.0** on the converged vocabulary.
- **Held-out and training CQ pass rates within 10% of each other**
  (anti-overfitting check).
- **No iteration in the trace shows generator and critic agreeing
  on a clearly-wrong diagnosis** (manual review of 3 random
  iterations).

**Failure decision**: if held-out CQ pass rate plateaus below 60%
across multiple vocab variants, the PG essays may genuinely lack the
deductive structure required. Decision point: do you accept lower
quality, expand the source corpus, or shift to a hybrid
LLM-as-reasoner architecture? Do not proceed to Phase 2 without
explicit decision.

**Estimated effort**: 5-7 days, ~$100 in API costs.

## Phase 2 — Full-corpus extraction with converged vocab

**Goal**: Apply the converged vocabulary to the chosen essay subset
(start with 6, the same ones used in `/reason`), producing a
production-quality Prolog axiom file.

**Tasks**:

1. Lock the vocab YAML from Phase 1.
2. Run constrained-vocab extraction on every paragraph of the 6
   essays.
3. Validate every extracted axiom against `vocab.yaml` (reject
   axioms using unknown predicates).
4. Convert axioms to Horn-clause `.pl` form via a deterministic
   translator (no LLM in this step).
5. Compute corpus-level metrics: paragraph coverage, predicate
   density, full-corpus CQ pass rate (both training and held-out).
6. Manual review of 20 random axioms for semantic correctness.

**Deliverable**: `backend/data/prolog/axioms.pl` (production Prolog
KB) and a metrics report.

**Quality gate (must pass to proceed)**:

- **Paragraph coverage ≥ 90%** (not 100% — controlled vocab will
  legitimately fail on some paragraphs).
- **Predicate density ≥ 3.0** at corpus scale.
- **Full-corpus held-out CQ pass rate within 5%** of Phase 1
  sample-scale result (proves the vocabulary generalizes).
- **Manual review**: ≥ 17 of 20 sampled axioms judged
  semantically faithful to source passage.
- **Every axiom compiles**: `swipl -g halt axioms.pl` exits 0.

**Failure decision**: if coverage or pass rate drops sharply versus
Phase 1, the sample was non-representative. Iterate the vocabulary
with more paragraphs in Phase 1 before proceeding.

**Estimated effort**: 3-5 days, ~$30-50 in API costs.

## Phase 3 — Prolog runtime core

**Goal**: Stand up the Prolog execution layer with deterministic
derivation, proof-tree extraction, and unproven-subgoal reporting.

**Tasks**:

1. Add SWI-Prolog as a project dependency (install scripts,
   `Dockerfile` if applicable).
2. Choose PySWIP vs subprocess. Recommendation: subprocess for
   isolation and easier debugging; PySWIP if performance demands.
3. Implement `engine.py`: wraps Prolog invocation, accepts query
   + facts file, returns either `{proven: [theorems with trees]}`
   or `{unproven: [subgoals]}`.
4. Implement `chats.py`: per-chat working-memory persistence to
   `backend/data/prolog/chats/<chat_id>.pl`.
5. Smoke-test deterministic execution: run identical queries 10
   times against the same KB + facts, assert byte-identical output.

**Deliverable**: `backend/app/prolog/engine.py` and a test suite
that asserts determinism + handles edge cases (cycles, empty fact
set, unsatisfiable queries).

**Quality gate (must pass to proceed)**:

- **100% of axioms** from Phase 2 compile to executable Prolog.
- **Determinism**: 10 identical runs produce byte-identical
  output (after sorting unordered result sets).
- **Performance**: typical query (≤ 5 facts asserted, top-level
  recommend query) returns in < 500ms on local machine.
- **Cycle safety**: a deliberately cyclic axiom set is detected
  and reported, not infinite-looped.
- **Empty-facts case**: query against an empty fact set returns
  unproven subgoals correctly (this is the first-turn case).

**Estimated effort**: 5-7 days, no API cost.

## Phase 4 — Deterministic mediator (fact extraction + question gating)

**Goal**: Implement the §12 algorithm (Phases 1-5 of the deterministic
follow-up question algorithm).

**Tasks**:

1. Implement `fact_extractor.py`: LLM call that produces structured
   facts using the canonical vocab. Strict output validator that
   rejects unknown predicates. Idempotency: same input → same
   output (use temperature 0).
2. Implement `mediator.py`: §12 Phases 1-4 (identify unproven
   predicates, rank by info gain, cluster coherence, ask-vs-answer
   decision). No LLM calls in this module.
3. Implement `counterfactual.py`: branching logic for hypothetical
   queries (Turn 4 of the SEO conversation).
4. Build a test harness with 5 canonical conversations (SEO,
   fundraising, hiring, ideation, founder-fit) and golden expected
   question choices per turn.

**Deliverable**: `backend/app/prolog/mediator.py` + a test harness
with deterministic golden outputs.

**Quality gate (must pass to proceed)**:

- **Determinism**: 5 runs of each canonical conversation produce
  identical follow-up questions per turn.
- **Test harness pass rate**: ≥ 18 of 20 turns (5 conversations × 4
  turns) match the gold-standard question choice.
- **Mediator latency**: < 200ms per turn (no LLM calls in this
  module).
- **Branching**: counterfactual branches fire correctly on at least
  2 of the 5 test conversations.

**Estimated effort**: 5-7 days, ~$10 in API costs (fact extractor).

## Phase 5 — Synthesizer + multi-turn state

**Goal**: Render mediator output as PG-voice prose. Manage per-chat
fact accumulation.

**Tasks**:

1. Implement `synthesizer.py`: LLM call that takes mediator decision
   + proof tree + question templates and produces PG-voice text.
   Strict prompt with examples ensures the LLM only phrases (does
   not invent content).
2. Wire up per-chat fact persistence: every assistant turn updates
   `chats/<chat_id>.pl`.
3. Build `runner.py`: end-to-end orchestrator (fact extract →
   Prolog → mediator → synthesizer → persist).
4. Add SSE streaming for the inner-workings panel.
5. Smoke test the full SEO conversation end-to-end.

**Deliverable**: `backend/app/prolog/runner.py` with a working CLI
that drives an entire conversation.

**Quality gate (must pass to proceed)**:

- **End-to-end SEO conversation** produces a response per turn that
  is recognizably PG-voiced and uses the deterministic mediator's
  question choice.
- **Citation discipline**: every recommendation in synthesizer
  output cites real axiom IDs from the KB (post-hoc validator
  passes).
- **Multi-turn coherence**: fact set persists; turn 3's response
  correctly uses facts asserted in turns 1 and 2.
- **Full turn latency**: < 30s for typical case, < 60s worst-case.

**Estimated effort**: 4-5 days, ~$5 in API costs for smoke tests.

## Phase 6 — Frontend `/prolog-test`

**Goal**: Build the user-facing consultation surface, including
side-by-side comparison with existing modes.

**Tasks**:

1. Create `web/app/prolog-test/page.tsx` based on the
   `/reason-test` structure but isolated.
2. Add a four-tab mode picker: `default` / `strict ⛨` / `apply ⚙` /
   `prolog λ`. Tabs route to the appropriate backend.
3. Build the inner-workings panel for prolog mode: facts asserted,
   query attempted, proof tree (collapsible), unproven subgoals,
   mediator decision, ranked question candidates.
4. Add side-by-side mode: same query goes to all four reasoners
   simultaneously; results render in a 4-column grid.
5. Build `web/app/prolog/page.tsx` (build-time control plane):
   shows current iteration status, CQ pass rate over time,
   predicate density over time, latest critic feedback, vocab
   browser.

**Deliverable**: Two working pages.

**Quality gate (must pass to proceed)**:

- **Same SEO conversation through all four modes** completes
  without errors.
- **Side-by-side view** correctly shows the differences in
  question phrasing per turn.
- **Build-time UI** correctly streams progress during a 20-iteration
  feedbacker run.
- **Inner-workings panel** for prolog mode renders the full proof
  tree with collapsible subtrees.

**Estimated effort**: 5-7 days, no API cost.

## Phase 7 — Blinded evaluation against current system

**Goal**: Empirically verify the new system meets the 90%-of-gold
claim and outperforms current modes on diagnostic questioning.

**Tasks**:

1. Curate 20 test conversations covering the three question
   categories from earlier research:
   - **Category A** (10): paraphrase of existing essay topics.
   - **Category B** (7): in-domain but not directly addressed
     (SEO, AI tools, etc.).
   - **Category C** (3): require novel inference (harder; both
     systems may fail).
2. Run every conversation through all four modes
   (default / strict / apply / prolog).
3. Recruit two blinded raters (or self-rate without knowing which
   mode produced which response). Rate each turn on:
   - Question quality (was the diagnostic question right?)
   - Answer quality (did it apply principles correctly?)
   - Citation discipline (does it cite real axioms?)
4. Aggregate per-category, per-mode scores.

**Deliverable**: Evaluation report comparing the four modes
across the three categories.

**Quality gate (defines success of the entire project)**:

- **Category A**: prolog mode wins ≥ 50% of turns vs default
  (proves rigor doesn't sacrifice quality on home turf).
- **Category B**: prolog mode wins ≥ 60% of turns on
  **question quality** specifically (this is the diagnostic-
  questioning win the architecture is designed for).
- **Category C**: prolog mode loses by ≤ 10% vs default (proves
  closed-world assumption doesn't tank novel-question
  performance).
- **Cost**: average per-turn cost ≤ 2× current default mode.

**Failure decision**: if Category B does not show the predicted
diagnostic-question advantage, the controlled-vocab + Prolog
architecture does not deliver its core value. Decision point on
whether to ship as a niche mode or roll back.

**Estimated effort**: 3-4 days plus rater time.

---

# Part V — Operational notes

## 13. Schema and data isolation

The new system must not touch any existing data. Concretely:

- New SQLite DB: `backend/data/prolog/vocab.db` for vocabulary,
  CQs, iteration logs, judge verdicts.
- New filesystem path: `backend/data/prolog/` for everything else.
- New backend package: `backend/app/prolog/`.
- New frontend routes: `/prolog` and `/prolog-test`.
- New FastAPI router: `/api/prolog/*`.
- **Existing DBs read-only**: the new system may read
  `backend/data/passages.sqlite` (to access raw essay text) and
  `backend/data/reason/graph.db` (for comparison purposes), but
  **must not write to either**.

## 14. Reusing the existing extraction infrastructure

Where it makes sense, the new system can reuse existing utilities:

- LLM client (`backend/app/agent/llm.py` or
  `backend/app/reason/consult/...`). Same Anthropic / OpenAI
  wrappers.
- Passage loading from `backend/data/passages.sqlite`.
- Embedding cache from `backend/data/embed_cache/`.

What is **not** reused:

- The existing extraction prompt (it allows free predicates; new
  one constrains).
- The existing refiner (different goal — refiner refines an
  existing graph, vocab feedbacker iterates the vocabulary itself).
- The seven-axis evaluation loop from v1 (`backend/app/losses/`).
  The new system uses only two metrics (CQ pass rate + predicate
  density) by deliberate design. The seven-axis machinery stays
  for the `/reason` system.

## 15. Decision points and exits

There are three decision points in the phase plan where the user
must explicitly choose whether to continue:

1. **End of Phase 0** — pilot fails after 3 vocab revisions: stop
   and reconsider the architecture.
2. **End of Phase 1** — held-out CQ pass rate plateaus below 60%:
   accept lower quality, expand source corpus, or shift to hybrid
   LLM-as-reasoner.
3. **End of Phase 7** — Category B does not show diagnostic-
   question advantage: ship as niche mode or roll back.

Document the decision and rationale in
`backend/data/prolog/decisions.md` at each point.

## 16. Estimated total cost and timeline

| Phase | Days | API cost |
|---|---|---|
| 0 — single-essay pilot | 1-2 | $5 |
| 1 — vocabulary feedbacker | 5-7 | $100 |
| 2 — full-corpus extraction | 3-5 | $50 |
| 3 — Prolog runtime core | 5-7 | $0 |
| 4 — deterministic mediator | 5-7 | $10 |
| 5 — synthesizer + state | 4-5 | $5 |
| 6 — frontend | 5-7 | $0 |
| 7 — blinded evaluation | 3-4 | $20 |
| **Total** | **31-44 days** | **~$190** |

This is realistic engineering time, not aspirational. Phases 0 and 1
are the high-risk-of-failure phases — both have explicit failure
decisions before committing the bulk of the work. Phases 3 through 6
are mechanical engineering once the vocabulary is right.

---

# Appendix A — Related docs

- `KG_EVALUATION_RUBRIC.md` — the 5-metric rubric for the existing KG.
  Run it for any comparison against the current `/reason` or `/agent`
  outputs.
- `EXTRACTION_AND_REFINER_STATE.md` — current state of the `/reason`
  pipeline. Read before auditing.
- `AGENT_SYSTEM_DESIGN.md` — design of the `/agent` multi-agent
  extractor. Read before auditing.
- `LEAN_REFINER_EXTENSION.md` — proposed lean refiner extension
  (separate workstream).

# Appendix B — Glossary

- **CQ (Competency Question)** — a hand-crafted question used to
  test whether the vocabulary supports answering real founder
  questions. Pass/fail is structural: did Prolog find a proof?
- **Predicate density** — `axiom_uses / unique_predicates`. Measures
  how well predicates are reused across axioms. Today's old KG is at
  ~0.28; healthy target is ≥ 3.0.
- **Horn clause** — a Prolog rule of the form `head :- body1, body2.`
  The subset of FOL that Prolog can execute natively.
- **Working memory** — per-chat fact set; persists across turns so
  Prolog can re-derive with accumulating context.
- **Counterfactual branching** — when a decisive fact is unknown but
  the user asks hypothetically, present both branches with the
  gating fact called out.
- **Information gain** — composite score combining axiom coverage,
  decision criticality, and hierarchical depth. Used to rank which
  unproven predicate to ask about first.
