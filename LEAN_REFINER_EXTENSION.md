# Lean alternative — cross-essay linker pass added to existing refiner

This is the **backup plan**. It is NOT the chosen direction — we are
building the multi-agent system at `/agent` (see `AGENT_SYSTEM_DESIGN.md`).

This document captures the lean alternative in enough detail that we
can fall back to it cleanly if the multi-agent build stalls, blows
budget, or shows poor ROI in early phases.

Author this doc was written from: 2026-05-12.

---

## What it is

A single new step appended to the existing `/reason/refiner.py`
post-extraction loop. The step operates on the **already-extracted
axioms of the most recent essay** and asks the LLM to propose
cross-essay edges connecting them to the rest of the graph.

That's it. No new endpoint, no new database tables, no new agents,
no new UI pages. The intervention lives entirely inside the current
refiner with one new prompt block, one new candidate-generation
helper, and one new accept/reject criterion.

---

## What it is NOT

- It is **not** a multi-agent system. There's still one LLM doing one
  pass.
- It does **not** add focused tension creation (no Adjudicator role).
- It does **not** have an Auditor / metric-enforcement loop. The
  refiner stops when its existing budget is exhausted regardless of
  whether Synthesis Density actually improved.
- It does **not** address the essay-island problem in the Synthesis
  Density target sense (we'd expect ~50%, not ≥70%).
- It does **not** introduce per-axiom traceability beyond what the
  current refiner's audit log already captures.

---

## The intervention (1 new prompt block)

After the existing refiner's per-essay analysis, inject a new block
into the user prompt:

```
CROSS-ESSAY LINKING DUTY

For each NEW axiom from this essay (listed below), evaluate up to 15
candidate axioms drawn from OTHER essays and propose edges where a
real structural relationship exists.

Candidates are pre-filtered to:
- top-15 cosine similarity on `natural` text
- max 5 candidates per essay (no single-essay flood)
- excludes axioms already linked to a same-essay axiom of this group

For each candidate that is a real match, propose an edge with:
- type: refines | supports | implies | equivalent | overrides | contradicts
- natural: 1-sentence justification
- evidence_quotes: substring from each axiom's verbatim that supports the edge

If a candidate is NOT a match, you do not need to mention it.

Reject candidates whose only relationship is "both about startups." A
real relationship is something like:
- one axiom's prescription is sharpened by the other (refines)
- one axiom's premise is established by the other (implies)
- one axiom is the same claim in different vocabulary (equivalent)
- one axiom's exception is articulated by the other (overrides)
- the two axioms point in opposite directions about the same situation (contradicts)
```

The candidate-generation helper computes the top-15 cosine
neighbours from other essays for each new axiom (using the existing
`embeddings.py` infrastructure) and dumps them into the prompt.

---

## Implementation sketch

### File touches (5 small changes)

1. `backend/app/reason/refiner.py`
   - Add `_build_cross_essay_candidates(new_axioms, all_axioms, k=15)`:
     compute top-k cross-essay candidates per axiom (cosine; cap per
     essay).
   - Add a new prompt block via `_build_cross_essay_block(new_axioms,
     candidates)` injected into `_build_user_prompt`.
   - Bump `MAX_STEPS` budget by ~10 to absorb the additional work.
2. `backend/app/reason/extractor.py` (apply_action)
   - No change. The existing `add_edge` action handles the new edges.
   - The existing edge invariants apply (reference integrity, edge type
     enum, no duplicate same-type edge between same axioms).
3. Add a new diagnostic to `LIVE GRAPH STATS`:
   - `synthesis_density` (% axioms with ≥1 cross-essay edge).
   - The diagnostic warns if density < 50% after a refine pass on a
     graph with ≥3 essays.
4. `EXTRACTION_AND_REFINER_STATE.md`
   - Document the new prompt block in "Refiner prompt blocks (v6)".
   - Add Synthesis Density to the headline metrics table.
5. No DB schema changes. No new endpoints. No new UI surface (the new
   edges show up in the existing graph viz automatically).

### Estimated effort

| step | hours |
|---|---|
| candidate-generation helper | 2 |
| prompt block authoring + iteration | 4 |
| diagnostic block | 1 |
| testing on one essay | 4 |
| testing on full corpus + tuning | 8 |
| docs update | 1 |
| **total** | **~20 hours / 1 calendar week** |

Roughly 30% of the multi-agent build's effort.

---

## Expected gains

| metric | current | lean ext | multi-agent |
|---|---|---|---|
| Paragraph Coverage | 1.000 | 1.000 | 1.000 |
| Verbatim Diversity | within tol | within tol | within tol |
| Synthesis Density | 23% | **~50%** | **≥70%** |
| Tension Coverage | low | small uplift | **≥80%** |
| Reasoning Quality (composite) | unknown | medium gain | **large gain** |

The honest assessment: the lean extension closes ~60% of the gap on
Synthesis Density but very little on Tension Coverage (because there's
no focused tension-creation work). If the user's primary complaint is
"the system can't connect axioms across essays," the lean version
addresses 60% of that. If the complaint is "the system doesn't ask
the right questions," the lean version helps less because it doesn't
enrich `overrides` / `contradicts` edges.

---

## When to use this fallback

Trigger any of:

1. Multi-agent build stalls in Phase 1-3 (toolkit / coordinator / Reader)
   with hard blockers we can't unblock in 2 days.
2. Multi-agent build completes Phase 4 (Linker) and Synthesis Density
   gain is < 30 percentage points on the rebalance pass — meaning the
   architecture pays off less than predicted, in which case the lean
   version's 60% gain at 30% cost is a better deal.
3. Cost budget for the multi-agent build is rejected.
4. We need to ship something to demo before the multi-agent build is
   ready.

If none of these triggers fire, the multi-agent build is the chosen
direction and this fallback stays on the shelf.

---

## How to test it (if we ever build it)

Same evaluation methodology as `KG_EVALUATION_RUBRIC.md`:

1. Snapshot the current graph (call it `pre_lean`).
2. Run the extended refiner on the most recent essay (or in
   "rebalance" mode against the whole corpus).
3. Measure all 5 metrics. Compare to `pre_lean`.
4. Run the auto-probe set (Reasoning Quality coverage).
5. Compare to a parallel multi-agent run on the same starting state
   if available.

Pass criteria:
- Synthesis Density ≥ 50%
- No regression on Paragraph Coverage or Verbatim Diversity
- Reasoning Quality composite ≥ 0.65 (lower bar than the multi-agent
  target of 0.80, reflecting the lean version's narrower scope)

---

## Cross-references

- Chosen direction: `AGENT_SYSTEM_DESIGN.md` (multi-agent system)
- Evaluation rubric: `KG_EVALUATION_RUBRIC.md`
- Current refiner being extended: `backend/app/reason/refiner.py`
- Current state doc: `EXTRACTION_AND_REFINER_STATE.md`
