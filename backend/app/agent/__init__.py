"""Multi-agent extraction, refinement, and interconnection system.

This package implements the system described in `AGENT_SYSTEM_DESIGN.md`
at the project root. It exists in parallel to `/reason` (which is the
existing extractor + refiner + concepts pipeline) — nothing in
`backend/app/reason/` is touched by this package.

Responsibilities:
- Extract axioms from new essays (READER agent)
- Connect new axioms to existing graph, especially across essays (LINKER)
- Find pattern-level cross-essay relationships (SYNTHESIZER)
- Resolve tensions and conflicts (ADJUDICATOR)
- Enforce structural-health metrics (AUDITOR)
- Pure-code orchestration: routing, invariants, stop conditions
  (COORDINATOR)
- Shared graph-walk toolkit so agents pull context on demand instead
  of having corpus dumps stuffed into prompts.

Critical invariants this package preserves (from the design doc):

1. Axiom and edge schemas are unchanged from /reason. We READ axioms
   and edges from the same SQLite tables (`axioms`, `edges`) that the
   /reason extractor and refiner write to. We never mutate them
   directly outside the existing apply layer.
2. Hard graph invariants (paragraph coverage, verbatim diversity,
   reference integrity) are enforced deterministically by the
   coordinator BEFORE any DB write. LLM judgement never overrides
   structural invariants.
3. Every action is auditable. Every proposal, validation pass/fail,
   and apply emits an event with `who / what / why`. Replay from the
   event log must reconstruct the exact graph state.
4. The consultation layer (`/reason-test`) is read-only from this
   package's perspective. Consultation enhancements that depend on the
   new graph live alongside under `/agent-test` (separate routes).

Module layout (subset filled in over phased build):
- `db.py`              session/action/event/ticket/snapshot tables
- `toolkit.py`         shared graph-walk + invariant-probe API
- `coordinator.py`     routing + invariant gate + apply pipeline
- `prompts.py`         system prompts for every agent role
- `reader.py`          (Phase 3) per-paragraph extractor
- `linker.py`          (Phase 4) per-axiom cross-essay integration
- `synthesizer.py`     (Phase 6) cluster-level pattern relator
- `adjudicator.py`     (Phase 6) tension-and-conflict resolver
- `auditor.py`         (Phase 5) structural-health enforcer
- `routes.py`          FastAPI surface at /api/agent
"""
