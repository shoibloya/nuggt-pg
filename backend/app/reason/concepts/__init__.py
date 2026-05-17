"""Concept layer over the FOL axiom graph.

A concept is a reusable IDEA PATTERN (not a topic) that groups multiple
axioms which fire in the same family of situations. Every concept must
be expressible as a complete pattern sentence (subject + verb +
qualifier expressing a regularity), and all its member axioms must be
useful retrievals for the same kind of query.

The concept layer wraps around the axiom layer — it never replaces it.
At consultation time the planner picks which concepts apply, the
axiom retriever pulls evidence inside those concepts, and the reasoner
(unchanged) derives theorems by composing axioms via R1-R10. Concepts
never appear in the answer text; they exist only to organise retrieval.

Modules:
  db.py          - concepts / memberships / concept_edges / concept_sessions
  clustering.py  - deterministic candidate-cluster generation (embeddings + graph)
  prompts.py     - the SINGLE curator prompt used by every mode
  curator.py     - the curator loop with bootstrap / incremental / rebalance scopes
  planner.py     - query-type detection + concept selection (consultation Stage 1)
  retriever.py   - concept-aware axiom retrieval (consultation Stage 2)
  routes.py      - FastAPI endpoints under /api/reason/concepts

Design invariant: bootstrap, incremental, and rebalance share the SAME
prompt and the SAME decision rules. They differ only in which axioms /
concepts the curator sees in any given call. This keeps quality
consistent over time as the corpus grows.
"""
