"""Consultation layer for /reason — the LLM-as-reasoner over the FOL graph.

The base graph (axioms + edges + predicates from extraction/refinement) is
the substrate. A consultation is a chat where the LLM walks that graph in
PG-voice first-person monologue, derives new theorems via named inference
rules, and answers the user's questions. Each chat owns its own theorem
layer; theorems live for the chat's lifetime and never write back to the
base graph.

Modules:
  db.py       - chat / message / theorem / event tables
  prompts.py  - reasoner system prompt + marker grammar reference
  parser.py   - extracts ">> ..." structured markers from LLM stream
  loop.py     - per-turn reasoning loop (retrieval + streaming + validation)
  routes.py   - FastAPI router mounted at /api/reason/consult
"""
