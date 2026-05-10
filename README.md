# paul-kg

A KG-trainer for Paul Graham's 229 essays.

This builds and iteratively trains a typed knowledge graph (principles + conditions + exceptions + tensions + verbatim anchors) over PG's essays, scored on a seven-axis composite loss with **application** as the headline. Each iteration: extract → score → critic → update (KG + extraction prompt + predicate vocabulary) → validate on held-out → promote or revert.

## Architecture

- **L1 — Passages**: SQLite (apsw) + FTS5 + `sqlite-vec` (OpenAI text-embedding-3-large).
- **L2 — Principle KG**: Kuzu (embedded, Cypher). Each principle has a natural-language description AND a formal logical encoding over a closed predicate vocabulary.
- **L3 — agent loop**: not part of this app. This app builds the L2 artifact.
- **Solvers**: `clingo` (ASP / defeasible logic), `z3` (SMT consistency).
- **Loss axes**: faithfulness, coverage, compression, consistency, logsound, application, invariance.
- **Backend**: FastAPI sidecar, streams structured logs over SSE.
- **Frontend**: Next.js, manual step-through iteration runner with live log feed.

## Setup

1. Backend
   ```bash
   cd backend
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   cp .env.example .env
   # fill in ANTHROPIC_API_KEY and OPENAI_API_KEY
   ./run.sh   # serves on :8000
   ```

2. Frontend
   ```bash
   cd web
   npm install
   npm run dev   # serves on :3000, proxies /api/* to :8000
   ```

3. Open http://localhost:3000
   - Click **Ingest 229 essays** (one-time, ~5 min for embeddings).
   - Click **Run iteration 0**. Watch the log pane.
   - Repeat. The system promotes when application score improves; reverts otherwise.

## Files

```
backend/
  app/
    main.py              FastAPI routes
    ingest.py            essay → paragraph chunks
    schema.py            KG schema, seed predicate vocab, seed extraction prompt
    extractor.py         Claude extraction → KG merge
    critic.py            critic → local edits + global prompt/vocab updates
    loop.py              extract → score → critic → update → promote/revert
    state.py             persisted iteration state
    logbus.py            SSE log bus
    llm.py               Anthropic client
    embeddings.py        OpenAI client
    storage/
      passages.py        SQLite + FTS5 + sqlite-vec
      kg.py              Kuzu wrapper
    solvers/
      asp.py             clingo
      smt.py             z3
    losses/
      faithfulness.py    NLI judge over anchors
      coverage.py        % paragraphs anchored
      compression.py     held-out paragraph regeneration vs KG
      consistency.py     Z3 unsat detection + schema invariants
      logsound.py        formal encodings parse/check
      application.py     held-out essay scenario reconstruction (HEADLINE)
      invariance.py      paraphrase + re-extract; jaccard over fingerprints
  data/
    passages.sqlite
    kg.kuzu/
    snapshots/           per-iteration KG snapshots for revert
    logs/                JSONL log persistence
    extraction_prompt.md (mutates each iteration via critic)
    predicate_vocab.json (mutates each iteration via critic)
    state.json
web/
  app/page.tsx           single-page dashboard with live logs
```
