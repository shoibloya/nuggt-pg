# /agent — Multi-agent extraction, refinement, and interconnection system

This is the design and implementation plan for the new `/agent` endpoint
— a multi-agent system that builds and maintains the FOL knowledge graph
through specialised LLM roles with shared graph-walk tooling.

It exists in parallel to `/reason` (current monolithic extractor +
refiner) so the existing system stays untouched until we cut over.

The `/reason-test` consultation layer is **not** changed here — it stays
as the fuzzy-SAT reasoner that walks the graph and applies R1-R10. The
agent system's job is to ensure the graph is rich enough that the
reasoner can find what it needs (especially across essay boundaries).

Last updated: 2026-05-12 (initial design).

---

## Why this exists (problem statement)

The current extraction + refinement pipeline produces an **essay-islanded
graph**. Concrete evidence (live state at design time):

| signal | value |
|---|---|
| total approved edges | 1,058 |
| within-essay edges | 884 (83.6%) |
| cross-essay edges | 174 (16.4%) |
| `startupideas` axioms with ≥1 cross-essay edge | 37 / 161 (23%) |
| `startupideas` ↔ `ds` connection density | 27 / 13,846 = 0.195% |

Two reasoning lines that should obviously connect ("founder must be
member of target peer group" from `startupideas`; "early adopter peer
network required for organic initial market" from `ds`) have **zero**
direct edges and require a 2-hop path through unrelated hubs to
intersect. The same axiom-pair has been confirmed manually as a missed
`equivalent` or `refines` edge.

The structural cause is that today's pipeline processes essays
sequentially, refines within each essay, and never runs a corpus-wide
pass that asks "should this new axiom connect to existing axioms in
other essays?". The downstream symptoms — consultation-layer regressions
when adding new essays, retrieval bias toward whichever essay has the
most similar vocabulary, prescriptive axioms without their tension
partners — are all rooted in this single missing step.

A monolithic global refiner is not the answer at corpus scale: context
size grows quadratically with the corpus, LLM judgement degrades on
overlong contexts, and the per-decision audit trail collapses. The
right answer is **divide the work, not the context**.

---

## Design invariants (cannot be relaxed without explicit decision)

1. **Axiom and edge schemas do not change.** Same `predicate / natural
   / verbatim / strength / modality / scope / frame / extractor_reason`
   for axioms; same six edge types (`refines / supports / implies /
   equivalent / overrides / contradicts`). Adding a new field requires
   showing it gives drastic improvement and updating this doc.
2. **The consultation layer is unchanged.** `/reason-test` reads the
   same axiom + edge graph regardless of which extractor produced it.
   No agent prompt or output ever appears in the consultation prompt.
3. **No agent ever receives the full corpus.** Per-LLM-call context
   is bounded (target ≤ 5K tokens user prompt). Context expands via
   tool calls, never via prompt-stuffing.
4. **Every action is auditable.** Every proposal, validation, apply,
   reject, and merge emits an event with `who / what / why / which
   axioms / which edges`. Replay from event log must reconstruct the
   exact graph state at any point.
5. **Hard invariants are checked deterministically.** Paragraph
   coverage, verbatim diversity, axiom-id uniqueness, edge-type
   validity — coordinator validates before any DB write. LLM
   judgement is not trusted to enforce structural invariants.
6. **Test queries are never used to tune the system.** The
   Reasoning Quality metric (see KG_EVALUATION_RUBRIC.md) is
   observation-only during agent runs. Probes are auto-generated from
   the graph at evaluation time using a versioned sampler config that
   the agents never see; spot-check probes (human-authored, also
   observation-only) are likewise off-limits to agents.

---

## The architecture (one picture)

```
                         ┌───────────────┐
                         │ COORDINATOR   │  (no LLM, pure code)
                         │ routing +     │  enforces invariants
                         │ invariant gate│  manages action queue
                         │ + audit log   │  decides when to STOP
                         └───────┬───────┘
                                 │
            ┌────────┬───────────┼───────────┬────────┐
            │        │           │           │        │
        ┌───▼──┐  ┌──▼───┐  ┌────▼──────┐ ┌──▼──────┐ ┌▼────────┐
        │READER│  │LINKER│  │SYNTHESIZER│ │ADJUDIC. │ │AUDITOR  │
        │      │  │      │  │           │ │         │ │         │
        │1 par │  │1 ax  │  │1 cluster  │ │1 conflict│ │stats +  │
        │raw   │  │struct│  │of new ax  │ │tension  │ │tickets  │
        │claims│  │ural  │  │against    │ │resolution│ │         │
        │      │  │integr│  │whole graph│ │         │ │         │
        └──────┘  └──────┘  └───────────┘ └─────────┘ └─────────┘
            │        │           │           │           │
            └────────┴───────────┴───────────┴───────────┘
                                 │
                       ┌─────────▼──────────┐
                       │  GRAPH-WALK TOOLKIT │
                       │  (shared API,       │
                       │   per-call context) │
                       └─────────┬──────────┘
                                 │
                       ┌─────────▼──────────┐
                       │  AXIOM-EDGE GRAPH   │
                       │  (SQLite, same      │
                       │   schema as today)  │
                       └────────────────────┘
```

---

## The five agents

Every agent is a single LLM role with: a fixed system prompt (the
"contract"), a per-turn user prompt (the "ticket"), a subset of the
graph-walk toolkit, and an output schema validated by the coordinator
before anything writes to the DB.

### 1. READER — atomic claim extractor

**Role:** the closest analog to today's `extractor.py`. Reads ONE
paragraph and proposes axiom additions.

**Sees per turn:** the paragraph text + essay title + 1-paragraph essay
summary (for framing). **No graph context.** This is deliberate: pre-
seeding the Reader with existing vocabulary biases new axioms toward
familiar predicates and away from the genuinely new claim.

**Tools used:** none (pure extraction).

**Output:** axiom proposals with full schema fields.

**Contract guarantees:**
- every proposed axiom anchored to a verbatim substring of the paragraph
- axiom is one atomic claim (no compound conjunctions)
- predicate is in `snake_case`
- strength / modality / scope / frame chosen from fixed enums

**Why isolated:** structural integration is the Linker's job, not the
Reader's. Mixing the two produces axioms warped to fit existing
vocabulary instead of saying what the paragraph actually says.

---

### 2. LINKER — structural integrator (highest-impact new agent)

**Role:** for ONE freshly proposed axiom, find its place in the graph.
Proposes within-essay AND cross-essay edges.

**Sees per turn:** the new axiom + a small set of candidate neighbours
(typically 10-20 axioms) fetched via tool calls.

**Tools used:**
- `semantic_neighbors(axiom.natural, k=15)` → cosine top-15 from whole corpus
- `predicate_neighbors(axiom.predicate, k=8)` → vocab-cluster matches
- `graph_neighbors(seed_id, edge_types, depth=1)` → BFS from highest-cosine seed
- `find_tensions_for(seed_id)` → existing override partners of nearby axioms
- `propose_edge(...)` → emit one edge proposal

**Per-turn budget:** 1 axiom = ≤ 5 tool calls = ≤ 25 candidate axioms inspected.

**Output schema:**
```json
{
  "axiom_id": "A_xxx",
  "edges_proposed": [
    {
      "from_axiom_id": "A_xxx",
      "to_axiom_id": "A_yyy",
      "type": "refines | supports | implies | equivalent | overrides | contradicts",
      "natural": "1-sentence justification of the edge",
      "evidence_quotes": ["substring from from-axiom verbatim", "substring from to-axiom verbatim"],
      "cross_essay": true|false
    }
  ],
  "no_link_reason": "if edges_proposed is empty, justify why no neighbour was a real match"
}
```

**Why this agent matters most:** the absence of a Linker pass over the
corpus is the root cause of essay-islanding. Every new axiom getting a
forced structural-integration check is the structural fix.

---

### 3. SYNTHESIZER — pattern-level cross-essay relator

**Role:** the Linker thinks "this one axiom"; the Synthesizer thinks
"this pattern." It looks at CLUSTERS of axioms (typically 3-7 axioms
that share a regularity) and asks "what cross-essay relationships does
this whole pattern have?"

**Sees per turn:** a cluster of new axioms (deterministic clustering by
the coordinator) + a small set of structurally-similar axioms drawn from
*other essays*, retrieved by the cluster's pattern signature rather than
single-axiom cosine.

**Tools used:**
- `cluster_pattern_summary(axiom_ids)` → 1-sentence pattern summary
- `essay_axioms(essay_slug, criterion="importance", n=15)` → top axioms from candidate essays
- `semantic_neighbors(pattern_summary, k=20)`
- `propose_edge(...)`

**Output schema:** same as Linker, but typically proposes more abstract
edges (`equivalent` between patterns expressed differently in two essays;
`refines` where one essay's specific case sharpens another essay's
general statement).

**Why separate from Linker:** Linker matches on surface vocabulary.
Synthesizer matches on abstract regularity. Different prompt frames,
different success cases. Combining them produces the loose pattern-
matching that today's refiner has been criticized for.

---

### 4. ADJUDICATOR — tension and conflict resolver

**Role:** when the Linker or Synthesizer surfaces a near-equivalent pair,
or when two axioms have a tension that could be `overrides`, `contradicts`,
or `refines` — decide. Produce high-quality `overrides` and `contradicts`
edges (the ones today's graph is starved of).

**Sees per turn:** ONE conflict at a time. The two axioms in question +
their full verbatim quotes + their existing edges + the tension proposal.

**Tools used:**
- `get_axiom_verbatim(id)` → full paragraph context
- `find_tensions_for(id)` → existing override structure around each
- `propose_edge(...)`
- `propose_modify_axiom(id, changes, reason)` → for clarification merges
- `propose_merge_axioms(ids, target_id, reason)` → only when truly identical

**Output schema:** one of:
```json
{ "decision": "merge", "target_id": "...", "loser_id": "...", "reason": "..." }
{ "decision": "overrides", "from_id": "...", "to_id": "...", "natural": "...", "evidence_quotes": [...] }
{ "decision": "contradicts", "from_id": "...", "to_id": "...", "natural": "...", "evidence_quotes": [...] }
{ "decision": "refines_with_qualification", "from_id": "...", "to_id": "...", "natural": "...", "evidence_quotes": [...] }
{ "decision": "leave_separate", "reason": "why neither merge nor tension applies" }
```

**Why separate:** tension resolution requires reading both axioms in full,
checking their verbatim contexts, and making a high-confidence judgement.
Mixing this with edge-volume work produces low-quality overrides. Isolating
it gives this work the prompt budget it deserves.

---

### 5. AUDITOR — structural-health enforcer (mostly deterministic, minimal LLM)

**Role:** after every batch of agent actions, runs structural-health
checks and generates work tickets for the Coordinator to route.

**Sees:** aggregate corpus statistics + targeted samples (e.g., 5 of the
prescriptive-without-tension axioms, 5 of the island-confined axioms).

**Tools used:**
- `corpus_stats()` → all 5 KG metrics (see KG_EVALUATION_RUBRIC.md)
- `cross_essay_edge_matrix()` → essay-pair edge density grid
- `prescriptive_tension_map()` → which prescriptive axioms have / lack tensions
- `centrality_analysis()` → which axioms are isolated, which are over-central
- `predicate_concentration()` → vocab fragmentation diagnostic
- LLM call (one per Auditor pass) to interpret the stats and generate
  human-readable work tickets

**Output:** a list of work tickets, e.g.
```json
[
  {"agent": "linker", "axiom_id": "A_xxx", "reason": "island-confined: 0 cross-essay edges"},
  {"agent": "synthesizer", "cluster": ["A_aaa", "A_bbb", "A_ccc"], "reason": "pattern likely connects to <essay>"},
  {"agent": "adjudicator", "pair": ["A_xxx", "A_yyy"], "reason": "prescriptive without tension partner; nearby contradiction candidate"}
]
```

**Stop condition the Auditor enforces:** a refinement pass is COMPLETE
when:
- Paragraph Coverage holds (invariant)
- Verbatim Diversity holds within 10% (invariant)
- Synthesis Density ≥ target OR no further actions improve it
- Tension Coverage ≥ target OR no further actions improve it
- Auditor's last 3 passes generated no new work tickets

**Why this agent exists:** without an enforcement loop, every other agent
is just producing actions optimistically. The Auditor is the metric-
enforcement mechanism. It's the answer to "when is the graph done?"

---

## The coordinator (no LLM, pure code)

Three responsibilities:

### 1. Routing
- New paragraphs → Reader
- New axiom proposals from Reader → Linker
- Axiom clusters (every N new axioms, deterministically clustered) → Synthesizer
- Conflicts surfaced by Linker/Synthesizer (e.g., "this edge contradicts an existing one"; "these two axioms are 0.95 cosine") → Adjudicator
- End of batch (every K actions, configurable) → Auditor
- Auditor work tickets → routed back to the appropriate agent

### 2. Invariant guards (run before any DB write)
- Schema validation: axiom/edge fields, enum values, ID format
- Verbatim anchoring: proposed verbatim must be exact substring of paragraph
- Reference integrity: edge endpoints must exist as approved axioms
- Paragraph Coverage probe: would this action drop coverage? if yes, reject
- Verbatim Diversity probe: would this drop diversity > 10%? if yes, reject
- Cycle prevention: edges that create dependency cycles in `refines/implies` are rejected (warn + skip)

A rejected action is logged as an event (`action_rejected`) with the
violated invariant and the agent's original payload. The agent can
re-propose if its next call addresses the rejection reason.

### 3. Stop conditions
- Per-pass budget exhausted (LLM calls / wall time / cost)
- Auditor reports clean (all metrics ≥ target, no pending tickets)
- Recoverable error budget exhausted (3 consecutive parse errors per agent type → halt that agent type only)

The coordinator NEVER lets the system loop on duplicate work (the bridge-
queue spam from the previous concept curator). Each ticket has a unique
ID; processed tickets cannot be re-queued unless explicitly re-opened by
the Auditor with a different reason.

---

## The graph-walk toolkit (the heart of "context on demand")

All agents share a single API. Per-call payloads are small; agents pull
only what they need, never receive a corpus dump.

### Read-only operations

```python
get_axiom(axiom_id: str) -> dict
get_edge(edge_id: str) -> dict
semantic_neighbors(text: str, k: int = 20,
                    essay_filter: list[str] | None = None) -> list[dict]
                    # → [{id, natural, predicate, essay_slug, cosine}, ...]
predicate_neighbors(predicate: str, k: int = 10) -> list[dict]
graph_neighbors(axiom_id: str,
                 edge_types: list[str] | None = None,
                 depth: int = 1, limit: int = 15) -> list[dict]
                 # → [{axiom: ..., via_edge: {type, id}, hops: 1|2}, ...]
find_tensions_for(axiom_id: str) -> list[dict]
                 # → existing overrides/contradicts partners
essay_axioms(essay_slug: str,
              criterion: str = "importance",  # or "centrality" / "recent"
              n: int = 20) -> list[dict]
cross_essay_edge_density(essay_a: str, essay_b: str) -> float
get_paragraph_for_axiom(axiom_id: str) -> str
                 # → full paragraph the verbatim came from
```

### Invariant probes (deterministic, free)

```python
paragraph_coverage() -> {"covered": int, "total": int, "fraction": float}
verbatim_diversity() -> {"distinct_verbatims": int, "n_axioms": int, "ratio": float}
synthesis_density() -> {"axioms_with_cross_essay_edge": int, "n_axioms": int, "fraction": float}
tension_coverage() -> {"prescriptive_with_tension": int, "n_prescriptive": int, "fraction": float}
```

### Propose operations (queued, validated, then applied)

```python
propose_axiom(predicate, natural, verbatim, paragraph_idx, essay_slug,
              strength, modality, scope, frame, extractor_reason) -> str
propose_edge(from_axiom_id, to_axiom_id, type, natural,
             evidence_quotes, edge_strength="usual") -> str
propose_modify_axiom(axiom_id, changes: dict, reason: str) -> str
propose_modify_edge(edge_id, changes: dict, reason: str) -> str
propose_merge_axioms(loser_id, winner_id, reason: str) -> str
propose_delete_edge(edge_id, reason: str) -> str
```

Each propose-call returns an `action_id`. The Coordinator runs
invariants; if all pass, it calls `apply_action(action_id)`. If any
fail, it emits `action_rejected` with the violated invariant.

### Tool-call accounting

Every tool call is logged in the action's events with:
- which agent made the call
- arguments
- result size (number of records returned)
- elapsed ms

This makes per-axiom or per-essay extraction cost auditable down to the
individual graph-read operation.

---

## Workflow A — extracting + integrating ONE new essay

```
Input: essay text + slug + title.

Step 1 — Coordinator: split essay into paragraphs.

Step 2 — Reader (parallel-safe, one LLM call per paragraph):
   for each paragraph:
       Reader → propose_axiom(...) ×N
       Coordinator validates schema + verbatim anchoring + dedup against
       this same essay's existing axioms; queues approved adds.

Step 3 — Coordinator: commit Reader's approved axioms with
         status = "approved" (same as today's extractor).

Step 4 — Linker (one LLM call per new axiom, parallel-safe):
   for each newly approved axiom:
       Linker → tools: semantic_neighbors, predicate_neighbors,
                       graph_neighbors, find_tensions_for
              → propose_edge(...) ×K (typically 1-3)
       Coordinator validates each edge (reference integrity, no
       duplicate of existing edge, edge type allowed).

Step 5 — Coordinator: cluster new axioms by pattern (deterministic
         clustering using embeddings, target cluster size 3-7).

Step 6 — Synthesizer (one LLM call per cluster):
   for each cluster:
       Synthesizer → tools: cluster_pattern_summary, semantic_neighbors,
                            essay_axioms (other essays)
                   → propose_edge(...) ×K (cross-essay focus)

Step 7 — Coordinator routes any conflicts (near-equivalent pairs found
         by Linker/Synthesizer) → Adjudicator → resolution actions.

Step 8 — Auditor: full structural-health pass.
         If metrics within target AND no work tickets → DONE.
         Otherwise → tickets routed back to step 4 / 6 / 7.

Step 9 — Repeat 4-8 until Auditor signs off OR budget exhausted.

Step 10 — Coordinator emits session_done with full summary:
          - LLM calls per agent
          - actions applied / rejected per agent
          - all 5 metrics before / after
          - any open work tickets at termination
          - snapshot id of the new state
```

**Estimated LLM calls per essay** (M = approved axioms):
- Reader: M
- Linker: M
- Synthesizer: ~M / 5
- Adjudicator: ~M / 30
- Auditor: ~3 cycles × 1 call = 3
- **Total: ~2.4M calls**

For a 60-axiom essay: ~145 calls. Each call is small (≤5K tokens), so
cost stays bounded and per-action latency is acceptable.

---

## Workflow B — corpus-wide re-interconnection (no new essay)

This is the pass that fixes the current essay-islanded graph without
re-extracting anything.

```
Step 1 — Auditor runs first, identifies deficits:
         - which essays are island-confined?
         - which prescriptive axioms have no tension partners?
         - which axiom-clusters have low edge density?
         - which axiom pairs across essays are >0.85 cosine but unconnected?

Step 2 — Coordinator queues work tickets, ordered by impact:
         - "scan A_xxx (island-confined startupideas axiom) against rest of corpus"
         - "find tension partner for A_yyy (prescriptive, no overrides/contradicts)"
         - "evaluate pair A_aaa ↔ A_bbb (high-cosine, no edge)"

Step 3 — Linker / Synthesizer / Adjudicator burn down the queue.
         Each ticket → one LLM call.

Step 4 — Auditor re-runs after every batch of 20 actions.
         If metrics improved AND new tickets generated → repeat step 3.
         If metrics improved AND no new tickets → DONE.
         If metrics did NOT improve over 2 consecutive batches → DONE
         (further work has marginal returns).

Step 5 — Coordinator emits session_done with all 5 metrics before/after
         and a list of "deficits remaining" the Auditor flagged but
         couldn't close.
```

**Estimated LLM calls per pass** (current 412-axiom corpus): ~200-400
Linker/Synthesizer/Adjudicator calls + ~5 Auditor cycles. This is
comparable to today's concept-curator runs but the work is structurally
focused on graph improvement rather than concept catalogue maintenance.

---

## Storage schema additions

The agent system reuses the existing `axioms` and `edges` tables
unchanged (per the schema invariant). New tables:

### `agent_sessions`
```sql
CREATE TABLE agent_sessions (
  id TEXT PRIMARY KEY,                    -- "asess_<uuid8>"
  mode TEXT NOT NULL,                     -- "extract_essay" | "rebalance" | "targeted"
  scope_json TEXT NOT NULL,               -- {"essay_slug": "...", "tickets": [...]}
  status TEXT NOT NULL,                   -- "running" | "paused" | "done" | "stopped" | "error"
  approval_mode TEXT NOT NULL,            -- "auto" | "manual"
  step_budget INTEGER NOT NULL DEFAULT 0, -- 0 = no limit
  step_count INTEGER NOT NULL DEFAULT 0,
  llm_call_count INTEGER NOT NULL DEFAULT 0,
  llm_cost_usd_cents INTEGER NOT NULL DEFAULT 0,
  metrics_pre_json TEXT,                  -- 5-metric snapshot at session start
  metrics_post_json TEXT,                 -- 5-metric snapshot at session end
  started_at REAL NOT NULL,
  finished_at REAL,
  notes TEXT
);
```

### `agent_actions`
```sql
CREATE TABLE agent_actions (
  id TEXT PRIMARY KEY,                    -- "aact_<uuid8>"
  session_id TEXT NOT NULL,
  agent_role TEXT NOT NULL,               -- "reader" | "linker" | "synthesizer" | "adjudicator" | "auditor"
  ticket_id TEXT,                         -- if this action came from a routed ticket
  type TEXT NOT NULL,                     -- "propose_axiom" | "propose_edge" | "propose_modify_axiom" | ...
  payload_json TEXT NOT NULL,
  reason TEXT NOT NULL,                   -- agent's stated reason (≤ 500 chars)
  status TEXT NOT NULL,                   -- "pending" | "applied" | "rejected" | "auto_applied"
  rejection_invariant TEXT,               -- which invariant fired, if rejected
  decision TEXT,                          -- "auto" | "manual_approve" | "manual_reject" | "invariant"
  decided_by TEXT,                        -- "coordinator" | "<user>"
  applied_axiom_id TEXT,                  -- for propose_axiom: the resulting axiom id
  applied_edge_id TEXT,                   -- for propose_edge: the resulting edge id
  llm_call_count INTEGER NOT NULL DEFAULT 1,
  llm_cost_usd_cents INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  resolved_at REAL,
  notes TEXT
);
```

### `agent_events`
```sql
CREATE TABLE agent_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  type TEXT NOT NULL,                     -- "session_started" | "action_proposed" | "action_applied" |
                                           -- "action_rejected" | "tool_call" | "auditor_report" |
                                           -- "ticket_routed" | "session_done" | ...
  payload_json TEXT NOT NULL,
  agent_role TEXT,
  action_id TEXT,
  ticket_id TEXT,
  created_at REAL NOT NULL
);

CREATE INDEX idx_agent_events_session ON agent_events(session_id, id);
```

### `agent_tickets`
```sql
CREATE TABLE agent_tickets (
  id TEXT PRIMARY KEY,                    -- "atick_<uuid8>"
  session_id TEXT NOT NULL,
  origin TEXT NOT NULL,                   -- "auditor" | "agent_conflict" | "user_request"
  target_agent TEXT NOT NULL,             -- "linker" | "synthesizer" | "adjudicator"
  payload_json TEXT NOT NULL,             -- the work spec (e.g. {"axiom_id": "...", "reason": "..."})
  status TEXT NOT NULL,                   -- "pending" | "in_progress" | "resolved" | "abandoned"
  resolved_action_id TEXT,                -- which action closed this ticket
  created_at REAL NOT NULL,
  resolved_at REAL
);
```

### `agent_snapshots`
A snapshot is a checkpoint of `axioms + edges + predicates` at a moment
in time, taggable by user. The agent system writes a snapshot at:
- start of every session (`*_pre`)
- end of every session (`*_post`)
- on user-explicit save

```sql
CREATE TABLE agent_snapshots (
  id TEXT PRIMARY KEY,                    -- "asnap_<uuid8>"
  session_id TEXT,
  trigger TEXT NOT NULL,                  -- "session_pre" | "session_post" | "user_star" | "milestone"
  label TEXT,                             -- user-supplied label (optional)
  starred BOOLEAN NOT NULL DEFAULT 0,
  axioms_json TEXT NOT NULL,              -- full axioms snapshot
  edges_json TEXT NOT NULL,               -- full edges snapshot
  predicates_json TEXT NOT NULL,
  metrics_json TEXT NOT NULL,             -- 5-metric snapshot at this point
  created_at REAL NOT NULL,
  notes TEXT
);
```

Snapshots are restorable in O(seconds) via a single SQL `DELETE +
INSERT` block executed inside a transaction (mirrors today's
`/reason` snapshot/restore behaviour).

---

## Traceability features (built in, not bolted on)

### Per-action trace
For any action ID, the system can answer:
- which agent proposed it
- which ticket (if any) prompted it
- which session it was part of
- which tool calls preceded it (with their results)
- the agent's stated reason
- which invariant rejected it (if rejected) or which axiom/edge it created
- LLM call count + cost

```python
trace_action(action_id) -> {
  "session": {...},
  "ticket": {...} | None,
  "agent": "linker",
  "tool_calls": [{tool, args, result_size, ms}, ...],
  "proposal": {...},
  "validation": {"invariants_passed": [...], "invariants_failed": [...]},
  "outcome": "applied" | "rejected",
  "resulting_objects": {"axiom_id": "...", "edge_id": "..."},
  "cost": {"llm_calls": 1, "usd_cents": 0.4}
}
```

### Per-axiom trace
For any axiom ID, the system can answer:
- which session created it
- which agent proposed it (always Reader for net-new; Synthesizer/Adjudicator for merges)
- which paragraph it came from (full text)
- every modification ever made to it (with timestamp + agent + reason)
- every edge ever proposed touching it (applied + rejected)

```python
trace_axiom(axiom_id) -> {
  "axiom": {...},
  "creation": {session_id, action_id, agent, paragraph_text, timestamp},
  "modifications": [{action_id, agent, changes, reason, timestamp}, ...],
  "edges_history": {applied: [...], rejected: [...]},
  "current_status": "approved" | "superseded" | "merged_into:<id>"
}
```

### Per-session trace
- 5-metric snapshot pre + post
- action breakdown by agent + status
- LLM call breakdown by agent + cost
- snapshot IDs at start + end
- list of unresolved tickets at termination
- replay capability: `replay_session(session_id, target_state="post")`
  reconstructs the exact graph state by re-applying actions in order
  from the start-snapshot.

### Snapshot management UI
- `/agent` UI must list all snapshots with: id, label, session, trigger,
  metrics summary, created_at, starred flag
- One-click restore (with confirmation modal showing diff)
- One-click star/unstar
- Diff between any two snapshots: axioms added/removed, edges added/
  removed, predicate-vocabulary changes

### Live event stream
The agent system streams events via SSE during a running session
(mirrors today's curator stream). UI shows:
- which agent is currently active
- what ticket they're processing
- their thought stream (if the LLM is producing thinking)
- proposed action + invariant validation result
- live update of all 5 metrics

This is critical for catching pathological behaviour early (e.g.,
Linker repeatedly proposing edges that all get rejected by an
invariant — same as the duplicate-edge spam we caught in the curator).

---

## API surface (`/api/agent`)

### Sessions
```
POST   /api/agent/sessions/start
       body: {mode, scope, approval_mode, step_budget, label?}
       → {session_id, snapshot_pre_id}

GET    /api/agent/sessions
       query: ?mode=&status=&limit=
       → [session, ...]

GET    /api/agent/sessions/{session_id}
       → full session with metrics_pre / metrics_post

GET    /api/agent/sessions/{session_id}/stream
       → SSE event stream (live)

GET    /api/agent/sessions/{session_id}/events
       query: ?after_id=&types=
       → [event, ...]

POST   /api/agent/sessions/{session_id}/pause
POST   /api/agent/sessions/{session_id}/resume
POST   /api/agent/sessions/{session_id}/stop
```

### Actions
```
GET    /api/agent/actions
       query: ?session_id=&status=&agent_role=&type=
       → [action, ...]

GET    /api/agent/actions/{action_id}
       → full action record

GET    /api/agent/actions/{action_id}/trace
       → trace_action(action_id) result (see above)

POST   /api/agent/actions/{action_id}/approve     # manual mode
POST   /api/agent/actions/{action_id}/reject      # manual mode
POST   /api/agent/actions/{action_id}/modify      # manual mode
```

### Tickets
```
GET    /api/agent/tickets
       query: ?session_id=&status=&target_agent=
       → [ticket, ...]
```

### Snapshots
```
GET    /api/agent/snapshots
       query: ?starred=&limit=
       → [snapshot_summary, ...]

POST   /api/agent/snapshots/save
       body: {session_id?, label, notes?}
       → {snapshot_id}

POST   /api/agent/snapshots/{snap_id}/star
POST   /api/agent/snapshots/{snap_id}/unstar
POST   /api/agent/snapshots/{snap_id}/restore
       → {restored_at, axioms_count, edges_count}

GET    /api/agent/snapshots/{snap_a}/diff/{snap_b}
       → {axioms_added, axioms_removed, edges_added, edges_removed, ...}
```

### Diagnostics
```
GET    /api/agent/metrics
       → {paragraph_coverage, verbatim_diversity, synthesis_density,
           tension_coverage} (live values)

GET    /api/agent/auditor/report
       → most recent Auditor pass output (deficits, tickets generated)

GET    /api/agent/axioms/{axiom_id}/trace
       → trace_axiom(axiom_id) result

GET    /api/agent/cost
       query: ?session_id=
       → LLM call + cost breakdown by agent role
```

---

## Build order (phased; each phase has a binary success criterion)

### Phase 0 — design lock + eval scaffolding **[BUILT]**
- Sampler config locked at v1 (`backend/data/eval_sampler_config.json`,
  `locked_at: 2026-05-13`) per `KG_EVALUATION_RUBRIC.md`. Defaults
  `T_theorem=0.80`, `T_ask=0.65`. Calibration is governed but not yet
  empirically locked — see `backend/eval_calibrate.py` for the
  one-time-per-cosine-model protocol; a calibration log will live at
  `backend/data/eval_runs/calibration_<date>.md` once run.
- Spot-check probe set authored at `backend/data/eval_spot_checks_v1.json`
  (7 real-feel probes, observation-only, never used as a target).
- Implemented:
  * `backend/eval_probe_sampler.py` — Type A (synthesis chains via R1/R7),
    Type B (defeasibility from `overrides`/`contradicts` edges),
    Type C (missing precondition from explicit conditional clauses).
    Runs anti-leakage gating per rubric §531-§536 (no near-rephrase
    of any target; ≥1 planted target must miss naive top-30 cosine).
  * `backend/eval_reasoning.py` — async runner that drives every probe
    through the live `/api/reason/consult` chat→turn→poll loop, captures
    full assistant payload + persisted theorems, with bounded
    concurrency. Exercises the same code path as a real user; never
    short-circuits the reasoner.
  * `backend/eval_score.py` — applies all five rubric sub-scores
    (`walk_recall`, `theorem_derivation`, `rule_validity`,
    `application_specificity`, `ask_specificity`), writes
    `scores.jsonl`, and produces the rubric-shaped `report.md`
    (with diagnostics + failure-mode mapping per rubric §351).
  * `backend/eval_calibrate.py` — `prepare` (emit blank workbook of
    candidate cosine pairs) + `judge` (consume hand-judged workbook,
    F1-optimal threshold sweep, calibration log). Threshold lock is a
    human edit per rubric governance — script never overwrites the
    locked config.
- Run order (per probe-set):
  ```
  python eval_probe_sampler.py --out data/eval_runs/<id>/probes.jsonl
  python eval_reasoning.py     --probes ... --out .../results.jsonl
  python eval_score.py         --probes ... --results ...
  ```
- Smoke-verified end-to-end on the live graph: sampler authored 6 hard
  probes (2 per type), runner drove the consult API, scorer marked
  walk_recall / rule_validity / application_specificity / ask_specificity
  correctly. Baseline numbers will land with Phase 9.

### Phase 1 — graph-walk toolkit (no LLM)
- Implement the read-only API + invariant probes as a single Python
  module: `backend/app/agent/toolkit.py`.
- Unit-test every function on the live graph.
- Success: every function returns correct results for hand-checked test
  cases on the current 412-axiom graph.

### Phase 2 — coordinator + invariant gate (no LLM)
- Implement `backend/app/agent/coordinator.py` with the routing,
  invariant validation, and propose-action pipeline.
- Unit-test invariant rejection: feed it adversarial proposed actions
  (cycle-creating edges, dropped paragraph coverage, etc.) and verify
  rejection.
- Implement DB schema (`agent_sessions`, `agent_actions`, `agent_events`,
  `agent_tickets`, `agent_snapshots`).
- Success: coordinator can run a no-LLM "smoke session" that proposes
  10 hand-crafted actions and correctly applies / rejects each.

### Phase 3 — Reader agent (the lowest-risk LLM agent)
- Implement `backend/app/agent/reader.py` and its prompt
  (`reader_prompts.py`). Reuse existing extractor prompt verbatim.
- Run extraction on ONE essay; compare output to today's extractor on
  the same essay (same essay processed today via `/reason/extract`).
- Success: ≥ 95% axiom-overlap with today's extraction (Reader is doing
  the same job, no regression). Same paragraph coverage.

### Phase 4 — Linker agent (highest-impact)
- Implement `backend/app/agent/linker.py` and its prompt.
- Run on the existing 412-axiom corpus in "rebalance" mode (no new
  essay; Linker scans every axiom against the rest of the corpus).
- Measure Synthesis Density delta.
- Success: Synthesis Density rises from 23% to ≥ 50% on this single pass.
  Tension Coverage rises (because Linker proposes some tensions too).
- This is the moment we know the architecture pays off.

### Phase 5 — Auditor (the metric-enforcement loop)
- Implement `backend/app/agent/auditor.py` and its prompt.
- Wire Auditor into the Coordinator's batch-end hook.
- Verify Auditor correctly identifies deficits and routes tickets.
- Success: when Auditor reports "done," all metrics are ≥ target OR
  the Auditor has explicit reason for each unmet metric.

### Phase 6 — Synthesizer + Adjudicator
- Implement both. They build on the Linker+Auditor foundation and add
  pattern-level work (Synthesizer) and tension-resolution work
  (Adjudicator).
- Success: Tension Coverage rises to ≥ target after a full corpus pass
  with all four LLM agents wired in.

### Phase 7 — UI + traceability surface
- Implement `web/app/agent/page.tsx` with four tabs: RUN (start work
  for any agent), LIVE (active session: streaming PG-voice deltas +
  per-action approve/reject cards + per-paragraph progress), TICKETS
  (Auditor work queue with candidate previews), SNAPSHOTS (graph-state
  checkpoints with star/restore controls).
- Implement trace-action and trace-axiom panels via `EventRow`
  expansion + the `/api/agent/actions/{id}/trace` endpoint.
- Success: UI can answer "why does this axiom exist?" and "why was this
  edge proposed?" in 2 clicks for any axiom/edge.
- Decision: `/agent-test` deferred. The consultation surface lives at
  `/reason-test`; building a parallel `/agent-test` would duplicate
  the entire chat UI for a graph that the agent system writes to in
  place. Instead, we updated the `/reason-test` reasoner prompt to
  leverage the cross-essay edges the agent system produces (see
  `app/reason/consult/prompts.py`). If we later want a snapshot-pinned
  consultation surface, it can be added as a starred-snapshot picker
  on top of `/reason-test`, not a duplicate page.

### Phase 8 — full-corpus re-extraction (Workflow A run end-to-end)
- Run `/agent` extraction on a single essay end-to-end via
  `backend/agent_e2e.py` (Reader → Linker → Auditor → Adjudicator).
- Measure all metrics against pre-run baseline (the script prints a
  delta table) and revert by default for safe iteration.
- Success: equal or better on all 5 metrics; substantially better on
  Synthesis Density and Tension Coverage.
- Status (build verification): a 5-paragraph run on `5founders`
  produced +10 axioms, +31 edges, −11 islands, +4.0pp synthesis_density
  (0.413 → 0.453), +2.1pp tension_coverage (0.936 → 0.957), and a
  clean revert to baseline. Cost ~$0.75 across 18 LLM calls.

### Phase 9 — Reasoning Quality evaluation **[FIRST BASELINE LANDED]**
- First baseline run executed against the live agent-built graph
  (412 axioms, 1058 edges):
  `backend/data/eval_runs/baseline_20260513_1358/` — see the
  `README.md` in that directory for the full read-out.
- Headline: 30 probes (10 per type), composite **0%** at default
  thresholds, but five sub-scores tell five different stories:
  * `walk_recall = 73%` — graph walking is mostly working.
  * `rule_validity = 80%` — when theorems are emitted, the declared
    rule's premise structure is right.
  * `theorem_derivation = 0%` — **almost certainly a calibration
    artefact**, not a derivation failure: 10/10 type-A probes had a
    theorem using the expected rule, but the cosine vs. the verbose
    "If `<A.natural>`, then `<C.natural>`" template falls below 0.80.
    Run `eval_calibrate.py prepare` + `judge` before treating this
    as a real number.
  * `application_specificity = 20%` — real signal: the answerer is
    reciting axiom natural-text verbatim much of the time. Prompt-
    tuning candidate.
  * `ask_specificity = 0%` — real signal: of the 20 probes that
    *should* ask (B + C), the system asked 4 and answered 16. The
    asking-discipline gap that led to the multi-agent build in the
    first place is still measurable from the consultation surface.
- To re-run after a graph change:
  ```bash
  RID=$(date +%Y%m%d_%H%M)
  RUN=backend/data/eval_runs/$RID
  python backend/eval_probe_sampler.py --out $RUN/probes.jsonl
  python backend/eval_reasoning.py     --probes $RUN/probes.jsonl \
                                       --out    $RUN/results.jsonl
  python backend/eval_score.py         --probes $RUN/probes.jsonl \
                                       --results $RUN/results.jsonl
  ```
- Spot-check probe set (`backend/data/eval_spot_checks_v1.json`,
  7 hand-authored real-feel probes) is in place but unrun. The same
  scorer applies — point it at a hand-authored `probes.jsonl` shaped
  the same way (or extend `eval_reasoning.py` to read the spot-check
  schema directly).
- Per the rubric, Metric 5 is observation-only — it informs
  consultation-prompt tuning and probe-set evolution, never used as a
  stop condition or invariant.
- Success target stays: Reasoning Quality Coverage ≥ 0.80 composite,
  no per-type pass rate below 0.70, spot-check within 15pp of
  auto-probe. Achievement of that target is gated on calibration of
  `T_theorem` and `T_ask` and the consultation-prompt iterations
  pointed at by the failure-mode mapping in `report.md`.

Each phase produces a starred snapshot at completion so we can compare,
roll back, and trace.

---

## What this design DOES NOT solve (honest limits)

1. **Cost per pass.** ~2-3× today's extraction cost per essay (multiple
   LLM agents instead of one). Acceptable for a one-time investment per
   essay; expensive for ad-hoc tweaks. Mitigation: Phase 7's UI shows
   live cost, so a session can be stopped if it's running away.

2. **Wall-clock time.** Serial agent calls add latency. Parallelisation
   within an agent (multiple Linkers in flight) is possible but adds
   coordinator complexity. Initial implementation: serial.

3. **Auditor's targeted-work generation requires LLM judgement** about
   whether an axiom is prescriptive vs descriptive. A misjudgement
   produces wasted Adjudicator work but cannot damage the graph
   (invariants still gate every action).

4. **Cross-essay edges remain LLM-driven.** We can't deterministically
   prove that two axioms from different essays should be `equivalent`.
   We can only have an Auditor that flags candidate pairs and an
   Adjudicator that decides. False negatives (missed connections) will
   exist.

5. **The agent system does not generate axioms from thin air.** It
   only reads what the corpus contains. If PG never wrote about
   topic X, no agent produces axioms about X. The system improves
   structural quality of the existing corpus; it doesn't expand it.

6. **No self-rewriting prompts.** Each agent's prompt is fixed per
   build. Iteration on prompts happens between sessions, by humans,
   via this document. Agents don't tune themselves.

---

## Cross-references

- Evaluation methodology: `KG_EVALUATION_RUBRIC.md`
- Current extractor + refiner state (preserved, untouched):
  `EXTRACTION_AND_REFINER_STATE.md`
- Eval sampler config + spot-check probes + threshold calibration:
  see `KG_EVALUATION_RUBRIC.md` (Probe sampler governance, Threshold
  calibration, Spot-check probe set sections)
