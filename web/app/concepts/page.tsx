"use client";

/**
 * /concepts — the curator UI.
 *
 * The concept layer wraps around the axiom graph: it groups axioms that
 * fire in the same family of situations into ~80-130 named patterns.
 * The consultation system uses concepts to pick which axioms to put in
 * front of the reasoner. Concepts NEVER appear in answer text — they're
 * an internal routing layer.
 *
 * Three panels:
 *   LEFT   - mode picker + scope inputs + "Start session" + recent sessions list.
 *   CENTER - the curator's PG-voice thinking stream + action queue with
 *            approve / reject / modify per pending action.
 *   RIGHT  - concept catalogue: each concept's label, pattern sentence,
 *            importance, and member count. Click for full member list.
 *
 * Single curator prompt across bootstrap / incremental / rebalance —
 * mode only changes scope, never decision rules.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

type CuratorMode = "bootstrap" | "incremental" | "rebalance";
type ApprovalMode = "manual" | "auto";

type Stats = {
  n_concepts: number;
  n_memberships: number;
  n_concept_edges: number;
  n_axioms_total: number;
  n_axioms_assigned: number;
  axiom_coverage_fraction: number;
  avg_memberships_per_assigned_axiom: number;
  importance_dist: Record<string, number>;
  edge_type_dist: Record<string, number>;
};

type Concept = {
  id: string;
  label: string;
  pattern_sentence: string;
  definition: string;
  inclusion_criteria: string;
  exclusion_criteria: string;
  importance: "pivotal" | "strong" | "useful" | "peripheral";
  status: string;
  version: number;
  created_at: number;
  updated_at: number;
  source_session_id?: string | null;
  n_members?: number;
};

type Membership = {
  axiom_id: string;
  concept_id: string;
  role: "primary" | "member" | "tangential";
  confidence: number;
  justification: string;
  concept_label?: string;
  concept_importance?: string;
};

type Axiom = {
  id: string;
  predicate: string;
  natural: string;
  verbatim: string;
  essay_slug: string;
  paragraph_idx: number;
  strength: string;
  modality: string;
  membership?: Membership;
};

type ConceptDetail = {
  concept: Concept;
  members: Axiom[];
  concept_edges_out: ConceptEdge[];
  concept_edges_in: ConceptEdge[];
};

type ConceptEdge = {
  id: string;
  from_concept_id: string;
  to_concept_id: string;
  type: string;
  natural: string;
  strength: string;
  supporting_axiom_edges: string[];
};

type Session = {
  id: string;
  mode: CuratorMode;
  status: "running" | "paused" | "done" | "stopped";
  approval_mode: ApprovalMode;
  scope: Record<string, unknown>;
  step_count: number;
  step_budget: number;
  candidate_count: number;
  started_at: number;
  finished_at: number | null;
  notes: string | null;
};

type Action = {
  id: string;
  session_id: string;
  type: string;
  payload: Record<string, any>;
  reason: string;
  status: "pending" | "applied" | "rejected" | "invariant_rejected";
  decision: string | null;
  decided_at: number | null;
  notes: string | null;
  created_at: number;
  candidate_id: string | null;
};

type StreamEvent = {
  type: string;
  payload: any;
  ts: number;
  id?: number;
};

type Essay = { slug: string; title: string; n_axioms: number };

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const IMPORTANCE_COLORS: Record<string, string> = {
  pivotal: "bg-fuchsia-700/40 text-fuchsia-200 border-fuchsia-700/60",
  strong: "bg-blue-700/40 text-blue-200 border-blue-700/60",
  useful: "bg-zinc-700/40 text-zinc-200 border-zinc-700/60",
  peripheral: "bg-zinc-800/60 text-zinc-400 border-zinc-700/40",
};

const ACTION_TYPE_COLORS: Record<string, string> = {
  create_concept: "bg-emerald-700/30 text-emerald-200",
  modify_concept: "bg-amber-700/30 text-amber-200",
  merge_concepts: "bg-purple-700/30 text-purple-200",
  split_concept: "bg-orange-700/30 text-orange-200",
  delete_concept: "bg-red-700/30 text-red-200",
  set_importance: "bg-amber-700/30 text-amber-200",
  add_membership: "bg-cyan-700/30 text-cyan-200",
  modify_membership: "bg-cyan-700/30 text-cyan-200",
  remove_membership: "bg-red-700/30 text-red-200",
  add_concept_edge: "bg-violet-700/30 text-violet-200",
  modify_concept_edge: "bg-violet-700/30 text-violet-200",
  remove_concept_edge: "bg-red-700/30 text-red-200",
};

function timeAgo(ts: number) {
  const dt = Math.max(0, Date.now() / 1000 - ts);
  if (dt < 60) return `${Math.floor(dt)}s`;
  if (dt < 3600) return `${Math.floor(dt / 60)}m`;
  if (dt < 86400) return `${Math.floor(dt / 3600)}h`;
  return `${Math.floor(dt / 86400)}d`;
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function ConceptsPage() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeSession, setActiveSession] = useState<Session | null>(null);
  const [actions, setActions] = useState<Action[]>([]);
  const [thoughtBuffer, setThoughtBuffer] = useState("");
  const [streamEvents, setStreamEvents] = useState<StreamEvent[]>([]);
  const [essays, setEssays] = useState<Essay[]>([]);
  const [selectedConcept, setSelectedConcept] = useState<ConceptDetail | null>(null);

  // Form state
  const [formMode, setFormMode] = useState<CuratorMode>("bootstrap");
  const [formApprovalMode, setFormApprovalMode] = useState<ApprovalMode>("manual");
  const [formEssaySlug, setFormEssaySlug] = useState<string>("");

  const sseRef = useRef<EventSource | null>(null);
  const thoughtScrollRef = useRef<HTMLDivElement>(null);

  // ----- API helpers -----
  const refreshStats = useCallback(async () => {
    try {
      const r = await fetch(`${BACKEND}/api/reason/concepts/stats`);
      if (r.ok) setStats(await r.json());
    } catch {}
  }, []);

  const refreshConcepts = useCallback(async () => {
    try {
      const r = await fetch(`${BACKEND}/api/reason/concepts/`);
      if (r.ok) {
        const d = await r.json();
        setConcepts(d.concepts || []);
      }
    } catch {}
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const r = await fetch(`${BACKEND}/api/reason/concepts/sessions`);
      if (r.ok) {
        const d = await r.json();
        setSessions(d.sessions || []);
      }
    } catch {}
  }, []);

  const refreshActions = useCallback(async (sessionId: string) => {
    try {
      const r = await fetch(
        `${BACKEND}/api/reason/concepts/actions?session_id=${sessionId}&status=pending`,
      );
      if (r.ok) {
        const d = await r.json();
        setActions(d.actions || []);
      }
    } catch {}
  }, []);

  // ----- initial loads -----
  useEffect(() => {
    refreshStats();
    refreshConcepts();
    refreshSessions();
    fetch(`${BACKEND}/api/reason/essays`).then(async (r) => {
      if (r.ok) {
        const d = await r.json();
        setEssays(d.essays || []);
      }
    });
  }, [refreshStats, refreshConcepts, refreshSessions]);

  // ----- SSE subscription for active session -----
  useEffect(() => {
    if (!activeSession) {
      if (sseRef.current) {
        sseRef.current.close();
        sseRef.current = null;
      }
      return;
    }
    const es = new EventSource(
      `${BACKEND}/api/reason/concepts/sessions/${activeSession.id}/stream`,
    );
    sseRef.current = es;
    setThoughtBuffer("");
    setStreamEvents([]);

    es.addEventListener("msg", (e: MessageEvent) => {
      try {
        const ev = JSON.parse(e.data) as StreamEvent;
        setStreamEvents((prev) => [...prev, ev]);
        if (ev.type === "thought_delta") {
          setThoughtBuffer((prev) => prev + (ev.payload?.text || ""));
        } else if (ev.type === "step_start") {
          setThoughtBuffer((prev) =>
            prev + `\n\n── step ${ev.payload?.step} ─────────────────────────────────\n${ev.payload?.phase_hint || ""}\n\n`,
          );
        } else if (ev.type === "action_proposed") {
          // Refresh actions; the new pending one will surface.
          refreshActions(activeSession.id);
        } else if (
          ev.type === "action_applied" ||
          ev.type === "action_rejected" ||
          ev.type === "action_invariant_rejected" ||
          ev.type === "candidate_skipped"
        ) {
          refreshActions(activeSession.id);
          refreshConcepts();
          refreshStats();
        } else if (ev.type === "session_done" || ev.type === "session_stopped") {
          refreshSessions();
          refreshActions(activeSession.id);
          refreshConcepts();
          refreshStats();
        }
      } catch {}
    });
    es.onerror = () => {
      // Auto-close on error; the user can restart manually.
    };
    return () => {
      es.close();
      sseRef.current = null;
    };
  }, [activeSession, refreshActions, refreshConcepts, refreshSessions, refreshStats]);

  // Auto-scroll thought stream
  useEffect(() => {
    if (thoughtScrollRef.current) {
      thoughtScrollRef.current.scrollTop = thoughtScrollRef.current.scrollHeight;
    }
  }, [thoughtBuffer]);

  // ----- start a session -----
  const startSession = useCallback(async () => {
    const body: any = {
      mode: formMode,
      approval_mode: formApprovalMode,
    };
    if (formMode === "incremental" && formEssaySlug) {
      body.essay_slug = formEssaySlug;
    }
    try {
      const r = await fetch(`${BACKEND}/api/reason/concepts/sessions/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (r.ok) {
        const sess = await r.json();
        setActiveSession(sess);
        await refreshSessions();
        await refreshActions(sess.id);
      } else {
        const txt = await r.text();
        alert(`Could not start session: ${txt}`);
      }
    } catch (e) {
      alert(`Network error: ${e}`);
    }
  }, [formMode, formApprovalMode, formEssaySlug, refreshSessions, refreshActions]);

  // ----- session controls -----
  const setMode = useCallback(
    async (newMode: ApprovalMode) => {
      if (!activeSession) return;
      const r = await fetch(
        `${BACKEND}/api/reason/concepts/sessions/${activeSession.id}/mode`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approval_mode: newMode }),
        },
      );
      if (r.ok) {
        const updated = await r.json();
        setActiveSession(updated);
      }
    },
    [activeSession],
  );

  const pauseSession = useCallback(async () => {
    if (!activeSession) return;
    await fetch(`${BACKEND}/api/reason/concepts/sessions/${activeSession.id}/pause`, {
      method: "POST",
    });
    refreshSessions();
  }, [activeSession, refreshSessions]);

  const resumeSession = useCallback(async () => {
    if (!activeSession) return;
    await fetch(`${BACKEND}/api/reason/concepts/sessions/${activeSession.id}/resume`, {
      method: "POST",
    });
    refreshSessions();
  }, [activeSession, refreshSessions]);

  const stopSession = useCallback(async () => {
    if (!activeSession) return;
    if (!confirm("Stop this curator session? Pending actions stay queued.")) return;
    await fetch(`${BACKEND}/api/reason/concepts/sessions/${activeSession.id}/stop`, {
      method: "POST",
    });
    refreshSessions();
  }, [activeSession, refreshSessions]);

  // ----- action approval -----
  const approveAction = useCallback(
    async (actionId: string) => {
      const r = await fetch(`${BACKEND}/api/reason/concepts/actions/${actionId}/approve`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (r.ok) {
        if (activeSession) refreshActions(activeSession.id);
        refreshConcepts();
        refreshStats();
      } else {
        alert(`Approve failed: ${await r.text()}`);
      }
    },
    [activeSession, refreshActions, refreshConcepts, refreshStats],
  );

  const rejectAction = useCallback(
    async (actionId: string) => {
      const r = await fetch(`${BACKEND}/api/reason/concepts/actions/${actionId}/reject`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notes: null }),
      });
      if (r.ok && activeSession) refreshActions(activeSession.id);
    },
    [activeSession, refreshActions],
  );

  // ----- open a session from history -----
  const openSession = useCallback(
    (sess: Session) => {
      setActiveSession(sess);
      refreshActions(sess.id);
    },
    [refreshActions],
  );

  // ----- concept detail -----
  const openConcept = useCallback(async (cid: string) => {
    const r = await fetch(`${BACKEND}/api/reason/concepts/${cid}`);
    if (r.ok) setSelectedConcept(await r.json());
  }, []);

  // ----- derived UI bits -----
  const sortedConcepts = useMemo(() => {
    const order: Record<string, number> = {
      pivotal: 0, strong: 1, useful: 2, peripheral: 3,
    };
    return [...concepts].sort((a, b) => {
      const da = order[a.importance] ?? 9;
      const db = order[b.importance] ?? 9;
      if (da !== db) return da - db;
      return a.label.localeCompare(b.label);
    });
  }, [concepts]);

  return (
    <main className="min-h-screen bg-zinc-950 text-zinc-100 font-mono text-sm">
      <header className="border-b border-zinc-800 px-6 py-3 flex items-center gap-6 sticky top-0 bg-zinc-950 z-40">
        <h1 className="font-semibold tracking-tight">paul-kg :: concepts</h1>
        <nav className="flex gap-3 text-xs text-zinc-400">
          <a href="/" className="hover:text-zinc-100">/</a>
          <a href="/reason" className="hover:text-zinc-100">/reason</a>
          <a href="/reason-test" className="hover:text-zinc-100">/reason-test</a>
          <a href="/test" className="hover:text-zinc-100">/test</a>
        </nav>

        {stats && (
          <div className="ml-auto flex items-center gap-4 text-xs text-zinc-400">
            <span><span className="text-zinc-200">{stats.n_concepts}</span> concepts</span>
            <span><span className="text-zinc-200">{stats.n_memberships}</span> memberships</span>
            <span><span className="text-zinc-200">{stats.n_concept_edges}</span> concept-edges</span>
            <span>
              coverage: <span className="text-zinc-200">{(100 * stats.axiom_coverage_fraction).toFixed(1)}%</span>
              {" "}({stats.n_axioms_assigned}/{stats.n_axioms_total})
            </span>
            {Object.keys(stats.importance_dist).length > 0 && (
              <span className="flex items-center gap-1">
                {Object.entries(stats.importance_dist).map(([k, n]) => (
                  <span key={k} className={`px-1.5 py-0.5 rounded border text-[10px] ${IMPORTANCE_COLORS[k] || ""}`}>
                    {k}: {n}
                  </span>
                ))}
              </span>
            )}
          </div>
        )}
      </header>

      <div className="grid grid-cols-[320px_minmax(0,1fr)_360px] gap-px bg-zinc-800">
        {/* LEFT: control panel */}
        <aside className="bg-zinc-950 p-4 space-y-6 overflow-y-auto h-[calc(100vh-58px)]">
          <section>
            <h2 className="text-xs uppercase tracking-wider text-zinc-500 mb-2">
              Start curator session
            </h2>
            <div className="space-y-3">
              <div>
                <label className="text-[11px] text-zinc-400">Mode</label>
                <div className="grid grid-cols-3 gap-1 mt-1">
                  {(["bootstrap", "incremental", "rebalance"] as CuratorMode[]).map((m) => (
                    <button
                      key={m}
                      onClick={() => setFormMode(m)}
                      className={`text-[11px] py-1.5 rounded border transition ${
                        formMode === m
                          ? "bg-zinc-100 text-zinc-950 border-zinc-100"
                          : "bg-zinc-900 text-zinc-300 border-zinc-700 hover:border-zinc-500"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
                <div className="mt-1 text-[10px] text-zinc-500">
                  {formMode === "bootstrap" && "Clean-slate: build the catalogue from every approved axiom."}
                  {formMode === "incremental" && "Extend the catalogue with new axioms (e.g. after refining a new essay)."}
                  {formMode === "rebalance" && "Review the existing catalogue for merges/splits/relabels."}
                </div>
              </div>

              {formMode === "incremental" && (
                <div>
                  <label className="text-[11px] text-zinc-400">Essay (scope)</label>
                  <select
                    value={formEssaySlug}
                    onChange={(e) => setFormEssaySlug(e.target.value)}
                    className="w-full mt-1 bg-zinc-900 border border-zinc-700 rounded px-2 py-1 text-xs"
                  >
                    <option value="">— pick an essay —</option>
                    {essays.map((e) => (
                      <option key={e.slug} value={e.slug}>
                        {e.title} ({e.n_axioms})
                      </option>
                    ))}
                  </select>
                </div>
              )}

              <div>
                <label className="text-[11px] text-zinc-400">Approval mode</label>
                <div className="grid grid-cols-2 gap-1 mt-1">
                  {(["manual", "auto"] as ApprovalMode[]).map((m) => (
                    <button
                      key={m}
                      onClick={() => setFormApprovalMode(m)}
                      className={`text-[11px] py-1.5 rounded border transition ${
                        formApprovalMode === m
                          ? "bg-zinc-100 text-zinc-950 border-zinc-100"
                          : "bg-zinc-900 text-zinc-300 border-zinc-700 hover:border-zinc-500"
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              <button
                onClick={startSession}
                className="w-full bg-emerald-700 hover:bg-emerald-600 text-white py-2 rounded text-xs font-medium"
              >
                Start session
              </button>
            </div>
          </section>

          <section>
            <h2 className="text-xs uppercase tracking-wider text-zinc-500 mb-2">
              Recent sessions
            </h2>
            <div className="space-y-1">
              {sessions.length === 0 && (
                <div className="text-zinc-600 text-xs italic">no sessions yet</div>
              )}
              {sessions.slice(0, 12).map((s) => (
                <button
                  key={s.id}
                  onClick={() => openSession(s)}
                  className={`w-full text-left px-2 py-1.5 rounded border text-[11px] transition ${
                    activeSession?.id === s.id
                      ? "bg-zinc-800 border-zinc-600"
                      : "bg-zinc-900 border-zinc-800 hover:border-zinc-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-zinc-200">{s.mode}</span>
                    <span className={`text-[10px] ${
                      s.status === "running" ? "text-emerald-400" :
                      s.status === "done" ? "text-zinc-500" :
                      s.status === "stopped" ? "text-red-400" : "text-amber-400"
                    }`}>
                      {s.status}
                    </span>
                  </div>
                  <div className="text-zinc-500 mt-0.5">
                    step {s.step_count}/{s.step_budget || "∞"} · {timeAgo(s.started_at)}
                  </div>
                </button>
              ))}
            </div>
          </section>
        </aside>

        {/* CENTER: thinking + action queue */}
        <section className="bg-zinc-950 flex flex-col h-[calc(100vh-58px)] overflow-hidden">
          {activeSession ? (
            <>
              <div className="border-b border-zinc-800 px-4 py-2 flex items-center gap-3 text-xs">
                <span className="font-semibold text-zinc-200">{activeSession.mode}</span>
                <span className={`px-1.5 py-0.5 rounded text-[10px] ${
                  activeSession.status === "running" ? "bg-emerald-700/30 text-emerald-200" :
                  activeSession.status === "done" ? "bg-zinc-700/30 text-zinc-300" :
                  activeSession.status === "stopped" ? "bg-red-700/30 text-red-200" :
                  "bg-amber-700/30 text-amber-200"
                }`}>
                  {activeSession.status}
                </span>
                <span className="text-zinc-500">
                  step {activeSession.step_count}/{activeSession.step_budget || "∞"}
                </span>
                <span className="text-zinc-500">
                  · {activeSession.candidate_count} candidates
                </span>
                <div className="ml-auto flex items-center gap-1">
                  <button
                    onClick={() => setMode("manual")}
                    className={`text-[11px] px-2 py-0.5 rounded border ${
                      activeSession.approval_mode === "manual"
                        ? "bg-zinc-100 text-zinc-950 border-zinc-100"
                        : "border-zinc-700 text-zinc-400 hover:border-zinc-500"
                    }`}
                  >
                    manual
                  </button>
                  <button
                    onClick={() => setMode("auto")}
                    className={`text-[11px] px-2 py-0.5 rounded border ${
                      activeSession.approval_mode === "auto"
                        ? "bg-zinc-100 text-zinc-950 border-zinc-100"
                        : "border-zinc-700 text-zinc-400 hover:border-zinc-500"
                    }`}
                  >
                    auto
                  </button>
                  {activeSession.status === "running" && (
                    <button
                      onClick={pauseSession}
                      className="text-[11px] px-2 py-0.5 rounded border border-zinc-700 text-zinc-400 hover:border-zinc-500"
                    >
                      pause
                    </button>
                  )}
                  {activeSession.status === "paused" && (
                    <button
                      onClick={resumeSession}
                      className="text-[11px] px-2 py-0.5 rounded border border-zinc-700 text-zinc-400 hover:border-zinc-500"
                    >
                      resume
                    </button>
                  )}
                  {(activeSession.status === "running" || activeSession.status === "paused") && (
                    <button
                      onClick={stopSession}
                      className="text-[11px] px-2 py-0.5 rounded border border-red-800 text-red-300 hover:border-red-600"
                    >
                      stop
                    </button>
                  )}
                </div>
              </div>

              <div className="grid grid-rows-[1fr_auto] flex-1 overflow-hidden">
                {/* Thinking stream */}
                <div
                  ref={thoughtScrollRef}
                  className="overflow-y-auto px-4 py-3 text-xs whitespace-pre-wrap text-zinc-300 font-mono bg-zinc-950"
                >
                  {thoughtBuffer || (
                    <span className="text-zinc-600 italic">
                      curator is thinking… (the prose will stream here as the LLM writes it)
                    </span>
                  )}
                </div>

                {/* Action queue */}
                <div className="border-t border-zinc-800 max-h-[45vh] overflow-y-auto bg-zinc-925">
                  <div className="px-4 py-2 text-[11px] uppercase tracking-wider text-zinc-500">
                    Action queue ({actions.length} pending)
                  </div>
                  <div className="space-y-2 px-4 pb-4">
                    {actions.length === 0 && (
                      <div className="text-zinc-600 italic text-xs">
                        no pending actions
                      </div>
                    )}
                    {actions.map((a) => (
                      <ActionCard
                        key={a.id}
                        action={a}
                        onApprove={() => approveAction(a.id)}
                        onReject={() => rejectAction(a.id)}
                      />
                    ))}
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="flex-1 flex items-center justify-center text-zinc-600 text-xs italic">
              start a session or open one from the left to begin
            </div>
          )}
        </section>

        {/* RIGHT: concept catalogue */}
        <aside className="bg-zinc-950 overflow-y-auto h-[calc(100vh-58px)]">
          <div className="px-4 py-3 border-b border-zinc-800 sticky top-0 bg-zinc-950">
            <h2 className="text-xs uppercase tracking-wider text-zinc-500">
              Concept catalogue
            </h2>
          </div>
          <div className="p-3 space-y-2">
            {sortedConcepts.length === 0 && (
              <div className="text-zinc-600 italic text-xs">
                empty — run a bootstrap session
              </div>
            )}
            {sortedConcepts.map((c) => (
              <button
                key={c.id}
                onClick={() => openConcept(c.id)}
                className="w-full text-left p-2 rounded border border-zinc-800 bg-zinc-900 hover:border-zinc-600 text-xs space-y-1"
              >
                <div className="flex items-center gap-2">
                  <span className={`px-1.5 py-0.5 text-[9px] uppercase tracking-wider rounded border ${IMPORTANCE_COLORS[c.importance] || ""}`}>
                    {c.importance}
                  </span>
                  <span className="text-zinc-200 font-medium">{c.label}</span>
                  <span className="ml-auto text-zinc-500 text-[10px]">{c.n_members ?? 0}m</span>
                </div>
                <div className="text-zinc-400 leading-relaxed">{c.pattern_sentence}</div>
              </button>
            ))}
          </div>
        </aside>
      </div>

      {selectedConcept && (
        <ConceptDetailModal
          detail={selectedConcept}
          onClose={() => setSelectedConcept(null)}
        />
      )}
    </main>
  );
}

// ---------------------------------------------------------------------------
// Action card
// ---------------------------------------------------------------------------

function ActionCard({
  action,
  onApprove,
  onReject,
}: {
  action: Action;
  onApprove: () => void;
  onReject: () => void;
}) {
  const colorClass = ACTION_TYPE_COLORS[action.type] || "bg-zinc-700/30 text-zinc-200";
  return (
    <div className="rounded border border-zinc-800 bg-zinc-900 p-3 space-y-2">
      <div className="flex items-center gap-2">
        <span className={`px-2 py-0.5 rounded text-[10px] ${colorClass}`}>
          {action.type}
        </span>
        <span className="text-zinc-500 text-[10px]">{action.id.slice(0, 14)}</span>
        <span className="ml-auto text-zinc-600 text-[10px]">{timeAgo(action.created_at)}</span>
      </div>
      <div className="text-xs text-zinc-300 leading-relaxed">{action.reason}</div>
      <ActionPayloadView payload={action.payload} type={action.type} />
      <div className="flex gap-2 pt-1">
        <button
          onClick={onApprove}
          className="flex-1 bg-emerald-700/40 hover:bg-emerald-700 text-emerald-100 text-xs py-1 rounded border border-emerald-700/60"
        >
          approve
        </button>
        <button
          onClick={onReject}
          className="flex-1 bg-red-700/30 hover:bg-red-700 text-red-100 text-xs py-1 rounded border border-red-700/40"
        >
          reject
        </button>
      </div>
    </div>
  );
}

function ActionPayloadView({ payload, type }: { payload: any; type: string }) {
  if (!payload) return null;
  if (type === "create_concept") {
    return (
      <div className="bg-zinc-925 border border-zinc-800 rounded p-2 space-y-1 text-[11px]">
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">label</span>
          <span className="text-zinc-200 font-medium">{payload.label}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">pattern</span>
          <span className="text-zinc-300 italic">{payload.pattern_sentence}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">definition</span>
          <span className="text-zinc-300">{payload.definition}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">includes</span>
          <span className="text-zinc-400">{payload.inclusion_criteria}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">excludes</span>
          <span className="text-zinc-400">{payload.exclusion_criteria}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">importance</span>
          <span className="text-zinc-300">{payload.importance}</span>
        </div>
        <div>
          <div className="text-zinc-500 mt-1">members ({(payload.memberships || []).length})</div>
          <div className="space-y-0.5 mt-1 max-h-32 overflow-y-auto">
            {(payload.memberships || []).map((m: any, i: number) => (
              <div key={i} className="flex gap-2 text-[10px]">
                <span className="text-zinc-500">{m.axiom_id}</span>
                <span className="text-zinc-400">conf={m.confidence?.toFixed(2)}</span>
                <span className="text-zinc-300 truncate flex-1">{m.justification}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }
  if (type === "add_membership" || type === "modify_membership") {
    return (
      <div className="bg-zinc-925 border border-zinc-800 rounded p-2 space-y-1 text-[11px]">
        <div className="flex gap-2">
          <span className="text-zinc-500 w-16">axiom</span>
          <span className="text-zinc-300">{payload.axiom_id}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-16">concept</span>
          <span className="text-zinc-300">{payload.concept_id}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-16">conf</span>
          <span className="text-zinc-300">{payload.confidence?.toFixed(2)} ({payload.role})</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-16">why</span>
          <span className="text-zinc-300">{payload.justification}</span>
        </div>
      </div>
    );
  }
  if (type === "add_concept_edge") {
    return (
      <div className="bg-zinc-925 border border-zinc-800 rounded p-2 space-y-1 text-[11px]">
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">edge</span>
          <span className="text-zinc-300">
            {payload.from_concept_id} <span className="text-violet-300">--{payload.type}--{">"}</span> {payload.to_concept_id}
          </span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">natural</span>
          <span className="text-zinc-300">{payload.natural}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">strength</span>
          <span className="text-zinc-300">{payload.strength}</span>
        </div>
        <div className="flex gap-2">
          <span className="text-zinc-500 w-20">supporting</span>
          <span className="text-zinc-400">{(payload.supporting_axiom_edges || []).length} axiom-edges</span>
        </div>
      </div>
    );
  }
  // Fallback: pretty-print the JSON
  return (
    <pre className="bg-zinc-925 border border-zinc-800 rounded p-2 text-[10px] text-zinc-400 max-h-32 overflow-auto whitespace-pre-wrap">
      {JSON.stringify(payload, null, 2)}
    </pre>
  );
}

// ---------------------------------------------------------------------------
// Concept detail modal
// ---------------------------------------------------------------------------

function ConceptDetailModal({
  detail,
  onClose,
}: {
  detail: ConceptDetail;
  onClose: () => void;
}) {
  const c = detail.concept;
  return (
    <div
      className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-6"
      onClick={onClose}
    >
      <div
        className="bg-zinc-950 border border-zinc-800 rounded-lg max-w-3xl w-full max-h-[80vh] overflow-y-auto"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-3 border-b border-zinc-800 flex items-center gap-3">
          <span className={`px-2 py-0.5 rounded border text-[10px] uppercase tracking-wider ${IMPORTANCE_COLORS[c.importance] || ""}`}>
            {c.importance}
          </span>
          <h2 className="text-lg font-medium text-zinc-100">{c.label}</h2>
          <span className="text-zinc-500 text-xs">v{c.version}</span>
          <button
            onClick={onClose}
            className="ml-auto text-zinc-500 hover:text-zinc-200 text-xl leading-none"
          >
            ×
          </button>
        </div>
        <div className="p-5 space-y-4 text-xs">
          <section>
            <div className="text-zinc-500 uppercase tracking-wider text-[10px] mb-1">Pattern</div>
            <div className="text-zinc-100 italic leading-relaxed">{c.pattern_sentence}</div>
          </section>
          <section>
            <div className="text-zinc-500 uppercase tracking-wider text-[10px] mb-1">Definition</div>
            <div className="text-zinc-300 leading-relaxed">{c.definition}</div>
          </section>
          <div className="grid grid-cols-2 gap-3">
            <section>
              <div className="text-zinc-500 uppercase tracking-wider text-[10px] mb-1">Includes when</div>
              <div className="text-zinc-300 leading-relaxed">{c.inclusion_criteria}</div>
            </section>
            <section>
              <div className="text-zinc-500 uppercase tracking-wider text-[10px] mb-1">Excludes when</div>
              <div className="text-zinc-300 leading-relaxed">{c.exclusion_criteria}</div>
            </section>
          </div>
          <section>
            <div className="text-zinc-500 uppercase tracking-wider text-[10px] mb-2">
              Members ({detail.members.length})
            </div>
            <div className="space-y-2">
              {detail.members.map((m) => (
                <div key={m.id} className="rounded border border-zinc-800 bg-zinc-900 p-2 space-y-1">
                  <div className="flex items-center gap-2 text-[10px]">
                    <span className="text-zinc-500">{m.id}</span>
                    <span className="px-1.5 py-0.5 rounded text-[9px] bg-zinc-800 text-zinc-300">
                      {m.predicate}
                    </span>
                    <span className="text-zinc-500">{m.essay_slug}#p{m.paragraph_idx}</span>
                    {m.membership && (
                      <span className="ml-auto text-zinc-400">
                        conf={m.membership.confidence.toFixed(2)} · {m.membership.role}
                      </span>
                    )}
                  </div>
                  <div className="text-zinc-200">{m.natural}</div>
                  <div className="text-zinc-500 italic text-[10px] truncate">"{m.verbatim}"</div>
                  {m.membership?.justification && (
                    <div className="text-zinc-400 text-[10px] pt-1 border-t border-zinc-800">
                      {m.membership.justification}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>
          {(detail.concept_edges_out.length > 0 || detail.concept_edges_in.length > 0) && (
            <section>
              <div className="text-zinc-500 uppercase tracking-wider text-[10px] mb-2">
                Concept edges
              </div>
              <div className="space-y-1">
                {detail.concept_edges_out.map((e) => (
                  <div key={e.id} className="text-[11px] text-zinc-300">
                    <span className="text-violet-300">--{e.type}--&gt;</span> {e.to_concept_id}
                    <span className="text-zinc-500"> · {e.natural}</span>
                  </div>
                ))}
                {detail.concept_edges_in.map((e) => (
                  <div key={e.id} className="text-[11px] text-zinc-300">
                    {e.from_concept_id} <span className="text-violet-300">--{e.type}--&gt;</span>
                    <span className="text-zinc-500"> · {e.natural}</span>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
