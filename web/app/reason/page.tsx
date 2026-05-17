"use client";

/**
 * /reason — live, approval-based extraction.
 *
 * Three panels:
 *   LEFT   - the passage being analyzed (with the verbatim quote
 *            highlighted as soon as the extractor names one)
 *   CENTER - the action queue: every proposed axiom and edge gets a
 *            card with reason, the structured fields, and approve /
 *            reject / modify controls. In auto mode the cards still
 *            appear here briefly with an "auto-applied" badge.
 *   RIGHT  - the live graph: axioms (nodes) and edges, growing as
 *            actions land. Click a node for details.
 *
 * Header:
 *   - Essay picker, mode toggle (manual <-> auto), pause/resume/stop.
 *
 * Bottom:
 *   - Streaming PG-voice "thinking" panel (collapsible). Tokens arrive
 *     as the extractor speaks.
 *
 * Strict isolation: no shared state with the iteration loop or /test.
 * Sonnet-only on the backend.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

// react-force-graph-2d touches the DOM at import time so it must never
// run on the server. The whole GraphCanvas wrapper is loaded lazily on
// click, which also avoids paying the bundle cost until the user wants
// to visualize.
const GraphCanvas = dynamic(() => import("./GraphCanvas"), {
  ssr: false,
  loading: () => (
    <div className="fixed inset-0 z-50 bg-black/95 flex items-center justify-center text-zinc-500 text-sm">
      loading graph engine…
    </div>
  ),
});

// ---------------------------------------------------------------------------
// Types — mirror the backend payloads.
// ---------------------------------------------------------------------------

type Essay = { slug: string; title: string; date: string; url: string; n_axioms: number };

type Session = {
  id: string;
  essay_slug: string;
  current_passage_idx: number;
  total_passages: number;
  mode: "manual" | "auto";
  status: "idle" | "running" | "paused" | "stopped" | "done";
  started_at: number;
  finished_at: number | null;
  kind?: "extract" | "refine";
  snapshot_id?: string | null;
  step_count?: number;
};

type Invariants = {
  paragraph_coverage: number;
  verbatim_diversity: number;
  n_unique_verbatims: number;
  n_axioms: number;
  by_essay_paragraph_coverage: Record<string, number>;
};

type EssayParagraph = { paragraph_idx: number; text: string };

type Axiom = {
  id: string;
  predicate: string;
  natural: string;
  formal: string | null;
  verbatim: string;
  essay_slug: string;
  paragraph_idx: number;
  strength: string;
  modality: string;
  scope: string;
  frame: string | null;
  extractor_reason: string;
  status: string;
  created_at: number;
  approved_by: string | null;
};

type Edge = {
  id: string;
  type: string;
  from_axiom_id: string;
  to_axiom_id: string;
  natural: string;
  condition: string | null;
  strength: string | null;
  extractor_reason: string;
  status: string;
};

type ActionType =
  | "add_axiom" | "add_edge"
  | "modify_axiom" | "modify_edge"
  | "merge_axioms"
  | "delete_axiom" | "delete_edge";

type Action = {
  id: string;
  type: ActionType;
  payload: Record<string, unknown>;
  reason: string;
  status: "pending" | "approved" | "rejected" | "applied";
  decision: string | null;
  created_at: number;
  session_id: string | null;
  passage_id: string | null;
};

type StreamEvent = {
  type: string;
  payload: Record<string, unknown>;
  ts: number;
};

type Rule = { id: string; name: string; natural: string; formal: string; when_to_use: string; example: string };

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function ReasonPage() {
  const [essays, setEssays] = useState<Essay[]>([]);
  const [selectedEssay, setSelectedEssay] = useState<string>("");
  const [session, setSession] = useState<Session | null>(null);
  const [actions, setActions] = useState<Action[]>([]);
  const [axioms, setAxioms] = useState<Axiom[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [currentPassage, setCurrentPassage] = useState<{ text: string; passage_id: string } | null>(null);
  const [thinking, setThinking] = useState<string>("");
  const [thinkingOpen, setThinkingOpen] = useState(true);
  const [rules, setRules] = useState<Rule[]>([]);
  const [showRules, setShowRules] = useState(false);
  const [selectedAxiom, setSelectedAxiom] = useState<Axiom | null>(null);
  const [showGraph, setShowGraph] = useState(false);
  const [showPredicates, setShowPredicates] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Snapshot of graph counts at session-start, so the session-done
  // banner can show "added X axioms / Y edges in this session" rather
  // than just the absolute totals.
  const [sessionStartCounts, setSessionStartCounts] = useState<{ axioms: number; edges: number } | null>(null);
  const [sessionSummary, setSessionSummary] = useState<{ status: "done" | "stopped"; addedAxioms: number; addedEdges: number; ts: number } | null>(null);

  // Refine-specific state — the LEFT panel switches to a full-essay
  // view and the RIGHT panel grows an invariant header. `invariants`
  // is the live count, `invariantsStart` is what was true at the
  // moment the session's snapshot was taken.
  const [essayParagraphs, setEssayParagraphs] = useState<EssayParagraph[]>([]);
  const [invariants, setInvariants] = useState<Invariants | null>(null);
  const [invariantsStart, setInvariantsStart] = useState<Invariants | null>(null);
  const [invariantBanner, setInvariantBanner] = useState<{ actionId: string; reason: string } | null>(null);
  const [refiningStep, setRefiningStep] = useState<{ step: number; max: number } | null>(null);

  const eventCount = useRef(0);

  // ---------- bootstrap fetch ----------
  useEffect(() => {
    fetch(`${BACKEND}/api/reason/essays`)
      .then((r) => r.json())
      .then((d) => {
        setEssays(d.essays || []);
        if (d.essays?.length) setSelectedEssay(d.essays[0].slug);
      })
      .catch(() => {});
    fetch(`${BACKEND}/api/reason/inference-rules`)
      .then((r) => r.json())
      .then((d) => setRules(d.rules || []))
      .catch(() => {});
    refreshGraph();
  }, []);

  const refreshGraph = useCallback(async (slug?: string) => {
    const u = new URL(`${BACKEND}/api/reason/graph`);
    if (slug) u.searchParams.set("essay_slug", slug);
    const r = await fetch(u.toString());
    const d = await r.json();
    setAxioms(d.axioms || []);
    setEdges(d.edges || []);
  }, []);

  const refreshActions = useCallback(async (sid: string) => {
    const r = await fetch(`${BACKEND}/api/reason/actions?session_id=${sid}&status=pending`);
    const d = await r.json();
    setActions(d.actions || []);
  }, []);

  // Pull current invariants — used by the right-panel header during
  // refine, after every applied action so the bar updates live.
  const refreshInvariants = useCallback(async (sid: string) => {
    try {
      const r = await fetch(`${BACKEND}/api/reason/sessions/${sid}/invariants`);
      if (!r.ok) return;
      const d = await r.json();
      setInvariants(d.now || null);
      if (d.start) setInvariantsStart(d.start);
    } catch {}
  }, []);

  const loadEssayParagraphs = useCallback(async (slug: string) => {
    try {
      const r = await fetch(`${BACKEND}/api/reason/essays/${slug}/paragraphs`);
      if (!r.ok) return;
      const d = await r.json();
      setEssayParagraphs(d.paragraphs || []);
    } catch {
      setEssayParagraphs([]);
    }
  }, []);

  // ---------- session lifecycle ----------
  const startSession = useCallback(async (mode: "manual" | "auto") => {
    if (!selectedEssay) return;
    setBusy(true); setError(null);
    setActions([]); setThinking(""); setCurrentPassage(null);
    setSessionSummary(null);
    // Snapshot counts so the session-done banner can compute the delta.
    setSessionStartCounts({ axioms: axioms.length, edges: edges.length });
    eventCount.current = 0;
    try {
      const r = await fetch(`${BACKEND}/api/reason/sessions/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ essay_slug: selectedEssay, mode }),
      });
      if (!r.ok) throw new Error(await r.text());
      const sess: Session = await r.json();
      setSession(sess);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }, [selectedEssay, axioms.length, edges.length]);

  // Kick off a refine session for the essay tied to the current
  // session-summary banner. The backend takes a snapshot on the
  // first turn so the entire pass is undoable in one click.
  const startRefine = useCallback(async (essaySlug: string, mode: "manual" | "auto") => {
    setBusy(true); setError(null);
    setActions([]); setThinking(""); setCurrentPassage(null);
    setSessionSummary(null);
    setRefiningStep(null);
    setInvariants(null); setInvariantsStart(null); setInvariantBanner(null);
    setSessionStartCounts({ axioms: axioms.length, edges: edges.length });
    eventCount.current = 0;
    try {
      const r = await fetch(`${BACKEND}/api/reason/refine/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ essay_slug: essaySlug, mode }),
      });
      if (!r.ok) throw new Error(await r.text());
      const sess: Session = await r.json();
      setSession(sess);
      // Pre-load the full essay so the LEFT panel renders immediately
      // even before the first refine_step_start event arrives.
      loadEssayParagraphs(essaySlug);
      refreshInvariants(sess.id);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }, [axioms.length, edges.length, loadEssayParagraphs, refreshInvariants]);

  const restoreSnapshot = useCallback(async (snapshotId: string) => {
    if (!confirm("Restore the pre-refine snapshot? This will undo every action this refine session has taken (added axioms removed, deleted ones restored, merges undone). Cannot be reversed.")) {
      return;
    }
    setBusy(true);
    try {
      const r = await fetch(`${BACKEND}/api/reason/snapshots/${snapshotId}/restore`, { method: "POST" });
      if (!r.ok) throw new Error(await r.text());
      await refreshGraph(session?.essay_slug);
      if (session) await refreshInvariants(session.id);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }, [refreshGraph, refreshInvariants, session]);

  const setMode = useCallback(async (mode: "manual" | "auto") => {
    if (!session) return;
    const r = await fetch(`${BACKEND}/api/reason/sessions/${session.id}/mode`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
    if (r.ok) setSession(await r.json());
  }, [session]);

  const pauseResume = useCallback(async () => {
    if (!session) return;
    const action = session.status === "paused" ? "resume" : "pause";
    const r = await fetch(`${BACKEND}/api/reason/sessions/${session.id}/${action}`, { method: "POST" });
    if (r.ok) setSession(await r.json());
  }, [session]);

  const stopSession = useCallback(async () => {
    if (!session) return;
    await fetch(`${BACKEND}/api/reason/sessions/${session.id}/stop`, { method: "POST" });
    setSession((s) => s ? { ...s, status: "stopped" } : s);
  }, [session]);

  // ---------- SSE subscription ----------
  useEffect(() => {
    if (!session) return;
    const es = new EventSource(`${BACKEND}/api/reason/sessions/${session.id}/stream?after_id=${eventCount.current}`);
    es.addEventListener("msg", (ev: MessageEvent) => {
      try {
        const data: StreamEvent = JSON.parse(ev.data);
        handleStreamEvent(data);
      } catch {}
    });
    es.onerror = () => { /* let browser auto-reconnect via EventSource */ };
    return () => es.close();
  }, [session?.id]);

  const handleStreamEvent = useCallback((evt: StreamEvent) => {
    eventCount.current += 1;
    const { type, payload } = evt;
    switch (type) {
      case "session_started":
        setSession((s) => s ? { ...s, total_passages: Number(payload.total_passages || 0) } : s);
        break;
      case "passage":
        setCurrentPassage({ text: String(payload.text || ""), passage_id: String(payload.passage_id || "") });
        setThinking("");
        break;
      case "passage_skipped":
        setThinking((t) => t + `\n\n[skipped — ${payload.reason}]`);
        break;
      case "thought_start":
        setThinking("");
        break;
      case "thought_delta":
        setThinking((t) => t + String(payload.text || ""));
        break;
      case "thought_end":
        // No-op — final text is already accumulated.
        break;
      case "action_proposed":
        setActions((arr) => [...arr, payload as unknown as Action]);
        break;
      case "action_applied":
        // Remove from pending list, refresh the graph so the new node/edge appears.
        setActions((arr) => arr.filter((a) => a.id !== payload.action_id));
        if (session) {
          refreshGraph(session.essay_slug);
          if (session.kind === "refine") refreshInvariants(session.id);
        }
        break;
      case "action_rejected":
        setActions((arr) => arr.filter((a) => a.id !== payload.action_id));
        break;
      case "action_invariant_rejected":
        // Refine-only: an action would have violated paragraph_coverage
        // or burned the verbatim_diversity floor. Remove it from the
        // queue and surface a banner so the user knows what happened.
        setActions((arr) => arr.filter((a) => a.id !== payload.action_id));
        setInvariantBanner({
          actionId: String(payload.action_id),
          reason: String(payload.reason || "invariant violated"),
        });
        if (session) refreshInvariants(session.id);
        break;
      case "action_error":
        setError(`action error: ${payload.error}`);
        setActions((arr) => arr.filter((a) => a.id !== payload.action_id));
        break;
      case "refine_started":
        setInvariantsStart((payload.invariants_start as Invariants) || null);
        if (payload.snapshot_id) {
          setSession((s) => s ? { ...s, snapshot_id: String(payload.snapshot_id), kind: "refine" } : s);
        }
        if (session) refreshInvariants(session.id);
        break;
      case "refine_step_start":
        setRefiningStep({
          step: Number(payload.step || 0),
          max: Number(payload.max || 30),
        });
        setThinking("");
        break;
      case "refine_step_end":
        // No-op — the next refine_step_start will reset thinking.
        break;
      case "refine_done_called":
        // The refiner explicitly emitted `done`. Keep the loop closure
        // for the SessionSummary; we'll see session_done shortly.
        break;
      case "snapshot_restored":
        if (session) {
          refreshGraph(session.essay_slug);
          refreshInvariants(session.id);
        }
        setActions([]);
        setInvariantBanner(null);
        break;
      case "extract_error":
      case "passage_error":
        setError(String(payload.error || "extractor error"));
        break;
      case "mode_changed":
        setSession((s) => s ? { ...s, mode: payload.mode as Session["mode"] } : s);
        break;
      case "session_paused":
        setSession((s) => s ? { ...s, status: "paused" } : s);
        break;
      case "session_resumed":
        setSession((s) => s ? { ...s, status: "running" } : s);
        break;
      case "session_done":
      case "session_stopped":
        setSession((s) => s ? { ...s, status: type === "session_done" ? "done" : "stopped" } : s);
        if (session) {
          refreshGraph(session.essay_slug);
          if (session.kind === "refine") refreshInvariants(session.id);
        }
        // Compute deltas vs start-of-session and lock in a summary so
        // the passage panel stops showing the stale last-passage text.
        setSessionSummary({
          status: type === "session_done" ? "done" : "stopped",
          addedAxioms: 0, addedEdges: 0, ts: Date.now(),
        });
        // After refreshGraph lands the new totals, the rendered banner
        // computes the delta itself (we re-derive in the JSX). Clear
        // the live passage / thinking panels so the user sees a clean
        // "session complete" state instead of frozen mid-stream text.
        setCurrentPassage(null);
        setThinking("");
        setRefiningStep(null);
        break;
    }
  }, [session, refreshGraph, refreshInvariants]);

  // ---------- action handlers ----------
  const approve = useCallback(async (id: string) => {
    const r = await fetch(`${BACKEND}/api/reason/actions/${id}/approve`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    if (!r.ok) setError(await r.text());
  }, []);

  const reject = useCallback(async (id: string, notes?: string) => {
    await fetch(`${BACKEND}/api/reason/actions/${id}/reject`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ notes: notes || null }),
    });
  }, []);

  const modify = useCallback(async (id: string, changes: Record<string, unknown>) => {
    const r = await fetch(`${BACKEND}/api/reason/actions/${id}/modify`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ changes }),
    });
    if (!r.ok) setError(await r.text());
  }, []);

  const approveAllVisible = useCallback(async () => {
    for (const a of actions) {
      // Approve sequentially so edge actions land after their axiom
      // siblings (the apply step depends on this:N being resolved).
      // eslint-disable-next-line no-await-in-loop
      await approve(a.id);
    }
  }, [actions, approve]);

  // ---------- render ----------
  return (
    <main className="font-mono text-sm h-screen flex flex-col bg-black text-zinc-100">
      <Header
        essays={essays}
        selectedEssay={selectedEssay}
        setSelectedEssay={setSelectedEssay}
        session={session}
        startSession={startSession}
        startRefine={(mode) => selectedEssay && startRefine(selectedEssay, mode)}
        setMode={setMode}
        pauseResume={pauseResume}
        stopSession={stopSession}
        showRules={showRules}
        setShowRules={setShowRules}
        showPredicates={showPredicates}
        setShowPredicates={setShowPredicates}
        busy={busy}
        n_axioms={axioms.length}
        n_edges={edges.length}
      />

      {error && (
        <div className="px-4 py-1.5 bg-red-950 border-b border-red-900 text-red-300 text-xs">
          {error}{" "}
          <button onClick={() => setError(null)} className="ml-2 underline">dismiss</button>
        </div>
      )}

      {showRules && <RulesPanel rules={rules} onClose={() => setShowRules(false)} />}

      {invariantBanner && (
        <div className="px-4 py-2 bg-amber-950 border-b border-amber-800 text-amber-200 text-xs flex items-start gap-3">
          <span className="font-bold uppercase tracking-wider text-[10px] mt-0.5">invariant veto</span>
          <span className="flex-1">{invariantBanner.reason}</span>
          <button onClick={() => setInvariantBanner(null)}
            className="text-amber-300 hover:text-amber-100 text-[10px] underline shrink-0">
            dismiss
          </button>
        </div>
      )}

      <div className="flex-1 grid grid-cols-12 gap-px bg-zinc-900 overflow-hidden">
        {/* LEFT: passage (extract) / full essay (refine) / session summary */}
        <section className="col-span-3 bg-zinc-950 overflow-y-auto p-3">
          {sessionSummary && (session?.status === "done" || session?.status === "stopped") ? (
            <SessionSummary
              status={sessionSummary.status}
              startCounts={sessionStartCounts}
              currentCounts={{ axioms: axioms.length, edges: edges.length }}
              essaySlug={session?.essay_slug || ""}
              kind={session?.kind || "extract"}
              snapshotId={session?.snapshot_id || null}
              invariants={invariants}
              invariantsStart={invariantsStart}
              onVisualize={() => setShowGraph(true)}
              onRefine={(mode) => session && startRefine(session.essay_slug, mode)}
              onRestore={(snapId) => restoreSnapshot(snapId)}
              onDismiss={() => { setSessionSummary(null); setSession(null); }}
            />
          ) : session?.kind === "refine" ? (
            <FullEssayPanel
              paragraphs={essayParagraphs}
              axioms={axioms.filter((a) => a.essay_slug === session.essay_slug)}
              session={session}
              refiningStep={refiningStep}
            />
          ) : (
            <PassagePanel passage={currentPassage} session={session} />
          )}
        </section>

        {/* CENTER: action queue */}
        <section className="col-span-5 bg-zinc-950 overflow-y-auto">
          <div className="sticky top-0 bg-zinc-950 border-b border-zinc-900 px-3 py-2 flex items-center justify-between text-[11px] text-zinc-400">
            <span>action queue · {actions.length} pending</span>
            {session?.mode === "manual" && actions.length > 0 && (
              <button
                onClick={approveAllVisible}
                className="px-2 py-0.5 bg-emerald-700 hover:bg-emerald-600 text-white rounded text-[10px]"
              >
                approve all ({actions.length})
              </button>
            )}
          </div>
          <div className="p-3 space-y-3">
            {actions.length === 0 && (
              <div className="text-zinc-600 text-xs italic">
                {session ? "(waiting for the extractor — thoughts streaming below)" : "(start a session to begin)"}
              </div>
            )}
            {actions.map((a) => {
              const common = {
                onApprove: () => approve(a.id),
                onReject: (notes?: string) => reject(a.id, notes),
              };
              if (a.type === "add_axiom") {
                return <ActionAxiomCard key={a.id} action={a} {...common}
                  onModify={(changes) => modify(a.id, changes)} />;
              }
              if (a.type === "add_edge") {
                return <ActionEdgeCard key={a.id} action={a} axioms={axioms} actions={actions} {...common} />;
              }
              if (a.type === "merge_axioms") {
                return <ActionMergeCard key={a.id} action={a} axioms={axioms} {...common} />;
              }
              if (a.type === "modify_axiom") {
                return <ActionModifyAxiomCard key={a.id} action={a} axioms={axioms} {...common} />;
              }
              if (a.type === "modify_edge") {
                return <ActionModifyEdgeCard key={a.id} action={a} edges={edges} axioms={axioms} {...common} />;
              }
              if (a.type === "delete_axiom") {
                return <ActionDeleteAxiomCard key={a.id} action={a} axioms={axioms} {...common} />;
              }
              if (a.type === "delete_edge") {
                return <ActionDeleteEdgeCard key={a.id} action={a} edges={edges} axioms={axioms} {...common} />;
              }
              return null;
            })}
          </div>
        </section>

        {/* RIGHT: live graph (with invariant bar in refine sessions) */}
        <section className="col-span-4 bg-zinc-950 overflow-y-auto">
          <div className="sticky top-0 bg-zinc-950 border-b border-zinc-900 px-3 py-2 flex items-center justify-between text-[11px] text-zinc-400 gap-2">
            <span>live graph · {axioms.length} axioms · {edges.length} edges</span>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setShowGraph(true)}
                disabled={axioms.length === 0}
                className="px-2 py-0.5 rounded bg-emerald-700 hover:bg-emerald-600 text-white text-[10px] font-bold disabled:opacity-40 disabled:cursor-not-allowed"
                title="Open the interactive force-directed visualization"
              >
                visualize graph
              </button>
              <button
                onClick={() => refreshGraph(selectedEssay || undefined)}
                className="text-zinc-500 hover:text-zinc-300"
              >
                refresh
              </button>
            </div>
          </div>
          {session?.kind === "refine" && (
            <InvariantBar
              now={invariants}
              start={invariantsStart}
              snapshotId={session?.snapshot_id || null}
              onRestore={(id) => restoreSnapshot(id)}
              busy={busy}
            />
          )}
          <GraphList axioms={axioms} edges={edges} onSelect={setSelectedAxiom} selectedId={selectedAxiom?.id || null} />
        </section>
      </div>

      {/* BOTTOM: live thinking panel */}
      <ThinkingPanel
        text={thinking}
        open={thinkingOpen}
        setOpen={setThinkingOpen}
      />

      {/* GraphCanvas first; the audit modal renders AFTER it so the
          modal always sits on top in the DOM stacking order. The modal
          also uses z-[60] vs the canvas's z-50 to be doubly safe in
          case future overlays re-shuffle this. */}
      {showGraph && (
        <GraphCanvas
          axioms={axioms}
          edges={edges}
          onClose={() => setShowGraph(false)}
          onSelectAxiom={(a) => setSelectedAxiom(a)}
        />
      )}

      {selectedAxiom && (
        <AxiomDetailModal axiom={selectedAxiom} edges={edges} axioms={axioms} onClose={() => setSelectedAxiom(null)} />
      )}

      {showPredicates && (
        <PredicatesPanel
          onClose={() => setShowPredicates(false)}
          onChanged={() => refreshGraph(selectedEssay || undefined)}
        />
      )}
    </main>
  );
}

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

// Searchable essay picker — replaces the bare <select>. We have ~200
// essays in the corpus so a free-form search is the only sane UI.
// Filters by title or slug (case-insensitive). Already-extracted essays
// show their axiom count and float to the top of the list.
function EssayPicker({
  essays, selected, onSelect, disabled,
}: {
  essays: Essay[];
  selected: string;
  onSelect: (slug: string) => void;
  disabled: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlight, setHighlight] = useState(0);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const selectedMeta = essays.find((e) => e.slug === selected);

  // Filter + sort: extracted-first within each category, then alphabetical.
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const match = (e: Essay) =>
      !q ||
      e.title.toLowerCase().includes(q) ||
      e.slug.toLowerCase().includes(q);
    const list = essays.filter(match);
    list.sort((a, b) => {
      // extracted essays first (descending by count), then alphabetical.
      if ((a.n_axioms > 0) !== (b.n_axioms > 0)) {
        return a.n_axioms > 0 ? -1 : 1;
      }
      if (a.n_axioms !== b.n_axioms) return b.n_axioms - a.n_axioms;
      return a.title.localeCompare(b.title);
    });
    return list;
  }, [essays, query]);

  useEffect(() => {
    if (!open) return;
    setHighlight(0);
    // Focus the search input when the popover opens.
    requestAnimationFrame(() => inputRef.current?.focus());
  }, [open]);

  // Click-outside to close.
  useEffect(() => {
    if (!open) return;
    const onDoc = (ev: MouseEvent) => {
      if (!wrapRef.current?.contains(ev.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, [open]);

  // Keep the highlighted row visible.
  useEffect(() => {
    if (!open || !listRef.current) return;
    const el = listRef.current.querySelector<HTMLElement>(
      `[data-row-idx="${highlight}"]`,
    );
    el?.scrollIntoView({ block: "nearest" });
  }, [highlight, open, filtered.length]);

  const commit = (idx: number) => {
    const e = filtered[idx];
    if (!e) return;
    onSelect(e.slug);
    setOpen(false);
    setQuery("");
  };

  return (
    <div ref={wrapRef} className="relative">
      <button
        type="button"
        disabled={disabled}
        onClick={() => setOpen((v) => !v)}
        className="bg-zinc-950 border border-zinc-800 rounded px-2 py-1 text-xs disabled:opacity-50 hover:border-zinc-700 flex items-center gap-1.5 min-w-[18rem] max-w-[28rem]"
        title={selectedMeta ? `${selectedMeta.title} · ${selectedMeta.slug}` : "Pick an essay"}
      >
        <span className="truncate flex-1 text-left">
          {selectedMeta
            ? `${selectedMeta.title}${selectedMeta.n_axioms > 0 ? ` · ${selectedMeta.n_axioms} axioms` : ""}`
            : "Select essay…"}
        </span>
        <span className="text-zinc-600 text-[10px]">▾</span>
      </button>

      {open && (
        <div className="absolute right-0 top-full mt-1 w-[28rem] max-w-[90vw] bg-zinc-950 border border-zinc-800 rounded shadow-2xl z-50 flex flex-col">
          <div className="p-2 border-b border-zinc-900">
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => { setQuery(e.target.value); setHighlight(0); }}
              onKeyDown={(e) => {
                if (e.key === "Escape") { setOpen(false); }
                else if (e.key === "ArrowDown") { e.preventDefault(); setHighlight((h) => Math.min(h + 1, filtered.length - 1)); }
                else if (e.key === "ArrowUp")   { e.preventDefault(); setHighlight((h) => Math.max(h - 1, 0)); }
                else if (e.key === "Enter")     { e.preventDefault(); commit(highlight); }
              }}
              placeholder={`Search ${essays.length} essays by title or slug…`}
              className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1.5 text-xs outline-none focus:border-emerald-700"
            />
            <div className="text-[10px] text-zinc-600 mt-1 px-0.5">
              {filtered.length} match{filtered.length === 1 ? "" : "es"}
              <span className="ml-2 text-zinc-700">↑/↓ navigate · Enter pick · Esc close</span>
            </div>
          </div>
          <div ref={listRef} className="overflow-y-auto max-h-80">
            {filtered.length === 0 ? (
              <div className="p-3 text-xs text-zinc-500 italic">no essays match “{query}”</div>
            ) : (
              filtered.map((e, i) => {
                const isSelected = e.slug === selected;
                const isHighlighted = i === highlight;
                return (
                  <button
                    key={e.slug}
                    data-row-idx={i}
                    onClick={() => commit(i)}
                    onMouseEnter={() => setHighlight(i)}
                    className={`w-full text-left px-3 py-1.5 text-xs flex items-center gap-2 ${
                      isHighlighted ? "bg-zinc-900" : ""
                    } ${isSelected ? "border-l-2 border-emerald-500" : "border-l-2 border-transparent"}`}
                  >
                    <span className="flex-1 truncate text-zinc-200">{e.title}</span>
                    <span className="text-[10px] text-zinc-600 font-mono">{e.slug}</span>
                    {e.n_axioms > 0 && (
                      <span className="text-[10px] text-emerald-500 font-mono whitespace-nowrap">
                        {e.n_axioms}ax
                      </span>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function Header({
  essays, selectedEssay, setSelectedEssay, session, startSession, startRefine, setMode,
  pauseResume, stopSession, showRules, setShowRules,
  showPredicates, setShowPredicates,
  busy, n_axioms, n_edges,
}: {
  essays: Essay[];
  selectedEssay: string;
  setSelectedEssay: (s: string) => void;
  session: Session | null;
  startSession: (mode: "manual" | "auto") => void;
  startRefine: (mode: "manual" | "auto") => void;
  setMode: (mode: "manual" | "auto") => void;
  pauseResume: () => void;
  stopSession: () => void;
  showRules: boolean;
  setShowRules: (b: boolean) => void;
  showPredicates: boolean;
  setShowPredicates: (b: boolean) => void;
  busy: boolean;
  n_axioms: number;
  n_edges: number;
}) {
  const sessActive = !!session && session.status !== "done" && session.status !== "stopped";
  // Refine is only meaningful when the selected essay already has
  // axioms anchored to it — refining a never-extracted essay would
  // be a no-op (and the backend rejects it with a 400 anyway).
  const selectedEssayMeta = essays.find((e) => e.slug === selectedEssay);
  const canRefine = !sessActive && (selectedEssayMeta?.n_axioms ?? 0) > 0;
  return (
    <header className="border-b border-zinc-900 px-4 py-2 flex items-center gap-3 bg-black/95">
      <a href="/" className="text-emerald-400 font-bold hover:underline text-sm">paul-kg</a>
      <span className="text-zinc-600">/</span>
      <span className="text-zinc-200 font-bold">reason</span>
      <a href="/reason-test" className="text-zinc-500 hover:text-zinc-200 text-xs ml-2">/reason-test</a>
      <a href="/concepts" className="text-zinc-500 hover:text-zinc-200 text-xs">/concepts</a>
      <span className="text-[10px] text-zinc-500">FOL extraction · sonnet only · approval-gated</span>

      <div className="flex-1" />

      <EssayPicker
        essays={essays}
        selected={selectedEssay}
        onSelect={setSelectedEssay}
        disabled={sessActive}
      />

      {!sessActive ? (
        <>
          <span className="text-[10px] text-zinc-600 uppercase tracking-wider mr-1">extract</span>
          <button
            onClick={() => startSession("manual")}
            disabled={busy || !selectedEssay}
            className="px-2.5 py-1 bg-emerald-700 hover:bg-emerald-600 rounded text-white text-xs font-bold disabled:opacity-50"
            title="Per-passage extraction sweep — Sonnet reads one paragraph at a time, proposes axioms + edges, you approve."
          >
            manual
          </button>
          <button
            onClick={() => startSession("auto")}
            disabled={busy || !selectedEssay}
            className="px-2.5 py-1 bg-amber-700 hover:bg-amber-600 rounded text-white text-xs font-bold disabled:opacity-50"
            title="Same extraction sweep but actions auto-apply (no per-action approval)."
          >
            auto
          </button>
          <span className="text-zinc-700">·</span>
          <span className={`text-[10px] uppercase tracking-wider mr-1 ${canRefine ? "text-cyan-400" : "text-zinc-700"}`}
                title={canRefine ? "Holistic second-pass cleanup over this essay's axioms" : "Refine needs an essay that already has axioms — extract first."}>
            refine
          </span>
          <button
            onClick={() => startRefine("manual")}
            disabled={busy || !canRefine}
            className="px-2.5 py-1 bg-cyan-700 hover:bg-cyan-600 rounded text-white text-xs font-bold disabled:opacity-30 disabled:cursor-not-allowed"
            title="Holistic second pass — Sonnet sees the full essay + entire graph, proposes one cleanup action per turn, invariant-gated. Manual approval per action."
          >
            manual
          </button>
          <button
            onClick={() => startRefine("auto")}
            disabled={busy || !canRefine}
            className="px-2.5 py-1 bg-cyan-900 hover:bg-cyan-800 rounded text-white text-xs disabled:opacity-30 disabled:cursor-not-allowed"
            title="Same as refine-manual but actions auto-apply unless they violate the invariant gate."
          >
            auto
          </button>
        </>
      ) : (
        <>
          <span className="text-[10px] text-zinc-500">passage</span>
          <span className="text-xs text-zinc-200 tabular-nums">
            {session.current_passage_idx + 1}/{session.total_passages || "?"}
          </span>
          <ModePill mode={session.mode} setMode={setMode} disabled={session.status === "stopped"} />
          <StatusPill status={session.status} />
          <button onClick={pauseResume}
            className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-xs">
            {session.status === "paused" ? "resume" : "pause"}
          </button>
          <button onClick={stopSession}
            className="px-2 py-1 bg-red-900 hover:bg-red-800 rounded text-xs text-red-100">
            stop
          </button>
        </>
      )}

      <span className="text-[10px] text-zinc-500 ml-3">
        graph: {n_axioms} axioms · {n_edges} edges
      </span>
      <button
        onClick={() => setShowPredicates(true)}
        className="px-2 py-1 bg-zinc-900 hover:bg-zinc-800 rounded text-xs text-zinc-300"
        title="Browse and merge near-duplicate predicates"
      >
        predicates
      </button>
      <button
        onClick={() => setShowRules(!showRules)}
        className="px-2 py-1 bg-zinc-900 hover:bg-zinc-800 rounded text-xs text-zinc-300"
      >
        {showRules ? "hide" : "show"} rules
      </button>
    </header>
  );
}

function ModePill({ mode, setMode, disabled }: {
  mode: "manual" | "auto";
  setMode: (m: "manual" | "auto") => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex border border-zinc-800 rounded overflow-hidden text-[10px]">
      <button
        onClick={() => setMode("manual")} disabled={disabled}
        className={`px-2 py-1 ${mode === "manual" ? "bg-emerald-700 text-white" : "bg-zinc-900 text-zinc-400"} disabled:opacity-50`}
      >
        manual
      </button>
      <button
        onClick={() => setMode("auto")} disabled={disabled}
        className={`px-2 py-1 ${mode === "auto" ? "bg-amber-700 text-white" : "bg-zinc-900 text-zinc-400"} disabled:opacity-50`}
      >
        auto
      </button>
    </div>
  );
}

function StatusPill({ status }: { status: Session["status"] }) {
  const colors: Record<string, string> = {
    running: "bg-emerald-900 text-emerald-200",
    paused: "bg-amber-900 text-amber-200",
    done: "bg-zinc-800 text-zinc-300",
    stopped: "bg-red-900 text-red-200",
    idle: "bg-zinc-900 text-zinc-400",
  };
  return (
    <span className={`px-2 py-0.5 rounded text-[10px] ${colors[status] || "bg-zinc-900"}`}>
      {status}
    </span>
  );
}

function PassagePanel({ passage, session }: {
  passage: { text: string; passage_id: string } | null;
  session: Session | null;
}) {
  if (!session) {
    return (
      <div className="text-zinc-600 text-xs italic">
        Pick an essay and start a session.
      </div>
    );
  }
  if (!passage) {
    return (
      <div className="text-zinc-600 text-xs italic">
        Loading first passage…
      </div>
    );
  }
  return (
    <div className="space-y-2">
      <div className="text-[10px] text-zinc-500 uppercase tracking-wider">
        {passage.passage_id}
      </div>
      <div className="text-zinc-200 text-sm leading-relaxed whitespace-pre-wrap">
        {passage.text}
      </div>
    </div>
  );
}

function StrengthBadge({ s }: { s: string | null }) {
  if (!s) return null;
  const colors: Record<string, string> = {
    "near-universal": "bg-violet-900 text-violet-100",
    "strong": "bg-emerald-900 text-emerald-100",
    "usual": "bg-cyan-900 text-cyan-100",
    "sometimes": "bg-amber-900 text-amber-100",
    "rare": "bg-zinc-800 text-zinc-300",
  };
  return <span className={`px-1.5 py-0.5 rounded text-[10px] ${colors[s] || "bg-zinc-800"}`}>{s}</span>;
}

function ActionAxiomCard({ action, onApprove, onReject, onModify }: {
  action: Action;
  onApprove: () => void;
  onReject: (notes?: string) => void;
  onModify: (changes: Record<string, unknown>) => void;
}) {
  const p = action.payload as Record<string, string>;
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState({
    natural: String(p.natural || ""),
    formal: String(p.formal || ""),
    verbatim: String(p.verbatim || ""),
    strength: String(p.strength || "usual"),
    modality: String(p.modality || "default"),
    scope: String(p.scope || "generic"),
    frame: String(p.frame || ""),
    predicate: String(p.predicate || ""),
  });
  return (
    <div className="border border-emerald-900/60 bg-emerald-950/20 rounded p-3 space-y-2">
      <div className="flex items-center gap-2">
        <span className="px-1.5 py-0.5 bg-emerald-800 text-emerald-100 text-[10px] rounded">+ axiom</span>
        <code className="text-[10px] text-emerald-300">{p.predicate}</code>
        <StrengthBadge s={p.strength} />
        <span className="text-[10px] text-zinc-500">{p.modality} · {p.scope}</span>
        {p.is_new_predicate && (
          <span className="px-1.5 py-0.5 bg-violet-900 text-violet-100 text-[10px] rounded" title={p.predicate_definition}>
            new predicate
          </span>
        )}
      </div>

      {!editing ? (
        <>
          <div className="text-zinc-100 text-sm">{p.natural}</div>
          {p.frame && (
            <div className="text-[11px] italic text-emerald-300/80">PG voice: "{p.frame}"</div>
          )}
          {p.formal && (
            <details className="text-[10px]">
              <summary className="cursor-pointer text-zinc-500">formal</summary>
              <code className="block mt-1 text-cyan-300 font-mono whitespace-pre-wrap">{p.formal}</code>
            </details>
          )}
          <div className="border-l-2 border-zinc-800 pl-2 text-[11px] text-zinc-400 italic">
            "{p.verbatim}"
          </div>
          <div className="text-[10px] text-zinc-500">
            <span className="text-zinc-600 uppercase">why: </span>{action.reason}
          </div>
        </>
      ) : (
        <div className="space-y-1.5 text-[11px]">
          {(["natural", "formal", "verbatim", "frame"] as const).map((k) => (
            <div key={k}>
              <div className="text-zinc-500 uppercase text-[9px]">{k}</div>
              <textarea
                value={draft[k]}
                onChange={(e) => setDraft((d) => ({ ...d, [k]: e.target.value }))}
                rows={k === "natural" || k === "verbatim" ? 2 : 1}
                className="w-full bg-zinc-950 border border-zinc-800 rounded p-1 text-zinc-100 text-[11px] font-mono"
              />
            </div>
          ))}
          <div className="grid grid-cols-3 gap-2">
            {(["strength", "modality", "scope"] as const).map((k) => (
              <div key={k}>
                <div className="text-zinc-500 uppercase text-[9px]">{k}</div>
                <input
                  value={draft[k]}
                  onChange={(e) => setDraft((d) => ({ ...d, [k]: e.target.value }))}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded p-1 text-zinc-100 text-[11px] font-mono"
                />
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="flex gap-2 pt-1">
        {!editing ? (
          <>
            <button onClick={onApprove}
              className="px-2 py-1 bg-emerald-700 hover:bg-emerald-600 rounded text-white text-xs font-bold">
              approve
            </button>
            <button onClick={() => onReject()}
              className="px-2 py-1 bg-red-900 hover:bg-red-800 rounded text-red-100 text-xs">
              reject
            </button>
            <button onClick={() => setEditing(true)}
              className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-100 text-xs">
              modify
            </button>
          </>
        ) : (
          <>
            <button
              onClick={() => { onModify(draft); setEditing(false); }}
              className="px-2 py-1 bg-emerald-700 hover:bg-emerald-600 rounded text-white text-xs font-bold">
              save & approve
            </button>
            <button onClick={() => setEditing(false)}
              className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-100 text-xs">
              cancel
            </button>
          </>
        )}
      </div>
    </div>
  );
}

function ActionEdgeCard({ action, axioms, actions, onApprove, onReject }: {
  action: Action;
  axioms: Axiom[];
  actions: Action[];
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const p = action.payload as Record<string, string>;
  // Resolve display labels for from/to: existing axiom by id, or
  // sibling action by this:N.
  const labelFor = (idOrPlaceholder: string): string => {
    if (idOrPlaceholder?.startsWith("this:")) {
      const n = Number(idOrPlaceholder.split(":")[1]);
      const sib = actions.filter((a) => a.type === "add_axiom" && a.passage_id === action.passage_id)[n];
      return sib ? `(sibling) ${(sib.payload as { natural?: string }).natural?.slice(0, 60) || sib.id}` : idOrPlaceholder;
    }
    const a = axioms.find((x) => x.id === idOrPlaceholder);
    return a ? `${a.id} · ${a.natural.slice(0, 60)}` : idOrPlaceholder;
  };
  return (
    <div className="border border-cyan-900/60 bg-cyan-950/20 rounded p-3 space-y-1.5">
      <div className="flex items-center gap-2">
        <span className="px-1.5 py-0.5 bg-cyan-800 text-cyan-100 text-[10px] rounded">+ edge</span>
        <code className="text-[10px] text-cyan-300">{p.type}</code>
        {p.strength && <StrengthBadge s={p.strength} />}
      </div>
      <div className="text-zinc-100 text-sm">{p.natural}</div>
      <div className="text-[11px] text-zinc-400 grid grid-cols-[auto,1fr] gap-x-2 gap-y-0.5">
        <span className="text-zinc-500">from</span><span>{labelFor(p.from_axiom_id)}</span>
        <span className="text-zinc-500">to</span><span>{labelFor(p.to_axiom_id)}</span>
        {p.condition && <><span className="text-zinc-500">when</span><span className="italic">{p.condition}</span></>}
      </div>
      <div className="text-[10px] text-zinc-500">
        <span className="text-zinc-600 uppercase">why: </span>{action.reason}
      </div>
      <div className="flex gap-2 pt-1">
        <button onClick={onApprove}
          className="px-2 py-1 bg-cyan-700 hover:bg-cyan-600 rounded text-white text-xs font-bold">
          approve
        </button>
        <button onClick={() => onReject()}
          className="px-2 py-1 bg-red-900 hover:bg-red-800 rounded text-red-100 text-xs">
          reject
        </button>
      </div>
    </div>
  );
}

function GraphList({ axioms, edges, onSelect, selectedId }: {
  axioms: Axiom[];
  edges: Edge[];
  onSelect: (a: Axiom) => void;
  selectedId: string | null;
}) {
  const edgesByFrom = useMemo(() => {
    const m = new Map<string, Edge[]>();
    for (const e of edges) {
      if (!m.has(e.from_axiom_id)) m.set(e.from_axiom_id, []);
      m.get(e.from_axiom_id)!.push(e);
    }
    return m;
  }, [edges]);

  if (axioms.length === 0) {
    return <div className="p-4 text-zinc-600 text-xs italic">(graph is empty — approve an axiom to start populating it)</div>;
  }
  return (
    <div className="p-3 space-y-2">
      {axioms.map((a) => {
        const outgoing = edgesByFrom.get(a.id) || [];
        const isSel = a.id === selectedId;
        return (
          <div key={a.id}
            onClick={() => onSelect(a)}
            className={`border rounded p-2 cursor-pointer ${isSel ? "border-emerald-700 bg-emerald-950/30" : "border-zinc-800 bg-zinc-900/40 hover:border-zinc-700"}`}
          >
            <div className="flex items-center gap-2">
              <code className="text-[10px] text-zinc-400">{a.id}</code>
              <code className="text-[10px] text-emerald-400">{a.predicate}</code>
              <StrengthBadge s={a.strength} />
              {a.approved_by && (
                <span className={`text-[9px] px-1 rounded ${a.approved_by === "auto" ? "bg-amber-900 text-amber-200" : "bg-zinc-800 text-zinc-300"}`}>
                  {a.approved_by}
                </span>
              )}
            </div>
            <div className="text-zinc-100 text-xs mt-1">{a.natural}</div>
            {outgoing.length > 0 && (
              <div className="mt-1 text-[10px] text-zinc-500">
                {outgoing.length} outgoing edge{outgoing.length === 1 ? "" : "s"}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

function AxiomDetailModal({ axiom, edges, axioms, onClose }: {
  axiom: Axiom;
  edges: Edge[];
  axioms: Axiom[];
  onClose: () => void;
}) {
  const outgoing = edges.filter((e) => e.from_axiom_id === axiom.id);
  const incoming = edges.filter((e) => e.to_axiom_id === axiom.id);
  const byId = new Map(axioms.map((a) => [a.id, a]));
  return (
    <div className="fixed inset-0 bg-black/80 z-[60] flex items-center justify-center p-6" onClick={onClose}>
      <div onClick={(e) => e.stopPropagation()}
        className="bg-zinc-950 border border-zinc-800 rounded-lg max-w-3xl w-full max-h-[85vh] overflow-y-auto p-5 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <code className="text-xs text-zinc-400">{axiom.id}</code>
            <code className="text-xs text-emerald-400">{axiom.predicate}</code>
            <StrengthBadge s={axiom.strength} />
            <span className="text-[10px] text-zinc-500">{axiom.modality} · {axiom.scope}</span>
          </div>
          <button onClick={onClose} className="text-zinc-400 hover:text-zinc-100 text-xs">close ✕</button>
        </div>
        <div className="text-zinc-100 text-sm">{axiom.natural}</div>
        {axiom.frame && (
          <div className="text-[11px] italic text-emerald-300/80">PG voice: "{axiom.frame}"</div>
        )}
        {axiom.formal && (
          <div>
            <div className="text-[10px] text-zinc-500 uppercase mb-1">formal</div>
            <code className="block bg-zinc-900 border border-zinc-800 rounded p-2 text-cyan-300 text-[11px] whitespace-pre-wrap">{axiom.formal}</code>
          </div>
        )}
        <div>
          <div className="text-[10px] text-zinc-500 uppercase mb-1">verbatim ({axiom.essay_slug}#p{axiom.paragraph_idx})</div>
          <div className="border-l-2 border-zinc-800 pl-2 text-[11px] text-zinc-300 italic whitespace-pre-wrap">
            "{axiom.verbatim}"
          </div>
        </div>
        <div>
          <div className="text-[10px] text-zinc-500 uppercase mb-1">extractor reason</div>
          <div className="text-[11px] text-zinc-400">{axiom.extractor_reason}</div>
        </div>
        {(outgoing.length > 0 || incoming.length > 0) && (
          <div className="space-y-3 pt-1">
            <div>
              <div className="text-[10px] text-zinc-500 uppercase mb-1.5 flex items-center gap-2">
                <span>outgoing — this axiom connects to</span>
                <span className="text-zinc-600">({outgoing.length})</span>
              </div>
              <div className="space-y-1.5">
                {outgoing.length === 0 && (
                  <div className="text-[11px] text-zinc-600 italic">(no outgoing edges)</div>
                )}
                {outgoing.map((e) => (
                  <ConnectionRow
                    key={e.id} edge={e} direction="out"
                    other={byId.get(e.to_axiom_id)}
                  />
                ))}
              </div>
            </div>
            <div>
              <div className="text-[10px] text-zinc-500 uppercase mb-1.5 flex items-center gap-2">
                <span>incoming — these axioms point to this one</span>
                <span className="text-zinc-600">({incoming.length})</span>
              </div>
              <div className="space-y-1.5">
                {incoming.length === 0 && (
                  <div className="text-[11px] text-zinc-600 italic">(no incoming edges)</div>
                )}
                {incoming.map((e) => (
                  <ConnectionRow
                    key={e.id} edge={e} direction="in"
                    other={byId.get(e.from_axiom_id)}
                  />
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// Edge type → color tokens. Mirrors the canvas legend so the modal,
// the action cards, and the visualizer all use the same vocabulary.
const EDGE_TONES: Record<string, { fg: string; bg: string; border: string }> = {
  implies:     { fg: "text-cyan-300",   bg: "bg-cyan-950/40",   border: "border-cyan-900/60" },
  refines:     { fg: "text-violet-300", bg: "bg-violet-950/40", border: "border-violet-900/60" },
  overrides:   { fg: "text-amber-300",  bg: "bg-amber-950/40",  border: "border-amber-900/60" },
  contradicts: { fg: "text-red-300",    bg: "bg-red-950/40",    border: "border-red-900/60" },
  supports:    { fg: "text-zinc-300",   bg: "bg-zinc-900/60",   border: "border-zinc-800" },
  equivalent:  { fg: "text-emerald-300",bg: "bg-emerald-950/40",border: "border-emerald-900/60" },
};

function ConnectionRow({ edge, other, direction }: {
  edge: Edge;
  other: Axiom | undefined;
  direction: "in" | "out";
}) {
  const tone = EDGE_TONES[edge.type] || EDGE_TONES.supports;
  // Direction phrasing: outgoing reads naturally as "→ <verb> → other";
  // incoming flips to show the source first so the user can follow the
  // actual direction of the edge in the graph.
  return (
    <div className={`rounded border ${tone.border} ${tone.bg} p-2`}>
      <div className="flex items-center gap-1.5 text-[10px] mb-1 flex-wrap">
        <code className={`px-1.5 py-0.5 rounded bg-zinc-900 ${tone.fg} font-bold`}>
          {direction === "out" ? `→ ${edge.type} →` : `← ${edge.type} ←`}
        </code>
        {edge.strength && <StrengthBadge s={edge.strength} />}
        {edge.condition && (
          <span className="text-zinc-400 italic" title="Condition for the edge to fire">
            when {edge.condition}
          </span>
        )}
      </div>
      {edge.natural && (
        <div className="text-[11px] text-zinc-300 mb-1.5 italic">"{edge.natural}"</div>
      )}
      {other ? (
        <div className="bg-black/40 border border-zinc-900 rounded p-1.5">
          <div className="flex items-center gap-2 text-[10px] mb-0.5">
            <code className="text-zinc-400">{other.id}</code>
            <code className="text-emerald-400">{other.predicate}</code>
            <StrengthBadge s={other.strength} />
            <span className="text-zinc-500 text-[9px]">{other.essay_slug}#p{other.paragraph_idx}</span>
          </div>
          <div className="text-zinc-100 text-[11px]">{other.natural}</div>
          {other.verbatim && (
            <details className="mt-1 text-[10px]">
              <summary className="cursor-pointer text-zinc-500 hover:text-zinc-300">verbatim</summary>
              <div className="border-l-2 border-zinc-800 pl-2 mt-1 text-zinc-400 italic whitespace-pre-wrap">
                "{other.verbatim}"
              </div>
            </details>
          )}
        </div>
      ) : (
        <div className="text-[10px] text-amber-300">
          (target axiom <code>{direction === "out" ? edge.to_axiom_id : edge.from_axiom_id}</code> not in current graph view)
        </div>
      )}
      {edge.extractor_reason && (
        <div className="text-[10px] text-zinc-500 mt-1.5">
          <span className="text-zinc-600 uppercase">why this edge: </span>
          {edge.extractor_reason}
        </div>
      )}
    </div>
  );
}

function ThinkingPanel({ text, open, setOpen }: {
  text: string;
  open: boolean;
  setOpen: (b: boolean) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (ref.current && open) {
      ref.current.scrollTop = ref.current.scrollHeight;
    }
  }, [text, open]);
  return (
    <div className="border-t border-zinc-900 bg-black">
      <button
        onClick={() => setOpen(!open)}
        className="w-full px-4 py-1.5 text-left text-[11px] text-zinc-500 hover:bg-zinc-950 flex justify-between"
      >
        <span>extractor's thinking · {text.length} chars</span>
        <span>{open ? "▼" : "▲"}</span>
      </button>
      {open && (
        <div ref={ref} className="max-h-48 overflow-y-auto px-4 py-2 text-[11px] text-zinc-400 whitespace-pre-wrap font-mono">
          {text || "(no thoughts yet — extractor is loading…)"}
        </div>
      )}
    </div>
  );
}

function SessionSummary({
  status, startCounts, currentCounts, essaySlug, kind, snapshotId,
  invariants, invariantsStart,
  onVisualize, onRefine, onRestore, onDismiss,
}: {
  status: "done" | "stopped";
  startCounts: { axioms: number; edges: number } | null;
  currentCounts: { axioms: number; edges: number };
  essaySlug: string;
  kind: "extract" | "refine";
  snapshotId: string | null;
  invariants: Invariants | null;
  invariantsStart: Invariants | null;
  onVisualize: () => void;
  onRefine: (mode: "manual" | "auto") => void;
  onRestore: (snapshotId: string) => void;
  onDismiss: () => void;
}) {
  const deltaAxioms = currentCounts.axioms - (startCounts?.axioms ?? currentCounts.axioms);
  const deltaEdges = currentCounts.edges - (startCounts?.edges ?? currentCounts.edges);
  const isRefine = kind === "refine";
  const tone = status === "done"
    ? "border-emerald-700 bg-emerald-950/40 text-emerald-100"
    : "border-amber-700 bg-amber-950/40 text-amber-100";

  const fmt = (n: number) => n >= 0 ? `+${n}` : `${n}`;
  const verbatimDelta = isRefine && invariants && invariantsStart
    ? invariants.verbatim_diversity - invariantsStart.verbatim_diversity
    : 0;
  const paragraphDelta = isRefine && invariants && invariantsStart
    ? invariants.paragraph_coverage - invariantsStart.paragraph_coverage
    : 0;

  return (
    <div className={`border rounded-lg p-4 ${tone} space-y-3`}>
      <div className="flex items-center justify-between">
        <div className="text-xs uppercase tracking-wider opacity-70">
          {isRefine ? "refine" : "extract"} session {status}
        </div>
        <button
          onClick={onDismiss}
          className="text-[10px] text-zinc-400 hover:text-zinc-100"
          title="Dismiss summary and start a new session"
        >
          dismiss ✕
        </button>
      </div>
      <div className="text-2xl font-bold">
        {fmt(deltaAxioms)} axioms · {fmt(deltaEdges)} edges
      </div>
      {isRefine && invariants && invariantsStart && (
        <div className="text-[11px] opacity-80 space-y-0.5">
          <div>paragraph_coverage: <span className="font-bold">{invariants.paragraph_coverage}</span> ({fmt(paragraphDelta)})</div>
          <div>verbatim_diversity: <span className="font-bold">{invariants.verbatim_diversity}</span> chars ({fmt(verbatimDelta)})</div>
        </div>
      )}
      <div className="text-xs opacity-80">
        from <code className="text-emerald-300">{essaySlug}</code>
      </div>
      <div className="text-[11px] opacity-60">
        Graph total: {currentCounts.axioms} axioms · {currentCounts.edges} edges.
        {!isRefine && status === "done" && " The extractor processed every passage in the essay."}
        {!isRefine && status === "stopped" && " You stopped the session early — passages after the current one were not processed."}
        {isRefine && status === "done" && " The refiner ran until it emitted done or hit the step budget."}
        {isRefine && status === "stopped" && " You stopped the refine session early."}
      </div>
      <div className="flex flex-wrap gap-2 pt-1">
        <button
          onClick={onVisualize}
          className="px-3 py-1.5 bg-emerald-700 hover:bg-emerald-600 text-white rounded text-xs font-bold"
        >
          visualize graph →
        </button>
        {!isRefine && (
          <>
            <button
              onClick={() => onRefine("manual")}
              className="px-3 py-1.5 bg-cyan-700 hover:bg-cyan-600 text-white rounded text-xs font-bold"
              title="Holistic second pass over this essay's axioms — full essay + entire graph in one prompt, one action per turn, manual approval."
            >
              refine this essay (manual)
            </button>
            <button
              onClick={() => onRefine("auto")}
              className="px-3 py-1.5 bg-cyan-900 hover:bg-cyan-800 text-white rounded text-xs"
              title="Same as manual but actions auto-apply if they don't violate invariants."
            >
              refine (auto)
            </button>
          </>
        )}
        {isRefine && snapshotId && (
          <button
            onClick={() => onRestore(snapshotId)}
            className="px-3 py-1.5 bg-red-900 hover:bg-red-800 text-red-100 rounded text-xs"
            title="Roll the graph back to its pre-refine state. Cannot be undone."
          >
            undo all refinement
          </button>
        )}
        <button
          onClick={onDismiss}
          className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 text-zinc-100 rounded text-xs"
        >
          start another session
        </button>
      </div>
    </div>
  );
}


type PredicateRow = {
  name: string;
  arity: number;
  description: string;
  axiom_count: number;
};

function PredicatesPanel({ onClose, onChanged }: {
  onClose: () => void;
  onChanged: () => void;
}) {
  const [preds, setPreds] = useState<PredicateRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [from, setFrom] = useState<string>("");
  const [to, setTo] = useState<string>("");
  const [filter, setFilter] = useState<string>("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const r = await fetch(`${BACKEND}/api/reason/predicates`);
      const d = await r.json();
      setPreds((d.predicates || []) as PredicateRow[]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const filtered = preds.filter((p) =>
    !filter || p.name.toLowerCase().includes(filter.toLowerCase())
            || p.description.toLowerCase().includes(filter.toLowerCase())
  );

  const doMerge = async () => {
    if (!from || !to || from === to) return;
    setBusy(true); setMsg(null);
    try {
      const r = await fetch(`${BACKEND}/api/reason/predicates/merge`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from_predicate: from, to_predicate: to }),
      });
      const d = await r.json();
      if (!r.ok) throw new Error(d.detail || JSON.stringify(d));
      setMsg(`merged: ${d.axioms_rebound} axiom${d.axioms_rebound === 1 ? "" : "s"} rebound from ${from} → ${to}`);
      setFrom(""); setTo("");
      await refresh();
      onChanged();
    } catch (e) {
      setMsg(`error: ${e}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-[60] bg-black/85 flex items-center justify-center p-4" onClick={onClose}>
      <div onClick={(e) => e.stopPropagation()}
        className="bg-zinc-950 border border-zinc-800 rounded-lg max-w-5xl w-full max-h-[88vh] overflow-hidden flex flex-col">
        {/* Header */}
        <div className="px-4 py-3 border-b border-zinc-900 flex items-center gap-3">
          <span className="text-emerald-400 font-bold text-sm">predicates</span>
          <span className="text-zinc-500 text-xs">{preds.length} total · click two rows to merge near-duplicates</span>
          <div className="flex-1" />
          <input
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="filter…"
            className="bg-zinc-900 border border-zinc-800 rounded px-2 py-1 text-xs text-zinc-100 w-56"
          />
          <button onClick={onClose} className="text-zinc-400 hover:text-zinc-100 text-xs">close ✕</button>
        </div>

        {/* Merge bar (sticky) */}
        <div className="px-4 py-2 border-b border-zinc-900 bg-zinc-900/40 flex items-center gap-2 text-xs">
          <span className="text-zinc-500">merge</span>
          <code className={`px-1.5 py-0.5 rounded ${from ? "bg-red-950 text-red-200 border border-red-900" : "bg-zinc-900 text-zinc-600 border border-zinc-800"}`}>
            {from || "(pick FROM)"}
          </code>
          <span className="text-zinc-500">into</span>
          <code className={`px-1.5 py-0.5 rounded ${to ? "bg-emerald-950 text-emerald-200 border border-emerald-900" : "bg-zinc-900 text-zinc-600 border border-zinc-800"}`}>
            {to || "(pick TO)"}
          </code>
          <button
            onClick={doMerge}
            disabled={busy || !from || !to || from === to}
            className="px-3 py-1 bg-emerald-700 hover:bg-emerald-600 rounded text-white text-[11px] font-bold disabled:opacity-40"
          >
            {busy ? "merging…" : "merge"}
          </button>
          {(from || to) && (
            <button
              onClick={() => { setFrom(""); setTo(""); }}
              className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-300 text-[11px]"
            >
              clear
            </button>
          )}
          {msg && <span className="ml-3 text-[11px] text-zinc-300">{msg}</span>}
        </div>

        {/* List */}
        <div className="flex-1 overflow-y-auto p-3 space-y-1">
          {loading ? (
            <div className="text-zinc-500 text-xs italic">loading…</div>
          ) : filtered.length === 0 ? (
            <div className="text-zinc-600 text-xs italic">no predicates</div>
          ) : filtered.map((p) => {
            const isFrom = p.name === from;
            const isTo   = p.name === to;
            return (
              <div
                key={p.name}
                className={`grid grid-cols-[1fr,auto,auto] gap-3 items-center p-2 rounded border text-xs ${
                  isFrom ? "border-red-700 bg-red-950/40"
                  : isTo ? "border-emerald-700 bg-emerald-950/40"
                  : "border-zinc-900 bg-zinc-900/40 hover:border-zinc-700"
                }`}
              >
                <div>
                  <div className="flex items-center gap-2">
                    <code className="text-emerald-400 font-bold">{p.name}</code>
                    <span className="text-[10px] text-zinc-500">/{p.arity}</span>
                    <span className="text-[10px] text-zinc-500">· {p.axiom_count} axiom{p.axiom_count === 1 ? "" : "s"}</span>
                  </div>
                  <div className="text-[11px] text-zinc-300 mt-0.5">{p.description}</div>
                </div>
                <button
                  onClick={() => setFrom(p.name === from ? "" : p.name)}
                  disabled={p.name === to}
                  className={`px-2 py-1 rounded text-[10px] border ${
                    isFrom ? "bg-red-700 text-white border-red-600"
                           : "bg-zinc-900 text-zinc-300 border-zinc-800 hover:border-red-700"
                  } disabled:opacity-30`}
                  title="Mark as the predicate that will be removed"
                >
                  set FROM
                </button>
                <button
                  onClick={() => setTo(p.name === to ? "" : p.name)}
                  disabled={p.name === from}
                  className={`px-2 py-1 rounded text-[10px] border ${
                    isTo ? "bg-emerald-700 text-white border-emerald-600"
                         : "bg-zinc-900 text-zinc-300 border-zinc-800 hover:border-emerald-700"
                  } disabled:opacity-30`}
                  title="Mark as the predicate to merge INTO (this one survives)"
                >
                  set TO
                </button>
              </div>
            );
          })}
        </div>

        <div className="px-4 py-2 border-t border-zinc-900 text-[10px] text-zinc-500">
          merging removes the FROM predicate and rebinds all its axioms to TO. each rebound axiom gets a marker in its <code>extractor_reason</code> recording the original predicate name. the action is irreversible via the API.
        </div>
      </div>
    </div>
  );
}


function RulesPanel({ rules, onClose }: { rules: Rule[]; onClose: () => void }) {
  return (
    <div className="border-b border-zinc-900 bg-zinc-950 px-4 py-3 space-y-2">
      <div className="flex items-center justify-between">
        <div className="text-zinc-300 text-xs font-bold">10 named inference rules · the reasoner cites these by id</div>
        <button onClick={onClose} className="text-zinc-500 hover:text-zinc-300 text-xs">hide ✕</button>
      </div>
      <div className="grid grid-cols-2 gap-2">
        {rules.map((r) => (
          <div key={r.id} className="border border-zinc-800 rounded p-2">
            <div className="text-[10px] text-emerald-400 font-bold">{r.id} · {r.name}</div>
            <div className="text-[11px] text-zinc-200 mt-0.5">{r.natural}</div>
            <div className="text-[10px] text-zinc-500 mt-1 italic">{r.example}</div>
          </div>
        ))}
      </div>
    </div>
  );
}


// ---------------------------------------------------------------------------
// Refine-only components
// ---------------------------------------------------------------------------

/**
 * The LEFT-panel essay view used during a refine session. Shows every
 * paragraph in order, with a small badge in the right margin counting
 * how many approved axioms anchor on that paragraph. Empty paragraphs
 * (no anchored axiom) get a faded "no anchor" pill so the refiner's
 * "this paragraph has nothing" calls are visible to the user.
 */
function FullEssayPanel({ paragraphs, axioms, session, refiningStep }: {
  paragraphs: EssayParagraph[];
  axioms: Axiom[];
  session: Session;
  refiningStep: { step: number; max: number } | null;
}) {
  const countByPara = useMemo(() => {
    const m = new Map<number, number>();
    for (const a of axioms) m.set(a.paragraph_idx, (m.get(a.paragraph_idx) || 0) + 1);
    return m;
  }, [axioms]);
  if (!paragraphs.length) {
    return (
      <div className="text-zinc-600 text-xs italic">
        loading {session.essay_slug}…
      </div>
    );
  }
  return (
    <div className="space-y-3">
      <div className="text-[10px] uppercase tracking-wider text-cyan-400 flex items-center gap-2">
        <span>refining · {session.essay_slug}</span>
        {refiningStep && (
          <span className="text-zinc-500">step {refiningStep.step}/{refiningStep.max}</span>
        )}
      </div>
      <div className="text-[11px] text-zinc-500 italic leading-relaxed">
        Full essay below. The badge in the margin counts approved axioms anchored on each paragraph. The refiner sees this same view (plus all related axioms in the graph).
      </div>
      <div className="space-y-2">
        {paragraphs.map((p) => {
          const n = countByPara.get(p.paragraph_idx) || 0;
          return (
            <div key={p.paragraph_idx} className="grid grid-cols-[auto,1fr] gap-2 items-start">
              <div className="flex flex-col items-end gap-1 pt-1 min-w-[44px]">
                <span className="text-[9px] text-zinc-600 font-mono">p{p.paragraph_idx}</span>
                {n > 0 ? (
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-950/60 border border-emerald-900 text-emerald-300 font-mono">
                    {n} ax
                  </span>
                ) : (
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-600 font-mono">
                    —
                  </span>
                )}
              </div>
              <div className={`text-[12px] leading-relaxed whitespace-pre-wrap ${n > 0 ? "text-zinc-200" : "text-zinc-500"}`}>
                {p.text}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}


/**
 * Live invariant counters shown above the graph list during refine.
 * paragraph_coverage is a hard floor (red if below start); verbatim
 * diversity has a session-budget bar (10% of start chars).
 */
function InvariantBar({ now, start, snapshotId, onRestore, busy }: {
  now: Invariants | null;
  start: Invariants | null;
  snapshotId: string | null;
  onRestore: (id: string) => void;
  busy: boolean;
}) {
  if (!now || !start) {
    return (
      <div className="px-3 py-2 border-b border-zinc-900 text-[10px] text-zinc-600 italic">
        invariants pending…
      </div>
    );
  }
  const startVerb = Math.max(1, start.verbatim_diversity);
  const used = startVerb - now.verbatim_diversity;
  const usedPct = Math.max(0, Math.min(100, (used / startVerb) * 100));
  const budgetPct = Math.max(0, Math.min(100, (used / (startVerb * 0.10)) * 100));
  const paragraphsDelta = now.paragraph_coverage - start.paragraph_coverage;
  return (
    <div className="px-3 py-2 border-b border-zinc-900 bg-zinc-900/40 space-y-1.5">
      <div className="flex items-center justify-between text-[10px] text-zinc-400">
        <span className="font-bold uppercase tracking-wider text-cyan-400">invariants</span>
        {snapshotId && (
          <button
            onClick={() => onRestore(snapshotId)}
            disabled={busy}
            className="px-2 py-0.5 bg-red-900 hover:bg-red-800 rounded text-red-100 text-[10px] font-bold disabled:opacity-40"
            title="Restore the snapshot taken before refinement started"
          >
            undo all refinement
          </button>
        )}
      </div>
      <div className="grid grid-cols-2 gap-3 text-[10px]">
        <div>
          <div className="text-zinc-500">paragraph_coverage</div>
          <div className={`font-mono font-bold ${paragraphsDelta < 0 ? "text-red-300" : "text-emerald-300"}`}>
            {now.paragraph_coverage} <span className="text-zinc-500">({paragraphsDelta >= 0 ? "+" : ""}{paragraphsDelta})</span>
          </div>
          <div className="text-zinc-600 text-[9px]">strict floor — cannot drop</div>
        </div>
        <div>
          <div className="text-zinc-500 flex items-center gap-1">
            verbatim_diversity
            <span className="text-zinc-600">({usedPct.toFixed(1)}% used)</span>
          </div>
          <div className="font-mono font-bold text-zinc-200">
            {now.verbatim_diversity}<span className="text-zinc-500"> / {start.verbatim_diversity}</span>
          </div>
          <div className="h-1 bg-zinc-900 rounded mt-0.5 overflow-hidden">
            <div
              className={`h-full ${budgetPct > 80 ? "bg-red-500" : budgetPct > 50 ? "bg-amber-500" : "bg-cyan-500"}`}
              style={{ width: `${budgetPct}%` }}
              title={`${used} of ${Math.floor(startVerb * 0.10)} char budget used`}
            />
          </div>
        </div>
      </div>
    </div>
  );
}


// ---------------------------------------------------------------------------
// Refine action cards (merge / modify / delete)
// ---------------------------------------------------------------------------

function ActionShell({ tone, label, badge, action, children, onApprove, onReject }: {
  tone: "cyan" | "amber" | "violet" | "red";
  label: string;
  badge?: React.ReactNode;
  action: Action;
  children: React.ReactNode;
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const tones = {
    cyan:   "border-cyan-900/60 bg-cyan-950/20",
    amber:  "border-amber-900/60 bg-amber-950/20",
    violet: "border-violet-900/60 bg-violet-950/20",
    red:    "border-red-900/60 bg-red-950/20",
  } as const;
  const pill = {
    cyan:   "bg-cyan-800 text-cyan-100",
    amber:  "bg-amber-800 text-amber-100",
    violet: "bg-violet-800 text-violet-100",
    red:    "bg-red-800 text-red-100",
  } as const;
  return (
    <div className={`border rounded p-3 space-y-2 ${tones[tone]}`}>
      <div className="flex items-center gap-2 flex-wrap">
        <span className={`px-1.5 py-0.5 text-[10px] rounded ${pill[tone]}`}>{label}</span>
        {badge}
      </div>
      {children}
      <div className="text-[10px] text-zinc-500">
        <span className="text-zinc-600 uppercase">why: </span>{action.reason}
      </div>
      <div className="flex gap-2 pt-1">
        <button onClick={onApprove}
          className="px-2 py-1 bg-emerald-700 hover:bg-emerald-600 rounded text-white text-xs font-bold">
          approve
        </button>
        <button onClick={() => onReject()}
          className="px-2 py-1 bg-red-900 hover:bg-red-800 rounded text-red-100 text-xs">
          reject
        </button>
      </div>
    </div>
  );
}

function ActionMergeCard({ action, axioms, onApprove, onReject }: {
  action: Action;
  axioms: Axiom[];
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const p = action.payload as { winner_id?: string; loser_id?: string; canonical_verbatim?: string };
  const winner = axioms.find((a) => a.id === p.winner_id);
  const loser = axioms.find((a) => a.id === p.loser_id);
  return (
    <ActionShell tone="violet" label="⇄ merge axioms" action={action}
      onApprove={onApprove} onReject={onReject}
      badge={
        <span className="text-[10px] text-violet-300/80 font-mono">
          {p.winner_id} ← {p.loser_id}
        </span>
      }
    >
      <div className="grid grid-cols-2 gap-2 text-[11px]">
        <div className="border border-emerald-900 bg-emerald-950/20 rounded p-2 space-y-1">
          <div className="text-[9px] uppercase tracking-wider text-emerald-300/70">survivor</div>
          {winner ? (
            <>
              <code className="text-[10px] text-emerald-300">{winner.predicate}</code>
              <div className="text-zinc-100">{winner.natural}</div>
              <div className="text-[10px] text-zinc-500 italic border-l-2 border-zinc-800 pl-1.5">"{winner.verbatim}"</div>
            </>
          ) : <span className="text-amber-300">winner axiom not found</span>}
        </div>
        <div className="border border-red-900 bg-red-950/20 rounded p-2 space-y-1">
          <div className="text-[9px] uppercase tracking-wider text-red-300/70">superseded</div>
          {loser ? (
            <>
              <code className="text-[10px] text-red-300">{loser.predicate}</code>
              <div className="text-zinc-100">{loser.natural}</div>
              <div className="text-[10px] text-zinc-500 italic border-l-2 border-zinc-800 pl-1.5">"{loser.verbatim}"</div>
            </>
          ) : <span className="text-amber-300">loser axiom not found</span>}
        </div>
      </div>
      {p.canonical_verbatim && (
        <div className="text-[10px]">
          <span className="text-zinc-500">canonical_verbatim: </span>
          <span className="text-zinc-300 italic">"{p.canonical_verbatim.slice(0, 200)}{p.canonical_verbatim.length > 200 ? "…" : ""}"</span>
        </div>
      )}
    </ActionShell>
  );
}

function ActionModifyAxiomCard({ action, axioms, onApprove, onReject }: {
  action: Action;
  axioms: Axiom[];
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const p = action.payload as { axiom_id?: string; changes?: Record<string, unknown> };
  const target = axioms.find((a) => a.id === p.axiom_id);
  const changes = p.changes || {};
  return (
    <ActionShell tone="amber" label="✎ modify axiom" action={action}
      onApprove={onApprove} onReject={onReject}
      badge={<code className="text-[10px] text-amber-300">{p.axiom_id}</code>}
    >
      {target && (
        <div className="text-[11px] text-zinc-300">
          <code className="text-emerald-400 text-[10px]">{target.predicate}</code>
          <div className="text-zinc-100">{target.natural}</div>
        </div>
      )}
      <div className="space-y-1 text-[11px]">
        <div className="text-[9px] uppercase tracking-wider text-amber-300/70">changes</div>
        {Object.entries(changes).map(([k, v]) => {
          const before = target ? String((target as unknown as Record<string, unknown>)[k] ?? "") : "";
          const after = String(v);
          return (
            <div key={k} className="grid grid-cols-[80px,1fr] gap-2 py-0.5">
              <code className="text-[10px] text-zinc-500">{k}</code>
              <div className="space-y-0.5">
                <div className="text-red-400/80 text-[10px] line-through">{before || "(empty)"}</div>
                <div className="text-emerald-300 text-[11px]">{after}</div>
              </div>
            </div>
          );
        })}
      </div>
    </ActionShell>
  );
}

function ActionModifyEdgeCard({ action, edges, axioms, onApprove, onReject }: {
  action: Action;
  edges: Edge[];
  axioms: Axiom[];
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const p = action.payload as { edge_id?: string; changes?: Record<string, unknown> };
  const target = edges.find((e) => e.id === p.edge_id);
  const changes = p.changes || {};
  const frm = target ? axioms.find((a) => a.id === target.from_axiom_id) : null;
  const to = target ? axioms.find((a) => a.id === target.to_axiom_id) : null;
  return (
    <ActionShell tone="amber" label="✎ modify edge" action={action}
      onApprove={onApprove} onReject={onReject}
      badge={<code className="text-[10px] text-amber-300">{p.edge_id}</code>}
    >
      {target && (
        <div className="text-[11px] text-zinc-400">
          <code className="text-amber-300 text-[10px]">{target.type}</code>
          {" "}
          <span className="text-zinc-300">{frm?.predicate || target.from_axiom_id}</span>
          {" → "}
          <span className="text-zinc-300">{to?.predicate || target.to_axiom_id}</span>
          <div className="text-zinc-100">{target.natural}</div>
        </div>
      )}
      <div className="space-y-1 text-[11px]">
        <div className="text-[9px] uppercase tracking-wider text-amber-300/70">changes</div>
        {Object.entries(changes).map(([k, v]) => (
          <div key={k} className="grid grid-cols-[80px,1fr] gap-2 py-0.5">
            <code className="text-[10px] text-zinc-500">{k}</code>
            <div className="text-emerald-300 text-[11px]">{String(v)}</div>
          </div>
        ))}
      </div>
    </ActionShell>
  );
}

function ActionDeleteAxiomCard({ action, axioms, onApprove, onReject }: {
  action: Action;
  axioms: Axiom[];
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const p = action.payload as { axiom_id?: string };
  const target = axioms.find((a) => a.id === p.axiom_id);
  return (
    <ActionShell tone="red" label="✕ delete axiom" action={action}
      onApprove={onApprove} onReject={onReject}
      badge={<code className="text-[10px] text-red-300">{p.axiom_id}</code>}
    >
      <div className="border-l-2 border-red-900 pl-2 text-[11px] space-y-0.5">
        {target ? (
          <>
            <code className="text-[10px] text-emerald-400">{target.predicate}</code>
            <div className="text-zinc-100 line-through opacity-70">{target.natural}</div>
            <div className="text-[10px] text-zinc-500 italic">"{target.verbatim}"</div>
            <div className="text-[10px] text-zinc-500">{target.essay_slug}#p{target.paragraph_idx}</div>
          </>
        ) : <span className="text-amber-300">axiom not found in current view</span>}
      </div>
      <div className="text-[10px] text-red-300/70">
        Will be marked rejected. The audit row stays in the DB.
      </div>
    </ActionShell>
  );
}

function ActionDeleteEdgeCard({ action, edges, axioms, onApprove, onReject }: {
  action: Action;
  edges: Edge[];
  axioms: Axiom[];
  onApprove: () => void;
  onReject: (notes?: string) => void;
}) {
  const p = action.payload as { edge_id?: string };
  const target = edges.find((e) => e.id === p.edge_id);
  const frm = target ? axioms.find((a) => a.id === target.from_axiom_id) : null;
  const to = target ? axioms.find((a) => a.id === target.to_axiom_id) : null;
  return (
    <ActionShell tone="red" label="✕ delete edge" action={action}
      onApprove={onApprove} onReject={onReject}
      badge={<code className="text-[10px] text-red-300">{p.edge_id}</code>}
    >
      {target ? (
        <div className="border-l-2 border-red-900 pl-2 text-[11px] space-y-0.5">
          <code className="text-[10px] text-amber-300">{target.type}</code>
          <div className="text-zinc-300">
            {frm?.predicate || target.from_axiom_id} → {to?.predicate || target.to_axiom_id}
          </div>
          <div className="text-zinc-100 line-through opacity-70">{target.natural}</div>
        </div>
      ) : <span className="text-amber-300">edge not found in current view</span>}
    </ActionShell>
  );
}
