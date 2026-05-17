"use client";

/**
 * /reason-test — consultation layer.
 *
 * Two-panel layout:
 *   LEFT  - chat thread. User messages + PG-voice reasoning trace,
 *           streaming live as the LLM walks the graph. Theorems
 *           and asks/answers appear inline.
 *   RIGHT - the graph (axioms + edges + this chat's theorems),
 *           with focus highlighting that pulses as the reasoner
 *           emits FOCUS markers.
 *
 * Design intent (per the user spec):
 *   * The LLM IS the reasoner — its narration is shown verbatim, not
 *     summarized.
 *   * Every focused axiom highlights in the graph with a gold ring +
 *     pulse for ~6s after the marker arrives.
 *   * Each derived theorem shows a card under the assistant message
 *     with rule id, premises, and rationale. Click → modal with full
 *     deduction chain.
 *   * Asks render as a callout the founder can answer in the next turn.
 *   * Answers render with inline verbatim citations expandable on hover.
 *   * Theorems for THIS chat live for the chat's lifetime; new chats
 *     start fresh.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

const ConsultGraph = dynamic(() => import("./ConsultGraph"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-full flex items-center justify-center text-zinc-500 text-xs italic">
      loading graph engine…
    </div>
  ),
});

// ---------------------------------------------------------------------------
// Types — mirror backend payloads
// ---------------------------------------------------------------------------

type Chat = {
  id: string;
  title: string | null;
  status: "active" | "closed";
  base_snapshot_id: string | null;
  reply_model: string;
  reasoner_mode?: ReasonerMode;
  created_at: number;
  last_activity_at: number;
};

type ReasonerMode = "default" | "strict" | "apply";

type StrictGateCheck = {
  edge_id?: string;
  axiom_id?: string;
  from_axiom_id?: string;
  to_axiom_id?: string;
  condition?: string;
  preconditions_summary?: string;
  verdict?: "satisfied" | "not_satisfied" | "uncertain";
  acknowledged?: boolean;
  reason?: string;
};

type StrictGateRuleCheck = {
  theorem_id?: string;
  rule_id?: string;
  natural?: string;
  valid: boolean;
  reason?: string;
};

type StrictGateReport = {
  started_at: number;
  finished_at: number;
  elapsed_ms: number;
  inputs_summary: {
    n_cited_axioms: number;
    n_override_edges_to_check: number;
    n_prescriptive_to_check: number;
    n_contradicts_pairs_to_check: number;
    history_turns_considered: number;
  };
  judgment: {
    override_checks: StrictGateCheck[];
    prescriptive_checks: StrictGateCheck[];
    tension_checks: StrictGateCheck[];
    blocking_decision?: { block?: boolean; reason?: string; suggested_ask?: string };
  };
  blocking_decision: {
    block: boolean;
    reason: string;
    suggested_ask: string;
    uncertain_override_count: number;
    uncertain_prescriptive_count: number;
  };
  rule_checks: StrictGateRuleCheck[];
  raw_llm_text?: string;
  error?: string;
};

type Snapshot = {
  id: string;
  label: string;
  name: string | null;
  essay_slug: string | null;
  created_at: number;
  starred: boolean;
  starred_at: number | null;
  invariants?: { n_axioms?: number; paragraph_coverage?: number };
};

type Premise = { kind: "axiom" | "theorem" | "fact"; id?: string; text?: string };

type Theorem = {
  id: string;
  chat_id: string;
  derived_in_message_id: string;
  natural: string;
  formal: string | null;
  predicate: string | null;
  strength: string;
  rule_id: string;
  premises: Premise[];
  reasoning: string;
  status: "live" | "retracted";
  created_at: number;
};

type Citation = { kind: "axiom" | "theorem"; id: string; verbatim_substring?: string };

type ApplyFact = {
  fact_id: string;
  text: string;
  source_msg_idx: number;
  confidence: "HIGH" | "MEDIUM" | "LOW";
  negation: boolean;
};

type ApplyJudge = {
  verdict: "HOLDS" | "DOES_NOT_HOLD" | "UNKNOWN";
  reasoning?: string;
  missing_fact?: string;
  cached?: boolean;
};

type ApplyOverrideStep = {
  edge_id: string;
  overriding_axiom_id: string;
  overridden_axiom_id: string;
  condition_text: string;
  verdict: ApplyJudge["verdict"];
  reasoning?: string;
  missing_fact?: string;
  fires: boolean;
  nested_overrides_fired?: string[];
  chain_summary?: string;
  cached?: boolean;
};

type ApplyTension = {
  edge_id: string;
  axiom_a_id: string;
  axiom_b_id: string;
  condition_text?: string;
  verdict: ApplyJudge["verdict"];
  reasoning?: string;
  fires: boolean;
};

type ApplySpecialization = {
  refines_edge_id: string;
  parent_axiom_id: string;
  child_axiom_id: string;
  verdict: ApplyJudge["verdict"];
  reasoning?: string;
  promoted: boolean;
};

type ApplyEvaluation = {
  axiom_id: string;
  status:
    | "PENDING"
    | "APPLIED"
    | "OVERRIDDEN"
    | "DROPPED"
    | "BLOCKED_ON_QUESTION"
    | "DEMOTED";
  applicability?: ApplyJudge | null;
  overrides_evaluated?: ApplyOverrideStep[];
  fired_override?: ApplyOverrideStep | null;
  tensions?: ApplyTension[];
  specializations?: ApplySpecialization[];
  blocking_question_ids?: string[];
  demoted_by_axiom_id?: string | null;
  facts_used?: string[];
  notes?: string[];
};

type ApplyQuestion = {
  question_id: string;
  natural: string;
  missing_fact_text: string;
  blocking_axiom_ids: string[];
  blocking_override_edge_ids: string[];
  flip_impact: number;
  branch_attempted: boolean;
  branch_skip_reason?: string;
};

type ApplyTheorem = {
  theorem_id: string;
  rule_id: string;
  natural: string;
  reasoning: string;
  strength: string;
  premises: { kind: string; id?: string; text?: string }[];
  formal?: string | null;
  predicate?: string | null;
};

type ApplyReport = {
  started_at: number;
  finished_at: number;
  elapsed_ms: number;
  goal?: { natural: string; goal_type: string; decision_required: string } | null;
  facts: ApplyFact[];
  seed_axiom_ids: string[];
  candidate_axiom_ids: string[];
  evaluations: ApplyEvaluation[];
  questions: ApplyQuestion[];
  theorems: ApplyTheorem[];
  chosen_question?: ApplyQuestion | null;
  final_decision: "ask" | "answer" | "no_ground" | "";
  answer_text: string;
  answer_headline: string;
  answer_tentative: boolean;
  cited_axiom_ids: string[];
  cited_theorem_ids: string[];
  llm_call_count: number;
  llm_cache_hits: number;
  stage_timings_ms: Record<string, number>;
  error?: string;
};

type AssistantPayload = {
  decision: "answer" | "ask" | "pending" | "error";
  reasoner_mode?: ReasonerMode;
  ask?: { question: string; why_it_matters: string; blocked_axioms: string[] };
  answer?: { text: string; headline: string; tentative: boolean; citations: Citation[] };
  theorems_derived?: string[];
  warnings?: { type: string;[k: string]: unknown }[];
  focus_chain?: { axioms?: string[]; edges?: string[]; note?: string }[];
  context?: { axiom_ids: string[]; edge_ids: string[]; theorem_ids: string[] };
  strict_gate_report?: StrictGateReport;
  strict_gate_blocked_draft_answer?: { text: string; headline: string; tentative: boolean; citations: Citation[] };
  apply_report?: ApplyReport;
};

type Message = {
  id: string;
  chat_id: string;
  turn_idx: number;
  role: "user" | "assistant" | "system";
  text: string;
  payload: AssistantPayload | null;
  raw_text: string | null;
  created_at: number;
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
  scope: string;
  formal: string | null;
  status: string;
};

type Edge = {
  id: string;
  type: string;
  from_axiom_id: string;
  to_axiom_id: string;
  natural: string;
  condition: string | null;
  strength: string | null;
};

type StreamEvent = { type: string; payload: Record<string, unknown>; ts: number };

// Per-streamed-turn buffer for the assistant's narration. We keep it
// out of message state until the turn finishes, so the message-list
// renderer doesn't have to mutate persisted rows.
type LiveTurn = {
  text: string;                // accumulated thought_delta text
  focus: { axioms: string[]; edges: string[]; note: string }[];
  theorems: { local_id?: string; canonical_id?: string; raw: Record<string, unknown> }[];
  ask: AssistantPayload["ask"] | null;
  answer: AssistantPayload["answer"] | null;
  warnings: { type: string;[k: string]: unknown }[];
  startedAt: number;
};

const FOCUS_DURATION_MS = 6000;

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function ReasonTestPage() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [chat, setChat] = useState<Chat | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [theorems, setTheorems] = useState<Theorem[]>([]);
  const [axioms, setAxioms] = useState<Axiom[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [liveTurn, setLiveTurn] = useState<LiveTurn | null>(null);
  const [focusedAxioms, setFocusedAxioms] = useState<Map<string, number>>(new Map());
  const [focusedEdges, setFocusedEdges] = useState<Map<string, number>>(new Map());
  const [focusedTheorems, setFocusedTheorems] = useState<Map<string, number>>(new Map());
  const [openTheorem, setOpenTheorem] = useState<Theorem | null>(null);
  const [openAxiom, setOpenAxiom] = useState<Axiom | null>(null);
  const [showTrace, setShowTrace] = useState<Record<string, boolean>>({});
  // Snapshot to pin the next new chat to. `null` = "live graph"
  // (whatever the base graph looks like at turn-time, may drift as
  // refinement runs). A starred snapshot makes the chat reproducible.
  const [pickedSnapshotId, setPickedSnapshotId] = useState<string | null>(null);
  const [pickedReasonerMode, setPickedReasonerMode] = useState<ReasonerMode>("default");

  const chatRef = useRef<Chat | null>(null);
  const eventCount = useRef(0);
  const transcriptEndRef = useRef<HTMLDivElement>(null);

  chatRef.current = chat;

  // ---------- bootstrap fetch ----------
  useEffect(() => {
    fetch(`${BACKEND}/api/reason/consult/chats`).then((r) => r.json())
      .then((d) => setChats(d.chats || []))
      .catch(() => undefined);
    fetch(`${BACKEND}/api/reason/consult/snapshots?starred_only=true&limit=200`).then((r) => r.json())
      .then((d) => setSnapshots(d.snapshots || []))
      .catch(() => undefined);
    refreshGraph();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Re-fetch the graph whenever the chat changes (so a new chat sees
  // the current base graph) and also after every turn finishes (so
  // newly-committed theorems land).
  const refreshGraph = useCallback(async () => {
    try {
      const u = new URL(`${BACKEND}/api/reason/graph`);
      u.searchParams.set("limit_axioms", "2000");
      u.searchParams.set("limit_edges", "5000");
      const r = await fetch(u.toString());
      const d = await r.json();
      setAxioms(d.axioms || []);
      setEdges(d.edges || []);
    } catch {
      /* swallow — page still functional without the graph */
    }
  }, []);

  // Auto-scroll the transcript to the bottom on every render (use
  // requestAnimationFrame to avoid layout thrash mid-stream).
  useEffect(() => {
    const id = requestAnimationFrame(() => {
      transcriptEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
    });
    return () => cancelAnimationFrame(id);
  }, [messages, liveTurn?.text]);

  // ---------- chat lifecycle ----------

  const openChat = useCallback(async (chatId: string) => {
    eventCount.current = 0;
    setLiveTurn(null);
    setFocusedAxioms(new Map());
    setFocusedEdges(new Map());
    setFocusedTheorems(new Map());
    setError(null);
    try {
      const r = await fetch(`${BACKEND}/api/reason/consult/chats/${chatId}`);
      if (!r.ok) throw new Error(`http ${r.status}`);
      const d = await r.json();
      setChat(d.chat);
      setMessages(d.messages || []);
      setTheorems(d.theorems || []);
    } catch (e) {
      setError(`couldn't open chat: ${(e as Error).message}`);
    }
  }, []);

  const newChat = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      const snapLabel = pickedSnapshotId
        ? snapshots.find((s) => s.id === pickedSnapshotId)?.name || pickedSnapshotId.slice(0, 12)
        : null;
      const modeSuffix =
        pickedReasonerMode === "strict"
          ? " · strict"
          : pickedReasonerMode === "apply"
          ? " · apply"
          : "";
      const titleSuffix = (snapLabel ? ` · ${snapLabel}` : "") + modeSuffix;
      const r = await fetch(`${BACKEND}/api/reason/consult/chats`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          title: `chat ${new Date().toLocaleString()}${titleSuffix}`,
          base_snapshot_id: pickedSnapshotId,
          reasoner_mode: pickedReasonerMode,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      setChats((cs) => [d.chat, ...cs]);
      await openChat(d.chat.id);
    } catch (e) {
      setError(`couldn't create chat: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }, [openChat, pickedSnapshotId, pickedReasonerMode, snapshots]);

  const deleteChat = useCallback(async (chatId: string) => {
    if (!confirm("Delete this chat and all its theorems?")) return;
    await fetch(`${BACKEND}/api/reason/consult/chats/${chatId}`, { method: "DELETE" });
    setChats((cs) => cs.filter((c) => c.id !== chatId));
    if (chat?.id === chatId) {
      setChat(null);
      setMessages([]);
      setTheorems([]);
    }
  }, [chat?.id]);

  // ---------- focus expiry timer ----------
  useEffect(() => {
    const t = setInterval(() => {
      const now = Date.now();
      const prune = (m: Map<string, number>) => {
        const next = new Map<string, number>();
        for (const [k, ts] of m.entries()) {
          if (now - ts < FOCUS_DURATION_MS) next.set(k, ts);
        }
        return next.size === m.size ? m : next;
      };
      setFocusedAxioms((m) => prune(m));
      setFocusedEdges((m) => prune(m));
      setFocusedTheorems((m) => prune(m));
    }, 700);
    return () => clearInterval(t);
  }, []);

  // ---------- SSE wiring ----------
  useEffect(() => {
    if (!chat) return;
    const es = new EventSource(
      `${BACKEND}/api/reason/consult/chats/${chat.id}/stream?after_id=${eventCount.current}`,
    );
    es.addEventListener("msg", (ev) => {
      try {
        const data = JSON.parse((ev as MessageEvent).data);
        if (typeof data.id === "number") eventCount.current = Math.max(eventCount.current, data.id);
        handleStreamEvent(data as StreamEvent);
      } catch (e) {
        console.error("bad SSE payload", e);
      }
    });
    es.onerror = () => {
      // Browser will auto-retry; nothing to do beyond surfacing once.
    };
    return () => es.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chat?.id]);

  const handleStreamEvent = useCallback((ev: StreamEvent) => {
    const t = ev.type;
    const p = ev.payload || {};
    if (t === "turn_started") {
      setLiveTurn({
        text: "",
        focus: [],
        theorems: [],
        ask: null,
        answer: null,
        warnings: [],
        startedAt: Date.now(),
      });
    } else if (t === "thought_delta") {
      setLiveTurn((lt) => lt ? { ...lt, text: lt.text + (p.text as string || "") } : lt);
    } else if (t === "focus") {
      const ax = (p.axioms as string[]) || [];
      const ed = (p.edges as string[]) || [];
      const note = (p.note as string) || "";
      const now = Date.now();
      setFocusedAxioms((m) => {
        const next = new Map(m);
        ax.forEach((id) => { if (id?.startsWith("A_")) next.set(id, now); });
        return next;
      });
      setFocusedTheorems((m) => {
        const next = new Map(m);
        ax.forEach((id) => { if (id?.startsWith("T_")) next.set(id, now); });
        return next;
      });
      setFocusedEdges((m) => {
        const next = new Map(m);
        ed.forEach((id) => next.set(id, now));
        return next;
      });
      setLiveTurn((lt) => lt ? { ...lt, focus: [...lt.focus, { axioms: ax, edges: ed, note }] } : lt);
    } else if (t === "theorem_proposed") {
      setLiveTurn((lt) => lt ? {
        ...lt,
        theorems: [...lt.theorems, { local_id: p.id as string | undefined, raw: p }],
      } : lt);
    } else if (t === "theorem_committed") {
      const th = (p.theorem as Theorem);
      setTheorems((ts) => {
        const idx = ts.findIndex((x) => x.id === th.id);
        if (idx >= 0) {
          const next = [...ts]; next[idx] = th; return next;
        }
        return [...ts, th];
      });
      const localId = (p.local_id as string) || "";
      setLiveTurn((lt) => {
        if (!lt) return lt;
        const updated = lt.theorems.map((x) =>
          (localId && x.local_id === localId) || (!x.canonical_id && x.local_id === undefined)
            ? { ...x, canonical_id: th.id }
            : x,
        );
        return { ...lt, theorems: updated };
      });
      // pulse the new theorem on the graph
      const now = Date.now();
      setFocusedTheorems((m) => {
        const next = new Map(m); next.set(th.id, now); return next;
      });
    } else if (t === "theorem_retracted") {
      const tid = p.theorem_id as string;
      setTheorems((ts) => ts.map((x) => x.id === tid ? { ...x, status: "retracted" as const } : x));
    } else if (t === "ask_proposed") {
      setLiveTurn((lt) => lt ? { ...lt, ask: p as unknown as AssistantPayload["ask"] } : lt);
    } else if (t === "answer_proposed") {
      setLiveTurn((lt) => lt ? { ...lt, answer: p as unknown as AssistantPayload["answer"] } : lt);
    } else if (t === "validation_citation_dropped" || t === "validation_premise_dropped" || t === "validation_answer_downgraded" || t === "validation_decision_missing") {
      setLiveTurn((lt) => lt ? { ...lt, warnings: [...lt.warnings, { type: t, ...p }] } : lt);
    } else if (t === "turn_finished") {
      const fullMsg = p.message as Message;
      if (fullMsg) {
        setMessages((ms) => {
          // Replace any placeholder for this id, otherwise append.
          const idx = ms.findIndex((m) => m.id === fullMsg.id);
          if (idx >= 0) {
            const next = [...ms]; next[idx] = fullMsg; return next;
          }
          return [...ms, fullMsg];
        });
      }
      setLiveTurn(null);
      // refresh graph after each turn (theorems landed)
      refreshGraph();
    } else if (t === "stream_error" || t === "fatal" || t === "turn_failed") {
      setError(`stream: ${(p.error as string) || t}`);
      setLiveTurn(null);
    } else if (t === "marker_error") {
      setLiveTurn((lt) => lt ? { ...lt, warnings: [...lt.warnings, { type: "marker_error", ...p }] } : lt);
    } else if (t === "context_ready") {
      // Pre-light the relevant axioms briefly so the user sees what
      // PG is about to consider before he speaks.
      const ids = (p.axiom_ids as string[]) || [];
      const now = Date.now();
      setFocusedAxioms((m) => {
        const next = new Map(m);
        // shorter-lived "preview" pulse
        ids.slice(0, 8).forEach((id) => next.set(id, now - FOCUS_DURATION_MS / 2));
        return next;
      });
    }
  }, [refreshGraph]);

  // We need to re-add the user message into the local list immediately
  // (the SSE stream doesn't replay messages, only events).
  const sendTurn = useCallback(async () => {
    if (!chat || !draft.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      const r = await fetch(`${BACKEND}/api/reason/consult/chats/${chat.id}/turns`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ text: draft }),
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      setMessages((ms) => ms.some((m) => m.id === d.user_message.id) ? ms : [...ms, d.user_message]);
      setDraft("");
    } catch (e) {
      setError(`couldn't send: ${(e as Error).message}`);
    } finally {
      setBusy(false);
    }
  }, [chat, draft, busy]);

  // ---------- derived ----------
  const axiomById = useMemo(() => {
    const m = new Map<string, Axiom>();
    for (const a of axioms) m.set(a.id, a);
    return m;
  }, [axioms]);

  const theoremById = useMemo(() => {
    const m = new Map<string, Theorem>();
    for (const t of theorems) m.set(t.id, t);
    return m;
  }, [theorems]);

  const focusedAxiomSet = useMemo(() => new Set(focusedAxioms.keys()), [focusedAxioms]);
  const focusedEdgeSet = useMemo(() => new Set(focusedEdges.keys()), [focusedEdges]);
  const focusedTheoremSet = useMemo(() => new Set(focusedTheorems.keys()), [focusedTheorems]);

  // ---------- render ----------
  return (
    <div className="min-h-screen bg-black text-zinc-100">
      {/* Top nav */}
      <header className="border-b border-zinc-900 bg-zinc-950 px-4 py-2 flex items-center gap-3">
        <a href="/" className="text-zinc-500 hover:text-zinc-200 text-xs">← home</a>
        <a href="/reason" className="text-zinc-500 hover:text-zinc-200 text-xs">/reason</a>
        <a href="/concepts" className="text-zinc-500 hover:text-zinc-200 text-xs">/concepts</a>
        <span className="text-emerald-400 font-bold text-sm">/reason-test</span>
        <span className="text-zinc-600 text-[10px]">consult the graph · LLM-as-reasoner · per-chat theorems</span>
        <div className="flex-1" />
        <span className="text-zinc-500 text-[10px]">{axioms.length} axioms · {edges.length} edges in base graph</span>
      </header>

      {error && (
        <div className="px-4 py-1.5 bg-red-950/60 border-b border-red-900 text-red-200 text-xs">{error}</div>
      )}

      <div className="grid grid-cols-12 gap-3 p-3" style={{ height: "calc(100vh - 44px)" }}>
        {/* LEFT: chat list */}
        <aside className="col-span-2 bg-zinc-950 border border-zinc-900 rounded-md p-2 flex flex-col gap-2 overflow-hidden">
          <div className="flex flex-col gap-1.5">
            <select
              value={pickedSnapshotId ?? ""}
              onChange={(e) => setPickedSnapshotId(e.target.value || null)}
              title="Pin the next chat to a snapshot of the graph (or leave on live)"
              className="w-full bg-black border border-zinc-800 rounded px-2 py-1 text-[11px] text-zinc-200 focus:outline-none focus:border-emerald-700"
            >
              <option value="">live graph (drifts as refinement runs)</option>
              {snapshots.map((s) => {
                const label = s.name || s.label || s.id;
                const ax = s.invariants?.n_axioms;
                return (
                  <option key={s.id} value={s.id}>
                    ★ {label}{ax ? ` · ${ax}ax` : ""}
                  </option>
                );
              })}
            </select>
            <div
              className="grid grid-cols-3 gap-1"
              title="Default = current reasoner (LLM follows prompt). Strict = adds hard guards (override / prescriptive / tension / rule). Apply = defeasible engine: deterministic control flow, atomic LLM judgments, recursive override resolution, R4 counterfactual branching, and concrete derived theorems."
            >
              <button
                onClick={() => setPickedReasonerMode("default")}
                className={`px-2 py-1 rounded text-[10px] font-bold border ${
                  pickedReasonerMode === "default"
                    ? "bg-emerald-950/60 border-emerald-700 text-emerald-200"
                    : "bg-black border-zinc-800 text-zinc-400 hover:text-zinc-200"
                }`}
              >default</button>
              <button
                onClick={() => setPickedReasonerMode("strict")}
                className={`px-2 py-1 rounded text-[10px] font-bold border ${
                  pickedReasonerMode === "strict"
                    ? "bg-amber-950/60 border-amber-700 text-amber-200"
                    : "bg-black border-zinc-800 text-zinc-400 hover:text-zinc-200"
                }`}
              >strict ⛨</button>
              <button
                onClick={() => setPickedReasonerMode("apply")}
                className={`px-2 py-1 rounded text-[10px] font-bold border ${
                  pickedReasonerMode === "apply"
                    ? "bg-sky-950/60 border-sky-700 text-sky-200"
                    : "bg-black border-zinc-800 text-zinc-400 hover:text-zinc-200"
                }`}
              >apply ⚙</button>
            </div>
            <button
              onClick={newChat}
              disabled={busy}
              className="px-3 py-1.5 rounded bg-emerald-700 hover:bg-emerald-600 disabled:opacity-50 text-xs font-bold text-emerald-50"
              title={`Create a chat with reasoner=${pickedReasonerMode}${pickedSnapshotId ? " pinned to snapshot" : " on live graph"}`}
            >
              + new chat{pickedSnapshotId ? " · ★" : ""}{pickedReasonerMode === "strict" ? " · ⛨" : pickedReasonerMode === "apply" ? " · ⚙" : ""}
            </button>
            {snapshots.length === 0 && (
              <div className="text-[9px] text-zinc-600 px-1 italic leading-tight">
                no starred snapshots yet — ask me to star one
              </div>
            )}
          </div>
          <div className="text-[10px] text-zinc-500 uppercase tracking-wider px-1 mt-1">recent</div>
          <div className="flex-1 overflow-y-auto flex flex-col gap-1">
            {chats.length === 0 && (
              <div className="text-zinc-600 italic text-xs px-1 py-2">no chats yet</div>
            )}
            {chats.map((c) => (
              <div
                key={c.id}
                className={`px-2 py-1.5 rounded text-xs cursor-pointer flex items-start gap-1 group ${
                  chat?.id === c.id ? "bg-emerald-950/40 border border-emerald-800" : "bg-zinc-900 hover:bg-zinc-800 border border-transparent"
                }`}
                onClick={() => openChat(c.id)}
              >
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-1">
                    <div className="truncate text-zinc-200 flex-1">{c.title || c.id}</div>
                    {c.reasoner_mode === "strict" && (
                      <span
                        className="text-[8px] px-1 py-px rounded bg-amber-950/60 text-amber-300 border border-amber-800 shrink-0"
                        title="Strict reasoner: override / prescriptive / tension / rule guards enforced"
                      >⛨</span>
                    )}
                    {c.reasoner_mode === "apply" && (
                      <span
                        className="text-[8px] px-1 py-px rounded bg-sky-950/60 text-sky-300 border border-sky-800 shrink-0"
                        title="Apply reasoner: defeasible engine with atomic semantic judgments and concrete derived theorems"
                      >⚙</span>
                    )}
                  </div>
                  <div className="text-[9px] text-zinc-500">{new Date(c.last_activity_at * 1000).toLocaleString()}</div>
                </div>
                <button
                  className="opacity-0 group-hover:opacity-100 text-zinc-500 hover:text-red-400"
                  onClick={(e) => { e.stopPropagation(); deleteChat(c.id); }}
                  title="delete"
                >×</button>
              </div>
            ))}
          </div>
        </aside>

        {/* CENTER: chat + reasoning trace */}
        <main className="col-span-6 bg-zinc-950 border border-zinc-900 rounded-md flex flex-col overflow-hidden">
          <div className="px-4 py-2 border-b border-zinc-900 flex items-center gap-2">
            <span className="text-emerald-400 text-xs font-bold">conversation</span>
            {chat && (
              <span className="text-zinc-500 text-[10px] truncate">· {chat.title || chat.id}</span>
            )}
            {chat?.base_snapshot_id && (
              <span
                className="text-[10px] px-1.5 py-0.5 rounded bg-amber-950/50 text-amber-300 border border-amber-800"
                title={`Answers grounded in snapshot ${chat.base_snapshot_id}`}
              >
                ★ {snapshots.find((s) => s.id === chat.base_snapshot_id)?.name
                    || snapshots.find((s) => s.id === chat.base_snapshot_id)?.label
                    || chat.base_snapshot_id.slice(0, 14)}
              </span>
            )}
            {chat?.reasoner_mode === "strict" && (
              <span
                className="text-[10px] px-1.5 py-0.5 rounded bg-amber-950/60 text-amber-200 border border-amber-700"
                title="Strict reasoner — override / prescriptive / tension / inference-rule guards are enforced server-side"
              >
                ⛨ strict
              </span>
            )}
            {chat?.reasoner_mode === "apply" && (
              <span
                className="text-[10px] px-1.5 py-0.5 rounded bg-sky-950/60 text-sky-200 border border-sky-700"
                title="Apply reasoner — defeasible engine with atomic semantic judgments, recursive override resolution, and concrete derived theorems"
              >
                ⚙ apply
              </span>
            )}
            {liveTurn && (
              <span className="ml-auto text-[10px] px-2 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800 animate-pulse">
                PG is reasoning…
              </span>
            )}
          </div>

          <div className="flex-1 overflow-y-auto px-4 py-3 space-y-3">
            {!chat && (
              <div className="text-center text-zinc-500 italic text-sm mt-12">
                Pick a chat or create a new one to start consulting the graph.
              </div>
            )}
            {chat && messages.length === 0 && !liveTurn && (
              <div className="text-zinc-500 italic text-sm">
                Ask Paul anything about your startup. He&apos;ll walk his graph aloud, derive what he can, and ask if anything&apos;s missing.
              </div>
            )}

            {messages.map((m) => (
              <MessageBlock
                key={m.id}
                message={m}
                axiomById={axiomById}
                theoremById={theoremById}
                showTrace={!!showTrace[m.id]}
                onToggleTrace={() => setShowTrace((s) => ({ ...s, [m.id]: !s[m.id] }))}
                onAxiomFocus={(ax) => setOpenAxiom(ax)}
                onTheoremFocus={(th) => setOpenTheorem(th)}
                onCitePulse={(ids) => {
                  const now = Date.now();
                  setFocusedAxioms((m2) => {
                    const next = new Map(m2);
                    ids.forEach((id) => next.set(id, now));
                    return next;
                  });
                }}
              />
            ))}

            {liveTurn && (
              <LiveTurnBlock
                turn={liveTurn}
                axiomById={axiomById}
                theoremById={theoremById}
                onAxiomFocus={(ax) => setOpenAxiom(ax)}
                onTheoremFocus={(th) => setOpenTheorem(th)}
              />
            )}

            <div ref={transcriptEndRef} />
          </div>

          <div className="border-t border-zinc-900 bg-zinc-950 p-3 flex items-end gap-2">
            <textarea
              className="flex-1 bg-black border border-zinc-800 rounded px-3 py-2 text-sm focus:outline-none focus:border-emerald-700 resize-none"
              placeholder={chat ? "ask Paul about your startup…  (cmd+enter to send)" : "open a chat first"}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  sendTurn();
                }
              }}
              disabled={!chat || !!liveTurn}
              rows={3}
            />
            <button
              onClick={sendTurn}
              disabled={!chat || !draft.trim() || !!liveTurn || busy}
              className="px-4 py-2 rounded bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 text-sm font-bold text-emerald-50"
            >
              send
            </button>
          </div>
        </main>

        {/* RIGHT: live graph */}
        <aside className="col-span-4 flex flex-col gap-2 overflow-hidden">
          <div className="flex-1 min-h-0">
            <ConsultGraph
              axioms={axioms}
              edges={edges}
              theorems={theorems}
              focusedAxiomIds={focusedAxiomSet}
              focusedEdgeIds={focusedEdgeSet}
              focusedTheoremIds={focusedTheoremSet}
              onSelectNode={(n) => {
                if (n.kind === "axiom") {
                  const ax = axiomById.get(n.id);
                  if (ax) setOpenAxiom(ax);
                } else {
                  const th = theoremById.get(n.id);
                  if (th) setOpenTheorem(th);
                }
              }}
            />
          </div>
          <TheoremListPanel
            theorems={theorems}
            onClick={(t) => setOpenTheorem(t)}
            focusedIds={focusedTheoremSet}
          />
        </aside>
      </div>

      {/* Modals */}
      {openTheorem && (
        <TheoremModal
          theorem={openTheorem}
          axiomById={axiomById}
          theoremById={theoremById}
          onClose={() => setOpenTheorem(null)}
          onJumpAxiom={(ax) => { setOpenTheorem(null); setOpenAxiom(ax); }}
          onJumpTheorem={(th) => setOpenTheorem(th)}
        />
      )}
      {openAxiom && (
        <AxiomModal axiom={openAxiom} onClose={() => setOpenAxiom(null)} />
      )}

    </div>
  );
}

// ---------------------------------------------------------------------------
// Message rendering
// ---------------------------------------------------------------------------

function MessageBlock({
  message, axiomById, theoremById, showTrace, onToggleTrace,
  onAxiomFocus, onTheoremFocus, onCitePulse,
}: {
  message: Message;
  axiomById: Map<string, Axiom>;
  theoremById: Map<string, Theorem>;
  showTrace: boolean;
  onToggleTrace: () => void;
  onAxiomFocus: (a: Axiom) => void;
  onTheoremFocus: (t: Theorem) => void;
  onCitePulse: (axiomIds: string[]) => void;
}) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] bg-zinc-900 border border-zinc-800 rounded-lg rounded-tr-none px-3 py-2 text-sm">
          {message.text}
        </div>
      </div>
    );
  }

  const p: AssistantPayload | null = message.payload || null;
  const decision = p?.decision || "pending";
  const traceText = (message.raw_text || "").replace(/^>>.*$/gm, "").trim();
  const derivedIds = p?.theorems_derived || [];
  const derivedTheorems = derivedIds.map((id) => theoremById.get(id)).filter(Boolean) as Theorem[];

  return (
    <div className="flex justify-start">
      <div className="w-full max-w-[95%] bg-zinc-900/60 border border-emerald-900/40 rounded-lg rounded-tl-none px-3 py-2.5 text-sm space-y-2">
        <div className="flex items-center gap-2 text-[10px] text-zinc-500">
          <span className="px-1.5 py-0.5 rounded bg-emerald-950/60 text-emerald-300 border border-emerald-900">PG</span>
          <span>{new Date(message.created_at * 1000).toLocaleTimeString()}</span>
          {derivedTheorems.length > 0 && (
            <span className="text-purple-300">· derived {derivedTheorems.length} theorem{derivedTheorems.length === 1 ? "" : "s"}</span>
          )}
          <button
            onClick={onToggleTrace}
            className="ml-auto text-zinc-500 hover:text-zinc-200"
          >
            {showTrace ? "hide reasoning trace" : "show reasoning trace"}
          </button>
        </div>

        {showTrace && traceText && (
          <details open className="bg-black/40 border border-zinc-800 rounded p-2 text-[12px] text-zinc-300 whitespace-pre-wrap leading-relaxed">
            <summary className="text-[10px] uppercase tracking-wide text-zinc-500 cursor-pointer mb-1">reasoning trace (PG-voice)</summary>
            {traceText}
          </details>
        )}

        {derivedTheorems.length > 0 && (
          <div className="space-y-1.5">
            {derivedTheorems.map((t) => (
              <TheoremCard key={t.id} theorem={t} onOpen={() => onTheoremFocus(t)} />
            ))}
          </div>
        )}

        {decision === "ask" && p?.ask && (
          <AskCard ask={p.ask} blocked={(p.ask.blocked_axioms || []).map((id) => axiomById.get(id)).filter(Boolean) as Axiom[]} onAxiomClick={onAxiomFocus} />
        )}

        {decision === "answer" && p?.answer && (
          <AnswerCard
            answer={p.answer}
            citations={(p.answer.citations || []).map((c) => ({
              ...c,
              axiom: c.kind === "axiom" ? axiomById.get(c.id) || null : null,
              theorem: c.kind === "theorem" ? theoremById.get(c.id) || null : null,
            }))}
            onCiteClick={(c) => {
              if (c.kind === "axiom" && c.axiom) {
                onAxiomFocus(c.axiom);
                onCitePulse([c.axiom.id]);
              } else if (c.kind === "theorem" && c.theorem) {
                onTheoremFocus(c.theorem);
              }
            }}
          />
        )}

        {decision === "pending" && (
          <div className="text-zinc-500 italic text-xs">processing decision…</div>
        )}
        {decision === "error" && (
          <div className="text-red-400 italic text-xs">an error occurred while reasoning. see logs.</div>
        )}

        {p?.strict_gate_report && (
          <StrictGateReportPanel
            report={p.strict_gate_report}
            blockedDraftAnswer={p.strict_gate_blocked_draft_answer}
            axiomById={axiomById}
            onAxiomFocus={onAxiomFocus}
          />
        )}

        {p?.apply_report && (
          <ApplyReasonerReportPanel
            report={p.apply_report}
            axiomById={axiomById}
            onAxiomFocus={onAxiomFocus}
          />
        )}

        {(p?.warnings && p.warnings.length > 0) && (
          <details className="text-[10px] text-amber-400">
            <summary className="cursor-pointer">{p.warnings.length} validation note{p.warnings.length === 1 ? "" : "s"}</summary>
            <ul className="ml-4 list-disc">
              {p.warnings.map((w, i) => (
                <li key={i}><code className="text-amber-300">{w.type}</code> {Object.entries(w).filter(([k]) => k !== "type").map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(" ")}</li>
              ))}
            </ul>
          </details>
        )}
      </div>
    </div>
  );
}

function StrictGateReportPanel({
  report,
  blockedDraftAnswer,
  axiomById,
  onAxiomFocus,
}: {
  report: StrictGateReport;
  blockedDraftAnswer?: AssistantPayload["strict_gate_blocked_draft_answer"];
  axiomById: Map<string, Axiom>;
  onAxiomFocus: (a: Axiom) => void;
}) {
  const blocked = !!report.blocking_decision?.block;
  const j = report.judgment;
  const ovChecks = j?.override_checks || [];
  const prChecks = j?.prescriptive_checks || [];
  const tnChecks = j?.tension_checks || [];
  const ruChecks = report.rule_checks || [];

  const ovUncertain = ovChecks.filter((c) => c.verdict === "uncertain").length;
  const prUncertain = prChecks.filter((c) => c.verdict === "uncertain").length;
  const tnUnacked = tnChecks.filter((c) => c.acknowledged === false).length;
  const ruInvalid = ruChecks.filter((c) => !c.valid).length;

  const headerColor = blocked
    ? "bg-amber-950/40 border-amber-700 text-amber-200"
    : "bg-emerald-950/30 border-emerald-800 text-emerald-200";
  const headerBadge = blocked ? "⛨ BLOCKED → forced ask" : "⛨ PASSED";

  const verdictPill = (verdict?: string) => {
    if (verdict === "satisfied") return <span className="text-emerald-400">✓ satisfied</span>;
    if (verdict === "not_satisfied") return <span className="text-zinc-400">✗ not satisfied</span>;
    if (verdict === "uncertain") return <span className="text-amber-400">⚠ uncertain → blocks</span>;
    return <span className="text-zinc-500">{verdict || "?"}</span>;
  };

  const ackPill = (ack?: boolean) =>
    ack ? <span className="text-emerald-400">✓ acknowledged</span>
        : <span className="text-amber-400">⚠ not acknowledged</span>;

  return (
    <div className={`mt-2 rounded border ${headerColor} p-2.5 text-[11px] space-y-2`}>
      <div className="flex items-center gap-2">
        <span className="font-bold tracking-wide">{headerBadge}</span>
        <span className="text-zinc-500">·</span>
        <span className="text-zinc-400">{report.elapsed_ms}ms</span>
        <span className="text-zinc-500">·</span>
        <span className="text-zinc-400">
          {report.inputs_summary.n_cited_axioms} cite ·{" "}
          {report.inputs_summary.n_override_edges_to_check} ovr ·{" "}
          {report.inputs_summary.n_prescriptive_to_check} prescr ·{" "}
          {report.inputs_summary.n_contradicts_pairs_to_check} tens
        </span>
      </div>

      {blocked && (
        <div className="bg-amber-950/40 border border-amber-800 rounded p-2 space-y-1">
          <div className="text-amber-300 font-bold">Why blocked: <span className="font-normal text-amber-100">{report.blocking_decision.reason}</span></div>
          <div className="text-amber-200">
            Forced question →{" "}
            <span className="bg-black/30 px-1.5 py-0.5 rounded text-amber-100">
              {report.blocking_decision.suggested_ask || "(none provided — using fallback)"}
            </span>
          </div>
          <div className="text-[10px] text-amber-400/80">
            {report.blocking_decision.uncertain_override_count} unresolved override condition(s),{" "}
            {report.blocking_decision.uncertain_prescriptive_count} unresolved prescriptive precondition(s)
          </div>
          {blockedDraftAnswer && (
            <details className="mt-1">
              <summary className="cursor-pointer text-zinc-400 text-[10px]">
                see the draft answer that was blocked
              </summary>
              <div className="mt-1 p-2 bg-black/40 border border-zinc-800 rounded text-zinc-300 italic">
                {blockedDraftAnswer.text}
              </div>
            </details>
          )}
        </div>
      )}

      {/* Override checks */}
      <details open={ovUncertain > 0} className="group">
        <summary className="cursor-pointer text-zinc-300 select-none">
          ▸ Override conditions{" "}
          <span className="text-zinc-500">[{ovChecks.length}]</span>
          {ovUncertain > 0 && (
            <span className="text-amber-400 ml-1">· {ovUncertain} uncertain</span>
          )}
          {ovChecks.length === 0 && (
            <span className="text-zinc-600 ml-1 italic">— no override edges touch the cited axioms</span>
          )}
        </summary>
        {ovChecks.length > 0 && (
          <ul className="mt-1.5 space-y-1.5 ml-3">
            {ovChecks.map((c, i) => {
              const fa = c.from_axiom_id ? axiomById.get(c.from_axiom_id) : null;
              const ta = c.to_axiom_id ? axiomById.get(c.to_axiom_id) : null;
              return (
                <li key={i} className="bg-black/30 border border-zinc-800 rounded p-1.5">
                  <div className="flex items-center gap-2 text-[10px]">
                    <span className="text-zinc-500">{c.edge_id || "?"}</span>
                    <span>{verdictPill(c.verdict)}</span>
                  </div>
                  {c.condition && (
                    <div className="mt-0.5 text-zinc-400 font-mono text-[10.5px]">condition: <span className="text-emerald-300">{c.condition}</span></div>
                  )}
                  <div className="mt-0.5 text-zinc-300">
                    {fa && (
                      <button
                        onClick={() => fa && onAxiomFocus(fa)}
                        className="text-emerald-400 hover:underline"
                      >{fa.id}</button>
                    )}
                    {fa && ta && <span className="text-zinc-600 mx-1">→ overrides →</span>}
                    {ta && (
                      <button
                        onClick={() => ta && onAxiomFocus(ta)}
                        className="text-emerald-400 hover:underline"
                      >{ta.id}</button>
                    )}
                  </div>
                  {c.reason && <div className="mt-0.5 text-zinc-500 text-[10.5px] italic">{c.reason}</div>}
                </li>
              );
            })}
          </ul>
        )}
      </details>

      {/* Prescriptive checks */}
      <details open={prUncertain > 0} className="group">
        <summary className="cursor-pointer text-zinc-300 select-none">
          ▸ Prescriptive preconditions{" "}
          <span className="text-zinc-500">[{prChecks.length}]</span>
          {prUncertain > 0 && (
            <span className="text-amber-400 ml-1">· {prUncertain} uncertain</span>
          )}
          {prChecks.length === 0 && (
            <span className="text-zinc-600 ml-1 italic">— no prescriptive (must/should) axioms cited</span>
          )}
        </summary>
        {prChecks.length > 0 && (
          <ul className="mt-1.5 space-y-1.5 ml-3">
            {prChecks.map((c, i) => {
              const ax = c.axiom_id ? axiomById.get(c.axiom_id) : null;
              return (
                <li key={i} className="bg-black/30 border border-zinc-800 rounded p-1.5">
                  <div className="flex items-center gap-2 text-[10px]">
                    {ax ? (
                      <button onClick={() => onAxiomFocus(ax)} className="text-emerald-400 hover:underline">
                        {ax.id}
                      </button>
                    ) : (
                      <span className="text-zinc-500">{c.axiom_id || "?"}</span>
                    )}
                    <span>{verdictPill(c.verdict)}</span>
                  </div>
                  {c.preconditions_summary && (
                    <div className="mt-0.5 text-zinc-400 text-[10.5px]">
                      preconditions: <span className="text-zinc-300">{c.preconditions_summary}</span>
                    </div>
                  )}
                  {c.reason && <div className="mt-0.5 text-zinc-500 text-[10.5px] italic">{c.reason}</div>}
                </li>
              );
            })}
          </ul>
        )}
      </details>

      {/* Tension checks */}
      <details open={tnUnacked > 0} className="group">
        <summary className="cursor-pointer text-zinc-300 select-none">
          ▸ Contradicts pairs{" "}
          <span className="text-zinc-500">[{tnChecks.length}]</span>
          {tnUnacked > 0 && (
            <span className="text-amber-400 ml-1">· {tnUnacked} unacknowledged (warn only)</span>
          )}
          {tnChecks.length === 0 && (
            <span className="text-zinc-600 ml-1 italic">— no contradicting pair among cited</span>
          )}
        </summary>
        {tnChecks.length > 0 && (
          <ul className="mt-1.5 space-y-1.5 ml-3">
            {tnChecks.map((c, i) => {
              const fa = c.from_axiom_id ? axiomById.get(c.from_axiom_id) : null;
              const ta = c.to_axiom_id ? axiomById.get(c.to_axiom_id) : null;
              return (
                <li key={i} className="bg-black/30 border border-zinc-800 rounded p-1.5">
                  <div className="flex items-center gap-2 text-[10px]">
                    <span className="text-zinc-500">{c.edge_id || "?"}</span>
                    <span>{ackPill(c.acknowledged)}</span>
                  </div>
                  <div className="mt-0.5 text-zinc-300">
                    {fa && (
                      <button onClick={() => fa && onAxiomFocus(fa)} className="text-emerald-400 hover:underline">{fa.id}</button>
                    )}
                    {fa && ta && <span className="text-zinc-600 mx-1">↔ contradicts ↔</span>}
                    {ta && (
                      <button onClick={() => ta && onAxiomFocus(ta)} className="text-emerald-400 hover:underline">{ta.id}</button>
                    )}
                  </div>
                  {c.reason && <div className="mt-0.5 text-zinc-500 text-[10.5px] italic">{c.reason}</div>}
                </li>
              );
            })}
          </ul>
        )}
      </details>

      {/* Inference-rule checks */}
      <details open={ruInvalid > 0} className="group">
        <summary className="cursor-pointer text-zinc-300 select-none">
          ▸ Inference rules registered{" "}
          <span className="text-zinc-500">[{ruChecks.length} theorems]</span>
          {ruInvalid > 0 && (
            <span className="text-red-400 ml-1">· {ruInvalid} invalid rule id</span>
          )}
          {ruChecks.length === 0 && (
            <span className="text-zinc-600 ml-1 italic">— no theorems derived this turn</span>
          )}
        </summary>
        {ruChecks.length > 0 && (
          <ul className="mt-1.5 ml-3 flex flex-wrap gap-1.5">
            {ruChecks.map((c, i) => (
              <li key={i} className={`text-[10px] px-1.5 py-0.5 rounded border ${
                c.valid
                  ? "bg-black/30 border-zinc-800 text-zinc-400"
                  : "bg-red-950/40 border-red-800 text-red-300"
              }`}>
                <code>{c.theorem_id || "?"}</code>
                <span className="mx-1 text-zinc-600">·</span>
                <code className={c.valid ? "text-emerald-300" : "text-red-300"}>{c.rule_id || "—"}</code>
                {!c.valid && (
                  <span className="ml-1 text-red-400">{c.reason}</span>
                )}
              </li>
            ))}
          </ul>
        )}
      </details>

      {/* Raw judgment (for debugging) */}
      {report.raw_llm_text && (
        <details className="group">
          <summary className="cursor-pointer text-zinc-500 text-[10px]">▸ raw LLM judgment (debug)</summary>
          <pre className="mt-1 p-2 bg-black/40 border border-zinc-800 rounded text-[10px] text-zinc-400 whitespace-pre-wrap max-h-64 overflow-auto">{report.raw_llm_text}</pre>
        </details>
      )}

      {report.error && (
        <div className="text-red-400 text-[10px]">gate error: {report.error}</div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Apply reasoner inner-workings panel
//
// Renders the full Stage 1 → Stage 8 trace from a persisted apply_report:
//   * Goal & decision required
//   * Extracted facts (with confidence pills)
//   * Per-stage timing summary
//   * Per-axiom evaluation cards (status, applicability verdict, override
//     chain steps, tensions, specialisations, blocking notes)
//   * Question queue (with R4 branch-skip indicators)
//   * Derived theorems (rule, premises, NL derivation)
//   * LLM-call budget summary
// ---------------------------------------------------------------------------

function ApplyReasonerReportPanel({
  report,
  axiomById,
  onAxiomFocus,
}: {
  report: ApplyReport;
  axiomById: Map<string, Axiom>;
  onAxiomFocus: (a: Axiom) => void;
}) {
  const decision = report.final_decision || "?";
  const headerColor =
    decision === "answer"
      ? "bg-sky-950/30 border-sky-800 text-sky-200"
      : decision === "ask"
      ? "bg-amber-950/30 border-amber-800 text-amber-200"
      : decision === "no_ground"
      ? "bg-zinc-950/40 border-zinc-700 text-zinc-300"
      : "bg-zinc-950/40 border-zinc-700 text-zinc-300";
  const headerBadge =
    decision === "answer"
      ? "⚙ APPLY · ANSWER"
      : decision === "ask"
      ? "⚙ APPLY · ASKING"
      : decision === "no_ground"
      ? "⚙ APPLY · NO GROUNDING"
      : "⚙ APPLY";

  const verdictPill = (verdict?: ApplyJudge["verdict"]) => {
    if (verdict === "HOLDS") return <span className="text-emerald-400">✓ HOLDS</span>;
    if (verdict === "DOES_NOT_HOLD") return <span className="text-zinc-400">✗ does not hold</span>;
    if (verdict === "UNKNOWN") return <span className="text-amber-400">⚠ unknown</span>;
    return <span className="text-zinc-500">{verdict || "?"}</span>;
  };

  const statusPill = (s: ApplyEvaluation["status"]) => {
    const cls: Record<ApplyEvaluation["status"], string> = {
      APPLIED: "bg-emerald-900/40 text-emerald-300 border-emerald-800",
      OVERRIDDEN: "bg-amber-900/40 text-amber-300 border-amber-800",
      DROPPED: "bg-zinc-900/40 text-zinc-500 border-zinc-800",
      BLOCKED_ON_QUESTION: "bg-amber-900/50 text-amber-200 border-amber-700",
      DEMOTED: "bg-purple-900/40 text-purple-300 border-purple-800",
      PENDING: "bg-zinc-900/40 text-zinc-400 border-zinc-800",
    };
    return (
      <span className={`text-[9px] px-1 py-px rounded border font-bold ${cls[s]}`}>
        {s.replace(/_/g, " ")}
      </span>
    );
  };

  const sortedEvals = [...report.evaluations].sort((a, b) => {
    const order: Record<ApplyEvaluation["status"], number> = {
      APPLIED: 0,
      OVERRIDDEN: 1,
      BLOCKED_ON_QUESTION: 2,
      DEMOTED: 3,
      PENDING: 4,
      DROPPED: 5,
    };
    return order[a.status] - order[b.status];
  });

  const nApplied = report.evaluations.filter((e) => e.status === "APPLIED").length;
  const nOverridden = report.evaluations.filter((e) => e.status === "OVERRIDDEN").length;
  const nBlocked = report.evaluations.filter((e) => e.status === "BLOCKED_ON_QUESTION").length;
  const nDropped = report.evaluations.filter((e) => e.status === "DROPPED").length;
  const nDemoted = report.evaluations.filter((e) => e.status === "DEMOTED").length;
  const nFiredTensions = report.evaluations.flatMap((e) => e.tensions || []).filter((t) => t.fires).length;

  return (
    <div className={`mt-2 rounded border ${headerColor} p-2.5 text-[11px] space-y-2`}>
      {/* Header bar */}
      <div className="flex items-center gap-2 flex-wrap">
        <span className="font-bold tracking-wide">{headerBadge}</span>
        <span className="text-zinc-500">·</span>
        <span className="text-zinc-400">{report.elapsed_ms}ms</span>
        <span className="text-zinc-500">·</span>
        <span className="text-zinc-400">
          {report.llm_call_count} LLM calls
          {report.llm_cache_hits > 0 && (
            <span className="text-zinc-500"> ({report.llm_cache_hits} cached)</span>
          )}
        </span>
        <span className="text-zinc-500">·</span>
        <span className="text-zinc-400">
          {report.candidate_axiom_ids.length} candidates · {nApplied} applied
          {nOverridden > 0 && <span className="text-amber-400"> · {nOverridden} overridden</span>}
          {nBlocked > 0 && <span className="text-amber-300"> · {nBlocked} blocked</span>}
          {nDemoted > 0 && <span className="text-purple-300"> · {nDemoted} demoted</span>}
          {nDropped > 0 && <span className="text-zinc-500"> · {nDropped} dropped</span>}
        </span>
      </div>

      {/* Goal */}
      {report.goal && (
        <div className="bg-black/30 border border-zinc-800 rounded p-1.5">
          <div className="text-[9px] text-zinc-500 uppercase tracking-wider mb-0.5">Goal extracted</div>
          <div className="text-zinc-200">{report.goal.natural}</div>
          {report.goal.decision_required && (
            <div className="text-[10px] text-zinc-500 italic mt-0.5">
              decision required: {report.goal.decision_required}
            </div>
          )}
        </div>
      )}

      {/* Facts */}
      <details open={report.facts.length > 0}>
        <summary className="cursor-pointer text-zinc-300 select-none">
          ▸ Facts extracted{" "}
          <span className="text-zinc-500">[{report.facts.length}]</span>
          {report.facts.length === 0 && (
            <span className="text-zinc-600 ml-1 italic">— none extracted (early turn)</span>
          )}
        </summary>
        {report.facts.length > 0 && (
          <ul className="mt-1.5 space-y-0.5 ml-3">
            {report.facts.map((f) => (
              <li key={f.fact_id} className="flex items-start gap-1.5 text-zinc-300">
                <code className="text-zinc-500">{f.fact_id}</code>
                <span
                  className={`text-[9px] px-1 py-px rounded border shrink-0 ${
                    f.confidence === "HIGH"
                      ? "border-emerald-800 text-emerald-400"
                      : f.confidence === "MEDIUM"
                      ? "border-zinc-700 text-zinc-300"
                      : "border-zinc-800 text-zinc-500"
                  }`}
                >
                  {f.confidence}
                </span>
                <span className="text-[11px]">
                  {f.negation && <span className="text-amber-400 mr-1">¬</span>}
                  {f.text}
                </span>
              </li>
            ))}
          </ul>
        )}
      </details>

      {/* Per-axiom evaluation trace */}
      <details open className="group">
        <summary className="cursor-pointer text-zinc-300 select-none">
          ▸ Stage 5 evaluation{" "}
          <span className="text-zinc-500">[{report.evaluations.length} axioms]</span>
        </summary>
        <ul className="mt-1.5 space-y-1.5 ml-3">
          {sortedEvals.map((ev) => (
            <ApplyAxiomEvaluationRow
              key={ev.axiom_id}
              ev={ev}
              axiomById={axiomById}
              onAxiomFocus={onAxiomFocus}
              verdictPill={verdictPill}
              statusPill={statusPill}
            />
          ))}
        </ul>
      </details>

      {/* Question queue */}
      {report.questions.length > 0 && (
        <details open={!!report.chosen_question}>
          <summary className="cursor-pointer text-zinc-300 select-none">
            ▸ Question queue{" "}
            <span className="text-zinc-500">[{report.questions.length}]</span>
            {report.chosen_question && (
              <span className="text-amber-400 ml-1">· asked one</span>
            )}
            {!report.chosen_question && report.questions.length > 0 && (
              <span className="text-emerald-400 ml-1">· R4 skipped all</span>
            )}
          </summary>
          <ul className="mt-1.5 space-y-1 ml-3">
            {report.questions.map((q) => (
              <li
                key={q.question_id}
                className={`bg-black/30 border rounded p-1.5 ${
                  report.chosen_question?.question_id === q.question_id
                    ? "border-amber-700"
                    : "border-zinc-800"
                }`}
              >
                <div className="flex items-center gap-2 text-[10px]">
                  <code className="text-zinc-500">{q.question_id}</code>
                  <span className="text-zinc-400">
                    flip impact: <span className="text-emerald-300">{q.flip_impact}</span>
                  </span>
                  {report.chosen_question?.question_id === q.question_id ? (
                    <span className="text-amber-300">→ chosen</span>
                  ) : q.branch_skip_reason ? (
                    <span className="text-emerald-400">R4 skip</span>
                  ) : null}
                </div>
                {q.natural && (
                  <div className="mt-0.5 text-amber-200 italic">&ldquo;{q.natural}&rdquo;</div>
                )}
                <div className="mt-0.5 text-zinc-400 text-[10.5px]">
                  needed: <span className="text-zinc-300">{q.missing_fact_text}</span>
                </div>
                {q.branch_skip_reason && (
                  <div className="mt-0.5 text-emerald-400/80 text-[10px] italic">
                    R4 branched: {q.branch_skip_reason}
                  </div>
                )}
                {q.blocking_axiom_ids.length > 0 && (
                  <div className="mt-0.5 flex flex-wrap gap-1 text-[10px]">
                    <span className="text-zinc-500">blocks:</span>
                    {q.blocking_axiom_ids.slice(0, 6).map((aid) => {
                      const ax = axiomById.get(aid);
                      return ax ? (
                        <button
                          key={aid}
                          onClick={() => onAxiomFocus(ax)}
                          className="text-emerald-400 hover:underline"
                        >{aid}</button>
                      ) : (
                        <span key={aid} className="text-zinc-500">{aid}</span>
                      );
                    })}
                    {q.blocking_axiom_ids.length > 6 && (
                      <span className="text-zinc-500">+{q.blocking_axiom_ids.length - 6} more</span>
                    )}
                  </div>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}

      {/* Theorems derived */}
      {report.theorems.length > 0 && (
        <details open>
          <summary className="cursor-pointer text-zinc-300 select-none">
            ▸ Derived theorems{" "}
            <span className="text-zinc-500">[{report.theorems.length}]</span>
          </summary>
          <ul className="mt-1.5 space-y-1 ml-3">
            {report.theorems.map((t) => (
              <li key={t.theorem_id} className="bg-black/30 border border-zinc-800 rounded p-1.5">
                <div className="flex items-center gap-2 text-[10px]">
                  <code className="text-purple-300">{t.theorem_id}</code>
                  <span className="px-1 py-px rounded bg-purple-950/60 text-purple-200 border border-purple-800">
                    {t.rule_id}
                  </span>
                  <span className="text-zinc-500">strength: {t.strength}</span>
                  <span className="text-zinc-500 ml-auto">
                    {t.premises.length} premise{t.premises.length === 1 ? "" : "s"}
                  </span>
                </div>
                <div className="mt-0.5 text-purple-100 text-[12px]">{t.natural}</div>
                <div className="mt-0.5 text-zinc-400 text-[10.5px] italic">{t.reasoning}</div>
                {t.premises.length > 0 && (
                  <div className="mt-0.5 flex flex-wrap gap-1 text-[10px]">
                    {t.premises.map((p, i) =>
                      p.kind === "axiom" && p.id ? (
                        (() => {
                          const ax = axiomById.get(p.id);
                          return ax ? (
                            <button
                              key={i}
                              onClick={() => onAxiomFocus(ax)}
                              className="px-1 py-px rounded bg-zinc-900 hover:bg-zinc-800 border border-zinc-800 text-emerald-400"
                            >{p.id}</button>
                          ) : (
                            <span key={i} className="text-zinc-500">{p.id}</span>
                          );
                        })()
                      ) : (
                        <span
                          key={i}
                          className="px-1 py-px rounded bg-zinc-900 border border-zinc-800 text-zinc-400"
                        >
                          {p.kind}: {(p.text || "").slice(0, 60)}
                        </span>
                      )
                    )}
                  </div>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}

      {/* Stage timings */}
      {Object.keys(report.stage_timings_ms).length > 0 && (
        <details>
          <summary className="cursor-pointer text-zinc-500 text-[10px]">
            ▸ Stage timings
          </summary>
          <div className="mt-1 ml-3 grid grid-cols-2 gap-1 text-[10px]">
            {Object.entries(report.stage_timings_ms).map(([k, v]) => (
              <div key={k} className="flex justify-between">
                <span className="text-zinc-500">{k}</span>
                <span className="text-zinc-300">{v}ms</span>
              </div>
            ))}
          </div>
        </details>
      )}

      {report.error && (
        <div className="text-red-400 text-[10px]">apply error: {report.error}</div>
      )}
    </div>
  );
}

function ApplyAxiomEvaluationRow({
  ev,
  axiomById,
  onAxiomFocus,
  verdictPill,
  statusPill,
}: {
  ev: ApplyEvaluation;
  axiomById: Map<string, Axiom>;
  onAxiomFocus: (a: Axiom) => void;
  verdictPill: (v?: ApplyJudge["verdict"]) => JSX.Element;
  statusPill: (s: ApplyEvaluation["status"]) => JSX.Element;
}) {
  const ax = axiomById.get(ev.axiom_id);
  const fired = ev.fired_override;
  const overrideSteps = ev.overrides_evaluated || [];
  const tensions = ev.tensions || [];
  const specs = ev.specializations || [];
  const importantStep =
    fired ||
    overrideSteps.find((s) => s.verdict === "UNKNOWN") ||
    overrideSteps[0];

  return (
    <li className="bg-black/30 border border-zinc-800 rounded p-1.5">
      <div className="flex items-center gap-2 text-[10px] flex-wrap">
        {statusPill(ev.status)}
        {ax ? (
          <button
            onClick={() => onAxiomFocus(ax)}
            className="text-emerald-400 hover:underline font-mono"
          >{ev.axiom_id}</button>
        ) : (
          <code className="text-zinc-500">{ev.axiom_id}</code>
        )}
        {ax && <span className="text-zinc-500 truncate max-w-[55%]">{ax.predicate}</span>}
        {ax?.modality && <span className="text-zinc-600">·{ax.modality}</span>}
        {ax?.strength && <span className="text-zinc-600">·{ax.strength}</span>}
      </div>
      {ax && (
        <div className="mt-0.5 text-zinc-300 text-[11px]">{ax.natural}</div>
      )}
      {ev.applicability && (
        <div className="mt-0.5 text-[10.5px]">
          <span className="text-zinc-500">applicability:</span>{" "}
          {verdictPill(ev.applicability.verdict)}
          {ev.applicability.cached && (
            <span className="text-zinc-600 ml-1">(cached)</span>
          )}
          {ev.applicability.reasoning && (
            <span className="text-zinc-400 italic ml-1">— {ev.applicability.reasoning}</span>
          )}
          {ev.applicability.missing_fact && (
            <div className="mt-0.5 text-amber-400 text-[10px]">
              ↳ needs: {ev.applicability.missing_fact}
            </div>
          )}
        </div>
      )}

      {ev.demoted_by_axiom_id && (
        <div className="mt-0.5 text-purple-300 text-[10px]">
          demoted by: <code>{ev.demoted_by_axiom_id}</code>
        </div>
      )}

      {/* Override chain */}
      {overrideSteps.length > 0 && (
        <details open={!!fired || ev.status === "BLOCKED_ON_QUESTION"} className="mt-0.5">
          <summary className="cursor-pointer text-[10px] text-zinc-400 select-none">
            ▸ override chain
            <span className="text-zinc-500"> [{overrideSteps.length} step{overrideSteps.length === 1 ? "" : "s"}]</span>
            {fired && <span className="text-amber-400 ml-1">· FIRED</span>}
          </summary>
          <ul className="mt-1 ml-3 space-y-0.5">
            {overrideSteps.map((s, i) => (
              <li
                key={i}
                className={`text-[10px] p-1 rounded border ${
                  s.fires
                    ? "bg-amber-950/30 border-amber-800"
                    : s.verdict === "UNKNOWN"
                    ? "bg-amber-950/10 border-amber-900/50"
                    : "bg-black/20 border-zinc-800"
                }`}
              >
                <div className="flex items-center gap-1 flex-wrap">
                  <code className="text-zinc-500">{s.edge_id}</code>
                  <span>{verdictPill(s.verdict)}</span>
                  {s.fires && <span className="text-amber-300 font-bold">→ FIRES</span>}
                  {(() => {
                    const o = axiomById.get(s.overriding_axiom_id);
                    return o ? (
                      <button onClick={() => onAxiomFocus(o)} className="text-emerald-400 hover:underline">
                        {s.overriding_axiom_id}
                      </button>
                    ) : (
                      <span className="text-zinc-500">{s.overriding_axiom_id}</span>
                    );
                  })()}
                  <span className="text-zinc-600">overrides</span>
                  {(() => {
                    const o = axiomById.get(s.overridden_axiom_id);
                    return o ? (
                      <button onClick={() => onAxiomFocus(o)} className="text-emerald-400 hover:underline">
                        {s.overridden_axiom_id}
                      </button>
                    ) : (
                      <span className="text-zinc-500">{s.overridden_axiom_id}</span>
                    );
                  })()}
                </div>
                {s.condition_text && (
                  <div className="text-zinc-400 mt-0.5">
                    condition: <span className="font-mono text-zinc-300">{s.condition_text}</span>
                  </div>
                )}
                {s.reasoning && (
                  <div className="text-zinc-500 italic">— {s.reasoning}</div>
                )}
                {s.missing_fact && (
                  <div className="text-amber-400">↳ needs: {s.missing_fact}</div>
                )}
                {s.chain_summary && s.chain_summary !== s.reasoning && (
                  <div className="text-zinc-600 text-[9.5px]">[{s.chain_summary}]</div>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}

      {/* Tensions */}
      {tensions.length > 0 && (
        <details className="mt-0.5">
          <summary className="cursor-pointer text-[10px] text-zinc-400 select-none">
            ▸ tensions <span className="text-zinc-500">[{tensions.length}]</span>
            {tensions.some((t) => t.fires) && (
              <span className="text-amber-400 ml-1">· {tensions.filter((t) => t.fires).length} firing</span>
            )}
          </summary>
          <ul className="mt-1 ml-3 space-y-0.5">
            {tensions.map((t) => {
              const other = t.axiom_a_id === ev.axiom_id ? t.axiom_b_id : t.axiom_a_id;
              const o = axiomById.get(other);
              return (
                <li
                  key={t.edge_id}
                  className={`text-[10px] p-1 rounded border ${
                    t.fires
                      ? "bg-amber-950/30 border-amber-800"
                      : "bg-black/20 border-zinc-800"
                  }`}
                >
                  <div className="flex items-center gap-1">
                    <code className="text-zinc-500">{t.edge_id}</code>
                    <span>{verdictPill(t.verdict)}</span>
                    <span className="text-zinc-600">↔</span>
                    {o ? (
                      <button onClick={() => onAxiomFocus(o)} className="text-emerald-400 hover:underline">
                        {other}
                      </button>
                    ) : (
                      <span className="text-zinc-500">{other}</span>
                    )}
                    {t.fires && <span className="text-amber-300">FIRES</span>}
                  </div>
                  {t.reasoning && <div className="text-zinc-500 italic">— {t.reasoning}</div>}
                </li>
              );
            })}
          </ul>
        </details>
      )}

      {/* Specialisations */}
      {specs.length > 0 && (
        <details className="mt-0.5">
          <summary className="cursor-pointer text-[10px] text-zinc-400 select-none">
            ▸ specialisations <span className="text-zinc-500">[{specs.length}]</span>
            {specs.some((s) => s.promoted) && (
              <span className="text-purple-300 ml-1">· {specs.filter((s) => s.promoted).length} promoted</span>
            )}
          </summary>
          <ul className="mt-1 ml-3 space-y-0.5">
            {specs.map((s) => (
              <li
                key={s.refines_edge_id}
                className={`text-[10px] p-1 rounded border ${
                  s.promoted
                    ? "bg-purple-950/30 border-purple-800"
                    : "bg-black/20 border-zinc-800"
                }`}
              >
                <div className="flex items-center gap-1">
                  <code className="text-zinc-500">{s.refines_edge_id}</code>
                  <span>{verdictPill(s.verdict)}</span>
                  <span className="text-zinc-500">parent</span>
                  <code className="text-zinc-400">{s.parent_axiom_id}</code>
                  <span className="text-zinc-500">child</span>
                  <code className="text-zinc-400">{s.child_axiom_id}</code>
                  {s.promoted && <span className="text-purple-300">PROMOTED</span>}
                </div>
                {s.reasoning && <div className="text-zinc-500 italic">— {s.reasoning}</div>}
              </li>
            ))}
          </ul>
        </details>
      )}

      {/* Notes */}
      {ev.notes && ev.notes.length > 0 && (
        <ul className="mt-0.5 ml-3 text-[10px] text-zinc-500">
          {ev.notes.map((n, i) => (
            <li key={i}>· {n}</li>
          ))}
        </ul>
      )}
    </li>
  );
}

function LiveTurnBlock({
  turn, axiomById, theoremById, onAxiomFocus, onTheoremFocus,
}: {
  turn: LiveTurn;
  axiomById: Map<string, Axiom>;
  theoremById: Map<string, Theorem>;
  onAxiomFocus: (a: Axiom) => void;
  onTheoremFocus: (t: Theorem) => void;
}) {
  const cleanText = turn.text.replace(/^>>.*$/gm, "").trim();
  return (
    <div className="flex justify-start">
      <div className="w-full max-w-[95%] bg-emerald-950/20 border border-emerald-800/60 rounded-lg rounded-tl-none px-3 py-2.5 text-sm space-y-2">
        <div className="flex items-center gap-2 text-[10px] text-emerald-400">
          <span className="px-1.5 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-800 animate-pulse">PG · live</span>
          <span className="text-zinc-500">streaming · {Math.floor((Date.now() - turn.startedAt) / 1000)}s</span>
        </div>
        <div className="text-[12.5px] text-zinc-200 whitespace-pre-wrap leading-relaxed">
          {cleanText || <span className="text-zinc-500 italic">…thinking</span>}
        </div>

        {turn.theorems.length > 0 && (
          <div className="space-y-1.5 mt-2">
            <div className="text-[10px] text-purple-300 uppercase tracking-wide">theorems being derived</div>
            {turn.theorems.map((tt, i) => {
              const committed = tt.canonical_id ? theoremById.get(tt.canonical_id) : null;
              if (committed) {
                return <TheoremCard key={committed.id} theorem={committed} onOpen={() => onTheoremFocus(committed)} />;
              }
              const raw = tt.raw as Record<string, unknown>;
              return (
                <div key={i} className="border border-purple-900 bg-purple-950/30 rounded p-2 text-[11px]">
                  <div className="text-purple-200 mb-0.5">
                    <span className="text-[10px] text-purple-400 mr-1">via {String(raw.rule || "?")}</span>
                    {String(raw.natural || "")}
                  </div>
                  <div className="text-zinc-500 italic text-[10px]">{String(raw.reasoning || "")}</div>
                </div>
              );
            })}
          </div>
        )}

        {turn.ask && (
          <AskCard
            ask={turn.ask}
            blocked={(turn.ask.blocked_axioms || []).map((id) => axiomById.get(id)).filter(Boolean) as Axiom[]}
            onAxiomClick={onAxiomFocus}
          />
        )}
        {turn.answer && (
          <AnswerCard
            answer={turn.answer}
            citations={(turn.answer.citations || []).map((c) => ({
              ...c,
              axiom: c.kind === "axiom" ? axiomById.get(c.id) || null : null,
              theorem: c.kind === "theorem" ? theoremById.get(c.id) || null : null,
            }))}
            onCiteClick={(c) => {
              if (c.kind === "axiom" && c.axiom) onAxiomFocus(c.axiom);
              else if (c.kind === "theorem" && c.theorem) onTheoremFocus(c.theorem);
            }}
          />
        )}
      </div>
    </div>
  );
}

function TheoremCard({ theorem, onOpen }: { theorem: Theorem; onOpen: () => void }) {
  const isRetracted = theorem.status === "retracted";
  return (
    <div
      onClick={onOpen}
      className={`cursor-pointer rounded p-2 border ${
        isRetracted
          ? "bg-zinc-950/30 border-zinc-800 opacity-50 line-through"
          : "bg-purple-950/30 border-purple-900 hover:border-purple-700"
      }`}
    >
      <div className="flex items-center gap-2 text-[10px] mb-0.5">
        <code className="text-purple-300">{theorem.id}</code>
        <span className="px-1 py-0.5 rounded bg-purple-900/60 text-purple-200">{theorem.rule_id}</span>
        <span className="text-zinc-500">{theorem.strength}</span>
        <span className="ml-auto text-zinc-500">{theorem.premises.length} premise{theorem.premises.length === 1 ? "" : "s"}</span>
      </div>
      <div className="text-[12px] text-purple-100">{theorem.natural}</div>
      <div className="text-[10px] text-zinc-500 italic mt-0.5">{theorem.reasoning}</div>
    </div>
  );
}

function AskCard({ ask, blocked, onAxiomClick }: {
  ask: NonNullable<AssistantPayload["ask"]>;
  blocked: Axiom[];
  onAxiomClick: (a: Axiom) => void;
}) {
  return (
    <div className="bg-amber-950/30 border border-amber-900 rounded p-2.5">
      <div className="text-[10px] text-amber-400 uppercase tracking-wide mb-1">PG asks</div>
      <div className="text-[13px] text-amber-100 font-medium mb-1">{ask.question}</div>
      {ask.why_it_matters && (
        <div className="text-[11px] text-amber-200/70 italic">why: {ask.why_it_matters}</div>
      )}
      {blocked.length > 0 && (
        <div className="mt-1.5 flex flex-wrap gap-1 text-[10px]">
          <span className="text-zinc-500">blocked on:</span>
          {blocked.map((a) => (
            <button key={a.id} onClick={() => onAxiomClick(a)} className="px-1.5 py-0.5 rounded bg-zinc-900 hover:bg-zinc-800 text-zinc-300 border border-zinc-800">
              {a.predicate}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function AnswerCard({ answer, citations, onCiteClick }: {
  answer: NonNullable<AssistantPayload["answer"]>;
  citations: Array<Citation & { axiom: Axiom | null; theorem: Theorem | null }>;
  onCiteClick: (c: Citation & { axiom: Axiom | null; theorem: Theorem | null }) => void;
}) {
  return (
    <div className={`rounded p-2.5 border ${answer.tentative ? "bg-yellow-950/30 border-yellow-900" : "bg-emerald-950/30 border-emerald-900"}`}>
      <div className="flex items-center gap-2 mb-1">
        <span className={`text-[10px] uppercase tracking-wide ${answer.tentative ? "text-yellow-300" : "text-emerald-300"}`}>
          PG&apos;s take{answer.tentative && " · tentative"}
        </span>
        {answer.headline && <span className="text-zinc-500 text-[10px]">· {answer.headline}</span>}
      </div>
      <div className={`text-[13.5px] leading-relaxed ${answer.tentative ? "text-yellow-100" : "text-emerald-50"}`}>
        {answer.text}
      </div>
      {citations.length > 0 && (
        <div className="mt-2 space-y-1">
          <div className="text-[10px] text-zinc-500 uppercase tracking-wide">grounded in</div>
          {citations.map((c, i) => (
            <button
              key={i}
              onClick={() => onCiteClick(c)}
              className="block w-full text-left bg-zinc-900/70 hover:bg-zinc-800 border border-zinc-800 rounded p-1.5 text-[11px]"
            >
              <code className={c.kind === "axiom" ? "text-emerald-400" : "text-purple-300"}>{c.id}</code>
              {c.kind === "axiom" && c.axiom && (
                <span className="text-zinc-500"> · {c.axiom.essay_slug}#p{c.axiom.paragraph_idx}</span>
              )}
              {c.verbatim_substring && (
                <div className="mt-0.5 text-zinc-300 italic">&ldquo;{c.verbatim_substring}&rdquo;</div>
              )}
              {c.kind === "theorem" && c.theorem && (
                <div className="mt-0.5 text-purple-200">{c.theorem.natural}</div>
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function TheoremListPanel({ theorems, onClick, focusedIds }: {
  theorems: Theorem[];
  onClick: (t: Theorem) => void;
  focusedIds: Set<string>;
}) {
  const live = theorems.filter((t) => t.status !== "retracted");
  return (
    <div className="bg-zinc-950 border border-zinc-900 rounded-md p-2 max-h-48 overflow-y-auto">
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-purple-300 text-[10px] uppercase tracking-wide">theorems this chat ({live.length})</span>
        {live.length > 0 && <span className="text-zinc-600 text-[9px]">click for chain</span>}
      </div>
      {live.length === 0 ? (
        <div className="text-zinc-600 italic text-xs">no derivations yet</div>
      ) : (
        <div className="space-y-1">
          {live.map((t) => (
            <button
              key={t.id}
              onClick={() => onClick(t)}
              className={`block w-full text-left px-2 py-1 rounded text-[11px] border ${
                focusedIds.has(t.id) ? "bg-amber-950/40 border-amber-700" : "bg-zinc-900 hover:bg-zinc-800 border-zinc-800"
              }`}
            >
              <div className="flex items-center gap-1 text-[9px] text-zinc-500">
                <code className="text-purple-300">{t.id}</code>
                <span className="px-1 rounded bg-purple-900/40 text-purple-200">{t.rule_id}</span>
                <span>{t.strength}</span>
              </div>
              <div className="text-zinc-200 truncate">{t.natural}</div>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Modals
// ---------------------------------------------------------------------------

function TheoremModal({
  theorem, axiomById, theoremById, onClose, onJumpAxiom, onJumpTheorem,
}: {
  theorem: Theorem;
  axiomById: Map<string, Axiom>;
  theoremById: Map<string, Theorem>;
  onClose: () => void;
  onJumpAxiom: (a: Axiom) => void;
  onJumpTheorem: (t: Theorem) => void;
}) {
  // Build the deduction chain by walking premises recursively.
  type ChainNode = { kind: "axiom" | "theorem" | "fact"; id?: string; text: string; sub?: ChainNode[]; meta?: Theorem | Axiom };
  const buildChain = (t: Theorem, seen: Set<string> = new Set()): ChainNode => {
    if (seen.has(t.id)) {
      return { kind: "theorem", id: t.id, text: `(cycle: ${t.id})` };
    }
    seen.add(t.id);
    const subs: ChainNode[] = [];
    for (const p of t.premises) {
      if (p.kind === "axiom" && p.id) {
        const ax = axiomById.get(p.id);
        subs.push({ kind: "axiom", id: p.id, text: ax?.natural || `(missing axiom ${p.id})`, meta: ax });
      } else if (p.kind === "theorem" && p.id) {
        const sub = theoremById.get(p.id);
        if (sub) subs.push(buildChain(sub, new Set(seen)));
        else subs.push({ kind: "theorem", id: p.id, text: `(missing theorem ${p.id})` });
      } else {
        subs.push({ kind: "fact", text: p.text || "(unspecified fact)" });
      }
    }
    return { kind: "theorem", id: t.id, text: t.natural, sub: subs, meta: t };
  };
  const chain = buildChain(theorem);

  const renderNode = (node: ChainNode, depth: number): React.ReactNode => {
    const indent = depth * 14;
    if (node.kind === "axiom") {
      return (
        <div key={`a-${node.id}-${depth}`} style={{ marginLeft: indent }} className="py-1 border-l-2 border-emerald-800/50 pl-2">
          <button
            onClick={() => node.meta && "natural" in node.meta && onJumpAxiom(node.meta as Axiom)}
            className="text-left hover:underline"
          >
            <code className="text-emerald-400 text-[10px]">{node.id}</code>
            <span className="text-zinc-200 text-[12px] ml-2">{node.text}</span>
          </button>
        </div>
      );
    }
    if (node.kind === "theorem") {
      return (
        <div key={`t-${node.id}-${depth}`} style={{ marginLeft: indent }} className="py-1 border-l-2 border-purple-800/50 pl-2">
          <button
            onClick={() => node.meta && "rule_id" in (node.meta as Theorem) && onJumpTheorem(node.meta as Theorem)}
            className="text-left hover:underline"
          >
            <code className="text-purple-300 text-[10px]">{node.id}</code>
            <span className="text-zinc-200 text-[12px] ml-2">{node.text}</span>
            {node.meta && "rule_id" in (node.meta as Theorem) && (
              <span className="text-purple-400 text-[10px] ml-2">via {(node.meta as Theorem).rule_id}</span>
            )}
          </button>
          {node.sub && node.sub.length > 0 && (
            <div className="mt-1">{node.sub.map((s) => renderNode(s, depth + 1))}</div>
          )}
        </div>
      );
    }
    return (
      <div key={`f-${depth}-${Math.random()}`} style={{ marginLeft: indent }} className="py-1 border-l-2 border-zinc-800 pl-2">
        <span className="text-zinc-400 text-[12px] italic">fact: {node.text}</span>
      </div>
    );
  };

  return (
    <div className="fixed inset-0 z-[60] bg-black/85 flex items-center justify-center p-6" onClick={onClose}>
      <div
        className="bg-zinc-950 border border-purple-800 rounded-lg max-w-2xl w-full max-h-[85vh] overflow-y-auto p-5"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between mb-3">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <code className="text-purple-300 text-sm">{theorem.id}</code>
              <span className="px-1.5 py-0.5 rounded bg-purple-900/60 text-purple-200 text-[10px]">{theorem.rule_id}</span>
              <span className="text-zinc-500 text-[10px]">strength: {theorem.strength}</span>
              {theorem.status === "retracted" && (
                <span className="text-red-300 text-[10px]">RETRACTED</span>
              )}
            </div>
            <div className="text-zinc-100 text-base">{theorem.natural}</div>
            {theorem.formal && (
              <div className="text-zinc-400 text-xs mt-1 font-mono">{theorem.formal}</div>
            )}
          </div>
          <button onClick={onClose} className="text-zinc-500 hover:text-zinc-200">×</button>
        </div>

        <div className="bg-zinc-900/40 border border-zinc-800 rounded p-3 mb-3 text-[12px] text-zinc-300 italic">
          {theorem.reasoning}
        </div>

        <div className="text-[10px] uppercase tracking-wide text-purple-300 mb-2">deduction chain</div>
        <div>{renderNode(chain, 0)}</div>
      </div>
    </div>
  );
}

function AxiomModal({ axiom, onClose }: { axiom: Axiom; onClose: () => void }) {
  return (
    <div className="fixed inset-0 z-[60] bg-black/85 flex items-center justify-center p-6" onClick={onClose}>
      <div
        className="bg-zinc-950 border border-emerald-800 rounded-lg max-w-2xl w-full max-h-[85vh] overflow-y-auto p-5"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between mb-3">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <code className="text-emerald-400 text-sm">{axiom.id}</code>
              <code className="text-zinc-300 text-[10px]">{axiom.predicate}</code>
              <span className="text-zinc-500 text-[10px]">strength: {axiom.strength}</span>
              <span className="text-zinc-500 text-[10px]">modality: {axiom.modality}</span>
              <span className="text-zinc-500 text-[10px]">scope: {axiom.scope}</span>
            </div>
            <div className="text-zinc-100 text-base">{axiom.natural}</div>
            {axiom.formal && (
              <div className="text-zinc-400 text-xs mt-1 font-mono">{axiom.formal}</div>
            )}
          </div>
          <button onClick={onClose} className="text-zinc-500 hover:text-zinc-200">×</button>
        </div>

        <div className="text-[10px] uppercase tracking-wide text-emerald-300 mb-1">verbatim from essay</div>
        <div className="bg-zinc-900/40 border border-zinc-800 rounded p-3 mb-3 text-[12.5px] text-zinc-200 italic leading-relaxed">
          &ldquo;{axiom.verbatim}&rdquo;
        </div>
        <div className="text-[10px] text-zinc-500">
          source: <code>{axiom.essay_slug}</code> · paragraph {axiom.paragraph_idx}
        </div>
      </div>
    </div>
  );
}
