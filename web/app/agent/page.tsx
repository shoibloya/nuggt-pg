"use client";

/**
 * /agent — multi-agent system control plane.
 *
 * One page, four tabs:
 *   RUN      — start work for any of the 5 agents (Reader / Linker /
 *              Adjudicator / Synthesizer / Auditor) with explicit
 *              approval-mode + targeting controls
 *   LIVE     — active session: streaming PG-voice deltas + per-action
 *              cards (auto-applied or pending approval) + per-paragraph
 *              progress
 *   TICKETS  — Auditor-produced work queue + recent session activity
 *   SNAPSHOTS — graph-state checkpoints with star/restore controls
 *
 * Strict isolation from /reason: this page never POSTs to /api/reason.
 * Every state-changing call goes through /api/agent/*. The canonical
 * /reason graph is the same physical graph, but writes happen via the
 * Coordinator's invariant gate so the audit trail is always agent-
 * attributed.
 *
 * SSE is opened against /api/agent/sessions/{id}/stream the moment a
 * new session is started; we listen for "log" events and update local
 * UI state per event.type.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

const BACKEND =
  process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

// ---------------------------------------------------------------------------
// Types — mirror the backend payloads.
// ---------------------------------------------------------------------------

type Essay = {
  slug: string;
  title: string;
  date: string;
  url: string;
  n_axioms: number;
};

type Session = {
  id: string;
  mode: string;
  scope: Record<string, unknown> | null;
  status: "running" | "done" | "stopped" | "error" | "paused";
  approval_mode: "manual" | "auto";
  step_budget: number;
  step_count: number;
  llm_call_count: number;
  llm_cost_usd_cents: number;
  pre_snapshot_id: string | null;
  post_snapshot_id: string | null;
  created_at: number;
  finished_at: number | null;
  notes: string | null;
};

type Ticket = {
  id: string;
  session_id: string;
  origin: string;
  target_agent: string;
  payload: Record<string, unknown> | null;
  status: "pending" | "in_progress" | "resolved" | "abandoned";
  created_at: number;
  reason: string | null;
};

type Snapshot = {
  id: string;
  session_id: string | null;
  trigger: string;
  label: string | null;
  starred: 0 | 1;
  created_at: number;
  notes: string | null;
};

type AgentEvent = {
  id: number;
  session_id: string;
  type: string;
  payload: Record<string, unknown> | null;
  ts: number;
  agent_role: string | null;
  action_id: string | null;
};

type AgentMetrics = {
  paragraph_coverage?: { fraction: number; covered: number; total: number };
  paragraph_coverage_strict?: { fraction: number; covered: number; total: number };
  verbatim_diversity?: { ratio: number; distinct: number; n_axioms: number };
  synthesis_density?: { fraction: number; with_cross_essay_edge: number; n_axioms: number };
  tension_coverage?: { fraction: number; with_tension: number; prescriptive: number };
  cross_essay_edge_matrix?: { pairs: unknown[] };
};

type Action = {
  id: string;
  session_id: string;
  agent_role: string | null;
  type: string;
  payload: Record<string, unknown> | null;
  reason: string | null;
  status: "pending" | "applied" | "auto_applied" | "rejected";
  rejection_invariant?: string | null;
  notes?: string | null;
  applied_axiom_id?: string | null;
  applied_edge_id?: string | null;
  created_at: number;
};

type Deficit = {
  code: string;
  severity: "info" | "warn" | "block";
  summary: string;
  target_value: unknown;
  actual_value: unknown;
  target_agent: string;
  n_candidates: number;
};

// ---------------------------------------------------------------------------
// Constants — agent metadata for the "Run" tab
// ---------------------------------------------------------------------------

const AGENTS = [
  {
    id: "reader",
    title: "Reader",
    blurb: "Per-paragraph extraction over a chosen essay. Reuses today's extractor prompt verbatim — same quality as /reason.",
    accent: "from-emerald-600/20 to-emerald-500/5 border-emerald-500/30",
    btn: "bg-emerald-600 hover:bg-emerald-500",
  },
  {
    id: "linker",
    title: "Linker",
    blurb: "Per-axiom cross-essay structural sweep. The highest-impact piece — closes the essay-island gap by proposing equivalence/refines/overrides edges.",
    accent: "from-sky-600/20 to-sky-500/5 border-sky-500/30",
    btn: "bg-sky-600 hover:bg-sky-500",
  },
  {
    id: "adjudicator",
    title: "Adjudicator",
    blurb: "Per-axiom tension finder. Proposes overrides/contradicts edges with carving conditions for prescriptive rules missing exception partners.",
    accent: "from-amber-600/20 to-amber-500/5 border-amber-500/30",
    btn: "bg-amber-600 hover:bg-amber-500",
  },
  {
    id: "synthesizer",
    title: "Synthesizer",
    blurb: "Cluster-level structural patterns. Sees a whole predicate-cluster or semantic neighbourhood at once and proposes chain / dual / equivalence-group edges.",
    accent: "from-violet-600/20 to-violet-500/5 border-violet-500/30",
    btn: "bg-violet-600 hover:bg-violet-500",
  },
  {
    id: "auditor",
    title: "Auditor",
    blurb: "Pure-code health check. Computes invariant + diagnostic metrics, emits work tickets for the other agents, and decides stop conditions.",
    accent: "from-zinc-600/20 to-zinc-500/5 border-zinc-500/30",
    btn: "bg-zinc-600 hover:bg-zinc-500",
  },
] as const;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function fmtTs(ts: number | null | undefined): string {
  if (!ts) return "—";
  const d = new Date(ts * 1000);
  return d.toLocaleString();
}

function fmtCents(cents: number): string {
  return `$${(cents / 100).toFixed(4)}`;
}

function pct(x: number | undefined): string {
  if (x === undefined || x === null) return "—";
  return `${(x * 100).toFixed(1)}%`;
}

function cls(...s: (string | false | null | undefined)[]): string {
  return s.filter(Boolean).join(" ");
}

async function api<T = unknown>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const r = await fetch(`${BACKEND}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!r.ok) {
    const txt = await r.text().catch(() => r.statusText);
    throw new Error(`${r.status} ${r.statusText}: ${txt.slice(0, 300)}`);
  }
  return r.json() as Promise<T>;
}

// ---------------------------------------------------------------------------
// Main component
// ---------------------------------------------------------------------------

export default function AgentPage() {
  const [tab, setTab] = useState<"run" | "live" | "tickets" | "snapshots">(
    "run"
  );
  const [essays, setEssays] = useState<Essay[]>([]);
  const [metrics, setMetrics] = useState<AgentMetrics | null>(null);
  const [activeSession, setActiveSession] = useState<Session | null>(null);
  const [recentSessions, setRecentSessions] = useState<Session[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Initial load + slow polls for header strip / sessions list.
  useEffect(() => {
    api<{ essays: Essay[] }>("/api/reason/essays")
      .then((d) => setEssays(d.essays))
      .catch((e) => setError(String(e)));
    refreshMetrics();
    refreshSessions();
    const iv = setInterval(() => {
      refreshMetrics();
      refreshSessions();
    }, 8000);
    return () => clearInterval(iv);
  }, []);

  const refreshMetrics = useCallback(() => {
    api<AgentMetrics>("/api/agent/metrics")
      .then((m) => setMetrics(m))
      .catch(() => {});
  }, []);

  const refreshSessions = useCallback(() => {
    api<{ items: Session[] }>("/api/agent/sessions?limit=12")
      .then((d) => setRecentSessions(d.items))
      .catch(() => {});
  }, []);

  // When a new session is created, switch to LIVE tab and adopt it.
  const adoptSession = useCallback((sid: string) => {
    setError(null);
    api<Session>(`/api/agent/sessions/${sid}`)
      .then((s) => {
        setActiveSession(s);
        setTab("live");
      })
      .catch((e) => setError(String(e)));
  }, []);

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <Header
        metrics={metrics}
        activeSession={activeSession}
        tab={tab}
        setTab={setTab}
      />
      {error && (
        <div className="px-4 py-2 bg-rose-900/40 border-y border-rose-700/50 text-rose-200 text-sm">
          {error}
        </div>
      )}
      <main className="px-4 sm:px-6 py-5 max-w-[1500px] mx-auto">
        {tab === "run" && (
          <RunTab
            essays={essays}
            onSession={adoptSession}
            setError={setError}
          />
        )}
        {tab === "live" && (
          <LiveTab
            session={activeSession}
            sessions={recentSessions}
            onPick={(s) => setActiveSession(s)}
            onMetricsChange={refreshMetrics}
          />
        )}
        {tab === "tickets" && (
          <TicketsTab
            sessions={recentSessions}
            onPickSession={adoptSession}
            onMetricsChange={refreshMetrics}
            setError={setError}
          />
        )}
        {tab === "snapshots" && (
          <SnapshotsTab
            sessions={recentSessions}
            onPickSession={adoptSession}
          />
        )}
      </main>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Header — title, metric strip, tab nav
// ---------------------------------------------------------------------------

function Header({
  metrics,
  activeSession,
  tab,
  setTab,
}: {
  metrics: AgentMetrics | null;
  activeSession: Session | null;
  tab: string;
  setTab: (t: "run" | "live" | "tickets" | "snapshots") => void;
}) {
  const nAx =
    metrics?.synthesis_density?.n_axioms ??
    metrics?.verbatim_diversity?.n_axioms ??
    0;
  return (
    <header className="border-b border-zinc-800 bg-zinc-950/95 sticky top-0 z-40 backdrop-blur">
      <div className="px-4 sm:px-6 py-3 max-w-[1500px] mx-auto flex flex-wrap gap-4 items-center">
        <div className="flex items-baseline gap-3 mr-auto">
          <h1 className="text-lg font-semibold tracking-tight">
            <span className="text-zinc-500">/</span>agent
          </h1>
          <span className="text-xs text-zinc-500">
            multi-agent KG construction
          </span>
        </div>
        <MetricChip
          label="paragraph"
          val={pct(metrics?.paragraph_coverage?.fraction)}
          floor={1.0}
          actual={metrics?.paragraph_coverage?.fraction}
        />
        <MetricChip
          label="diversity"
          val={pct(metrics?.verbatim_diversity?.ratio)}
          floor={0.9}
          actual={metrics?.verbatim_diversity?.ratio}
        />
        <MetricChip
          label="synthesis"
          val={pct(metrics?.synthesis_density?.fraction)}
          floor={0.7}
          actual={metrics?.synthesis_density?.fraction}
        />
        <MetricChip
          label="tension"
          val={pct(metrics?.tension_coverage?.fraction)}
          floor={0.8}
          actual={metrics?.tension_coverage?.fraction}
        />
        <div className="text-xs text-zinc-400 px-2 border-l border-zinc-800">
          <span className="text-zinc-500">axioms </span>
          <span className="font-mono text-zinc-200">{nAx}</span>
        </div>
        {activeSession && activeSession.status === "running" && (
          <span className="px-2 py-0.5 rounded bg-emerald-700/40 border border-emerald-600/40 text-xs text-emerald-200">
            running · {activeSession.id.slice(0, 12)}
          </span>
        )}
      </div>
      <nav className="px-4 sm:px-6 max-w-[1500px] mx-auto flex gap-1 text-sm">
        {(["run", "live", "tickets", "snapshots"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={cls(
              "px-3 py-2 -mb-px border-b-2 transition-colors",
              tab === t
                ? "border-emerald-500 text-zinc-100"
                : "border-transparent text-zinc-500 hover:text-zinc-300"
            )}
          >
            {t}
          </button>
        ))}
        <span className="ml-auto text-xs text-zinc-500 self-center">
          <a href="/reason" className="hover:text-zinc-300">
            /reason
          </a>{" "}
          ·{" "}
          <a href="/reason-test" className="hover:text-zinc-300">
            /reason-test
          </a>
        </span>
      </nav>
    </header>
  );
}

function MetricChip({
  label,
  val,
  floor,
  actual,
}: {
  label: string;
  val: string;
  floor: number;
  actual: number | undefined;
}) {
  const ok = actual !== undefined && actual >= floor;
  return (
    <div className="text-xs px-2 py-1 rounded border bg-zinc-900/60 border-zinc-800 flex flex-col items-end leading-tight">
      <span className="text-[10px] uppercase tracking-wide text-zinc-500">
        {label}
      </span>
      <span className={cls("font-mono", ok ? "text-emerald-300" : "text-amber-300")}>
        {val}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// RUN tab — start work for any agent
// ---------------------------------------------------------------------------

function RunTab({
  essays,
  onSession,
  setError,
}: {
  essays: Essay[];
  onSession: (sid: string) => void;
  setError: (e: string | null) => void;
}) {
  const [opened, setOpened] = useState<string | null>(null);
  return (
    <div className="grid gap-4 lg:grid-cols-2 xl:grid-cols-3">
      {AGENTS.map((a) => (
        <div
          key={a.id}
          className={cls(
            "rounded-lg border p-4 bg-gradient-to-br",
            a.accent
          )}
        >
          <div className="flex items-baseline justify-between mb-2">
            <h3 className="text-base font-semibold">{a.title}</h3>
            <span className="text-[10px] uppercase tracking-wider text-zinc-500">
              {a.id}
            </span>
          </div>
          <p className="text-xs text-zinc-400 leading-relaxed mb-4">
            {a.blurb}
          </p>
          <button
            className={cls(
              "px-3 py-1.5 rounded text-sm font-medium text-white",
              a.btn
            )}
            onClick={() => setOpened(a.id)}
          >
            Configure & start →
          </button>
        </div>
      ))}

      {opened === "reader" && (
        <ReaderModal
          essays={essays}
          onClose={() => setOpened(null)}
          onSession={(sid) => {
            setOpened(null);
            onSession(sid);
          }}
          setError={setError}
        />
      )}
      {opened === "linker" && (
        <LinkerModal
          essays={essays}
          onClose={() => setOpened(null)}
          onSession={(sid) => {
            setOpened(null);
            onSession(sid);
          }}
          setError={setError}
        />
      )}
      {opened === "adjudicator" && (
        <AdjudicatorModal
          onClose={() => setOpened(null)}
          onSession={(sid) => {
            setOpened(null);
            onSession(sid);
          }}
          setError={setError}
        />
      )}
      {opened === "synthesizer" && (
        <SynthesizerModal
          onClose={() => setOpened(null)}
          onSession={(sid) => {
            setOpened(null);
            onSession(sid);
          }}
          setError={setError}
        />
      )}
      {opened === "auditor" && (
        <AuditorModal
          onClose={() => setOpened(null)}
          onSession={(sid) => {
            setOpened(null);
            onSession(sid);
          }}
          setError={setError}
        />
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Modals — one per agent. Same shell, different fields.
// ---------------------------------------------------------------------------

function Modal({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: React.ReactNode;
}) {
  return (
    <div className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4">
      <div className="w-full max-w-lg rounded-lg border border-zinc-800 bg-zinc-950 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
          <h3 className="text-base font-semibold">{title}</h3>
          <button
            onClick={onClose}
            className="text-zinc-400 hover:text-zinc-200 text-xl leading-none"
          >
            ×
          </button>
        </div>
        <div className="p-4 space-y-3">{children}</div>
      </div>
    </div>
  );
}

function FieldRow({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
}) {
  return (
    <label className="block">
      <div className="text-xs text-zinc-400 mb-1 flex items-baseline gap-2">
        <span className="font-medium text-zinc-300">{label}</span>
        {hint && <span className="text-zinc-500">— {hint}</span>}
      </div>
      {children}
    </label>
  );
}

const inputCls =
  "w-full bg-zinc-900 border border-zinc-800 rounded px-3 py-1.5 text-sm font-mono " +
  "focus:outline-none focus:ring-1 focus:ring-emerald-500/40";

function ApprovalToggle({
  mode,
  setMode,
}: {
  mode: "manual" | "auto";
  setMode: (m: "manual" | "auto") => void;
}) {
  return (
    <FieldRow label="Approval mode" hint="auto = apply immediately if invariants pass">
      <div className="flex gap-1">
        {(["manual", "auto"] as const).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => setMode(m)}
            className={cls(
              "flex-1 px-3 py-1.5 rounded text-sm border",
              mode === m
                ? "bg-emerald-600/30 border-emerald-500 text-emerald-100"
                : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
            )}
          >
            {m}
          </button>
        ))}
      </div>
    </FieldRow>
  );
}

function StartButton({
  loading,
  onClick,
  label,
}: {
  loading: boolean;
  onClick: () => void;
  label: string;
}) {
  return (
    <button
      onClick={onClick}
      disabled={loading}
      className={cls(
        "w-full mt-2 px-3 py-2 rounded text-sm font-medium",
        loading
          ? "bg-zinc-700 text-zinc-300 cursor-wait"
          : "bg-emerald-600 hover:bg-emerald-500 text-white"
      )}
    >
      {loading ? "starting…" : label}
    </button>
  );
}

// EssayPicker — searchable + keyboard-navigable dropdown for the
// 100s of essay slugs. Mirrors the picker on /reason so the muscle
// memory transfers. Filters by title or slug; ↑/↓/Enter/Esc; auto-
// focus the search field on open.
function EssayPicker({
  essays,
  selected,
  onSelect,
}: {
  essays: Essay[];
  selected: string;
  onSelect: (slug: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlight, setHighlight] = useState(0);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const listRef = useRef<HTMLDivElement | null>(null);

  const selectedMeta = essays.find((e) => e.slug === selected);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const match = (e: Essay) =>
      !q ||
      e.title.toLowerCase().includes(q) ||
      e.slug.toLowerCase().includes(q);
    const list = essays.filter(match);
    list.sort((a, b) => {
      // extracted essays first (descending by count), then alphabetical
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
    requestAnimationFrame(() => inputRef.current?.focus());
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onDoc = (ev: MouseEvent) => {
      if (!wrapRef.current?.contains(ev.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDoc);
    return () => document.removeEventListener("mousedown", onDoc);
  }, [open]);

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
        onClick={() => setOpen((v) => !v)}
        className={
          inputCls + " flex items-center gap-2 cursor-pointer text-left"
        }
        title={
          selectedMeta
            ? `${selectedMeta.title} · ${selectedMeta.slug}`
            : "Pick an essay"
        }
      >
        <span className="truncate flex-1">
          {selectedMeta
            ? `${selectedMeta.title}${selectedMeta.n_axioms > 0 ? ` · ${selectedMeta.n_axioms} axioms` : ""}`
            : "Select essay…"}
        </span>
        <span className="text-zinc-600 text-[10px]">▾</span>
      </button>

      {open && (
        <div className="absolute left-0 right-0 top-full mt-1 bg-zinc-950 border border-zinc-800 rounded shadow-2xl z-50 flex flex-col">
          <div className="p-2 border-b border-zinc-900">
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setHighlight(0);
              }}
              onKeyDown={(e) => {
                if (e.key === "Escape") setOpen(false);
                else if (e.key === "ArrowDown") {
                  e.preventDefault();
                  setHighlight((h) => Math.min(h + 1, filtered.length - 1));
                } else if (e.key === "ArrowUp") {
                  e.preventDefault();
                  setHighlight((h) => Math.max(h - 1, 0));
                } else if (e.key === "Enter") {
                  e.preventDefault();
                  commit(highlight);
                }
              }}
              placeholder={`Search ${essays.length} essays by title or slug…`}
              className="w-full bg-zinc-900 border border-zinc-800 rounded px-2 py-1.5 text-xs outline-none focus:border-emerald-700"
            />
            <div className="text-[10px] text-zinc-600 mt-1 px-0.5">
              {filtered.length} match{filtered.length === 1 ? "" : "es"}
              <span className="ml-2 text-zinc-700">
                ↑/↓ navigate · Enter pick · Esc close
              </span>
            </div>
          </div>
          <div ref={listRef} className="overflow-y-auto max-h-80">
            {filtered.length === 0 ? (
              <div className="p-3 text-xs text-zinc-500 italic">
                no essays match “{query}”
              </div>
            ) : (
              filtered.map((e, i) => {
                const isSelected = e.slug === selected;
                const isHighlighted = i === highlight;
                return (
                  <button
                    key={e.slug}
                    type="button"
                    data-row-idx={i}
                    onClick={() => commit(i)}
                    onMouseEnter={() => setHighlight(i)}
                    className={`w-full text-left px-3 py-1.5 text-xs flex items-center gap-2 ${
                      isHighlighted ? "bg-zinc-900" : ""
                    } ${isSelected ? "border-l-2 border-emerald-500" : "border-l-2 border-transparent"}`}
                  >
                    <span className="flex-1 truncate text-zinc-200">
                      {e.title}
                    </span>
                    <span className="text-[10px] text-zinc-600 font-mono">
                      {e.slug}
                    </span>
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

function ReaderModal({
  essays,
  onClose,
  onSession,
  setError,
}: {
  essays: Essay[];
  onClose: () => void;
  onSession: (sid: string) => void;
  setError: (e: string | null) => void;
}) {
  const [slug, setSlug] = useState(essays[0]?.slug ?? "");
  const [mode, setMode] = useState<"manual" | "auto">("auto");
  const [startIdx, setStartIdx] = useState(0);
  const [limit, setLimit] = useState<string>("");
  const [stream, setStream] = useState(true);
  const [loading, setLoading] = useState(false);

  const start = async () => {
    setLoading(true);
    try {
      const body = {
        essay_slug: slug,
        approval_mode: mode,
        stream,
        start_idx: startIdx,
        limit: limit ? parseInt(limit, 10) : null,
      };
      const r = await api<{ session_id: string }>("/api/agent/extract", {
        method: "POST",
        body: JSON.stringify(body),
      });
      onSession(r.session_id);
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  };

  return (
    <Modal title="Reader — extract from essay" onClose={onClose}>
      <FieldRow label="Essay" hint={`${essays.length} available`}>
        <EssayPicker essays={essays} selected={slug} onSelect={setSlug} />
      </FieldRow>
      <div className="grid grid-cols-2 gap-3">
        <FieldRow label="Start at paragraph">
          <input
            type="number"
            min={0}
            className={inputCls}
            value={startIdx}
            onChange={(e) => setStartIdx(parseInt(e.target.value || "0", 10))}
          />
        </FieldRow>
        <FieldRow label="Limit (blank = all)">
          <input
            className={inputCls}
            value={limit}
            onChange={(e) => setLimit(e.target.value.replace(/\D/g, ""))}
          />
        </FieldRow>
      </div>
      <ApprovalToggle mode={mode} setMode={setMode} />
      <FieldRow label="Stream PG-voice">
        <label className="text-sm text-zinc-300 flex items-center gap-2">
          <input
            type="checkbox"
            checked={stream}
            onChange={(e) => setStream(e.target.checked)}
          />
          Show token-by-token narration
        </label>
      </FieldRow>
      <StartButton loading={loading} onClick={start} label="Start Reader →" />
    </Modal>
  );
}

function LinkerModal({
  essays,
  onClose,
  onSession,
  setError,
}: {
  essays: Essay[];
  onClose: () => void;
  onSession: (sid: string) => void;
  setError: (e: string | null) => void;
}) {
  const [target, setTarget] = useState<"essay" | "axioms" | "recent">(
    "recent"
  );
  const [slug, setSlug] = useState(essays[0]?.slug ?? "");
  const [axiomsRaw, setAxiomsRaw] = useState("");
  const [limit, setLimit] = useState(50);
  const [mode, setMode] = useState<"manual" | "auto">("auto");
  const [cap, setCap] = useState(20);
  const [loading, setLoading] = useState(false);

  const start = async () => {
    setLoading(true);
    try {
      const body: Record<string, unknown> = {
        approval_mode: mode,
        stream: false,
        candidate_cap: cap,
      };
      if (target === "essay") body.essay_slug = slug;
      if (target === "axioms")
        body.axiom_ids = axiomsRaw
          .split(/\s|,/)
          .map((s) => s.trim())
          .filter(Boolean);
      if (target === "recent") body.limit = limit;
      const r = await api<{ session_id: string }>("/api/agent/link", {
        method: "POST",
        body: JSON.stringify(body),
      });
      onSession(r.session_id);
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  };

  return (
    <Modal title="Linker — cross-essay edge sweep" onClose={onClose}>
      <FieldRow label="Target axioms">
        <div className="flex gap-1">
          {(["recent", "essay", "axioms"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTarget(t)}
              className={cls(
                "flex-1 px-3 py-1.5 rounded text-sm border",
                target === t
                  ? "bg-sky-600/30 border-sky-500 text-sky-100"
                  : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
              )}
            >
              {t}
            </button>
          ))}
        </div>
      </FieldRow>
      {target === "recent" && (
        <FieldRow
          label="Most recent N"
          hint="newest axioms first; typical use after extract"
        >
          <input
            type="number"
            min={1}
            className={inputCls}
            value={limit}
            onChange={(e) => setLimit(parseInt(e.target.value || "0", 10))}
          />
        </FieldRow>
      )}
      {target === "essay" && (
        <FieldRow label="Essay">
          <EssayPicker essays={essays} selected={slug} onSelect={setSlug} />
        </FieldRow>
      )}
      {target === "axioms" && (
        <FieldRow
          label="Axiom IDs"
          hint="A_xxxxxxxxx, comma- or whitespace-separated"
        >
          <textarea
            className={inputCls + " min-h-24"}
            value={axiomsRaw}
            onChange={(e) => setAxiomsRaw(e.target.value)}
            placeholder="A_45d3803ea4 A_b19c024c4c …"
          />
        </FieldRow>
      )}
      <FieldRow
        label="Candidate cap per axiom"
        hint="how many cross-essay neighbours the LLM scores per focal"
      >
        <input
          type="number"
          min={5}
          max={40}
          className={inputCls}
          value={cap}
          onChange={(e) => setCap(parseInt(e.target.value || "0", 10))}
        />
      </FieldRow>
      <ApprovalToggle mode={mode} setMode={setMode} />
      <StartButton loading={loading} onClick={start} label="Start Linker →" />
    </Modal>
  );
}

function AdjudicatorModal({
  onClose,
  onSession,
  setError,
}: {
  onClose: () => void;
  onSession: (sid: string) => void;
  setError: (e: string | null) => void;
}) {
  const [target, setTarget] = useState<"auto" | "axioms">("auto");
  const [axiomsRaw, setAxiomsRaw] = useState("");
  const [limit, setLimit] = useState(50);
  const [cap, setCap] = useState(18);
  const [mode, setMode] = useState<"manual" | "auto">("auto");
  const [loading, setLoading] = useState(false);

  const start = async () => {
    setLoading(true);
    try {
      const body: Record<string, unknown> = {
        approval_mode: mode,
        stream: false,
        candidate_cap: cap,
      };
      if (target === "axioms")
        body.axiom_ids = axiomsRaw
          .split(/\s|,/)
          .map((s) => s.trim())
          .filter(Boolean);
      else body.limit = limit;
      const r = await api<{ session_id: string }>("/api/agent/adjudicate", {
        method: "POST",
        body: JSON.stringify(body),
      });
      onSession(r.session_id);
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  };

  return (
    <Modal title="Adjudicator — find tension partners" onClose={onClose}>
      <FieldRow
        label="Target axioms"
        hint="auto = prescriptive axioms missing override/contradicts"
      >
        <div className="flex gap-1">
          {(["auto", "axioms"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTarget(t)}
              className={cls(
                "flex-1 px-3 py-1.5 rounded text-sm border",
                target === t
                  ? "bg-amber-600/30 border-amber-500 text-amber-100"
                  : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
              )}
            >
              {t}
            </button>
          ))}
        </div>
      </FieldRow>
      {target === "auto" && (
        <FieldRow label="Limit">
          <input
            type="number"
            min={1}
            className={inputCls}
            value={limit}
            onChange={(e) => setLimit(parseInt(e.target.value || "0", 10))}
          />
        </FieldRow>
      )}
      {target === "axioms" && (
        <FieldRow label="Axiom IDs" hint="explicit list, whitespace-separated">
          <textarea
            className={inputCls + " min-h-20"}
            value={axiomsRaw}
            onChange={(e) => setAxiomsRaw(e.target.value)}
          />
        </FieldRow>
      )}
      <FieldRow label="Candidate cap per axiom">
        <input
          type="number"
          min={5}
          max={40}
          className={inputCls}
          value={cap}
          onChange={(e) => setCap(parseInt(e.target.value || "0", 10))}
        />
      </FieldRow>
      <ApprovalToggle mode={mode} setMode={setMode} />
      <StartButton
        loading={loading}
        onClick={start}
        label="Start Adjudicator →"
      />
    </Modal>
  );
}

function SynthesizerModal({
  onClose,
  onSession,
  setError,
}: {
  onClose: () => void;
  onSession: (sid: string) => void;
  setError: (e: string | null) => void;
}) {
  const [mode, setSrc] = useState<"predicates" | "seeds">("predicates");
  const [keysRaw, setKeysRaw] = useState("");
  const [cap, setCap] = useState(12);
  const [approval, setApproval] = useState<"manual" | "auto">("auto");
  const [loading, setLoading] = useState(false);

  const start = async () => {
    setLoading(true);
    try {
      const keys = keysRaw
        .split(/\s|,/)
        .map((s) => s.trim())
        .filter(Boolean);
      const body: Record<string, unknown> = {
        mode,
        approval_mode: approval,
        cluster_cap: cap,
        stream: false,
        ...(mode === "predicates" ? { predicates: keys } : { seed_ids: keys }),
      };
      const r = await api<{ session_id: string }>("/api/agent/synthesize", {
        method: "POST",
        body: JSON.stringify(body),
      });
      onSession(r.session_id);
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  };

  return (
    <Modal title="Synthesizer — cluster-level edges" onClose={onClose}>
      <FieldRow label="Cluster source">
        <div className="flex gap-1">
          {(["predicates", "seeds"] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setSrc(t)}
              className={cls(
                "flex-1 px-3 py-1.5 rounded text-sm border",
                mode === t
                  ? "bg-violet-600/30 border-violet-500 text-violet-100"
                  : "bg-zinc-900 border-zinc-800 text-zinc-400 hover:text-zinc-200"
              )}
            >
              {t}
            </button>
          ))}
        </div>
      </FieldRow>
      <FieldRow
        label={mode === "predicates" ? "Predicates" : "Seed axiom IDs"}
        hint={
          mode === "predicates"
            ? "snake_case_names, whitespace-separated"
            : "A_xxxxxxxxx, whitespace-separated"
        }
      >
        <textarea
          className={inputCls + " min-h-24"}
          value={keysRaw}
          onChange={(e) => setKeysRaw(e.target.value)}
          placeholder={
            mode === "predicates"
              ? "founder_market_fit speed_dominates_time …"
              : "A_45d3803ea4 A_b19c024c4c …"
          }
        />
      </FieldRow>
      <FieldRow label="Cluster cap (members per cluster)">
        <input
          type="number"
          min={3}
          max={20}
          className={inputCls}
          value={cap}
          onChange={(e) => setCap(parseInt(e.target.value || "0", 10))}
        />
      </FieldRow>
      <ApprovalToggle mode={approval} setMode={setApproval} />
      <StartButton
        loading={loading}
        onClick={start}
        label="Start Synthesizer →"
      />
    </Modal>
  );
}

function AuditorModal({
  onClose,
  onSession,
  setError,
}: {
  onClose: () => void;
  onSession: (sid: string) => void;
  setError: (e: string | null) => void;
}) {
  const [emitTickets, setEmitTickets] = useState(true);
  const [topN, setTopN] = useState(50);
  const [previewOnly, setPreviewOnly] = useState(false);
  const [loading, setLoading] = useState(false);

  const start = async () => {
    setLoading(true);
    try {
      // The auditor route needs a session if we want tickets persisted.
      // Easiest path: spin a 'targeted' session, then POST /audit with
      // its id. We do both in one click.
      let sessionId: string | null = null;
      if (!previewOnly) {
        const sess = await api<Session>("/api/agent/sessions/start", {
          method: "POST",
          body: JSON.stringify({
            mode: "targeted",
            scope: { task: "audit_run", island_top_n: topN },
            approval_mode: "auto",
            step_budget: 0,
            notes: "auditor run from /agent UI",
          }),
        });
        sessionId = sess.id;
      }
      const r = await api<{
        deficits: Deficit[];
        tickets: Array<{ id: string; code: string }>;
      }>("/api/agent/audit", {
        method: "POST",
        body: JSON.stringify({
          session_id: sessionId,
          island_top_n: topN,
          coverage_top_n: topN,
          emit_tickets: !previewOnly && emitTickets,
        }),
      });
      // For preview-only there's no session to adopt; close the modal
      // and let the user see the results in the Tickets tab.
      if (sessionId) {
        await api<Session>(
          `/api/agent/sessions/${sessionId}/finish?status=done&notes=${encodeURIComponent(
            "audit complete: " +
              r.deficits.length +
              " deficits, " +
              r.tickets.length +
              " tickets"
          )}`,
          { method: "POST" }
        );
        onSession(sessionId);
      } else {
        onClose();
      }
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  };

  return (
    <Modal title="Auditor — health check + ticket producer" onClose={onClose}>
      <p className="text-xs text-zinc-400">
        Pure-code agent: zero LLM cost. Computes synthesis_density,
        tension_coverage, paragraph_coverage, verbatim_diversity, and
        emits work tickets for any deficit found. Use after any extract /
        link / synth run to see what work remains.
      </p>
      <FieldRow
        label="Top-N candidates per deficit"
        hint="how many axioms each ticket carries for the next agent"
      >
        <input
          type="number"
          min={5}
          max={500}
          className={inputCls}
          value={topN}
          onChange={(e) => setTopN(parseInt(e.target.value || "0", 10))}
        />
      </FieldRow>
      <FieldRow label="Preview only (no tickets persisted)">
        <label className="text-sm text-zinc-300 flex items-center gap-2">
          <input
            type="checkbox"
            checked={previewOnly}
            onChange={(e) => setPreviewOnly(e.target.checked)}
          />
          Just compute metrics; don't write tickets
        </label>
      </FieldRow>
      {!previewOnly && (
        <FieldRow label="Emit tickets">
          <label className="text-sm text-zinc-300 flex items-center gap-2">
            <input
              type="checkbox"
              checked={emitTickets}
              onChange={(e) => setEmitTickets(e.target.checked)}
            />
            Persist deficits as tickets in this session
          </label>
        </FieldRow>
      )}
      <StartButton loading={loading} onClick={start} label="Run Auditor →" />
    </Modal>
  );
}

// ---------------------------------------------------------------------------
// LIVE tab — active session: events + actions
// ---------------------------------------------------------------------------

function LiveTab({
  session,
  sessions,
  onPick,
  onMetricsChange,
}: {
  session: Session | null;
  sessions: Session[];
  onPick: (s: Session) => void;
  onMetricsChange: () => void;
}) {
  // Re-fetch the active session row so the badge updates from
  // running → done/error/stopped without needing a tab switch. The
  // backend emits a `session_done` log event the moment the
  // Coordinator finalises a session; we also refetch on SSE close as
  // a belt-and-braces in case the stream dies before the event lands.
  const refetchSession = useCallback(() => {
    if (!session) return;
    api<Session>(`/api/agent/sessions/${session.id}`)
      .then((s) => onPick(s))
      .catch(() => {});
  }, [session?.id, onPick]);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [actions, setActions] = useState<Action[]>([]);
  const [thinking, setThinking] = useState<string>("");
  const eventCount = useRef<number>(0);

  // Reset on session switch.
  useEffect(() => {
    setEvents([]);
    setActions([]);
    setThinking("");
    eventCount.current = 0;
  }, [session?.id]);

  // Pull initial events + actions when adopting a session.
  useEffect(() => {
    if (!session) return;
    api<{ items: AgentEvent[] }>(
      `/api/agent/sessions/${session.id}/events?limit=2000`
    )
      .then((d) => {
        setEvents(d.items);
        eventCount.current =
          d.items.length > 0 ? d.items[d.items.length - 1].id : 0;
      })
      .catch(() => {});
    api<{ items: Action[] }>(
      `/api/agent/actions?session_id=${session.id}&limit=500`
    )
      .then((d) => setActions(d.items))
      .catch(() => {});
  }, [session?.id]);

  // Open SSE stream.
  useEffect(() => {
    if (!session) return;
    const es = new EventSource(
      `${BACKEND}/api/agent/sessions/${session.id}/stream?after_id=${eventCount.current}`
    );
    es.addEventListener("log", (ev: MessageEvent) => {
      try {
        const data: AgentEvent = JSON.parse(ev.data);
        eventCount.current = Math.max(eventCount.current, data.id);
        setEvents((arr) => {
          const next = [...arr, data];
          return next.length > 4000 ? next.slice(-3000) : next;
        });
        // Side effects per type.
        const t = data.type;
        const p = (data.payload || {}) as Record<string, unknown>;
        if (t === "thought_delta" || t === "linker_thought_delta" ||
            t === "adjudicator_thought_delta" ||
            t === "synthesizer_thought_delta") {
          setThinking((s) => s + String(p.text || ""));
        } else if (
          t === "reader_paragraph_started" ||
          t === "linker_axiom_started" ||
          t === "adjudicator_axiom_started" ||
          t === "synthesizer_cluster_started"
        ) {
          setThinking("");
        } else if (t === "action_proposed") {
          api<{ items: Action[] }>(
            `/api/agent/actions?session_id=${session.id}&status=pending`
          )
            .then((d) => setActions(d.items))
            .catch(() => {});
        } else if (t === "action_applied" || t === "action_rejected") {
          onMetricsChange();
          api<{ items: Action[] }>(
            `/api/agent/actions?session_id=${session.id}&limit=500`
          )
            .then((d) => setActions(d.items))
            .catch(() => {});
        } else if (
          t === "session_done" ||
          t === "session_finished" ||
          t === "session_error" ||
          t === "session_stopped"
        ) {
          // Coordinator finalised the session. Refresh both the session
          // row (status badge) and the metric strip.
          refetchSession();
          onMetricsChange();
        }
      } catch {}
    });
    es.addEventListener("done", () => {
      es.close();
      onMetricsChange();
      refetchSession();
    });
    es.onerror = () => {
      // Browser auto-reconnect; SSE handler is idempotent.
    };
    return () => es.close();
  }, [session?.id, onMetricsChange, refetchSession]);

  if (!session) {
    return (
      <div className="grid lg:grid-cols-2 gap-4">
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-6">
          <h3 className="text-base font-semibold mb-2">No active session</h3>
          <p className="text-sm text-zinc-400">
            Start a Reader / Linker / Adjudicator / Synthesizer / Auditor
            from the <strong>run</strong> tab, or pick one below to inspect.
          </p>
        </div>
        <SessionList sessions={sessions} onPick={onPick} />
      </div>
    );
  }

  const pendingActions = actions.filter((a) => a.status === "pending");
  const finishedActions = actions.filter(
    (a) => a.status !== "pending"
  );

  return (
    <div className="grid lg:grid-cols-3 gap-4">
      <div className="lg:col-span-2 space-y-4">
        <SessionHeader session={session} />
        {thinking && (
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-3">
            <div className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
              live thinking
            </div>
            <pre className="text-sm text-zinc-200 whitespace-pre-wrap font-mono leading-relaxed max-h-96 overflow-auto">
              {thinking}
            </pre>
          </div>
        )}
        <ActionsPanel
          actions={pendingActions}
          title="Pending approval"
          onChange={(updates) => setActions((arr) =>
            arr.map((a) => (updates[a.id] ? { ...a, ...updates[a.id] } : a))
          )}
          onMetricsChange={onMetricsChange}
        />
        <ActionsPanel
          actions={finishedActions.slice(-25).reverse()}
          title={`Recent applied / rejected (${finishedActions.length} total)`}
        />
      </div>
      <div className="space-y-4">
        <EventsPanel events={events} />
        <SessionList sessions={sessions} onPick={onPick} active={session.id} />
      </div>
    </div>
  );
}

function SessionHeader({ session }: { session: Session }) {
  const elapsed = session.finished_at
    ? session.finished_at - session.created_at
    : Math.max(0, Date.now() / 1000 - session.created_at);
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="flex items-baseline justify-between gap-3 mb-2">
        <div>
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">
            session
          </div>
          <div className="font-mono text-sm">{session.id}</div>
        </div>
        <span
          className={cls(
            "px-2 py-0.5 rounded text-xs border",
            session.status === "running" &&
              "bg-emerald-700/30 border-emerald-600/40 text-emerald-200",
            session.status === "done" &&
              "bg-zinc-800 border-zinc-700 text-zinc-300",
            session.status === "error" &&
              "bg-rose-700/30 border-rose-600/40 text-rose-200",
            session.status === "stopped" &&
              "bg-amber-700/30 border-amber-600/40 text-amber-200"
          )}
        >
          {session.status}
        </span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
        <Stat label="mode" v={session.mode} />
        <Stat label="approval" v={session.approval_mode} />
        <Stat label="steps" v={`${session.step_count}`} />
        <Stat
          label="elapsed"
          v={`${Math.round(elapsed)}s`}
        />
        <Stat label="LLM calls" v={`${session.llm_call_count}`} />
        <Stat label="LLM cost" v={fmtCents(session.llm_cost_usd_cents)} />
        <Stat
          label="pre snapshot"
          v={session.pre_snapshot_id?.slice(0, 14) ?? "—"}
        />
        <Stat
          label="post snapshot"
          v={session.post_snapshot_id?.slice(0, 14) ?? "—"}
        />
      </div>
      {session.scope && Object.keys(session.scope).length > 0 && (
        <details className="mt-3 text-xs">
          <summary className="text-zinc-500 cursor-pointer">scope JSON</summary>
          <pre className="mt-1 text-zinc-400 font-mono overflow-x-auto">
            {JSON.stringify(session.scope, null, 2)}
          </pre>
        </details>
      )}
    </div>
  );
}

function Stat({ label, v }: { label: string; v: React.ReactNode }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-zinc-500">
        {label}
      </div>
      <div className="font-mono text-zinc-200">{v}</div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Actions panel (approve / reject UI + applied/rejected viewer)
// ---------------------------------------------------------------------------

function ActionsPanel({
  actions,
  title,
  onChange,
  onMetricsChange,
}: {
  actions: Action[];
  title: string;
  onChange?: (updates: Record<string, Partial<Action>>) => void;
  onMetricsChange?: () => void;
}) {
  if (actions.length === 0) return null;
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/40">
      <div className="px-4 py-2 border-b border-zinc-800 text-xs uppercase tracking-wider text-zinc-400">
        {title} <span className="text-zinc-600">({actions.length})</span>
      </div>
      <div className="divide-y divide-zinc-800/60 max-h-[700px] overflow-y-auto">
        {actions.map((a) => (
          <ActionCard
            key={a.id}
            action={a}
            onChange={onChange}
            onMetricsChange={onMetricsChange}
          />
        ))}
      </div>
    </div>
  );
}

function ActionCard({
  action,
  onChange,
  onMetricsChange,
}: {
  action: Action;
  onChange?: (updates: Record<string, Partial<Action>>) => void;
  onMetricsChange?: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const p = action.payload || {};
  const isAxiom = action.type === "propose_axiom";
  const isEdge = action.type === "propose_edge";

  const approve = async () => {
    setBusy(true);
    try {
      const updated = await api<Action>(
        `/api/agent/actions/${action.id}/approve`,
        {
          method: "POST",
          body: JSON.stringify({ decided_by: "user" }),
        }
      );
      onChange?.({ [action.id]: updated });
      onMetricsChange?.();
    } catch (e) {
      console.error(e);
    } finally {
      setBusy(false);
    }
  };
  const reject = async () => {
    setBusy(true);
    try {
      const updated = await api<Action>(
        `/api/agent/actions/${action.id}/reject`,
        {
          method: "POST",
          body: JSON.stringify({ decided_by: "user", notes: "manual reject" }),
        }
      );
      onChange?.({ [action.id]: updated });
    } catch (e) {
      console.error(e);
    } finally {
      setBusy(false);
    }
  };

  const status = action.status;
  return (
    <div className="px-4 py-3 hover:bg-zinc-900/30">
      <div className="flex items-baseline justify-between gap-2 mb-1">
        <div className="flex items-baseline gap-2 text-xs text-zinc-400">
          <span
            className={cls(
              "px-1.5 py-0.5 rounded font-mono",
              isAxiom && "bg-emerald-900/40 text-emerald-200",
              isEdge && "bg-sky-900/40 text-sky-200"
            )}
          >
            {action.type}
          </span>
          <span className="text-zinc-500">·</span>
          <span className="text-zinc-500">{action.agent_role}</span>
          <span className="text-zinc-500">·</span>
          <span className="font-mono">{action.id}</span>
        </div>
        <span
          className={cls(
            "text-xs px-1.5 py-0.5 rounded",
            status === "pending" &&
              "bg-amber-900/40 text-amber-200 border border-amber-700/40",
            status === "applied" &&
              "bg-emerald-900/40 text-emerald-200",
            status === "auto_applied" &&
              "bg-emerald-900/40 text-emerald-200",
            status === "rejected" &&
              "bg-rose-900/40 text-rose-200"
          )}
        >
          {status}
          {action.rejection_invariant && (
            <span className="ml-1 text-rose-300">
              · {action.rejection_invariant}
            </span>
          )}
        </span>
      </div>
      {isAxiom && (
        <div className="text-sm space-y-1">
          <div className="text-zinc-100">
            <span className="text-zinc-500 font-mono">predicate=</span>
            <span className="font-mono text-emerald-300">
              {String(p.predicate ?? "")}
            </span>
          </div>
          <div className="text-zinc-300">{String(p.natural ?? "")}</div>
          <div className="text-xs text-zinc-500 italic">
            “{String(p.verbatim ?? "").slice(0, 200)}”
          </div>
          <div className="text-[11px] text-zinc-500 font-mono">
            {String(p.essay_slug ?? "")}#p{String(p.paragraph_idx ?? "")} ·
            strength={String(p.strength ?? "")} · modality=
            {String(p.modality ?? "")}
          </div>
          {action.applied_axiom_id && (
            <div className="text-xs text-emerald-300 font-mono">
              → {action.applied_axiom_id}
            </div>
          )}
        </div>
      )}
      {isEdge && (
        <div className="text-sm space-y-1">
          <div className="text-zinc-100">
            <span className="text-zinc-500 font-mono">type=</span>
            <span className="font-mono text-sky-300">
              {String(p.type ?? "")}
            </span>
            {Boolean(p.condition) && (
              <>
                <span className="text-zinc-500 font-mono ml-2">condition=</span>
                <span className="font-mono text-amber-300">
                  {String(p.condition)}
                </span>
              </>
            )}
          </div>
          <div className="text-zinc-300">{String(p.natural ?? "")}</div>
          <div className="text-[11px] text-zinc-500 font-mono">
            {String(p.from_axiom_id ?? "")} → {String(p.to_axiom_id ?? "")}
          </div>
          {Boolean(p.evidence_focal || p.evidence_candidate) && (
            <div className="text-xs text-zinc-500 italic space-y-0.5">
              {Boolean(p.evidence_focal) && (
                <div>focal: “{String(p.evidence_focal).slice(0, 160)}”</div>
              )}
              {Boolean(p.evidence_candidate) && (
                <div>cand: “{String(p.evidence_candidate).slice(0, 160)}”</div>
              )}
            </div>
          )}
          {action.applied_edge_id && (
            <div className="text-xs text-sky-300 font-mono">
              → {action.applied_edge_id}
            </div>
          )}
        </div>
      )}
      {action.reason && (
        <div className="text-xs text-zinc-500 mt-2 leading-relaxed">
          {action.reason}
        </div>
      )}
      {status === "pending" && (
        <div className="flex gap-2 mt-3">
          <button
            disabled={busy}
            onClick={approve}
            className="px-3 py-1 text-xs rounded bg-emerald-600 hover:bg-emerald-500 text-white disabled:opacity-50"
          >
            approve
          </button>
          <button
            disabled={busy}
            onClick={reject}
            className="px-3 py-1 text-xs rounded bg-rose-700 hover:bg-rose-600 text-white disabled:opacity-50"
          >
            reject
          </button>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Events panel
// ---------------------------------------------------------------------------

function EventsPanel({ events }: { events: AgentEvent[] }) {
  const tail = useMemo(() => {
    // Initial-replay + SSE can both emit the same event id (the SSE
    // catch-up window overlaps with the snapshot fetch on connect).
    // De-dupe by id to keep React keys unique without re-engineering
    // the upstream subscriber.
    const seen = new Set<number | string>();
    const deduped: AgentEvent[] = [];
    for (const e of events) {
      if (seen.has(e.id)) continue;
      seen.add(e.id);
      deduped.push(e);
    }
    return deduped.slice(-200).reverse();
  }, [events]);
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/40">
      <div className="px-4 py-2 border-b border-zinc-800 text-xs uppercase tracking-wider text-zinc-400 flex items-center justify-between">
        <span>
          events <span className="text-zinc-600">({events.length})</span>
        </span>
      </div>
      <div className="max-h-[520px] overflow-y-auto divide-y divide-zinc-800/60">
        {tail.map((e) => (
          <EventRow key={e.id} event={e} />
        ))}
      </div>
    </div>
  );
}

function EventRow({ event }: { event: AgentEvent }) {
  const t = event.type;
  const p = (event.payload || {}) as Record<string, unknown>;
  const [open, setOpen] = useState(false);
  let summary: React.ReactNode = null;
  if (t === "reader_paragraph_started")
    summary = (
      <>
        <code>{String(p.essay_slug)}</code>#p{String(p.paragraph_idx)}
      </>
    );
  else if (t === "reader_paragraph_done")
    summary = `applied ${(p.applied_axioms as unknown[])?.length ?? 0} axioms, ${(p.applied_edges as unknown[])?.length ?? 0} edges`;
  else if (t === "linker_axiom_started")
    summary = (
      <>
        focal=<code>{String(p.axiom_id).slice(0, 14)}</code> ·{" "}
        {String(p.n_candidates)} candidates
      </>
    );
  else if (t === "linker_axiom_done")
    summary = `${(p.applied_edges as unknown[])?.length ?? 0} edges, ${(p.rejected as unknown[])?.length ?? 0} rejected`;
  else if (t === "adjudicator_axiom_started")
    summary = (
      <>
        focal=<code>{String(p.axiom_id).slice(0, 14)}</code> ·{" "}
        {String(p.n_candidates)} candidates
      </>
    );
  else if (t === "adjudicator_axiom_done")
    summary = `${(p.applied_edges as unknown[])?.length ?? 0} tension edges`;
  else if (t === "synthesizer_cluster_started")
    summary = (
      <>
        {String(p.label)} · {String(p.n_members)} members
      </>
    );
  else if (t === "synthesizer_cluster_done")
    summary = `${(p.applied_edges as unknown[])?.length ?? 0} edges`;
  else if (t === "auditor_run")
    summary = `${String(p.n_deficits)} deficits, ${String(p.n_tickets)} tickets`;
  else if (t === "action_proposed")
    summary = (
      <>
        <span className="text-zinc-500">{String(p.type)}</span>
      </>
    );
  else if (t === "action_applied")
    summary = `applied ${String(p.action_id ?? "")}`;
  else if (t === "action_rejected")
    summary = (
      <span className="text-rose-300">
        rejected {String(p.rejection_invariant ?? "")}
      </span>
    );
  else if (t === "llm_start")
    summary = (
      <>
        {String(p.label)} · {String(p.user_prompt_chars)} chars
      </>
    );
  else if (t === "llm_end")
    summary = (
      <>
        {String(p.label)} · in={String(p.input_tokens)} out=
        {String(p.output_tokens)} · {fmtCents(Number(p.cost_cents))}
      </>
    );
  else if (t === "session_started" || t === "session_done")
    summary = String(p.notes ?? "");
  else summary = JSON.stringify(p).slice(0, 120);

  return (
    <div className="px-4 py-1.5 text-xs hover:bg-zinc-900/30">
      <div className="flex items-baseline gap-2">
        <button
          onClick={() => setOpen((o) => !o)}
          className="text-zinc-500 hover:text-zinc-300 font-mono text-[10px] w-4"
          aria-label="toggle"
        >
          {open ? "▾" : "▸"}
        </button>
        <span className="text-[10px] text-zinc-500 font-mono w-12">
          {event.id}
        </span>
        <span className="text-zinc-300 font-mono w-44 truncate">{t}</span>
        <span className="text-zinc-400 truncate">{summary}</span>
      </div>
      {open && (
        <pre className="mt-1 ml-12 text-[10px] text-zinc-400 whitespace-pre-wrap font-mono">
          {JSON.stringify(event.payload, null, 2)}
        </pre>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Session list (small, used inside Live tab and Tickets tab)
// ---------------------------------------------------------------------------

function SessionList({
  sessions,
  onPick,
  active,
}: {
  sessions: Session[];
  onPick: (s: Session) => void;
  active?: string;
}) {
  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-900/40">
      <div className="px-4 py-2 border-b border-zinc-800 text-xs uppercase tracking-wider text-zinc-400">
        recent sessions
      </div>
      <div className="divide-y divide-zinc-800/60 max-h-[520px] overflow-y-auto">
        {sessions.length === 0 && (
          <div className="px-4 py-3 text-xs text-zinc-500">none yet</div>
        )}
        {sessions.map((s) => (
          <button
            key={s.id}
            onClick={() => onPick(s)}
            className={cls(
              "w-full text-left px-4 py-2 hover:bg-zinc-900/40 block",
              active === s.id && "bg-emerald-900/20"
            )}
          >
            <div className="flex items-baseline justify-between gap-2 text-xs">
              <span className="font-mono">{s.id.slice(0, 16)}</span>
              <span
                className={cls(
                  "px-1 rounded text-[10px]",
                  s.status === "running" && "bg-emerald-700/40",
                  s.status === "done" && "bg-zinc-800",
                  s.status === "error" && "bg-rose-800/50",
                  s.status === "stopped" && "bg-amber-800/50"
                )}
              >
                {s.status}
              </span>
            </div>
            <div className="text-[11px] text-zinc-400 mt-0.5 flex justify-between gap-2">
              <span>
                {s.mode} · {s.step_count} steps
              </span>
              <span className="text-zinc-500">{fmtTs(s.created_at)}</span>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// TICKETS tab
// ---------------------------------------------------------------------------

function TicketsTab({
  sessions,
  onPickSession,
  onMetricsChange,
  setError,
}: {
  sessions: Session[];
  onPickSession: (sid: string) => void;
  onMetricsChange: () => void;
  setError: (e: string | null) => void;
}) {
  const [tickets, setTickets] = useState<Ticket[]>([]);
  const [statusFilter, setStatusFilter] = useState<
    "pending" | "in_progress" | "resolved" | "all"
  >("pending");
  const [agentFilter, setAgentFilter] = useState<string>("");
  const [busy, setBusy] = useState<string | null>(null);

  const refresh = useCallback(() => {
    const params = new URLSearchParams();
    if (statusFilter !== "all") params.set("status", statusFilter);
    if (agentFilter) params.set("target_agent", agentFilter);
    api<{ items: Ticket[] }>(`/api/agent/tickets?${params.toString()}`)
      .then((d) => setTickets(d.items))
      .catch(() => {});
  }, [statusFilter, agentFilter]);

  useEffect(() => {
    refresh();
    const iv = setInterval(refresh, 8000);
    return () => clearInterval(iv);
  }, [refresh]);

  const dispatchTicket = async (t: Ticket) => {
    // For now we let the user manually start work via the Run tab; this
    // button copies the candidate ids into the right modal payload. To
    // keep things simple in v1 we just mark it in_progress and open the
    // session it came from so the user can see what's there.
    setBusy(t.id);
    try {
      onPickSession(t.session_id);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="grid lg:grid-cols-3 gap-4">
      <div className="lg:col-span-2 space-y-4">
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/40">
          <div className="px-4 py-2 border-b border-zinc-800 flex flex-wrap items-center gap-3">
            <span className="text-xs uppercase tracking-wider text-zinc-400">
              tickets
            </span>
            <select
              className={inputCls + " w-auto py-0.5 text-xs"}
              value={statusFilter}
              onChange={(e) =>
                setStatusFilter(
                  e.target.value as "pending" | "in_progress" | "resolved" | "all"
                )
              }
            >
              <option value="pending">pending</option>
              <option value="in_progress">in_progress</option>
              <option value="resolved">resolved</option>
              <option value="all">all</option>
            </select>
            <select
              className={inputCls + " w-auto py-0.5 text-xs"}
              value={agentFilter}
              onChange={(e) => setAgentFilter(e.target.value)}
            >
              <option value="">any agent</option>
              <option value="reader">reader</option>
              <option value="linker">linker</option>
              <option value="adjudicator">adjudicator</option>
              <option value="synthesizer">synthesizer</option>
              <option value="refiner">refiner</option>
            </select>
            <button
              onClick={refresh}
              className="ml-auto text-xs text-zinc-400 hover:text-zinc-200"
            >
              refresh
            </button>
          </div>
          <div className="divide-y divide-zinc-800/60 max-h-[700px] overflow-y-auto">
            {tickets.length === 0 && (
              <div className="px-4 py-6 text-sm text-zinc-500 text-center">
                no tickets · run the Auditor to populate
              </div>
            )}
            {tickets.map((t) => (
              <TicketRow
                key={t.id}
                ticket={t}
                busy={busy === t.id}
                onOpen={() => dispatchTicket(t)}
              />
            ))}
          </div>
        </div>
      </div>
      <div className="space-y-4">
        <SessionList
          sessions={sessions}
          onPick={(s) => onPickSession(s.id)}
        />
      </div>
    </div>
  );
}

function TicketRow({
  ticket,
  busy,
  onOpen,
}: {
  ticket: Ticket;
  busy: boolean;
  onOpen: () => void;
}) {
  const p = (ticket.payload || {}) as Record<string, unknown>;
  const [show, setShow] = useState(false);
  return (
    <div className="px-4 py-3">
      <div className="flex items-baseline justify-between gap-2 mb-1">
        <div className="flex items-baseline gap-2 text-xs">
          <span
            className={cls(
              "px-1.5 py-0.5 rounded font-mono",
              p.code === "SYNTHESIS_LOW" && "bg-sky-900/40 text-sky-200",
              p.code === "TENSION_LOW" && "bg-amber-900/40 text-amber-200",
              p.code === "ISLAND_AXIOMS" && "bg-violet-900/40 text-violet-200",
              p.code === "VERBATIM_DUPS" && "bg-rose-900/40 text-rose-200",
              p.code === "COVERAGE_GAP" && "bg-rose-900/40 text-rose-200"
            )}
          >
            {String(p.code ?? "?")}
          </span>
          <span className="text-zinc-500">→</span>
          <span className="text-zinc-300">{ticket.target_agent}</span>
          <span className="text-zinc-600">·</span>
          <span className="text-zinc-500 font-mono">{ticket.id}</span>
        </div>
        <span
          className={cls(
            "text-xs px-1.5 py-0.5 rounded",
            ticket.status === "pending" && "bg-amber-900/40 text-amber-200",
            ticket.status === "in_progress" && "bg-sky-900/40 text-sky-200",
            ticket.status === "resolved" && "bg-emerald-900/40 text-emerald-200",
            ticket.status === "abandoned" && "bg-zinc-800 text-zinc-400"
          )}
        >
          {ticket.status}
        </span>
      </div>
      <div className="text-sm text-zinc-200">{String(p.summary ?? "")}</div>
      <div className="text-[11px] text-zinc-500 mt-1 flex flex-wrap gap-3">
        <span>severity={String(p.severity ?? "")}</span>
        <span>target={String(p.target_value ?? "")}</span>
        <span>actual={String(p.actual_value ?? "")}</span>
        {Array.isArray(p.candidates) && (
          <span>{(p.candidates as unknown[]).length} candidates</span>
        )}
        <span>{fmtTs(ticket.created_at)}</span>
      </div>
      {Array.isArray(p.candidates) && (p.candidates as unknown[]).length > 0 && (
        <div className="mt-2">
          <button
            onClick={() => setShow((s) => !s)}
            className="text-[11px] text-zinc-500 hover:text-zinc-200"
          >
            {show ? "hide" : "show"} candidates
          </button>
          {show && (
            <ul className="mt-1 text-[11px] font-mono text-zinc-400 space-y-0.5 max-h-48 overflow-auto">
              {(p.candidates as Array<Record<string, unknown>>)
                .slice(0, 50)
                .map((c, i) => (
                  <li key={i}>
                    <span className="text-zinc-500">
                      {String(c.id ?? "?").slice(0, 14)}
                    </span>{" "}
                    {String(c.predicate ?? "")}{" "}
                    <span className="text-zinc-600">
                      {String(c.essay_slug ?? "")}
                    </span>
                  </li>
                ))}
            </ul>
          )}
        </div>
      )}
      <div className="flex gap-2 mt-2">
        <button
          disabled={busy}
          onClick={onOpen}
          className="text-xs px-2 py-1 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-200"
        >
          open audit session →
        </button>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// SNAPSHOTS tab
// ---------------------------------------------------------------------------

function SnapshotsTab({
  sessions,
  onPickSession,
}: {
  sessions: Session[];
  onPickSession: (sid: string) => void;
}) {
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [filter, setFilter] = useState<"all" | "starred">("all");

  const refresh = useCallback(() => {
    const q =
      filter === "starred"
        ? "?starred_only=true&limit=200"
        : "?limit=200";
    api<{ items: Snapshot[] }>(`/api/agent/snapshots${q}`)
      .then((d) => setSnapshots(d.items))
      .catch(() => {});
  }, [filter]);

  useEffect(() => {
    refresh();
    const iv = setInterval(refresh, 10000);
    return () => clearInterval(iv);
  }, [refresh]);

  const toggleStar = async (s: Snapshot) => {
    try {
      await api(
        `/api/agent/snapshots/${s.id}/${s.starred ? "unstar" : "star"}`,
        { method: "POST" }
      );
      refresh();
    } catch {}
  };

  return (
    <div className="grid lg:grid-cols-3 gap-4">
      <div className="lg:col-span-2 space-y-4">
        <div className="rounded-lg border border-zinc-800 bg-zinc-900/40">
          <div className="px-4 py-2 border-b border-zinc-800 flex items-center gap-3">
            <span className="text-xs uppercase tracking-wider text-zinc-400">
              snapshots
            </span>
            <select
              className={inputCls + " w-auto py-0.5 text-xs"}
              value={filter}
              onChange={(e) => setFilter(e.target.value as "all" | "starred")}
            >
              <option value="all">all</option>
              <option value="starred">starred</option>
            </select>
            <button
              onClick={refresh}
              className="ml-auto text-xs text-zinc-400 hover:text-zinc-200"
            >
              refresh
            </button>
          </div>
          <div className="divide-y divide-zinc-800/60 max-h-[700px] overflow-y-auto">
            {snapshots.length === 0 && (
              <div className="px-4 py-6 text-sm text-zinc-500 text-center">
                no snapshots
              </div>
            )}
            {snapshots.map((s) => (
              <div key={s.id} className="px-4 py-2">
                <div className="flex items-baseline justify-between gap-2 text-xs">
                  <span className="font-mono text-zinc-200">{s.id}</span>
                  <button
                    onClick={() => toggleStar(s)}
                    className={cls(
                      "text-sm",
                      s.starred
                        ? "text-amber-300"
                        : "text-zinc-600 hover:text-zinc-300"
                    )}
                    title={s.starred ? "unstar" : "star"}
                  >
                    ★
                  </button>
                </div>
                <div className="text-[11px] text-zinc-500 mt-0.5 flex flex-wrap gap-3">
                  <span>{s.trigger}</span>
                  {s.label && <span className="text-zinc-300">{s.label}</span>}
                  {s.session_id && (
                    <button
                      onClick={() =>
                        s.session_id && onPickSession(s.session_id)
                      }
                      className="text-sky-300 hover:text-sky-200 font-mono"
                    >
                      {s.session_id.slice(0, 14)}
                    </button>
                  )}
                  <span className="text-zinc-500">{fmtTs(s.created_at)}</span>
                </div>
                {s.notes && (
                  <div className="text-xs text-zinc-400 mt-1">{s.notes}</div>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>
      <div className="space-y-4">
        <SessionList
          sessions={sessions}
          onPick={(s) => onPickSession(s.id)}
        />
      </div>
    </div>
  );
}
