"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

// All long-running endpoints (SSE, /api/state polling) hit the backend
// directly. The Next.js rewrite proxy buffers Server-Sent Events, which
// would make the console look frozen even though the backend is busy.
// CORS on the backend already whitelists localhost:3000.
const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

type LogEvent = {
  ts: number;
  seq: number;
  level: string;
  phase: string;
  iteration: number;
  message: string;
  data?: Record<string, unknown>;
};

type Runtime = {
  phase: string;
  iteration: number;
  current: number;
  total: number;
  label: string;
  started_at: number;
  elapsed_s: number;
  eta_s: number | null;
};

type AppState = {
  iteration: number;
  phase: string;
  history: Array<{
    iteration: number;
    elapsed_s: number;
    composite_loss: number;
    axes: Record<string, number>;
    n_principles: number;
    critic_summary: string;
    local_updates: Record<string, number>;
    global_updates: Record<string, number>;
    promoted: boolean;
    decision: string;
    model_provider?: string;
    model_name?: string;
    post_switch?: boolean;
  }>;
  best_iteration: number;
  best_application: number;
  ingested: boolean;
  split: { train: string[]; test: string[] };
  passage_stats: Record<string, number>;
  kg_stats: Record<string, number>;
  runtime: Runtime;
  active_provider: string | null;
  active_provider_meta: ProviderMeta | null;
  default_provider: string;
  can_choose_provider: boolean;
};

type ProviderMeta = {
  model_name: string;
  label: string;
  notes: string;
  max_output_tokens: number;
  supports_prompt_cache: boolean;
  supports_json_schema: boolean;
  supports_json_object: boolean;
  env_key?: string;
  env_key_present?: boolean;
};

type Provider = ProviderMeta & { key: string };

type Health = {
  ok: boolean;
  model: string;
  embedding_model: string;
  loss_weights: Record<string, number>;
  essays_dir: string;
};

const AXES = ["faithfulness", "coverage", "compression", "consistency", "logsound", "application", "invariance"];

const LEVEL_COLORS: Record<string, string> = {
  info: "text-zinc-300",
  warn: "text-amber-400",
  error: "text-red-400",
  metric: "text-emerald-300",
  phase: "text-cyan-300",
  delta: "text-fuchsia-400",
};

const PHASE_COLORS: Record<string, string> = {
  ingest: "bg-zinc-700/40 text-zinc-200",
  embed: "bg-violet-700/30 text-violet-200",
  extract: "bg-blue-700/30 text-blue-200",
  score: "bg-emerald-700/30 text-emerald-200",
  critic: "bg-fuchsia-700/30 text-fuchsia-200",
  update: "bg-amber-700/30 text-amber-200",
  iteration: "bg-cyan-700/40 text-cyan-100",
  snapshot: "bg-zinc-700/30 text-zinc-200",
};

function fmtTime(ts: number) {
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour12: false }) + "." + String(d.getMilliseconds()).padStart(3, "0");
}

function fmtElapsed(s: number) {
  if (s == null || isNaN(s)) return "—";
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const r = Math.round(s - m * 60);
  if (m < 60) return `${m}m ${r}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m - h * 60}m`;
}

function fmtLogLine(ev: LogEvent) {
  const it = ev.iteration >= 0 ? `i${ev.iteration} ` : "    ";
  return `${fmtTime(ev.ts)} [${ev.level.padEnd(6)}] ${it}${ev.phase.padEnd(9)} ${ev.message}`;
}

export default function Home() {
  const [state, setState] = useState<AppState | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [logs, setLogs] = useState<LogEvent[]>([]);
  const [filter, setFilter] = useState<{ phase: string; level: string }>({ phase: "all", level: "all" });
  const [autoscroll, setAutoscroll] = useState(true);
  const [tab, setTab] = useState<"overview" | "principles" | "schema">("overview");
  const [principles, setPrinciples] = useState<any[]>([]);
  const [edges, setEdges] = useState<any[]>([]);
  const [vocab, setVocab] = useState<any>(null);
  const [extractionPrompt, setExtractionPrompt] = useState<string>("");
  const [selectedPrinciple, setSelectedPrinciple] = useState<any | null>(null);
  const [sseAlive, setSseAlive] = useState(false);
  const [lastEventTs, setLastEventTs] = useState<number | null>(null);
  const [consoleExpanded, setConsoleExpanded] = useState(false);
  const [transport, setTransport] = useState<"sse" | "poll" | "down">("down");
  // Provider catalog (fetched once on mount) + currently-selected provider
  // for the next fresh-extract iteration. The selector is only enabled
  // before a chain has started; once history is non-empty the chain locks
  // to whatever was chosen and the dropdown hides.
  const [providers, setProviders] = useState<Provider[]>([]);
  const [selectedProvider, setSelectedProvider] = useState<string>("");

  const logRef = useRef<HTMLDivElement>(null);
  // Latest seq we've received — used to ask the polling fallback only for
  // truly-new events instead of replaying the whole history.
  const lastSeqRef = useRef<number>(0);

  const appendLogs = useCallback((items: LogEvent[]) => {
    if (!items.length) return;
    setLogs((prev) => {
      const seen = new Set(prev.map((e) => e.seq));
      const additions = items.filter((e) => !seen.has(e.seq));
      if (!additions.length) return prev;
      for (const ev of additions) {
        if (ev.seq > lastSeqRef.current) lastSeqRef.current = ev.seq;
      }
      const next = [...prev, ...additions].sort((a, b) => a.seq - b.seq);
      if (next.length > 8000) next.splice(0, next.length - 8000);
      return next;
    });
    setLastEventTs(Date.now());
  }, []);

  const refreshState = useCallback(async () => {
    try {
      const r = await fetch(`${BACKEND_URL}/api/state`);
      setState(await r.json());
    } catch {}
  }, []);

  // 1) One-shot bootstrap: health + provider catalog + initial state.
  useEffect(() => {
    fetch(`${BACKEND_URL}/api/health`).then((r) => r.json()).then(setHealth).catch(() => {});
    fetch(`${BACKEND_URL}/api/providers`).then((r) => r.json()).then((d) => {
      const provs: Provider[] = d.providers || [];
      setProviders(provs);
      // Initial dropdown selection: prefer the active provider if one is
      // already locked, else the default (anthropic).
      setSelectedProvider((prev) => prev || d.default || (provs[0]?.key ?? "anthropic"));
    }).catch(() => {});
    refreshState();
  }, [refreshState]);

  // After the backend persists a new active provider (i.e. the user just
  // ran an iteration with a switch), we want the dropdown to confirm it
  // landed. We do NOT want to snap the dropdown back while the user is
  // actively staging a different choice — so we only sync when the new
  // active matches what was selected (or selection is still empty).
  useEffect(() => {
    if (!state?.active_provider) return;
    setSelectedProvider((prev) => prev || state.active_provider!);
  }, [state?.active_provider]);

  // 2) Permanent /api/state poll. Cheap, drives runtime strip + button state.
  useEffect(() => {
    const id = setInterval(refreshState, 1500);
    return () => clearInterval(id);
  }, [refreshState]);

  // 3) Live log transport: SSE direct to the backend with reconnection +
  //    polling fallback whenever the stream drops or stalls.
  useEffect(() => {
    let cancelled = false;
    let es: EventSource | null = null;
    let attempts = 0;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let pollTimer: ReturnType<typeof setInterval> | null = null;
    let stallCheckTimer: ReturnType<typeof setInterval> | null = null;
    let lastEventLocal = Date.now();

    const stopPolling = () => {
      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
    };

    const startPolling = () => {
      if (pollTimer || cancelled) return;
      setTransport("poll");
      const tick = async () => {
        try {
          const r = await fetch(
            `${BACKEND_URL}/api/logs/recent?since=${lastSeqRef.current}&limit=1000`
          );
          const d = await r.json();
          if (Array.isArray(d.items) && d.items.length) appendLogs(d.items);
        } catch {}
      };
      tick();
      pollTimer = setInterval(tick, 1500);
    };

    const connect = () => {
      if (cancelled) return;
      try {
        es = new EventSource(`${BACKEND_URL}/api/logs/stream`);
      } catch {
        scheduleReconnect();
        return;
      }
      es.onopen = () => {
        if (cancelled) return;
        attempts = 0;
        setSseAlive(true);
        setTransport("sse");
        // We may have missed events between disconnect and reconnect, so
        // catch up explicitly via the polling endpoint once.
        fetch(`${BACKEND_URL}/api/logs/recent?since=${lastSeqRef.current}&limit=1000`)
          .then((r) => r.json())
          .then((d) => {
            if (Array.isArray(d.items) && d.items.length) appendLogs(d.items);
          })
          .catch(() => {});
        stopPolling();
      };
      es.addEventListener("log", (e: MessageEvent) => {
        try {
          const ev: LogEvent = JSON.parse(e.data);
          lastEventLocal = Date.now();
          appendLogs([ev]);
        } catch {}
      });
      es.addEventListener("ping", () => {
        lastEventLocal = Date.now();
      });
      es.onerror = () => {
        if (cancelled) return;
        setSseAlive(false);
        if (es) {
          es.close();
          es = null;
        }
        startPolling();
        scheduleReconnect();
      };
    };

    const scheduleReconnect = () => {
      if (cancelled || reconnectTimer) return;
      attempts += 1;
      const delay = Math.min(30000, 500 * 2 ** Math.min(attempts, 6));
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connect();
      }, delay);
    };

    // Watchdog: if SSE thinks it's alive but no event/ping for 12s, treat as
    // stalled and force a reconnect (catches buffering proxies, suspended
    // tabs, etc.).
    stallCheckTimer = setInterval(() => {
      if (!es) return;
      if (Date.now() - lastEventLocal > 12_000) {
        setSseAlive(false);
        try {
          es.close();
        } catch {}
        es = null;
        startPolling();
        scheduleReconnect();
      }
    }, 4000);

    connect();

    return () => {
      cancelled = true;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      if (stallCheckTimer) clearInterval(stallCheckTimer);
      stopPolling();
      if (es) es.close();
    };
  }, [appendLogs]);

  useEffect(() => {
    if (autoscroll && logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [logs, autoscroll]);

  useEffect(() => {
    if (tab === "principles") {
      fetch(`${BACKEND_URL}/api/principles?limit=500`).then((r) => r.json()).then((d) => setPrinciples(d.items || []));
      fetch(`${BACKEND_URL}/api/edges`).then((r) => r.json()).then((d) => setEdges(d.items || []));
    }
    if (tab === "schema") {
      fetch(`${BACKEND_URL}/api/predicate-vocab`).then((r) => r.json()).then(setVocab);
      fetch(`${BACKEND_URL}/api/extraction-prompt`).then((r) => r.json()).then((d) => setExtractionPrompt(d.prompt || ""));
    }
  }, [tab, state?.iteration]);

  const runtimePhase = state?.runtime?.phase || "idle";
  const runtimeBusy = runtimePhase !== "idle";

  const runIngest = async () => {
    try {
      await fetch(`${BACKEND_URL}/api/ingest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ test_fraction: 0.2, seed: 13, force: false }),
      });
    } catch {}
    refreshState();
  };

  const runIteration = async (fresh: boolean) => {
    // Provider is sent on BOTH fresh and incremental. The backend treats
    // a different-than-active value as a model switch: it preserves the
    // KG and history, resets the promote/revert baseline, and stamps
    // every subsequent history entry with the new model so scores
    // produced by different judges aren't compared apples-to-oranges.
    const body: Record<string, unknown> = { fresh_extract: fresh, concurrency: 4 };
    if (selectedProvider) body.provider = selectedProvider;
    try {
      const r = await fetch(`${BACKEND_URL}/api/iterate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        const err = await r.json().catch(() => ({}));
        // Surface backend errors (e.g. missing CEREBRAS_API_KEY) inline so
        // the user doesn't have to dig through logs.
        alert(`Iterate failed (${r.status}): ${err.detail || "unknown"}`);
      }
    } catch (e) {
      alert(`Iterate failed: ${e}`);
    }
    refreshState();
  };

  const filteredLogs = useMemo(
    () =>
      logs.filter(
        (l) =>
          (filter.phase === "all" || l.phase === filter.phase) &&
          (filter.level === "all" || l.level === filter.level)
      ),
    [logs, filter]
  );

  // Pair BEGIN/END phase events to compute elapsed for END banners.
  const phaseElapsed = useMemo(() => {
    const beginAt: Record<string, number> = {};
    const endElapsed: Record<number, number> = {};
    for (const ev of filteredLogs) {
      if (ev.level !== "phase") continue;
      const isBegin = /\bBEGIN\b/.test(ev.message);
      const isEnd = /\bEND\b|complete\b/i.test(ev.message);
      const key = `${ev.phase}:${ev.iteration}`;
      if (isBegin) {
        beginAt[key] = ev.ts;
      } else if (isEnd && beginAt[key] != null) {
        endElapsed[ev.seq] = ev.ts - beginAt[key];
      }
    }
    return endElapsed;
  }, [filteredLogs]);

  const copyLogs = () => {
    const text = filteredLogs.map(fmtLogLine).join("\n");
    navigator.clipboard.writeText(text);
  };

  const lastIter = state?.history?.[state.history.length - 1];

  // If the user has staged a different provider than what's currently
  // locked, surface that "pending switch" everywhere the active model
  // is shown — otherwise the dropdown saying "Sonnet" while the rest of
  // the page says "GPT-OSS active" looks like a UI bug.
  const pendingSwitchTo = (() => {
    const active = state?.active_provider;
    if (!active || !selectedProvider || active === selectedProvider) return null;
    const sel = providers.find((p) => p.key === selectedProvider);
    return sel ? { key: sel.key, label: sel.label, model: sel.model_name } : null;
  })();

  return (
    <main className="font-mono text-sm">
      <header className="border-b border-zinc-900 sticky top-0 bg-black/90 backdrop-blur z-20">
        <div className="px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="text-emerald-400 font-bold">paul-kg</div>
            <div className="text-zinc-500 text-xs">PG essays → KG trainer</div>
            <a
              href="/test"
              className="text-xs px-2 py-1 rounded bg-zinc-900 border border-zinc-800 text-zinc-300 hover:text-emerald-300 hover:border-emerald-800 ml-2"
              title="Side-by-side consult: ask any KG snapshot a founder question"
            >
              consult /test →
            </a>
            <span className="text-xs flex items-center gap-1.5 ml-4">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  transport === "sse"
                    ? "bg-emerald-400 animate-pulse"
                    : transport === "poll"
                    ? "bg-amber-400 animate-pulse"
                    : "bg-zinc-700"
                }`}
              ></span>
              <span className="text-zinc-500">
                {transport === "sse" ? "live (sse)" : transport === "poll" ? "polling" : "disconnected"}
              </span>
              {lastEventTs && (
                <span className="text-zinc-600 ml-1">· last {Math.round((Date.now() - lastEventTs) / 1000)}s ago</span>
              )}
            </span>
          </div>
          <div className="flex items-center gap-4 text-xs text-zinc-500">
            <span>model: <span className="text-zinc-300">{health?.model || "..."}</span></span>
            <span>embed: <span className="text-zinc-300">{health?.embedding_model || "..."}</span></span>
            <span>essays_dir: <span className="text-zinc-300">{health?.essays_dir || "..."}</span></span>
          </div>
        </div>
        <PhaseStrip
          runtime={state?.runtime}
          activeModel={state?.active_provider_meta?.model_name || undefined}
          pendingModel={pendingSwitchTo?.model}
        />
      </header>

      <div className="flex">
        <aside className={`w-[380px] border-r border-zinc-900 p-4 space-y-4 max-h-[calc(100vh-89px)] overflow-y-auto ${consoleExpanded ? "hidden lg:block" : ""}`}>
          <Section title="State">
            <Stat label="ingested" value={state?.ingested ? "yes" : "no"} />
            <Stat label="phase" value={runtimePhase} />
            <Stat label="iteration" value={String(state?.iteration ?? 0)} />
            <Stat label="best_iter" value={String(state?.best_iteration ?? -1)} />
            <Stat label="best_application" value={(state?.best_application ?? -1) >= 0 ? state!.best_application.toFixed(3) : "—"} />
            <Stat
              label="active model"
              value={
                state?.active_provider_meta
                  ? state.active_provider_meta.label
                  : state?.can_choose_provider
                  ? "(unset — choose below)"
                  : "—"
              }
            />
            {pendingSwitchTo && (
              <Stat
                label="next iter"
                value={`→ ${pendingSwitchTo.label}`}
                accent="cyan"
              />
            )}
          </Section>

          <Section title="Corpus">
            <Stat label="essays" value={String(state?.passage_stats?.essays ?? 0)} />
            <Stat label="train" value={String(state?.passage_stats?.train_essays ?? 0)} />
            <Stat label="test" value={String(state?.passage_stats?.test_essays ?? 0)} />
            <Stat label="paragraphs" value={String(state?.passage_stats?.chunks ?? 0)} />
            <Stat label="embeddings" value={String(state?.passage_stats?.embeddings ?? 0)} />
          </Section>

          <Section title="KG">
            <Stat label="principles" value={String(state?.kg_stats?.principles ?? 0)} />
            <Stat label="anchors" value={String(state?.kg_stats?.anchored_in ?? 0)} />
            <Stat label="conditions" value={String(state?.kg_stats?.conditions ?? 0)} />
            <Stat label="exceptions" value={String(state?.kg_stats?.exceptions ?? 0)} />
            <Stat label="contradicts" value={String(state?.kg_stats?.contradicts ?? 0)} />
            <Stat label="defeasible_default" value={String(state?.kg_stats?.defeasible_default ?? 0)} />
            <Stat label="refines" value={String(state?.kg_stats?.refines ?? 0)} />
          </Section>

          <Section title="Actions">
            <div className="space-y-2">
              <button
                disabled={runtimeBusy}
                onClick={runIngest}
                className="w-full px-3 py-2 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-100 disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {runtimePhase === "ingest" || runtimePhase === "embed"
                  ? `${runtimePhase}…`
                  : state?.ingested
                  ? "Re-ingest corpus"
                  : "Ingest 229 essays"}
              </button>

              {/* Model selector — always usable between iterations. If the
                  user picks a different provider than what's currently
                  locked, the next iteration is treated as a "model switch"
                  on the backend: KG + history are preserved but the
                  promote/revert baseline resets so we never compare scores
                  from two different judges. */}
              <ModelPicker
                providers={providers}
                selected={selectedProvider}
                setSelected={setSelectedProvider}
                disabled={runtimeBusy}
                activeProvider={state?.active_provider ?? null}
                activeMeta={state?.active_provider_meta ?? null}
              />

              <button
                disabled={!state?.ingested || runtimeBusy || !providerKeyPresent(providers, selectedProvider)}
                onClick={() => runIteration(true)}
                className="w-full px-3 py-2 bg-emerald-700 hover:bg-emerald-600 rounded text-white disabled:opacity-50 disabled:cursor-not-allowed"
                title={
                  !providerKeyPresent(providers, selectedProvider)
                    ? `${selectedProvider} requires its API key in backend/.env`
                    : pendingSwitchTo
                    ? `Will switch the chain from ${state?.active_provider_meta?.label} to ${pendingSwitchTo.label}`
                    : ""
                }
              >
                {runtimeBusy && runtimePhase !== "ingest" && runtimePhase !== "embed" ? (
                  `running…  (${runtimePhase})`
                ) : (
                  <>
                    Run iteration {state?.history?.length ?? 0} (fresh extract)
                    {pendingSwitchTo && (
                      <span className="block text-[11px] text-emerald-200/90 font-normal mt-0.5">
                        with {pendingSwitchTo.label} ↔ switches chain
                      </span>
                    )}
                  </>
                )}
              </button>
              <button
                disabled={!state?.ingested || runtimeBusy || !providerKeyPresent(providers, selectedProvider)}
                onClick={() => runIteration(false)}
                className={
                  pendingSwitchTo
                    ? "w-full px-3 py-2 bg-cyan-900 hover:bg-cyan-800 rounded text-cyan-50 disabled:opacity-50 disabled:cursor-not-allowed border border-cyan-700"
                    : "w-full px-3 py-2 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-100 disabled:opacity-50 disabled:cursor-not-allowed"
                }
                title={
                  !providerKeyPresent(providers, selectedProvider)
                    ? `${selectedProvider} requires its API key in backend/.env`
                    : pendingSwitchTo
                    ? `Will switch the chain from ${state?.active_provider_meta?.label} to ${pendingSwitchTo.label} and reset comparison baseline`
                    : ""
                }
              >
                Run iteration {state?.history?.length ?? 0} (incremental)
                {pendingSwitchTo && (
                  <span className="block text-[11px] text-cyan-200/90 font-normal mt-0.5">
                    ↔ switch to {pendingSwitchTo.label}
                  </span>
                )}
              </button>
            </div>
          </Section>

          <Section title="Loss weights">
            <div className="space-y-1">
              {Object.entries(health?.loss_weights || {}).map(([k, v]) => (
                <div key={k} className="flex justify-between text-xs">
                  <span className="text-zinc-500">{k}</span>
                  <span className="text-zinc-300">{Number(v).toFixed(2)}</span>
                </div>
              ))}
            </div>
          </Section>

          {lastIter && (
            <Section title={`Iteration ${lastIter.iteration} scores`}>
              <Stat label="composite loss" value={lastIter.composite_loss.toFixed(4)} highlight />
              {AXES.map((a) => (
                <ScoreBar key={a} label={a} value={lastIter.axes?.[a] ?? 0} />
              ))}
              <div className="text-xs text-zinc-500 mt-3">decision</div>
              <div className={`text-xs ${lastIter.promoted ? "text-emerald-400" : "text-amber-400"}`}>
                {lastIter.promoted ? "PROMOTED" : "REVERTED"} — {lastIter.decision}
              </div>
              {lastIter.critic_summary && (
                <>
                  <div className="text-xs text-zinc-500 mt-2">critic</div>
                  <div className="text-xs text-zinc-400 italic">{lastIter.critic_summary}</div>
                </>
              )}
            </Section>
          )}
        </aside>

        <section className="flex-1 flex flex-col max-h-[calc(100vh-89px)]">
          {!consoleExpanded && (
            <div className="border-b border-zinc-900 max-h-[34vh] overflow-hidden flex flex-col">
              <nav className="px-4 flex items-center gap-1 border-b border-zinc-900">
                {(["overview", "principles", "schema"] as const).map((t) => (
                  <button
                    key={t}
                    onClick={() => setTab(t)}
                    className={`px-3 py-2 text-xs ${tab === t ? "text-emerald-400 border-b border-emerald-400" : "text-zinc-500 hover:text-zinc-200"}`}
                  >
                    {t}
                  </button>
                ))}
              </nav>
              <div className="flex-1 overflow-y-auto">
                {tab === "overview" && (
                  <div className="p-4 space-y-3">
                    {state?.history?.slice().reverse().map((h) => (
                      <IterationCard key={h.iteration} h={h} />
                    ))}
                    {!state?.history?.length && (
                      <div className="text-zinc-500 text-xs">
                        No iterations yet. {state?.ingested ? "Click 'Run iteration 0'." : "Click 'Ingest 229 essays' first. Watch the console below for live progress."}
                      </div>
                    )}
                  </div>
                )}
                {tab === "principles" && (
                  <div className="p-4 grid grid-cols-2 gap-3">
                    <div className="space-y-1 max-h-[28vh] overflow-y-auto pr-2">
                      <div className="text-xs text-zinc-500 mb-1">{principles.length} principles</div>
                      {principles.map((p) => (
                        <button
                          key={p.id}
                          onClick={() => fetch(`${BACKEND_URL}/api/principles/${encodeURIComponent(p.id)}`).then((r) => r.json()).then(setSelectedPrinciple)}
                          className={`block w-full text-left px-2 py-1 rounded hover:bg-zinc-900 text-xs ${selectedPrinciple?.id === p.id ? "bg-zinc-900" : ""}`}
                        >
                          <div className="text-emerald-400">{p.id}</div>
                          <div className="text-zinc-300 truncate">{p.name}</div>
                        </button>
                      ))}
                    </div>
                    <div className="text-xs space-y-2 max-h-[28vh] overflow-y-auto pr-2">
                      {selectedPrinciple ? (
                        <PrincipleDetail p={selectedPrinciple} />
                      ) : (
                        <>
                          <div className="text-zinc-500">Select a principle to view detail.</div>
                          <div className="text-zinc-500 mt-4">Edges ({edges.length}):</div>
                          <ul className="text-xs space-y-1">
                            {edges.slice(0, 80).map((e, i) => (
                              <li key={i} className="text-zinc-400">
                                <span className={`px-1 rounded ${PHASE_COLORS.update}`}>{e.type}</span>{" "}
                                {e.from} → {e.to}{" "}
                                {e.props?.except_when ? <span className="text-zinc-500">except_when="{e.props.except_when}"</span> : null}
                                {e.props?.under ? <span className="text-zinc-500">under="{e.props.under}"</span> : null}
                              </li>
                            ))}
                          </ul>
                        </>
                      )}
                    </div>
                  </div>
                )}
                {tab === "schema" && (
                  <div className="p-4 grid grid-cols-2 gap-4">
                    <div>
                      <div className="text-xs text-zinc-500 mb-2">Extraction prompt</div>
                      <pre className="text-xs text-zinc-300 whitespace-pre-wrap break-words bg-zinc-950 border border-zinc-900 p-3 rounded max-h-[26vh] overflow-y-auto">{extractionPrompt}</pre>
                    </div>
                    <div>
                      <div className="text-xs text-zinc-500 mb-2">Predicate vocabulary</div>
                      <pre className="text-xs text-zinc-300 bg-zinc-950 border border-zinc-900 p-3 rounded max-h-[26vh] overflow-y-auto">{vocab ? JSON.stringify(vocab, null, 2) : "—"}</pre>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          <Console
            logs={filteredLogs}
            allCount={logs.length}
            phaseElapsed={phaseElapsed}
            filter={filter}
            setFilter={setFilter}
            autoscroll={autoscroll}
            setAutoscroll={setAutoscroll}
            consoleExpanded={consoleExpanded}
            setConsoleExpanded={setConsoleExpanded}
            copyLogs={copyLogs}
            logRef={logRef}
          />
        </section>
      </div>
    </main>
  );
}

// ---------------------------------------------------------------------------
// PhaseStrip — live header bar showing what the backend is doing right now.
// "▶ EXTRACTING · iter 1 · essay 47/184 · 12.3% · ETA 8m 12s"
// Driven by the runtime block in /api/state, polled every 1.5s.
// ---------------------------------------------------------------------------

const RUNTIME_PHASE_STYLE: Record<string, { bar: string; bg: string; text: string; label: string }> = {
  ingest:    { bar: "bg-zinc-400",     bg: "bg-zinc-900/60",     text: "text-zinc-100",    label: "INGESTING" },
  embed:     { bar: "bg-violet-400",   bg: "bg-violet-900/30",   text: "text-violet-100",  label: "EMBEDDING" },
  extract:   { bar: "bg-blue-400",     bg: "bg-blue-900/30",     text: "text-blue-100",    label: "EXTRACTING" },
  score:     { bar: "bg-emerald-400",  bg: "bg-emerald-900/30",  text: "text-emerald-100", label: "SCORING" },
  critic:    { bar: "bg-fuchsia-400",  bg: "bg-fuchsia-900/30",  text: "text-fuchsia-100", label: "CRITIQUING" },
  update:    { bar: "bg-amber-400",    bg: "bg-amber-900/30",    text: "text-amber-100",   label: "UPDATING KG" },
  snapshot:  { bar: "bg-zinc-400",     bg: "bg-zinc-900/30",     text: "text-zinc-100",    label: "SNAPSHOTTING" },
  iteration: { bar: "bg-cyan-400",     bg: "bg-cyan-900/30",     text: "text-cyan-100",    label: "ITERATING" },
};

function PhaseStrip({
  runtime, activeModel, pendingModel,
}: {
  runtime?: Runtime; activeModel?: string; pendingModel?: string;
}) {
  if (!runtime || runtime.phase === "idle") {
    return (
      <div className="px-6 py-1.5 border-t border-zinc-900 text-[11px] text-zinc-600 flex items-center gap-2 bg-zinc-950/40">
        <span className="w-1.5 h-1.5 rounded-full bg-zinc-700"></span>
        <span>idle — no active work</span>
        {activeModel && (
          <span className="ml-3 px-1.5 py-0.5 rounded bg-zinc-900/80 border border-zinc-800 text-zinc-400">
            model: <span className="text-zinc-300">{activeModel}</span>
            {pendingModel && (
              <>
                {" "}<span className="text-cyan-400">→ {pendingModel}</span>
                <span className="text-zinc-600 ml-1">(next run)</span>
              </>
            )}
          </span>
        )}
      </div>
    );
  }
  const style = RUNTIME_PHASE_STYLE[runtime.phase] || {
    bar: "bg-zinc-300", bg: "bg-zinc-900/40", text: "text-zinc-100", label: runtime.phase.toUpperCase(),
  };
  const pct = runtime.total > 0 ? Math.min(100, (runtime.current / runtime.total) * 100) : 0;
  return (
    <div className={`relative px-6 py-2 border-t border-zinc-900 ${style.bg}`}>
      <div className="absolute inset-x-0 bottom-0 h-0.5 bg-zinc-900">
        <div
          className={`h-0.5 ${style.bar} transition-all duration-500`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div className="flex items-center gap-3 text-[12px]">
        <span className={`font-bold ${style.text}`}>▶ {style.label}</span>
        {runtime.iteration >= 0 && (
          <span className="text-zinc-500">· iter <span className="text-zinc-200">{runtime.iteration}</span></span>
        )}
        {runtime.label && <span className="text-zinc-300">· {runtime.label}</span>}
        {runtime.total > 0 && (
          <span className="text-zinc-500">
            · <span className="text-zinc-200">{pct.toFixed(1)}%</span>
          </span>
        )}
        <span className="text-zinc-600">· elapsed <span className="text-zinc-300">{fmtElapsed(runtime.elapsed_s)}</span></span>
        {runtime.eta_s != null && (
          <span className="text-zinc-600">· ETA <span className="text-emerald-300">{fmtElapsed(runtime.eta_s)}</span></span>
        )}
        {activeModel && (
          <span className="ml-auto px-1.5 py-0.5 rounded bg-zinc-900/80 border border-zinc-800 text-zinc-400 text-[11px]">
            model: <span className="text-zinc-200">{activeModel}</span>
            {pendingModel && (
              <>
                {" "}<span className="text-cyan-400">→ {pendingModel}</span>
                <span className="text-zinc-600 ml-1">(next run)</span>
              </>
            )}
          </span>
        )}
      </div>
    </div>
  );
}

function providerKeyPresent(providers: Provider[], key: string): boolean {
  if (!providers.length) return true; // not loaded yet, don't block
  const p = providers.find((p) => p.key === key);
  if (!p) return false;
  // env_key_present is undefined for providers without an env_key requirement.
  return p.env_key ? !!p.env_key_present : true;
}

// ---------------------------------------------------------------------------
// ModelPicker — dropdown for selecting which LLM provider the NEXT iteration
// will use. Always available between iterations (just disabled while the
// backend is busy). If the user picks a different provider than the one
// currently active on the chain, we render an inline "model switch" warning
// so they know the comparison baseline will reset.
// ---------------------------------------------------------------------------

function ModelPicker({
  providers, selected, setSelected, disabled, activeProvider, activeMeta,
}: {
  providers: Provider[];
  selected: string;
  setSelected: (k: string) => void;
  disabled: boolean;
  activeProvider: string | null;
  activeMeta: ProviderMeta | null;
}) {
  if (!providers.length) {
    return (
      <div className="text-[11px] text-zinc-500 italic">loading providers…</div>
    );
  }

  const sel = providers.find((p) => p.key === selected) || providers[0];
  const keyMissing = sel.env_key && !sel.env_key_present;
  const isSwitch = activeProvider != null && activeProvider !== sel.key;

  return (
    <div className="px-2.5 py-2 rounded bg-zinc-950 border border-zinc-800 space-y-1.5">
      <div className="flex items-center gap-2">
        <div className="text-[10px] text-zinc-500 uppercase tracking-wider">model for next iteration</div>
        {activeMeta && (
          <span className="text-[10px] text-zinc-500">
            · active: <span className="text-zinc-300">{activeMeta.label}</span>
          </span>
        )}
      </div>
      <select
        value={sel.key}
        onChange={(e) => setSelected(e.target.value)}
        disabled={disabled}
        className="w-full bg-zinc-900 border border-zinc-800 px-2 py-1.5 rounded text-zinc-100 text-xs disabled:opacity-50 disabled:cursor-not-allowed"
      >
        {providers.map((p) => (
          <option key={p.key} value={p.key}>
            {p.label}
            {activeProvider === p.key ? "  · ACTIVE" : ""}
            {p.env_key && !p.env_key_present ? "  ⚠ key missing" : ""}
          </option>
        ))}
      </select>
      <div className="text-[10px] text-zinc-500">{sel.notes}</div>
      <div className="text-[10px] text-zinc-600 flex flex-wrap gap-x-3">
        <span>max_out: {sel.max_output_tokens.toLocaleString()}</span>
        <span>{sel.supports_prompt_cache ? "✓ prompt cache" : "no prompt cache"}</span>
        <span>{sel.supports_json_schema ? "✓ json schema" : "no json schema"}</span>
      </div>
      {keyMissing && (
        <div className="text-[11px] text-amber-300">
          ⚠ Set <code className="text-amber-200">{sel.env_key}</code> in <code>backend/.env</code> before running
        </div>
      )}
      {isSwitch && !keyMissing && (
        <div className="text-[11px] text-cyan-300 bg-cyan-950/40 border border-cyan-900/60 rounded px-2 py-1.5">
          <div className="font-bold">↔ model switch</div>
          <div className="text-cyan-200/80 mt-0.5 leading-snug">
            The KG and full history are preserved. The promote/revert baseline
            resets — the next iteration becomes the new comparison anchor for{" "}
            <span className="text-cyan-100">{sel.label}</span>. (Scores from
            different judges aren't directly comparable.)
          </div>
        </div>
      )}
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-widest text-zinc-500 mb-2">{title}</div>
      <div className="space-y-1">{children}</div>
    </div>
  );
}

function Stat({
  label, value, highlight, accent,
}: {
  label: string; value: string; highlight?: boolean; accent?: "cyan";
}) {
  let cls = "text-zinc-200";
  if (highlight) cls = "text-emerald-400 font-bold";
  else if (accent === "cyan") cls = "text-cyan-300 font-bold";
  return (
    <div className="flex justify-between text-xs">
      <span className="text-zinc-500">{label}</span>
      <span className={cls}>{value}</span>
    </div>
  );
}

function ScoreBar({ label, value }: { label: string; value: number }) {
  const pct = Math.max(0, Math.min(1, value || 0));
  return (
    <div className="text-xs">
      <div className="flex justify-between">
        <span className="text-zinc-500">{label}</span>
        <span className="text-zinc-200">{(pct).toFixed(3)}</span>
      </div>
      <div className="h-1 bg-zinc-900 rounded mt-0.5">
        <div className="h-1 bg-emerald-500 rounded" style={{ width: `${pct * 100}%` }} />
      </div>
    </div>
  );
}

function IterationCard({ h }: { h: AppState["history"][number] }) {
  return (
    <div className={`border rounded p-3 ${h.promoted ? "border-emerald-900/60" : "border-amber-900/60"}`}>
      <div className="flex items-center justify-between text-xs">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-zinc-500">iter</span>
          <span className="text-zinc-100 font-bold">{h.iteration}</span>
          <span className={`text-xs px-1.5 py-0.5 rounded ${h.promoted ? "bg-emerald-900/40 text-emerald-300" : "bg-amber-900/40 text-amber-300"}`}>
            {h.promoted ? "promoted" : "reverted"}
          </span>
          {h.model_name && (
            <span
              className="text-[10px] px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-400"
              title={`Scored & critiqued by ${h.model_name}`}
            >
              {h.model_name}
            </span>
          )}
          {h.post_switch && (
            <span
              className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-950/60 border border-cyan-900/60 text-cyan-300"
              title="First iteration after a model switch — comparison baseline reset"
            >
              ↔ post-switch
            </span>
          )}
          <span className="text-zinc-500">{h.elapsed_s}s</span>
        </div>
        <div className="text-emerald-400 font-bold">L = {h.composite_loss.toFixed(4)}</div>
      </div>
      <div className="grid grid-cols-7 gap-2 mt-2">
        {AXES.map((a) => (
          <div key={a} className="text-xs">
            <div className="text-zinc-500 truncate">{a}</div>
            <div className="text-zinc-100">{(h.axes?.[a] ?? 0).toFixed(3)}</div>
          </div>
        ))}
      </div>
      <div className="mt-2 text-xs text-zinc-500">{h.decision}</div>
      {h.critic_summary && (
        <div className="mt-1 text-xs text-zinc-400 italic">critic: {h.critic_summary}</div>
      )}
      <div className="mt-1 text-xs text-zinc-500">
        local edits: {Object.entries(h.local_updates || {}).map(([k, v]) => `${k}=${v}`).join(" ") || "—"}{" • "}
        global: {Object.entries(h.global_updates || {}).map(([k, v]) => `${k}=${v}`).join(" ") || "—"}{" • "}
        principles after: {h.n_principles}
      </div>
    </div>
  );
}

function PrincipleDetail({ p }: { p: any }) {
  return (
    <div className="space-y-2">
      <div className="text-emerald-400">{p.id}</div>
      <div className="text-zinc-100 text-sm">{p.name}</div>
      <div className="text-zinc-300">{p.description}</div>
      <div className="text-zinc-500">abstraction: <span className="text-zinc-300">{p.abstraction}</span> &nbsp;
        formal_kind: <span className="text-zinc-300">{p.formal_kind || "—"}</span></div>
      {p.formal && (
        <div>
          <div className="text-zinc-500 mt-2">formal:</div>
          <pre className="bg-zinc-950 border border-zinc-900 p-2 rounded text-xs whitespace-pre-wrap">{p.formal}</pre>
        </div>
      )}
      {p.conditions?.length ? (
        <div>
          <div className="text-zinc-500 mt-2">applies_when:</div>
          <ul className="text-xs space-y-1">
            {p.conditions.map((c: any, i: number) => <li key={i} className="text-zinc-300">• {c.description}{c.formal ? ` :: ${c.formal}` : ""}</li>)}
          </ul>
        </div>
      ) : null}
      {p.exceptions?.length ? (
        <div>
          <div className="text-zinc-500 mt-2">fails_when:</div>
          <ul className="text-xs space-y-1">
            {p.exceptions.map((c: any, i: number) => <li key={i} className="text-amber-300">• {c.description}{c.formal ? ` :: ${c.formal}` : ""}</li>)}
          </ul>
        </div>
      ) : null}
      {p.anchors?.length ? (
        <div>
          <div className="text-zinc-500 mt-2">anchors ({p.anchors.length}):</div>
          {p.anchors.map((a: any, i: number) => (
            <div key={i} className="border-l border-emerald-900 pl-2 my-1">
              <div className="text-zinc-500 text-xs">{a.passage_id}</div>
              <div className="text-zinc-300 text-xs italic">{a.text}</div>
            </div>
          ))}
        </div>
      ) : null}
      {p.concepts?.length ? (
        <div className="text-zinc-500 mt-2">concepts: <span className="text-zinc-300">{p.concepts.join(", ")}</span></div>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Console — the main visual element. Banner-style markers, distinct rendering
// for metric/error/warn/phase events. Iteration boundaries get extra emphasis.
// ---------------------------------------------------------------------------

function Console({
  logs, allCount, phaseElapsed, filter, setFilter, autoscroll, setAutoscroll,
  consoleExpanded, setConsoleExpanded, copyLogs, logRef,
}: {
  logs: LogEvent[];
  allCount: number;
  phaseElapsed: Record<number, number>;
  filter: { phase: string; level: string };
  setFilter: (f: { phase: string; level: string }) => void;
  autoscroll: boolean;
  setAutoscroll: (v: boolean) => void;
  consoleExpanded: boolean;
  setConsoleExpanded: (v: boolean) => void;
  copyLogs: () => void;
  logRef: React.RefObject<HTMLDivElement | null>;
}) {
  return (
    <div className={`flex-1 bg-black border-t border-emerald-900/40 flex flex-col ${consoleExpanded ? "max-h-[calc(100vh-89px)]" : "max-h-[66vh]"}`}>
      <div className="px-3 py-2 border-b border-zinc-900 flex items-center gap-3 text-[11px] sticky top-0 bg-black z-10">
        <div className="text-emerald-400 font-bold">▼ CONSOLE</div>
        <div className="text-zinc-500">{logs.length} of {allCount} events</div>
        <div className="ml-auto flex items-center gap-2">
          <select value={filter.phase} onChange={(e) => setFilter({ ...filter, phase: e.target.value })} className="bg-zinc-950 border border-zinc-800 px-2 py-1 rounded text-zinc-200">
            <option value="all">phase: all</option>
            {Object.keys(PHASE_COLORS).map((p) => <option key={p} value={p}>phase: {p}</option>)}
          </select>
          <select value={filter.level} onChange={(e) => setFilter({ ...filter, level: e.target.value })} className="bg-zinc-950 border border-zinc-800 px-2 py-1 rounded text-zinc-200">
            <option value="all">level: all</option>
            {Object.keys(LEVEL_COLORS).map((p) => <option key={p} value={p}>level: {p}</option>)}
          </select>
          <label className="flex items-center gap-1 text-zinc-400">
            <input type="checkbox" checked={autoscroll} onChange={(e) => setAutoscroll(e.target.checked)} />
            autoscroll
          </label>
          <button onClick={copyLogs} className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-200">
            copy ({logs.length})
          </button>
          <button
            onClick={() => setConsoleExpanded(!consoleExpanded)}
            className="px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-200"
            title={consoleExpanded ? "Shrink" : "Fullscreen"}
          >
            {consoleExpanded ? "↓ shrink" : "↑ expand"}
          </button>
        </div>
      </div>
      <div className="flex-1 overflow-y-auto px-3 py-2 text-[12px] leading-relaxed font-mono" ref={logRef}>
        {logs.length === 0 && (
          <div className="text-zinc-600 italic">Waiting for events. Click an action in the sidebar to get started…</div>
        )}
        {logs.map((ev) => (
          <ConsoleLine key={ev.seq} ev={ev} elapsed={phaseElapsed[ev.seq]} />
        ))}
      </div>
    </div>
  );
}

function ConsoleLine({ ev, elapsed }: { ev: LogEvent; elapsed?: number }) {
  // Phase-level events become full-width banner separators.
  if (ev.level === "phase") {
    const isBegin = /\bBEGIN\b/.test(ev.message);
    const isEnd = /\bEND\b|complete\b/i.test(ev.message);
    const isIter = ev.phase === "iteration";

    if (isIter) {
      return (
        <div className="my-2">
          <div className={`px-3 py-2 rounded border-l-4 ${
            isBegin ? "border-cyan-400 bg-cyan-950/40" :
            isEnd ? "border-emerald-400 bg-emerald-950/40" :
            "border-zinc-700 bg-zinc-900/60"
          }`}>
            <div className="flex items-center gap-3">
              <span className="text-[10px] text-zinc-500">{fmtTime(ev.ts)}</span>
              <span className={`text-xs font-bold ${isBegin ? "text-cyan-300" : isEnd ? "text-emerald-300" : "text-zinc-300"}`}>
                {isBegin ? "▶▶▶  ITERATION" : isEnd ? "✓✓✓  ITERATION" : "ITERATION"} {ev.iteration >= 0 ? `· ${ev.iteration}` : ""}
                {elapsed != null ? ` · ${fmtElapsed(elapsed)}` : ""}
              </span>
            </div>
            <div className="text-zinc-200 mt-0.5 text-xs">{ev.message}</div>
          </div>
        </div>
      );
    }

    return (
      <div className="my-1.5">
        <div className={`px-2.5 py-1.5 rounded border-l-2 ${
          isBegin ? "border-cyan-500 bg-cyan-950/20" :
          isEnd ? "border-emerald-500 bg-emerald-950/20" :
          "border-zinc-700 bg-zinc-900/40"
        }`}>
          <div className="flex items-center gap-2 text-xs">
            <span className="text-[10px] text-zinc-600">{fmtTime(ev.ts)}</span>
            <span className={`px-1.5 py-0.5 rounded text-[10px] ${PHASE_COLORS[ev.phase] || "bg-zinc-800 text-zinc-300"}`}>
              {ev.phase}
            </span>
            {ev.iteration >= 0 && <span className="text-zinc-600 text-[10px]">i{ev.iteration}</span>}
            <span className={`text-xs font-bold ${isBegin ? "text-cyan-300" : isEnd ? "text-emerald-300" : "text-zinc-300"}`}>
              {isBegin ? "▶ BEGIN" : isEnd ? "✓ END" : "PHASE"}
            </span>
            {elapsed != null && (
              <span className="text-emerald-300 text-[11px]">· took {fmtElapsed(elapsed)}</span>
            )}
            <span className="text-zinc-300">{ev.message.replace(/^(BEGIN|END)\s+/i, "")}</span>
          </div>
        </div>
      </div>
    );
  }

  // Metrics — pull the score out and render with a tiny bar.
  if (ev.level === "metric") {
    const m = /=\s*([\d.]+)/.exec(ev.message);
    const val = m ? parseFloat(m[1]) : null;
    return (
      <div className="my-0.5 px-2 py-1 rounded bg-emerald-950/30 border border-emerald-900/60 flex items-center gap-2">
        <span className="text-[10px] text-zinc-600 shrink-0">{fmtTime(ev.ts)}</span>
        <span className="text-[10px] px-1.5 py-0.5 bg-emerald-700/40 text-emerald-200 rounded shrink-0">METRIC</span>
        <span className="text-zinc-600 text-[10px] shrink-0">i{ev.iteration}</span>
        <span className="text-emerald-200 text-xs flex-1">{ev.message}</span>
        {val != null && (
          <div className="w-24 h-1 bg-zinc-900 rounded shrink-0">
            <div className="h-1 bg-emerald-500 rounded" style={{ width: `${Math.max(0, Math.min(1, val)) * 100}%` }} />
          </div>
        )}
      </div>
    );
  }

  if (ev.level === "error") {
    return (
      <div className="my-0.5 px-2 py-1 rounded bg-red-950/40 border border-red-900/60">
        <div className="flex items-center gap-2 text-xs">
          <span className="text-[10px] text-zinc-600">{fmtTime(ev.ts)}</span>
          <span className="text-[10px] px-1.5 py-0.5 bg-red-700/40 text-red-200 rounded">ERROR</span>
          <span className={`px-1.5 py-0.5 rounded text-[10px] ${PHASE_COLORS[ev.phase] || ""}`}>{ev.phase}</span>
          {ev.iteration >= 0 && <span className="text-zinc-600 text-[10px]">i{ev.iteration}</span>}
          <span className="text-red-200">{ev.message}</span>
        </div>
        {ev.data?.trace ? (
          <pre className="mt-1 text-[10px] text-red-300/80 whitespace-pre-wrap">{String(ev.data.trace).slice(-1000)}</pre>
        ) : null}
      </div>
    );
  }

  if (ev.level === "warn") {
    return (
      <div className="flex gap-2 px-2 py-0.5 hover:bg-zinc-900/60">
        <span className="text-[10px] text-zinc-600 shrink-0 w-[88px]">{fmtTime(ev.ts)}</span>
        <span className="text-[10px] px-1.5 py-0.5 bg-amber-700/30 text-amber-200 rounded shrink-0">WARN</span>
        <span className={`px-1.5 py-0.5 rounded text-[10px] shrink-0 ${PHASE_COLORS[ev.phase] || ""}`}>{ev.phase}</span>
        <span className="text-zinc-600 text-[10px] shrink-0">{ev.iteration >= 0 ? `i${ev.iteration}` : ""}</span>
        <span className="text-amber-300">{ev.message}</span>
      </div>
    );
  }

  // Default info row.
  const tone = LEVEL_COLORS[ev.level] || "text-zinc-300";
  return (
    <div className="flex gap-2 px-2 py-0.5 hover:bg-zinc-900/40">
      <span className="text-[10px] text-zinc-700 shrink-0 w-[88px]">{fmtTime(ev.ts)}</span>
      <span className={`px-1.5 py-0.5 rounded text-[10px] shrink-0 ${PHASE_COLORS[ev.phase] || ""}`}>{ev.phase}</span>
      <span className="text-zinc-600 text-[10px] shrink-0 w-7">{ev.iteration >= 0 ? `i${ev.iteration}` : ""}</span>
      <span className={`${tone} break-all`}>{ev.message}</span>
    </div>
  );
}
