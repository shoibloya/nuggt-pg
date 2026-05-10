"use client";

/**
 * /test — side-by-side KG consultation.
 *
 * Lets the user pick TWO KG snapshots (live + any of the 22 historical
 * ones) and TWO reply models (Sonnet 4.6 / GPT-OSS 120B) and ask the
 * same founder question to both. The answer is rendered with inline
 * citation chips that resolve to either:
 *   - a principle from the chosen KG (click to see full description)
 *   - a verbatim PG quote from a real essay (click to see context)
 *
 * Every quote is server-validated against its source passage, so
 * hallucinated quotes get a red badge instead of being silently
 * presented as evidence.
 */

import { useCallback, useEffect, useMemo, useState } from "react";

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

type Snapshot = {
  id: string;
  label: string;
  iteration: number;
  kind: "live" | "snapshot";
  model_provider?: string | null;
  model_name?: string | null;
  post_switch?: boolean;
  promoted?: boolean | null;
  decision?: string | null;
  n_principles?: number | null;
  composite_loss?: number | null;
  application?: number | null;
  is_best?: boolean;
};

type Provider = {
  key: string;
  label: string;
  model_name: string;
  env_key: string | null;
  env_key_present: boolean | null;
  notes: string;
};

type Citation = {
  id: string;
  kind: "principle" | "quote";
  valid: boolean;
  reason?: string;
  // principle:
  principle_id?: string;
  // quote:
  passage_id?: string;
  quote?: string;
  essay_slug?: string;
  essay_title?: string;
};

type SuppliedPrinciple = {
  bracket_id: string;
  id: string;
  name: string;
  description: string;
  abstraction?: string;
  anchors?: Array<{ passage_id: string; text: string; confidence?: number }>;
  conditions?: Array<{ id: string; description: string; formal?: string }>;
  exceptions?: Array<{ id: string; description: string; formal?: string }>;
};

type SuppliedPassage = {
  bracket_id: string;
  passage_id: string;
  essay_slug: string;
  essay_title?: string;
  text: string;
  is_anchor?: boolean;
};

type AppliedPrinciple = {
  principle_id: string;
  bracket_id?: string;
  name: string;
  fires: boolean;
  trigger: string;
  blocking_exception?: string | null;
  defeated_by?: { by_principle: string; via?: string; reason?: string } | null;
  needs_facts?: string[];
  explained_by_llm: boolean;
};

type EdgeSupplied = {
  type: string;
  from_bracket?: string | null;
  from_id: string;
  to_bracket?: string | null;
  to_id: string;
  props: Record<string, unknown>;
};

type ConsultResult = {
  snapshot: string;
  reply_provider: string;
  reply_model: string;
  query: string;
  decision?: "ask" | "answer";
  decision_coerced?: boolean;
  missing_facts?: string[];
  answer_md: string;
  citations: Citation[];
  applied_principles?: AppliedPrinciple[];
  principles_used: string[];
  recommendation: string;
  tensions_noted: string[];
  coverage_gap: boolean;
  coverage_regime?: "direct" | "extension" | "passages_only" | "empty";
  validation: {
    n_quotes: number;
    n_invalid_quotes: number;
    n_principles: number;
    n_invalid_principles: number;
    trailing_citations?: number;
    total_markers?: number;
    trailing_ratio?: number;
    trailing_warning?: boolean;
  };
  retrieval: {
    n_passage_hits: number;
    n_anchored_principles: number;
    n_unanchored_passages?: number;
    n_edges?: number;
    principles_supplied: SuppliedPrinciple[];
    passages_supplied: SuppliedPassage[];
    edges_supplied?: EdgeSupplied[];
  };
};

type ChatMessage =
  | { role: "user"; content: string }
  | { role: "assistant"; content: string; result: ConsultResult };

type PaneState = {
  snapshotId: string;
  providerKey: string;
  loading: boolean;
  error: string | null;
  messages: ChatMessage[];
};

const initialPane = (): PaneState => ({
  snapshotId: "",
  providerKey: "",
  loading: false,
  error: null,
  messages: [],
});

export default function TestPage() {
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [providers, setProviders] = useState<Provider[]>([]);
  const [query, setQuery] = useState(
    "I have a B2B SaaS at $5k MRR growing 20% MoM with 3 cofounders. " +
      "Should I raise a seed round now or wait until $20k MRR?"
  );

  // Sensible defaults: left = best snapshot + cerebras (cheap),
  // right = best snapshot + sonnet (slow but smart). User can change.
  const [left, setLeft] = useState<PaneState>(initialPane);
  const [right, setRight] = useState<PaneState>(initialPane);

  // Initial fetch.
  useEffect(() => {
    Promise.all([
      fetch(`${BACKEND_URL}/api/snapshots`).then((r) => r.json()),
      fetch(`${BACKEND_URL}/api/providers`).then((r) => r.json()),
    ])
      .then(([snapsData, provData]) => {
        const snaps: Snapshot[] = snapsData.items || [];
        setSnapshots(snaps);
        const provs: Provider[] = provData.providers || [];
        setProviders(provs);
        // Default both panes to the best snapshot if known, else live.
        const best = snaps.find((s) => s.is_best) || snaps[snaps.length - 1] || snaps[0];
        const cerebras = provs.find((p) => p.key === "cerebras" && p.env_key_present);
        const anthropic = provs.find((p) => p.key === "anthropic" && p.env_key_present);
        const fallback = provs.find((p) => p.env_key_present) || provs[0];
        setLeft((p) => ({
          ...p,
          snapshotId: best?.id || "",
          providerKey: (cerebras || fallback)?.key || "",
        }));
        setRight((p) => ({
          ...p,
          snapshotId: best?.id || "",
          providerKey: (anthropic || fallback)?.key || "",
        }));
      })
      .catch(() => {});
  }, []);

  // Send the latest founder turn to one pane. The pane's existing
  // message thread is appended (user message immediately, assistant
  // reply after the call returns). Each pane keeps an INDEPENDENT
  // conversation so the two KGs can ask for different facts and
  // arrive at different conclusions — that divergence IS the
  // comparison.
  const sendToPane = useCallback(
    async (
      paneGet: () => PaneState,
      setter: React.Dispatch<React.SetStateAction<PaneState>>,
      userText: string,
    ) => {
      const pane = paneGet();
      if (!pane.snapshotId || !pane.providerKey || !userText.trim()) return;
      const userMsg: ChatMessage = { role: "user", content: userText.trim() };
      // Optimistically add the user message; flip loading.
      setter((p) => ({
        ...p,
        loading: true,
        error: null,
        messages: [...p.messages, userMsg],
      }));
      try {
        const apiMessages = [...pane.messages, userMsg].map((m) => ({
          role: m.role,
          content: m.content,
        }));
        const r = await fetch(`${BACKEND_URL}/api/consult`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            snapshot: pane.snapshotId,
            reply_provider: pane.providerKey,
            messages: apiMessages,
          }),
        });
        if (!r.ok) {
          const txt = await r.text();
          throw new Error(`${r.status}: ${txt.slice(0, 300)}`);
        }
        const result: ConsultResult = await r.json();
        const assistantMsg: ChatMessage = {
          role: "assistant",
          content: result.answer_md,
          result,
        };
        setter((p) => ({
          ...p,
          loading: false,
          messages: [...p.messages, assistantMsg],
        }));
      } catch (e) {
        setter((p) => ({ ...p, loading: false, error: String(e) }));
      }
    },
    [],
  );

  const sendBoth = useCallback(() => {
    if (!query.trim()) return;
    const text = query.trim();
    setQuery("");
    void sendToPane(() => left, setLeft, text);
    void sendToPane(() => right, setRight, text);
  }, [query, left, right, sendToPane]);

  const resetPane = useCallback(
    (setter: React.Dispatch<React.SetStateAction<PaneState>>) => {
      setter((p) => ({ ...p, messages: [], error: null, loading: false }));
    },
    [],
  );
  const resetBoth = useCallback(() => {
    resetPane(setLeft);
    resetPane(setRight);
  }, [resetPane]);

  const bothBusy = left.loading || right.loading;

  return (
    <main className="font-mono text-sm">
      <header className="border-b border-zinc-900 sticky top-0 bg-black/90 backdrop-blur z-20 px-6 py-3">
        <div className="flex items-center gap-3">
          <a href="/" className="text-emerald-400 font-bold hover:underline">
            paul-kg
          </a>
          <span className="text-zinc-600">/</span>
          <span className="text-zinc-200">test</span>
          <span className="text-zinc-500 text-xs ml-2">
            side-by-side KG consultation · evidence-anchored answers
          </span>
        </div>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-0">
        <ConsultPane
          side="LEFT"
          pane={left}
          setPane={setLeft}
          snapshots={snapshots}
          providers={providers}
          onSend={(text) => sendToPane(() => left, setLeft, text)}
          onReset={() => resetPane(setLeft)}
        />
        <div className="border-l border-zinc-900">
          <ConsultPane
            side="RIGHT"
            pane={right}
            setPane={setRight}
            snapshots={snapshots}
            providers={providers}
            onSend={(text) => sendToPane(() => right, setRight, text)}
            onReset={() => resetPane(setRight)}
          />
        </div>
      </div>

      {/* Shared composer at the bottom — sends to BOTH panes. Each pane
          also has its own send button if you want to send to just one. */}
      <section className="sticky bottom-0 px-6 py-3 border-t border-zinc-900 bg-black/95 backdrop-blur">
        <div className="flex gap-3 items-start">
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                e.preventDefault();
                sendBoth();
              }
            }}
            rows={2}
            placeholder="Type as a founder. PG will ask probing questions before giving advice. (⌘/Ctrl+Enter to send to both)"
            className="flex-1 bg-zinc-950 border border-zinc-800 rounded p-2.5 text-zinc-100 text-sm font-mono resize-y focus:border-emerald-700 outline-none"
          />
          <div className="flex flex-col gap-2">
            <button
              onClick={sendBoth}
              disabled={bothBusy || !query.trim() || !left.snapshotId || !right.snapshotId}
              className="px-4 py-2 bg-emerald-700 hover:bg-emerald-600 rounded text-white font-bold disabled:opacity-50 disabled:cursor-not-allowed text-xs whitespace-nowrap"
            >
              {bothBusy ? "asking…" : "send to both ▶"}
            </button>
            <button
              onClick={resetBoth}
              disabled={bothBusy}
              className="px-3 py-1.5 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-200 disabled:opacity-50 text-[11px] whitespace-nowrap"
            >
              reset both
            </button>
          </div>
        </div>
      </section>
    </main>
  );
}

// ---------------------------------------------------------------------------
// One side of the comparison
// ---------------------------------------------------------------------------

function ConsultPane({
  side, pane, setPane, snapshots, providers, onSend, onReset,
}: {
  side: "LEFT" | "RIGHT";
  pane: PaneState;
  setPane: React.Dispatch<React.SetStateAction<PaneState>>;
  snapshots: Snapshot[];
  providers: Provider[];
  onSend: (text: string) => void;
  onReset: () => void;
}) {
  const snap = snapshots.find((s) => s.id === pane.snapshotId);
  const prov = providers.find((p) => p.key === pane.providerKey);
  const keyMissing = prov?.env_key && !prov.env_key_present;
  const [paneInput, setPaneInput] = useState("");

  return (
    <div className="p-4 space-y-3 min-h-[60vh] flex flex-col">
      <div className="flex items-center justify-between">
        <div className="text-[10px] uppercase tracking-wider text-zinc-500">
          {side} pane · PG conversation
        </div>
        <button
          onClick={onReset}
          disabled={pane.loading || pane.messages.length === 0}
          className="text-[10px] px-2 py-0.5 bg-zinc-900 hover:bg-zinc-800 rounded text-zinc-400 disabled:opacity-50 disabled:cursor-not-allowed"
          title="Clear conversation in this pane"
        >
          reset
        </button>
      </div>

      <div className="grid grid-cols-2 gap-2">
        <SnapshotPicker
          snapshots={snapshots}
          selected={pane.snapshotId}
          onChange={(id) => setPane((p) => ({ ...p, snapshotId: id }))}
        />
        <ProviderPicker
          providers={providers}
          selected={pane.providerKey}
          onChange={(k) => setPane((p) => ({ ...p, providerKey: k }))}
        />
      </div>

      <SnapshotMeta snap={snap} />
      {keyMissing && (
        <div className="text-[11px] text-amber-300 px-2 py-1.5 bg-amber-950/40 border border-amber-900/60 rounded">
          ⚠ <code className="text-amber-200">{prov?.env_key}</code> missing in{" "}
          <code>backend/.env</code>
        </div>
      )}

      {pane.error && (
        <pre className="text-[11px] text-red-300 bg-red-950/40 border border-red-900/60 rounded p-2 whitespace-pre-wrap">
          {pane.error}
        </pre>
      )}

      <div className="flex-1 space-y-3 overflow-y-auto">
        {pane.messages.length === 0 && !pane.loading && (
          <div className="text-zinc-600 text-xs italic">
            (no conversation yet — type in the bottom box and send to both, or
            use this pane's input below for a one-sided question)
          </div>
        )}
        {pane.messages.map((m, i) =>
          m.role === "user" ? (
            <UserBubble key={i} text={m.content} />
          ) : (
            <AssistantTurn key={i} result={m.result} />
          )
        )}
        {pane.loading && (
          <div className="text-zinc-500 text-xs animate-pulse">
            PG is thinking…
          </div>
        )}
      </div>

      {/* Per-pane composer: lets you push the conversation only on this
          side, useful when the two panes have diverged (one asked for
          a different fact than the other). */}
      <div className="flex gap-2 pt-2 border-t border-zinc-900">
        <textarea
          value={paneInput}
          onChange={(e) => setPaneInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
              e.preventDefault();
              if (paneInput.trim()) {
                onSend(paneInput.trim());
                setPaneInput("");
              }
            }
          }}
          rows={1}
          placeholder="reply to this pane only…"
          className="flex-1 bg-zinc-950 border border-zinc-800 rounded px-2 py-1.5 text-zinc-100 text-xs font-mono resize-y focus:border-emerald-700 outline-none"
        />
        <button
          onClick={() => {
            if (paneInput.trim()) {
              onSend(paneInput.trim());
              setPaneInput("");
            }
          }}
          disabled={pane.loading || !paneInput.trim() || !pane.snapshotId || !!keyMissing}
          className="text-[11px] px-2 py-1 bg-zinc-800 hover:bg-zinc-700 rounded text-zinc-100 disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap"
        >
          send
        </button>
      </div>
    </div>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex gap-2">
      <div className="w-12 text-[10px] text-zinc-600 uppercase pt-1.5">
        founder
      </div>
      <div className="flex-1 bg-zinc-900/60 border border-zinc-800 rounded p-2 text-zinc-100 text-sm leading-relaxed">
        {text}
      </div>
    </div>
  );
}

function AssistantTurn({ result }: { result: ConsultResult }) {
  const isAsk = result.decision === "ask";
  const isCoerced = !!result.decision_coerced;
  return (
    <div className="flex gap-2">
      <div className="w-12 text-[10px] text-emerald-500 uppercase pt-1.5 font-bold">
        PG
      </div>
      <div className="flex-1 space-y-2">
        <div
          className={`rounded p-2 border text-sm leading-relaxed ${
            isAsk
              ? "bg-cyan-950/30 border-cyan-900/60 text-cyan-100"
              : "bg-emerald-950/20 border-emerald-900/60 text-emerald-50"
          }`}
        >
          {/* Decision badge inline so the user knows whether PG is
              asking for a fact or giving advice — and whether the
              decision was coerced because nothing fired. */}
          <div className="flex items-center gap-2 mb-1.5 text-[10px] flex-wrap">
            <span
              className={`px-1.5 py-0.5 rounded ${
                isAsk
                  ? "bg-cyan-900/60 text-cyan-200"
                  : "bg-emerald-900/60 text-emerald-200"
              }`}
            >
              {isAsk ? "asking" : "answering"}
            </span>
            {isCoerced && (
              <span
                className="px-1.5 py-0.5 rounded bg-amber-900/60 text-amber-200"
                title="The model wanted to answer but no principle fired, so the system forced an ask. Provide more facts."
              >
                ↺ coerced — no principle fired
              </span>
            )}
            <RegimeBadge regime={result.coverage_regime} />
            <span className="text-zinc-500">
              {result.reply_model} · {result.snapshot}
            </span>
          </div>
          {isAsk ? (
            <div>{result.answer_md}</div>
          ) : (
            <AnswerBody result={result} />
          )}
          {isAsk && result.missing_facts && result.missing_facts.length > 0 && (
            <div className="mt-2 text-[10px] text-cyan-400">
              waiting on: {result.missing_facts.map((f, i) => (
                <span key={i} className="ml-1 px-1 py-px bg-cyan-950/60 border border-cyan-900/60 rounded">
                  {f}
                </span>
              ))}
            </div>
          )}
        </div>
        {/* Always show the application trail so the user can audit what
            principles PG was reasoning about even on ask turns. */}
        {result.applied_principles && result.applied_principles.length > 0 && (
          <ApplicationTrail
            applied={result.applied_principles}
            edges={result.retrieval.edges_supplied || []}
          />
        )}
      </div>
    </div>
  );
}

function SnapshotPicker({
  snapshots, selected, onChange,
}: {
  snapshots: Snapshot[];
  selected: string;
  onChange: (id: string) => void;
}) {
  return (
    <div className="space-y-1">
      <div className="text-[10px] uppercase tracking-wider text-zinc-500">KG snapshot</div>
      <select
        value={selected}
        onChange={(e) => onChange(e.target.value)}
        className="w-full bg-zinc-950 border border-zinc-800 px-2 py-1.5 rounded text-zinc-100 text-xs"
      >
        {snapshots.map((s) => {
          const tag = s.is_best ? "★" : s.promoted === false ? "↩" : s.post_switch ? "↔" : "·";
          const m = s.model_name ? ` (${s.model_name.replace("claude-sonnet-4-6", "sonnet").replace("gpt-oss-120b", "gpt-oss")})` : "";
          const score = s.application != null ? ` app=${s.application.toFixed(3)}` : "";
          return (
            <option key={s.id} value={s.id}>
              {tag} {s.label}{m}{score}
            </option>
          );
        })}
      </select>
    </div>
  );
}

function ProviderPicker({
  providers, selected, onChange,
}: {
  providers: Provider[];
  selected: string;
  onChange: (k: string) => void;
}) {
  return (
    <div className="space-y-1">
      <div className="text-[10px] uppercase tracking-wider text-zinc-500">reply model</div>
      <select
        value={selected}
        onChange={(e) => onChange(e.target.value)}
        className="w-full bg-zinc-950 border border-zinc-800 px-2 py-1.5 rounded text-zinc-100 text-xs"
      >
        {providers.map((p) => (
          <option key={p.key} value={p.key}>
            {p.label}{p.env_key && !p.env_key_present ? "  ⚠ key missing" : ""}
          </option>
        ))}
      </select>
    </div>
  );
}

function RegimeBadge({ regime }: { regime?: string }) {
  if (!regime) return null;
  const styles: Record<string, { cls: string; label: string; tip: string }> = {
    direct: {
      cls: "bg-emerald-950/60 border-emerald-900/60 text-emerald-300",
      label: "direct",
      tip: "KG had principles directly relevant to the question; answer uses them as-stated.",
    },
    extension: {
      cls: "bg-cyan-950/60 border-cyan-900/60 text-cyan-300",
      label: "extension",
      tip: "Closest principles partially apply; PG's voice is being extended past their literal scope.",
    },
    passages_only: {
      cls: "bg-amber-950/60 border-amber-900/60 text-amber-300",
      label: "passages-only",
      tip: "No principles were anchored to relevant passages; PG voice is reasoning from quotes alone.",
    },
    empty: {
      cls: "bg-red-950/60 border-red-900/60 text-red-300",
      label: "no evidence",
      tip: "Neither principles nor passages were retrieved. Answer is PG voice from first principles only — treat with skepticism.",
    },
  };
  const s = styles[regime];
  if (!s) return null;
  return (
    <span
      className={`px-1.5 py-0.5 rounded border ${s.cls}`}
      title={s.tip}
    >
      regime: {s.label}
    </span>
  );
}

function SnapshotMeta({ snap }: { snap?: Snapshot }) {
  if (!snap) return null;
  return (
    <div className="text-[10px] text-zinc-500 flex flex-wrap gap-x-3 gap-y-0.5">
      {snap.kind === "snapshot" && snap.model_name && (
        <span>built by <span className="text-zinc-300">{snap.model_name}</span></span>
      )}
      {snap.is_best && <span className="text-emerald-400">★ best in chain</span>}
      {snap.post_switch && <span className="text-cyan-400">↔ first after switch</span>}
      {snap.promoted === false && <span className="text-amber-400">↩ reverted</span>}
      {snap.n_principles != null && (
        <span>{snap.n_principles} principles</span>
      )}
      {snap.composite_loss != null && (
        <span>L = {snap.composite_loss.toFixed(3)}</span>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Answer renderer with inline citation chips
// ---------------------------------------------------------------------------

function AnswerBody({ result }: { result: ConsultResult }) {
  // Inline-citation chip rendering with full tooltip / validity badges,
  // followed by the recommendation strip and the citation cards. The
  // application trail and the regime/model badges live in the parent
  // AssistantTurn so we don't double-render in chat layout.
  const citationsById = useMemo(
    () => Object.fromEntries(result.citations.map((c) => [c.id, c])),
    [result.citations]
  );
  const principlesByBracket = useMemo(
    () => Object.fromEntries(
      result.retrieval.principles_supplied.map((p) => [p.bracket_id, p])
    ),
    [result.retrieval.principles_supplied]
  );
  const passagesByBracket = useMemo(
    () => Object.fromEntries(
      result.retrieval.passages_supplied.map((p) => [p.bracket_id, p])
    ),
    [result.retrieval.passages_supplied]
  );
  const v = result.validation;
  return (
    <div className="space-y-2">
      <AnswerProse
        text={result.answer_md}
        citationsById={citationsById}
        principlesByBracket={principlesByBracket}
        passagesByBracket={passagesByBracket}
      />
      {result.recommendation && (
        <div className="text-xs text-emerald-300 bg-emerald-950/30 border border-emerald-900/60 rounded p-1.5">
          <span className="text-emerald-500 uppercase text-[10px] font-bold">recommendation:</span>{" "}
          {result.recommendation}
        </div>
      )}
      {result.tensions_noted?.length > 0 && (
        <div className="text-[11px] text-fuchsia-300 bg-fuchsia-950/30 border border-fuchsia-900/60 rounded p-1.5">
          <span className="text-fuchsia-500 uppercase text-[10px] font-bold">tensions: </span>
          {result.tensions_noted.join("; ")}
        </div>
      )}
      {(v.n_invalid_quotes > 0 || v.trailing_warning) && (
        <div className="text-[10px] flex flex-wrap gap-1">
          {v.n_invalid_quotes > 0 && (
            <span className="px-1.5 py-0.5 bg-red-950/60 border border-red-900/60 rounded text-red-300">
              ⚠ {v.n_invalid_quotes}/{v.n_quotes} quotes failed verbatim check
            </span>
          )}
          {v.trailing_warning && (
            <span className="px-1.5 py-0.5 bg-amber-950/60 border border-amber-900/60 rounded text-amber-300">
              ⚠ citations clustered at end ({v.trailing_citations}/{v.total_markers})
            </span>
          )}
        </div>
      )}
      {result.citations.length > 0 && (
        <details className="text-[11px]">
          <summary className="cursor-pointer text-zinc-500 hover:text-zinc-300">
            citations ({result.citations.length})
          </summary>
          <div className="space-y-1 mt-1">
            {result.citations.map((c) => (
              <CitationCard
                key={c.id}
                c={c}
                principle={c.kind === "principle" ? principlesByBracket[c.id] : undefined}
                passage={c.kind === "quote" ? passagesByBracket[c.id] : undefined}
              />
            ))}
          </div>
        </details>
      )}
    </div>
  );
}

/**
 * Tokenize answer_md on `[Pn]` / `[Qn]` markers and render each as an
 * inline chip. Anything else passes through as plain text. Newlines in
 * the LLM's output are converted to <br/> so paragraph structure is
 * preserved without pulling in a markdown lib.
 */
function AnswerProse({
  text, citationsById, principlesByBracket, passagesByBracket,
}: {
  text: string;
  citationsById: Record<string, Citation>;
  principlesByBracket: Record<string, SuppliedPrinciple>;
  passagesByBracket: Record<string, SuppliedPassage>;
}) {
  const re = /\[([PQ]\d+)\]/g;
  const parts: Array<{ kind: "text" | "marker"; value: string }> = [];
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) parts.push({ kind: "text", value: text.slice(last, m.index) });
    parts.push({ kind: "marker", value: m[1] });
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push({ kind: "text", value: text.slice(last) });

  return (
    <div className="text-zinc-100 text-sm leading-relaxed whitespace-pre-wrap">
      {parts.map((p, i) => {
        if (p.kind === "text") return <span key={i}>{p.value}</span>;
        const cid = p.value;
        const cit = citationsById[cid];
        const isPrinciple = cid.startsWith("P");
        const principle = isPrinciple ? principlesByBracket[cid] : undefined;
        const passage = !isPrinciple ? passagesByBracket[cid] : undefined;
        const valid = cit?.valid ?? true;
        const classes = isPrinciple
          ? valid
            ? "bg-blue-950/60 border-blue-800/60 text-blue-200 hover:bg-blue-900/60"
            : "bg-red-950/60 border-red-800/60 text-red-200"
          : valid
          ? "bg-emerald-950/60 border-emerald-800/60 text-emerald-200 hover:bg-emerald-900/60"
          : "bg-red-950/60 border-red-800/60 text-red-200";
        const tooltip = isPrinciple
          ? principle
            ? `${principle.name}\n${principle.description}`
            : valid
            ? "principle"
            : cit?.reason || "invalid principle ref"
          : valid && passage
          ? `${passage.essay_slug}: "${cit?.quote || passage.text.slice(0, 120)}…"`
          : cit?.reason || "quote validation failed";
        return (
          <span
            key={i}
            className={`inline-flex items-center px-1 py-px mx-0.5 rounded border text-[10px] font-bold align-baseline cursor-help ${classes}`}
            title={tooltip}
          >
            {valid ? cid : `${cid} ✗`}
          </span>
        );
      })}
    </div>
  );
}

function ApplicationTrail({
  applied, edges,
}: {
  applied: AppliedPrinciple[];
  edges: EdgeSupplied[];
}) {
  const fired = applied.filter((a) => a.fires);
  const blocked = applied.filter((a) => !a.fires);
  return (
    <details open className="text-[11px] bg-zinc-950 border border-zinc-800 rounded p-2 space-y-2">
      <summary className="cursor-pointer text-zinc-300 font-bold">
        application trail
        <span className="ml-2 text-zinc-500 font-normal">
          ({fired.length} fired, {blocked.length} not fired{edges.length > 0 ? `, ${edges.length} edges` : ""})
        </span>
      </summary>

      {fired.length > 0 && (
        <div className="space-y-1.5">
          <div className="text-[10px] uppercase tracking-wider text-emerald-500">fired</div>
          {fired.map((a) => (
            <div key={a.principle_id}
              className="bg-emerald-950/30 border border-emerald-900/60 rounded p-1.5"
            >
              <div className="flex items-center gap-2">
                {a.bracket_id && (
                  <span className="px-1 py-px bg-emerald-900/60 border border-emerald-800/60 rounded text-emerald-200 font-bold">
                    {a.bracket_id}
                  </span>
                )}
                <span className="text-emerald-300 font-bold">{a.name}</span>
                {!a.explained_by_llm && (
                  <span className="text-amber-400 text-[9px]" title="LLM didn't explain why this principle fired">
                    no trace
                  </span>
                )}
              </div>
              <div className="text-zinc-300 mt-0.5 leading-snug">
                <span className="text-zinc-500">trigger: </span>{a.trigger || "—"}
              </div>
            </div>
          ))}
        </div>
      )}

      {blocked.length > 0 && (
        <div className="space-y-1.5">
          <div className="text-[10px] uppercase tracking-wider text-amber-500">considered but not fired</div>
          {blocked.map((a) => (
            <div key={a.principle_id}
              className="bg-amber-950/20 border border-amber-900/40 rounded p-1.5"
            >
              <div className="flex items-center gap-2">
                {a.bracket_id && (
                  <span className="px-1 py-px bg-amber-900/60 border border-amber-800/60 rounded text-amber-200 font-bold">
                    {a.bracket_id}
                  </span>
                )}
                <span className="text-amber-300 font-bold">{a.name}</span>
                {!a.explained_by_llm && (
                  <span className="text-red-400 text-[9px]" title="LLM didn't explain — silently omitted from applied_principles">
                    silent omission
                  </span>
                )}
              </div>
              {a.trigger && (
                <div className="text-zinc-400 mt-0.5 leading-snug">
                  <span className="text-zinc-500">would apply because: </span>{a.trigger}
                </div>
              )}
              {a.blocking_exception && (
                <div className="text-amber-300 mt-0.5 leading-snug">
                  <span className="text-amber-500">blocked by exception: </span>{a.blocking_exception}
                </div>
              )}
              {a.defeated_by && (
                <div className="text-cyan-300 mt-0.5 leading-snug">
                  <span className="text-cyan-500">defeated by: </span>
                  <code className="text-cyan-200">{a.defeated_by.by_principle}</code>
                  {a.defeated_by.via && (
                    <span className="text-zinc-500"> via {a.defeated_by.via}</span>
                  )}
                  {a.defeated_by.reason && (
                    <div className="text-zinc-400 mt-0.5">{a.defeated_by.reason}</div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {edges.length > 0 && (
        <div className="space-y-1">
          <div className="text-[10px] uppercase tracking-wider text-cyan-500">structural edges (between retrieved principles)</div>
          {edges.map((e, i) => (
            <div key={i} className="text-cyan-200 leading-snug">
              <code className="text-cyan-300">{e.from_bracket || e.from_id}</code>
              <span className="text-zinc-500 mx-1">{edgeArrow(e.type)}</span>
              <code className="text-cyan-300">{e.to_bracket || e.to_id}</code>
              <span className="text-zinc-500 ml-1">[{e.type}]</span>
              {e.props?.except_when ? (
                <span className="text-zinc-400"> except_when: {String(e.props.except_when)}</span>
              ) : null}
              {e.props?.under ? (
                <span className="text-zinc-400"> under: {String(e.props.under)}</span>
              ) : null}
            </div>
          ))}
        </div>
      )}
    </details>
  );
}

function edgeArrow(type: string) {
  if (type === "contradicts") return "↔";
  if (type === "refines") return "⊑→";
  return "→";
}

function CitationCard({
  c, principle, passage,
}: {
  c: Citation;
  principle?: SuppliedPrinciple;
  passage?: SuppliedPassage;
}) {
  if (c.kind === "principle") {
    return (
      <div
        className={`text-[11px] rounded p-2 border ${
          c.valid
            ? "bg-blue-950/30 border-blue-900/60"
            : "bg-red-950/40 border-red-900/60"
        }`}
      >
        <div className="flex items-center gap-2 mb-1">
          <span className="px-1 py-px bg-blue-900/60 border border-blue-800/60 rounded text-blue-200 font-bold">
            {c.id}
          </span>
          <span className="text-blue-300 font-bold">
            {principle?.name || c.principle_id}
          </span>
          {!c.valid && (
            <span className="text-red-300">⚠ {c.reason || "invalid"}</span>
          )}
        </div>
        {principle ? (
          <div className="text-zinc-300 leading-snug">
            {principle.description}
            {principle.conditions && principle.conditions.length > 0 && (
              <div className="mt-1 text-zinc-400 text-[10px]">
                applies when: {principle.conditions.map((x) => x.description).join("; ")}
              </div>
            )}
            {principle.exceptions && principle.exceptions.length > 0 && (
              <div className="text-zinc-400 text-[10px]">
                fails when: {principle.exceptions.map((x) => x.description).join("; ")}
              </div>
            )}
          </div>
        ) : (
          <div className="text-zinc-500">principle_id: {c.principle_id || "?"}</div>
        )}
      </div>
    );
  }
  // quote
  return (
    <div
      className={`text-[11px] rounded p-2 border ${
        c.valid
          ? "bg-emerald-950/30 border-emerald-900/60"
          : "bg-red-950/40 border-red-900/60"
      }`}
    >
      <div className="flex items-center gap-2 mb-1 flex-wrap">
        <span className="px-1 py-px bg-emerald-900/60 border border-emerald-800/60 rounded text-emerald-200 font-bold">
          {c.id}
        </span>
        <span className="text-emerald-300">
          {c.essay_title || c.essay_slug || "(unknown essay)"}
        </span>
        {c.essay_slug && (
          <a
            href={`http://www.paulgraham.com/${c.essay_slug}.html`}
            target="_blank"
            rel="noreferrer"
            className="text-emerald-500/80 hover:text-emerald-300 text-[10px]"
          >
            paulgraham.com↗
          </a>
        )}
        {passage && passage.is_anchor === false && (
          <span
            className="text-cyan-400 text-[10px]"
            title="This passage is not yet attached to any principle in this KG; the answer is extrapolating from raw PG text."
          >
            unanchored
          </span>
        )}
        {c.valid ? (
          <span className="text-emerald-500 text-[10px]">✓ verbatim</span>
        ) : (
          <span className="text-red-300 text-[10px]">⚠ {c.reason || "not verbatim"}</span>
        )}
      </div>
      <div className={`text-zinc-100 leading-snug italic ${c.valid ? "" : "line-through opacity-70"}`}>
        “{c.quote || "(empty)"}”
      </div>
      {!c.valid && passage?.text && (
        <details className="mt-1.5">
          <summary className="text-[10px] text-zinc-500 cursor-pointer hover:text-zinc-300">
            show source passage (the model's quote should have come from here)
          </summary>
          <div className="text-[11px] text-zinc-400 mt-1 leading-snug">{passage.text}</div>
        </details>
      )}
    </div>
  );
}
