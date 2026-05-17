"use client";

/**
 * /diagnostics — retrieval debugger.
 *
 *   * Type a query, optionally pin to a snapshot, optionally choose a hop
 *     depth (1 or 2), hit RUN.
 *   * Backend runs the EXACT SAME retrieval pipeline as a fresh
 *     consultation chat — concept-aware planner + cosine + MMR + walk —
 *     and stops short of any LLM reasoning.
 *   * Result is shown as a force-directed graph: retrieved axioms are
 *     highlighted (gold ring + label), 1- or 2-hop neighbours are shown
 *     so you can see the structural neighbourhood the reasoner walks
 *     into. Edges colour-coded by type with hover labels.
 *   * If the result spans multiple disconnected sub-clusters, switch
 *     between them in the left panel.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const ForceGraph2D = dynamic(
  () => import("react-force-graph-2d").then((m) => m.default),
  { ssr: false }
) as unknown as React.ComponentType<any>;

const BACKEND = process.env.NEXT_PUBLIC_BACKEND_URL || "http://127.0.0.1:8000";

const EDGE_COLORS: Record<string, string> = {
  implies:     "#22d3ee",
  refines:     "#c084fc",
  overrides:   "#f59e0b",
  contradicts: "#ef4444",
  supports:    "#52525b",
  equivalent:  "#10b981",
};

// ---------------------------------------------------------------------------
// Types — mirror backend payloads
// ---------------------------------------------------------------------------

type Snapshot = {
  id: string;
  label: string;
  name: string | null;
  essay_slug: string | null;
  starred: boolean;
  invariants?: { n_axioms?: number };
};

type RetrievedAxiom = {
  id: string;
  predicate: string;
  natural: string;
  essay_slug: string;
  modality: string | null;
  score: number | null;
  component_id: string;
};

type SubgraphNode = {
  id: string;
  predicate: string | null;
  natural: string | null;
  verbatim: string | null;
  essay_slug: string | null;
  modality: string | null;
  scope: string | null;
  strength: string | null;
  is_retrieved: boolean;
  score: number | null;
  component_id: string;
};

type SubgraphEdge = {
  id: string;
  type: string;
  from: string;
  to: string;
  natural: string | null;
  condition: string | null;
  approved_by: string | null;
  component_id: string;
};

type ComponentSummary = {
  component_id: string;
  n_nodes: number;
  n_retrieved: number;
  retrieved_ids: string[];
  node_ids: string[];
};

type RetrievalDebug = {
  selected_concept_ids?: string[];
  bridge_concept_ids?: string[];
  query_type?: string;
  fallback_reason?: string | null;
  planner_rationale?: string;
  contributions_by_concept?: Record<string, string[]>;
  defeasibility_added?: number;
};

type DiagnosticsResult = {
  graph_source: string;
  neighbor_depth: number;
  n_axioms_total: number;
  n_edges_total: number;
  n_in_play_nodes: number;
  n_in_play_edges: number;
  retrieved_axioms: RetrievedAxiom[];
  retrieval_debug: RetrievalDebug;
  components: ComponentSummary[];
  subgraph: { nodes: SubgraphNode[]; edges: SubgraphEdge[] };
};

// ---------------------------------------------------------------------------
// Force-graph runtime types
// ---------------------------------------------------------------------------

type GNode = {
  id: string;
  label: string;
  is_retrieved: boolean;
  essay_slug: string | null;
  modality: string | null;
  predicate: string | null;
  natural: string | null;
  score: number | null;
  x?: number;
  y?: number;
};

type GLink = {
  id: string;
  source: string;
  target: string;
  type: string;
  natural: string | null;
  condition: string | null;
};

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function DiagnosticsPage() {
  const [snapshots, setSnapshots] = useState<Snapshot[]>([]);
  const [pickedSnapshotId, setPickedSnapshotId] = useState<string | null>(null);
  const [neighborDepth, setNeighborDepth] = useState<number>(1);
  const [query, setQuery] = useState<string>("");
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DiagnosticsResult | null>(null);
  const [activeComponent, setActiveComponent] = useState<string | null>(null);
  const [selectedNode, setSelectedNode] = useState<SubgraphNode | null>(null);
  const [selectedEdge, setSelectedEdge] = useState<SubgraphEdge | null>(null);
  const [edgeFilter, setEdgeFilter] = useState<Set<string>>(
    () => new Set(Object.keys(EDGE_COLORS))
  );
  const [showAllLabels, setShowAllLabels] = useState(false);

  useEffect(() => {
    fetch(`${BACKEND}/api/reason/consult/snapshots?starred_only=true&limit=200`)
      .then((r) => r.json())
      .then((d) => setSnapshots(d.snapshots || []))
      .catch(() => setSnapshots([]));
  }, []);

  const run = useCallback(async () => {
    if (!query.trim()) {
      setError("type a query first");
      return;
    }
    setSubmitting(true);
    setError(null);
    setSelectedNode(null);
    setSelectedEdge(null);
    try {
      const r = await fetch(`${BACKEND}/api/reason/diagnostics/retrieve`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          user_message: query,
          base_snapshot_id: pickedSnapshotId,
          neighbor_depth: neighborDepth,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      const d: DiagnosticsResult = await r.json();
      setResult(d);
      setActiveComponent(d.components[0]?.component_id || null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }, [query, pickedSnapshotId, neighborDepth]);

  // Build graph data filtered to active component + edge type filter
  const graphData = useMemo(() => {
    if (!result || !activeComponent) return { nodes: [] as GNode[], links: [] as GLink[] };
    const compNodes = result.subgraph.nodes.filter((n) => n.component_id === activeComponent);
    const compNodeIds = new Set(compNodes.map((n) => n.id));
    const nodes: GNode[] = compNodes.map((n) => ({
      id: n.id,
      label: n.predicate || n.id,
      is_retrieved: n.is_retrieved,
      essay_slug: n.essay_slug,
      modality: n.modality,
      predicate: n.predicate,
      natural: n.natural,
      score: n.score,
    }));
    const links: GLink[] = result.subgraph.edges
      .filter(
        (e) =>
          compNodeIds.has(e.from) && compNodeIds.has(e.to) && edgeFilter.has(e.type)
      )
      .map((e) => ({
        id: e.id,
        source: e.from,
        target: e.to,
        type: e.type,
        natural: e.natural,
        condition: e.condition,
      }));
    return { nodes, links };
  }, [result, activeComponent, edgeFilter]);

  const activeComp = useMemo(
    () => result?.components.find((c) => c.component_id === activeComponent),
    [result, activeComponent]
  );

  return (
    <div className="bg-black text-zinc-200 min-h-screen font-mono text-xs">
      <header className="px-4 py-2 border-b border-zinc-900 bg-zinc-950 flex items-center gap-3">
        <span className="text-emerald-400 font-bold text-sm">/diagnostics</span>
        <span className="text-zinc-600 text-[10px]">retrieval debugger · same pipeline as /reason-test, no LLM</span>
        <div className="flex-1" />
        {result && (
          <span className="text-zinc-500 text-[10px]">
            source: <span className="text-zinc-300">{result.graph_source}</span> ·
            corpus: <span className="text-zinc-300">{result.n_axioms_total}ax · {result.n_edges_total}e</span> ·
            in-play: <span className="text-emerald-300">{result.n_in_play_nodes}n · {result.n_in_play_edges}e</span>
          </span>
        )}
      </header>

      {error && (
        <div className="px-4 py-1.5 bg-red-950/60 border-b border-red-900 text-red-200 text-xs">{error}</div>
      )}

      {/* Query bar */}
      <div className="px-3 py-2 border-b border-zinc-900 bg-zinc-950 flex items-start gap-2">
        <select
          value={pickedSnapshotId ?? ""}
          onChange={(e) => setPickedSnapshotId(e.target.value || null)}
          className="bg-black border border-zinc-800 rounded px-2 py-1 text-[11px] text-zinc-200 w-72 shrink-0"
          title="Pin retrieval to a snapshot (mirrors /reason-test)"
        >
          <option value="">live graph</option>
          {snapshots.map((s) => (
            <option key={s.id} value={s.id}>
              ★ {s.name || s.label || s.id}{s.invariants?.n_axioms ? ` · ${s.invariants.n_axioms}ax` : ""}
            </option>
          ))}
        </select>
        <select
          value={neighborDepth}
          onChange={(e) => setNeighborDepth(Number(e.target.value))}
          className="bg-black border border-zinc-800 rounded px-2 py-1 text-[11px] text-zinc-200 w-32 shrink-0"
          title="How many hops out from each retrieved axiom to expand"
        >
          <option value={1}>1-hop neighbours</option>
          <option value={2}>2-hop neighbours</option>
          <option value={3}>3-hop neighbours</option>
        </select>
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run();
          }}
          placeholder="Ask the same question you'd ask in /reason-test. ⌘+Enter to run."
          className="flex-1 bg-black border border-zinc-800 rounded px-2 py-1 text-[12px] text-zinc-100 focus:outline-none focus:border-emerald-700 resize-y min-h-[40px]"
          rows={2}
        />
        <button
          onClick={run}
          disabled={submitting || !query.trim()}
          className="px-4 py-1.5 rounded bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 text-xs font-bold text-emerald-50 shrink-0"
        >
          {submitting ? "running…" : "run"}
        </button>
      </div>

      {/* Main split */}
      <div
        className="grid grid-cols-12 gap-2 p-2"
        style={{ height: "calc(100vh - 96px)" }}
      >
        {/* Left: retrieved axioms + retrieval debug + component picker */}
        <aside className="col-span-3 bg-zinc-950 border border-zinc-900 rounded-md flex flex-col overflow-hidden">
          {!result && (
            <div className="p-3 text-zinc-600 italic text-xs">
              run a query to see what the reasoner would receive.
            </div>
          )}

          {result && (
            <div className="overflow-y-auto p-2 flex flex-col gap-3">
              {/* Retrieval debug */}
              <section>
                <div className="text-[10px] uppercase tracking-wider text-zinc-500 mb-1">retrieval pipeline</div>
                <div className="bg-black/40 border border-zinc-800 rounded p-2 text-[11px] text-zinc-300 space-y-1">
                  <div>
                    <span className="text-zinc-500">query type: </span>
                    <span className="text-zinc-100">{result.retrieval_debug.query_type || "—"}</span>
                  </div>
                  {result.retrieval_debug.fallback_reason && (
                    <div>
                      <span className="text-zinc-500">fallback: </span>
                      <span className="text-amber-400">{result.retrieval_debug.fallback_reason}</span>
                    </div>
                  )}
                  {result.retrieval_debug.selected_concept_ids && result.retrieval_debug.selected_concept_ids.length > 0 && (
                    <div>
                      <span className="text-zinc-500">selected concepts:</span>{" "}
                      {result.retrieval_debug.selected_concept_ids.map((c) => (
                        <span key={c} className="text-emerald-300 mr-1">{c}</span>
                      ))}
                    </div>
                  )}
                  {result.retrieval_debug.bridge_concept_ids && result.retrieval_debug.bridge_concept_ids.length > 0 && (
                    <div>
                      <span className="text-zinc-500">bridge concepts:</span>{" "}
                      {result.retrieval_debug.bridge_concept_ids.map((c) => (
                        <span key={c} className="text-cyan-300 mr-1">{c}</span>
                      ))}
                    </div>
                  )}
                  {result.retrieval_debug.planner_rationale && (
                    <div className="text-zinc-400 italic mt-1">
                      {result.retrieval_debug.planner_rationale}
                    </div>
                  )}
                </div>
              </section>

              {/* Component picker */}
              <section>
                <div className="text-[10px] uppercase tracking-wider text-zinc-500 mb-1">
                  connected sub-clusters [{result.components.length}]
                </div>
                <div className="flex flex-col gap-1">
                  {result.components.map((c, i) => {
                    const active = activeComponent === c.component_id;
                    return (
                      <button
                        key={c.component_id}
                        onClick={() => { setActiveComponent(c.component_id); setSelectedNode(null); setSelectedEdge(null); }}
                        className={`text-left px-2 py-1 rounded border text-[11px] ${
                          active
                            ? "bg-emerald-950/40 border-emerald-700 text-emerald-200"
                            : "bg-black/40 border-zinc-800 text-zinc-300 hover:bg-zinc-900"
                        }`}
                      >
                        <div className="flex items-center gap-2">
                          <span className="font-bold">cluster {i + 1}</span>
                          <span className="text-zinc-500">{c.n_nodes}n</span>
                          <span className="ml-auto text-amber-400">{c.n_retrieved} retrieved</span>
                        </div>
                      </button>
                    );
                  })}
                  {result.components.length === 0 && (
                    <div className="text-zinc-600 italic text-[11px]">no components — retrieval returned nothing</div>
                  )}
                </div>
              </section>

              {/* Retrieved axioms in active component */}
              <section>
                <div className="text-[10px] uppercase tracking-wider text-zinc-500 mb-1">
                  retrieved axioms in this cluster [{activeComp?.retrieved_ids.length || 0}]
                </div>
                <div className="flex flex-col gap-1.5">
                  {(activeComp?.retrieved_ids || [])
                    .map((id) => result.retrieved_axioms.find((a) => a.id === id))
                    .filter((a): a is RetrievedAxiom => Boolean(a))
                    .sort((a, b) => (b.score || 0) - (a.score || 0))
                    .map((a) => {
                      const node = result.subgraph.nodes.find((n) => n.id === a.id) || null;
                      const isSel = selectedNode?.id === a.id;
                      return (
                        <button
                          key={a.id}
                          onClick={() => { setSelectedNode(node); setSelectedEdge(null); }}
                          className={`text-left px-2 py-1 rounded border text-[11px] ${
                            isSel
                              ? "bg-amber-950/40 border-amber-700 text-amber-100"
                              : "bg-black/40 border-zinc-800 text-zinc-300 hover:bg-zinc-900"
                          }`}
                          title={a.natural}
                        >
                          <div className="flex items-center gap-1">
                            <code className="text-emerald-400">{a.id.slice(0, 12)}</code>
                            <span className="ml-auto text-cyan-400">{(a.score || 0).toFixed(3)}</span>
                          </div>
                          <div className="text-zinc-200 mt-0.5">{a.predicate}</div>
                          <div className="text-zinc-500 text-[10px] truncate">{a.essay_slug}</div>
                        </button>
                      );
                    })}
                </div>
              </section>

              {/* Total retrieval (across all components) */}
              {result.components.length > 1 && (
                <section>
                  <div className="text-[10px] uppercase tracking-wider text-zinc-500 mb-1">
                    all retrieved axioms (across all clusters) [{result.retrieved_axioms.length}]
                  </div>
                  <div className="flex flex-col gap-1">
                    {result.retrieved_axioms
                      .slice()
                      .sort((a, b) => (b.score || 0) - (a.score || 0))
                      .map((a) => {
                        const inActive = a.component_id === activeComponent;
                        return (
                          <button
                            key={a.id}
                            onClick={() => {
                              setActiveComponent(a.component_id);
                              setSelectedNode(result.subgraph.nodes.find((n) => n.id === a.id) || null);
                              setSelectedEdge(null);
                            }}
                            className={`text-left px-2 py-0.5 rounded text-[10px] flex items-center gap-1 ${
                              inActive
                                ? "text-emerald-300"
                                : "text-zinc-400 hover:text-zinc-200"
                            }`}
                          >
                            <code className="text-zinc-500">{a.id.slice(0, 10)}</code>
                            <span className="truncate">{a.predicate}</span>
                            <span className="ml-auto text-cyan-500">{(a.score || 0).toFixed(2)}</span>
                          </button>
                        );
                      })}
                  </div>
                </section>
              )}
            </div>
          )}
        </aside>

        {/* Center: graph */}
        <main className="col-span-7 bg-zinc-950 border border-zinc-900 rounded-md relative overflow-hidden">
          <div className="absolute top-0 left-0 right-0 z-10 flex items-center gap-2 px-3 py-1.5 bg-zinc-950/85 border-b border-zinc-900 text-[10px]">
            <span className="text-zinc-500">{graphData.nodes.length}n · {graphData.links.length}e in cluster</span>
            <span className="ml-2 text-zinc-500">edges:</span>
            {Object.entries(EDGE_COLORS).map(([t, c]) => {
              const on = edgeFilter.has(t);
              return (
                <button
                  key={t}
                  onClick={() => setEdgeFilter((s) => {
                    const next = new Set(s);
                    if (next.has(t)) next.delete(t); else next.add(t);
                    return next;
                  })}
                  className={`px-1.5 py-0.5 rounded border ${on ? "border-zinc-700 bg-zinc-900" : "border-zinc-900 opacity-30"}`}
                  style={{ color: c }}
                >
                  <span className="inline-block w-2 h-2 rounded-full mr-1 align-middle" style={{ background: c }} />
                  {t}
                </button>
              );
            })}
            <button
              onClick={() => setShowAllLabels((v) => !v)}
              className={`ml-2 px-1.5 py-0.5 rounded border ${showAllLabels ? "border-emerald-700 bg-emerald-950/40 text-emerald-200" : "border-zinc-800 text-zinc-400"}`}
              title="By default only retrieved axioms show their predicate label. Toggle to label every node."
            >
              labels: {showAllLabels ? "all" : "retrieved only"}
            </button>
          </div>

          <div className="absolute inset-0 pt-7">
            {graphData.nodes.length === 0 ? (
              <div className="w-full h-full flex items-center justify-center text-zinc-600 text-xs italic">
                {result ? "(this cluster has no nodes — try a different one)" : "run a query to populate the graph"}
              </div>
            ) : (
              <GraphCanvas
                nodes={graphData.nodes}
                links={graphData.links}
                showAllLabels={showAllLabels}
                onSelectNode={(id) => {
                  const n = result?.subgraph.nodes.find((nn) => nn.id === id) || null;
                  setSelectedNode(n);
                  setSelectedEdge(null);
                }}
                onSelectLink={(id) => {
                  const e = result?.subgraph.edges.find((ee) => ee.id === id) || null;
                  setSelectedEdge(e);
                  setSelectedNode(null);
                }}
              />
            )}
          </div>
        </main>

        {/* Right: inspector */}
        <aside className="col-span-2 bg-zinc-950 border border-zinc-900 rounded-md flex flex-col overflow-hidden">
          <div className="px-3 py-1.5 border-b border-zinc-900 text-[10px] uppercase tracking-wider text-zinc-500">
            inspector
          </div>
          <div className="overflow-y-auto p-3 text-[11px]">
            {!selectedNode && !selectedEdge && (
              <div className="text-zinc-600 italic">click a node or edge to inspect.</div>
            )}
            {selectedNode && (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <code className="text-emerald-400">{selectedNode.id}</code>
                  {selectedNode.is_retrieved && (
                    <span className="px-1.5 py-0.5 rounded bg-amber-950/60 text-amber-300 border border-amber-800 text-[9px]">
                      RETRIEVED · score {selectedNode.score?.toFixed(3)}
                    </span>
                  )}
                </div>
                <div className="text-zinc-200 font-bold">{selectedNode.predicate}</div>
                <div className="text-zinc-300">{selectedNode.natural}</div>
                {selectedNode.verbatim && (
                  <div className="text-zinc-500 italic border-l-2 border-zinc-800 pl-2 text-[10.5px]">
                    “{selectedNode.verbatim}”
                  </div>
                )}
                <div className="text-[10px] text-zinc-500">
                  essay: <span className="text-zinc-300">{selectedNode.essay_slug}</span><br/>
                  modality: <span className="text-zinc-300">{selectedNode.modality}</span><br/>
                  scope: <span className="text-zinc-300">{selectedNode.scope}</span><br/>
                  strength: <span className="text-zinc-300">{selectedNode.strength}</span>
                </div>
              </div>
            )}
            {selectedEdge && (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <code className="text-zinc-500">{selectedEdge.id}</code>
                  <span
                    className="px-1.5 py-0.5 rounded text-[9px] border border-zinc-800"
                    style={{ color: EDGE_COLORS[selectedEdge.type] || "#fff" }}
                  >
                    {selectedEdge.type}
                  </span>
                </div>
                <div className="text-zinc-300">
                  <code className="text-emerald-400">{selectedEdge.from}</code>
                  <span className="text-zinc-500"> → </span>
                  <code className="text-emerald-400">{selectedEdge.to}</code>
                </div>
                {selectedEdge.natural && (
                  <div className="text-zinc-200">{selectedEdge.natural}</div>
                )}
                {selectedEdge.condition && (
                  <div className="text-amber-300 font-mono text-[10.5px] bg-amber-950/20 border border-amber-900/40 rounded p-1.5">
                    condition: {selectedEdge.condition}
                  </div>
                )}
                {selectedEdge.type === "overrides" && !selectedEdge.condition && (
                  <div className="text-amber-500 italic text-[10px]">
                    ⚠ override edge with no condition — strict gate cannot evaluate this
                  </div>
                )}
                <div className="text-[10px] text-zinc-500">
                  approved by: <span className="text-zinc-300">{selectedEdge.approved_by}</span>
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Graph canvas — separate so resize observer + force-graph2d isolate
// ---------------------------------------------------------------------------

function GraphCanvas({
  nodes,
  links,
  showAllLabels,
  onSelectNode,
  onSelectLink,
}: {
  nodes: GNode[];
  links: GLink[];
  showAllLabels: boolean;
  onSelectNode: (id: string) => void;
  onSelectLink: (id: string) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const fgRef = useRef<unknown>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });

  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current;
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Tighten layout when graph data changes — strong repulsion gives nicer
  // separation at the cost of slower settle (worth it for readability).
  useEffect(() => {
    const fg = fgRef.current as null | {
      d3Force: (k: string, fn: unknown) => unknown;
      zoomToFit: (ms: number, pad: number) => void;
    };
    if (!fg) return;
    type Force = { strength?: (n: number) => Force; distance?: (n: number) => Force };
    const charge = fg.d3Force("charge") as Force | null;
    if (charge?.strength) charge.strength(-180);
    const link = fg.d3Force("link") as Force | null;
    if (link?.distance) link.distance(60);
    setTimeout(() => fg.zoomToFit?.(700, 80), 800);
  }, [nodes, links]);

  // Memoize the dataset reference so force-graph doesn't re-init on every
  // unrelated render; React will only pass a new object when nodes/links
  // truly changed (we already memo'd them upstream).
  const data = useMemo(() => ({ nodes, links }), [nodes, links]);

  return (
    <div ref={containerRef} className="w-full h-full bg-black">
      <ForceGraph2D
        ref={fgRef as never}
        graphData={data}
        width={size.w}
        height={size.h}
        backgroundColor="#000000"
        nodeRelSize={5}
        cooldownTicks={120}
        d3VelocityDecay={0.4}
        nodeLabel={(n: GNode) =>
          `${n.predicate || n.id}\n${n.natural || ""}\n\nessay: ${n.essay_slug || "?"}\nmodality: ${n.modality || "?"}${n.is_retrieved ? `\nRETRIEVED · score ${(n.score || 0).toFixed(3)}` : ""}`
        }
        linkLabel={(l: GLink) =>
          `${l.type}: ${l.natural || ""}${l.condition ? `\ncondition: ${l.condition}` : ""}`
        }
        nodeCanvasObject={(node: GNode, ctx: CanvasRenderingContext2D, scale: number) => {
          const x = node.x ?? 0;
          const y = node.y ?? 0;
          const r = node.is_retrieved ? 7 : 4;

          // Outer ring for retrieved seeds
          if (node.is_retrieved) {
            ctx.beginPath();
            ctx.arc(x, y, r + 3, 0, 2 * Math.PI);
            ctx.strokeStyle = "#facc15";
            ctx.lineWidth = 2 / scale;
            ctx.stroke();
          }

          // Body
          ctx.beginPath();
          ctx.arc(x, y, r, 0, 2 * Math.PI);
          ctx.fillStyle = node.is_retrieved
            ? "#fbbf24"
            : node.modality === "prescribed" || node.modality === "strict" || node.modality === "must" || node.modality === "should"
              ? "#a855f7"
              : "#475569";
          ctx.fill();

          // Label — only on retrieved seeds (or all if toggled)
          const drawLabel = node.is_retrieved || showAllLabels;
          if (drawLabel && scale > 0.6) {
            const label = (node.predicate || node.id).replace(/_/g, " ");
            const trimmed = label.length > 38 ? label.slice(0, 38) + "…" : label;
            ctx.font = `${node.is_retrieved ? "bold " : ""}${10 / scale}px ui-monospace, monospace`;
            ctx.textAlign = "center";
            ctx.textBaseline = "top";
            ctx.fillStyle = node.is_retrieved ? "#fde68a" : "#71717a";
            // background pill for legibility
            const w = ctx.measureText(trimmed).width;
            ctx.fillStyle = "rgba(0,0,0,0.65)";
            ctx.fillRect(x - w / 2 - 2, y + r + 2, w + 4, 12 / scale);
            ctx.fillStyle = node.is_retrieved ? "#fde68a" : "#a1a1aa";
            ctx.fillText(trimmed, x, y + r + 3);
          }
        }}
        linkColor={(l: GLink) => EDGE_COLORS[l.type] || "#52525b"}
        linkWidth={1.2}
        linkDirectionalArrowLength={4}
        linkDirectionalArrowRelPos={0.92}
        onNodeClick={(n: GNode) => onSelectNode(n.id)}
        onLinkClick={(l: GLink) => onSelectLink(l.id)}
      />
    </div>
  );
}
