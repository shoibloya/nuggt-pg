"use client";

/**
 * Interactive force-directed visualization of the axiom graph.
 *
 * Uses `react-force-graph-2d` (canvas-based, ~60fps for hundreds of
 * nodes). Loaded via dynamic import in the consumer so it never runs
 * during SSR — the underlying force-graph library reaches for `window`
 * at module init.
 *
 * UX:
 *   - Drag any node to reposition; the rest of the graph re-settles.
 *   - Scroll to zoom, drag the background to pan.
 *   - Hover a node → tooltip with predicate + natural language.
 *   - Click a node → callback to open the audit-trail modal.
 *   - Edge color encodes its type; node color encodes axiom strength.
 *   - Legend at the top, filter chips below it, fullscreen by default.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";

// react-force-graph-2d touches `window` at import time → must be
// client-only. The wrapping `dynamic(..., {ssr:false})` in the page
// already handles this for THIS file, but we still ssr:false the
// underlying chart to be doubly safe and to keep dev-mode HMR happy.
//
// `dynamic()` erases the package's per-callback generics, so we cast
// to a permissive component type. Runtime contract is preserved by
// our own `GraphNode` / `GraphLink` shapes; the cast just stops TS
// from synthesizing `NodeObject` / `LinkObject` defaults that don't
// know about our extra fields.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const ForceGraph2D = dynamic(
  () => import("react-force-graph-2d").then((m) => m.default),
  { ssr: false }
) as unknown as React.ComponentType<any>;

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
};

const EDGE_COLORS: Record<string, string> = {
  implies:     "#22d3ee",  // cyan
  refines:     "#c084fc",  // violet
  overrides:   "#f59e0b",  // amber
  contradicts: "#ef4444",  // red
  supports:    "#71717a",  // zinc
  equivalent:  "#10b981",  // emerald
};

const STRENGTH_COLORS: Record<string, string> = {
  "near-universal": "#a855f7",
  "strong":         "#10b981",
  "usual":          "#06b6d4",
  "sometimes":      "#f59e0b",
  "rare":           "#71717a",
};

type GraphNode = {
  id: string;
  label: string;
  natural: string;
  predicate: string;
  strength: string;
  approved_by: string | null;
  essay_slug: string;
  // mutable fields force-graph attaches at runtime
  x?: number;
  y?: number;
  __degree?: number;
};

type GraphLink = {
  source: string;
  target: string;
  type: string;
  natural: string;
  id: string;
};

type Filter = {
  edgeTypes: Set<string>;
  strengths: Set<string>;
  hideOrphans: boolean;
};

const DEFAULT_FILTER: Filter = {
  edgeTypes: new Set(Object.keys(EDGE_COLORS)),
  strengths: new Set(Object.keys(STRENGTH_COLORS)),
  hideOrphans: false,
};

export default function GraphCanvas({
  axioms, edges, onClose, onSelectAxiom,
}: {
  axioms: Axiom[];
  edges: Edge[];
  onClose: () => void;
  onSelectAxiom: (a: Axiom) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const fgRef = useRef<unknown>(null);
  const [size, setSize] = useState({ w: 1200, h: 800 });
  const [filter, setFilter] = useState<Filter>(DEFAULT_FILTER);
  const [hovered, setHovered] = useState<GraphNode | null>(null);
  // Stick the tooltip to the screen when the user is hovering over IT
  // (not just the node). Without this the tooltip disappears the moment
  // the mouse crosses off the node, even if the user is heading for
  // the tooltip — making the "click here" affordance unreachable.
  const [tooltipHovered, setTooltipHovered] = useState(false);
  const [pinned, setPinned] = useState<GraphNode | null>(null);

  // Resize observer keeps the canvas filling whatever space the modal gives it.
  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current;
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Build the graph payload. Filter applies BEFORE we hand off to the
  // force engine so dropped nodes never enter the simulation cost.
  const { graphData, axiomById } = useMemo(() => {
    const byId = new Map<string, Axiom>(axioms.map((a) => [a.id, a]));
    const passingEdges = edges.filter((e) =>
      filter.edgeTypes.has(e.type) &&
      byId.has(e.from_axiom_id) && byId.has(e.to_axiom_id)
    );
    const degree = new Map<string, number>();
    for (const e of passingEdges) {
      degree.set(e.from_axiom_id, (degree.get(e.from_axiom_id) || 0) + 1);
      degree.set(e.to_axiom_id, (degree.get(e.to_axiom_id) || 0) + 1);
    }
    const nodes: GraphNode[] = axioms
      .filter((a) => filter.strengths.has(a.strength))
      .filter((a) => !filter.hideOrphans || (degree.get(a.id) || 0) > 0)
      .map((a) => ({
        id: a.id,
        label: a.predicate,
        natural: a.natural,
        predicate: a.predicate,
        strength: a.strength,
        approved_by: a.approved_by,
        essay_slug: a.essay_slug,
        __degree: degree.get(a.id) || 0,
      }));
    const nodeIds = new Set(nodes.map((n) => n.id));
    const links: GraphLink[] = passingEdges
      .filter((e) => nodeIds.has(e.from_axiom_id) && nodeIds.has(e.to_axiom_id))
      .map((e) => ({
        source: e.from_axiom_id,
        target: e.to_axiom_id,
        type: e.type,
        natural: e.natural,
        id: e.id,
      }));
    return { graphData: { nodes, links }, axiomById: byId };
  }, [axioms, edges, filter]);

  const toggleEdgeType = (t: string) => setFilter((f) => {
    const next = new Set(f.edgeTypes);
    if (next.has(t)) next.delete(t); else next.add(t);
    return { ...f, edgeTypes: next };
  });
  const toggleStrength = (s: string) => setFilter((f) => {
    const next = new Set(f.strengths);
    if (next.has(s)) next.delete(s); else next.add(s);
    return { ...f, strengths: next };
  });

  return (
    <div className="fixed inset-0 z-50 bg-black/95 flex flex-col">
      {/* Header */}
      <div className="flex items-center gap-3 px-4 py-2 border-b border-zinc-900 bg-zinc-950">
        <span className="text-emerald-400 font-bold text-sm">graph</span>
        <span className="text-zinc-500 text-xs">
          {graphData.nodes.length} nodes · {graphData.links.length} edges visible
          {(graphData.nodes.length !== axioms.length || graphData.links.length !== edges.length) &&
            ` (of ${axioms.length}/${edges.length})`}
        </span>

        <div className="flex-1" />

        {/* Edge-type legend / filter chips */}
        <div className="flex items-center gap-1.5 text-[10px]">
          <span className="text-zinc-500">edges:</span>
          {Object.entries(EDGE_COLORS).map(([t, c]) => {
            const on = filter.edgeTypes.has(t);
            return (
              <button
                key={t}
                onClick={() => toggleEdgeType(t)}
                className={`px-1.5 py-0.5 rounded border transition-opacity ${
                  on ? "border-zinc-700 bg-zinc-900" : "border-zinc-900 bg-transparent opacity-30"
                }`}
                style={{ color: c }}
                title={`Toggle ${t} edges`}
              >
                <span className="inline-block w-2 h-2 rounded-full mr-1 align-middle" style={{ background: c }} />
                {t}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5 text-[10px] ml-3">
          <span className="text-zinc-500">strength:</span>
          {Object.entries(STRENGTH_COLORS).map(([s, c]) => {
            const on = filter.strengths.has(s);
            return (
              <button
                key={s}
                onClick={() => toggleStrength(s)}
                className={`px-1.5 py-0.5 rounded border transition-opacity ${
                  on ? "border-zinc-700 bg-zinc-900" : "border-zinc-900 bg-transparent opacity-30"
                }`}
                style={{ color: c }}
              >
                <span className="inline-block w-2 h-2 rounded-full mr-1 align-middle" style={{ background: c }} />
                {s}
              </button>
            );
          })}
        </div>

        <button
          onClick={() => setFilter((f) => ({ ...f, hideOrphans: !f.hideOrphans }))}
          className={`px-2 py-0.5 rounded text-[10px] border ${
            filter.hideOrphans
              ? "border-emerald-700 bg-emerald-950/40 text-emerald-300"
              : "border-zinc-800 bg-zinc-900 text-zinc-400"
          }`}
          title="Hide nodes with no edges"
        >
          hide orphans
        </button>

        <button
          onClick={() => {
            const fg = fgRef.current as null | { zoomToFit: (ms: number, pad: number) => void };
            fg?.zoomToFit?.(400, 60);
          }}
          className="px-2 py-1 rounded text-[10px] bg-zinc-900 hover:bg-zinc-800 text-zinc-300"
        >
          fit
        </button>

        <button
          onClick={onClose}
          className="ml-2 px-2 py-1 rounded text-xs bg-zinc-800 hover:bg-zinc-700 text-zinc-100"
        >
          close ✕
        </button>
      </div>

      {/* Canvas */}
      <div ref={containerRef} className="flex-1 relative overflow-hidden">
        {graphData.nodes.length === 0 ? (
          <div className="absolute inset-0 flex items-center justify-center text-zinc-600 text-sm italic">
            (no nodes match the current filters)
          </div>
        ) : (
          <ForceGraph2D
            ref={fgRef as never}
            graphData={graphData}
            width={size.w}
            height={size.h}
            backgroundColor="#000000"
            nodeRelSize={6}
            nodeLabel={(n: GraphNode) => `${n.predicate}\n${n.natural}`}
            linkLabel={(l: GraphLink) => `${l.type}: ${l.natural}`}
            // Custom node renderer: filled circle sized by degree, with
            // the predicate name beneath at higher zoom levels.
            nodeCanvasObject={(node: GraphNode, ctx: CanvasRenderingContext2D, scale: number) => {
              const x = (node.x ?? 0); const y = (node.y ?? 0);
              const r = 5 + Math.min(8, (node.__degree || 0));
              ctx.beginPath();
              ctx.arc(x, y, r, 0, Math.PI * 2);
              ctx.fillStyle = STRENGTH_COLORS[node.strength] || "#71717a";
              ctx.fill();
              if (node.approved_by === "auto") {
                ctx.strokeStyle = "#f59e0b";  // amber ring = auto-applied
                ctx.lineWidth = 1.5 / scale;
                ctx.stroke();
              } else {
                ctx.strokeStyle = "#ffffff44";
                ctx.lineWidth = 1 / scale;
                ctx.stroke();
              }
              if (scale > 1.0) {
                const fontSize = Math.max(8, 12 / scale);
                ctx.font = `${fontSize}px ui-monospace, monospace`;
                ctx.fillStyle = "#e4e4e7";
                ctx.textAlign = "center";
                ctx.textBaseline = "top";
                const label = node.predicate.length > 28
                  ? node.predicate.slice(0, 25) + "…"
                  : node.predicate;
                ctx.fillText(label, x, y + r + 2);
              }
            }}
            nodePointerAreaPaint={(node: GraphNode, color: string, ctx: CanvasRenderingContext2D) => {
              const x = (node.x ?? 0); const y = (node.y ?? 0);
              // Generous click area — twice the visible radius plus a fixed
              // pad — so the user doesn't have to pixel-aim. The visible
              // node circle stays small; only the hit-test area grows.
              const r = (5 + Math.min(8, (node.__degree || 0))) * 2 + 6;
              ctx.fillStyle = color;
              ctx.beginPath();
              ctx.arc(x, y, r, 0, Math.PI * 2);
              ctx.fill();
            }}
            linkColor={(l: GraphLink) => EDGE_COLORS[l.type] || "#52525b"}
            linkWidth={(l: GraphLink) => l.type === "contradicts" ? 1.6 : 1.0}
            linkDirectionalArrowLength={6}
            linkDirectionalArrowRelPos={0.96}
            linkDirectionalParticles={(l: GraphLink) => l.type === "contradicts" ? 0 : 0}
            // Force tuning so the layout stays readable at hundreds of
            // nodes without flying apart.
            d3AlphaDecay={0.02}
            d3VelocityDecay={0.35}
            cooldownTicks={200}
            warmupTicks={50}
            onNodeHover={(n: GraphNode | null) => setHovered(n)}
            onNodeClick={(n: GraphNode) => {
              // Pin the tooltip on click so the user can study the node
              // without keeping the mouse perfectly steady. A second
              // click on the same node opens the audit trail; clicking
              // a different node re-pins to that one.
              if (pinned?.id === n.id) {
                const ax = axiomById.get(n.id);
                if (ax) onSelectAxiom(ax);
              } else {
                setPinned(n);
              }
            }}
            onBackgroundClick={() => setPinned(null)}
            onEngineStop={() => {
              const fg = fgRef.current as null | { zoomToFit: (ms: number, pad: number) => void };
              fg?.zoomToFit?.(400, 60);
            }}
          />
        )}

        {/* Floating panel — visible while hovering a node, while
            hovering the panel itself (so the user can move the mouse
            from the node onto the panel without losing it), or while
            a node is pinned by click. The panel itself is clickable
            and opens the audit trail; the underlying node also opens
            the audit trail on second click. */}
        {(() => {
          const target = pinned || (hovered ?? null);
          const visible = !!target && (!!hovered || tooltipHovered || !!pinned);
          if (!target || !visible) return null;
          return (
            <div
              className="absolute top-3 left-3 max-w-md bg-zinc-900/95 border border-zinc-700 rounded p-3 shadow-lg text-[11px] cursor-pointer hover:border-emerald-700"
              onMouseEnter={() => setTooltipHovered(true)}
              onMouseLeave={() => setTooltipHovered(false)}
              onClick={(e) => {
                e.stopPropagation();
                const ax = axiomById.get(target.id);
                if (ax) onSelectAxiom(ax);
              }}
            >
              <div className="flex items-center gap-2 mb-1">
                <code className="text-zinc-400">{target.id}</code>
                <span
                  className="px-1.5 py-0.5 rounded text-[10px]"
                  style={{ background: STRENGTH_COLORS[target.strength] + "33", color: STRENGTH_COLORS[target.strength] }}
                >
                  {target.strength}
                </span>
                <code className="text-emerald-400">{target.predicate}</code>
                {pinned && (
                  <span className="ml-auto text-[9px] px-1 py-0.5 rounded bg-emerald-900 text-emerald-200">
                    pinned · click bg to unpin
                  </span>
                )}
              </div>
              <div className="text-zinc-100 mb-1">{target.natural}</div>
              <div className="text-zinc-500 text-[10px]">
                from {target.essay_slug} · {(target.__degree || 0)} edge{(target.__degree || 0) === 1 ? "" : "s"}
                {target.approved_by === "auto" && (
                  <span className="ml-1 text-amber-300">· auto-applied</span>
                )}
              </div>
              <div className="text-emerald-400 text-[10px] mt-1.5 font-bold">
                → click here for full audit trail
              </div>
            </div>
          );
        })()}
      </div>

      {/* Footer hint */}
      <div className="px-4 py-1 border-t border-zinc-900 bg-zinc-950 text-[10px] text-zinc-600 flex items-center gap-3">
        <span>
          drag node to move · scroll to zoom · drag bg to pan ·
          click node to <span className="text-emerald-400">pin</span> →
          click pinned node <span className="text-emerald-400">again</span> or click panel to open audit trail
        </span>
        <span className="ml-auto">ring: <span className="text-amber-400">amber</span> = auto · <span className="text-zinc-300">white</span> = curator</span>
      </div>
    </div>
  );
}
