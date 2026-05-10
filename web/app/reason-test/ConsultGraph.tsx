"use client";

/**
 * Consultation graph: extends the base force-graph view with a
 * "focus mode" the reasoner drives.
 *
 *   * `focusedAxiomIds` get a thick gold ring + a brief pulse when added.
 *   * `focusedEdgeIds` get a thick gold stroke for the same window.
 *   * Theorems (T_xxx) appear as PURPLE diamond nodes; their premise
 *     links are dashed and animated. Premise links go FROM each premise
 *     TO the theorem so the chain reads bottom-up.
 *   * Hovering a theorem shows its rule, premises, and reasoning. Click
 *     to open the deduction modal in the parent.
 *
 * The component is intentionally "controlled" — `focusedAxiomIds` and
 * `focusedEdgeIds` are props; the page owns the lifetime/decay of focus.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import dynamic from "next/dynamic";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const ForceGraph2D = dynamic(
  () => import("react-force-graph-2d").then((m) => m.default),
  { ssr: false }
) as unknown as React.ComponentType<any>;

export type Axiom = {
  id: string;
  predicate: string;
  natural: string;
  verbatim: string;
  essay_slug: string;
  paragraph_idx: number;
  strength: string;
  modality: string;
  scope: string;
  status: string;
};

export type Edge = {
  id: string;
  type: string;
  from_axiom_id: string;
  to_axiom_id: string;
  natural: string;
};

export type Theorem = {
  id: string;
  natural: string;
  rule_id: string;
  strength: string;
  reasoning: string;
  status: string;
  premises: { kind: "axiom" | "theorem" | "fact"; id?: string; text?: string }[];
};

const EDGE_COLORS: Record<string, string> = {
  implies:     "#22d3ee",
  refines:     "#c084fc",
  overrides:   "#f59e0b",
  contradicts: "#ef4444",
  supports:    "#52525b",
  equivalent:  "#10b981",
  premise:     "#a855f7",
};

const STRENGTH_COLORS: Record<string, string> = {
  "near-universal": "#a855f7",
  "strong":         "#10b981",
  "usual":          "#06b6d4",
  "sometimes":      "#f59e0b",
  "rare":           "#71717a",
};

const FOCUS_RING = "#facc15"; // amber/gold

type GraphNode = {
  id: string;
  kind: "axiom" | "theorem";
  label: string;
  natural: string;
  predicate: string;
  strength: string;
  essay_slug: string;
  rule_id?: string;
  reasoning?: string;
  retracted?: boolean;
  // mutable fields force-graph attaches at runtime
  x?: number;
  y?: number;
  __degree?: number;
};

type GraphLink = {
  source: string;
  target: string;
  id: string;
  type: string;          // edge type OR "premise"
  natural: string;
  dashed?: boolean;
  premise?: boolean;
};

export default function ConsultGraph({
  axioms, edges, theorems,
  focusedAxiomIds, focusedEdgeIds, focusedTheoremIds,
  onSelectNode,
}: {
  axioms: Axiom[];
  edges: Edge[];
  theorems: Theorem[];
  focusedAxiomIds: Set<string>;
  focusedEdgeIds: Set<string>;
  focusedTheoremIds: Set<string>;
  onSelectNode: (n: { kind: "axiom" | "theorem"; id: string }) => void;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const fgRef = useRef<unknown>(null);
  const [size, setSize] = useState({ w: 800, h: 600 });
  const [hovered, setHovered] = useState<GraphNode | null>(null);
  // Filter chips: edge types + a "show theorems" toggle.
  const [edgeTypes, setEdgeTypes] = useState<Set<string>>(
    () => new Set(Object.keys(EDGE_COLORS).filter((k) => k !== "premise")),
  );
  const [showTheorems, setShowTheorems] = useState(true);
  const [pulseTick, setPulseTick] = useState(0);

  // Resize observer keeps the canvas filling its container.
  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current;
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Pulse animation: bump a tick every 80ms while focus is active so
  // the renderer can draw a sine ring radius. Cheap; only animates
  // when there's something to highlight.
  useEffect(() => {
    if (focusedAxiomIds.size === 0 && focusedTheoremIds.size === 0 && focusedEdgeIds.size === 0) {
      return;
    }
    const t = setInterval(() => setPulseTick((p) => (p + 1) % 1000), 80);
    return () => clearInterval(t);
  }, [focusedAxiomIds, focusedEdgeIds, focusedTheoremIds]);

  const graphData = useMemo(() => {
    const passingEdges = edges.filter((e) => edgeTypes.has(e.type));
    const degree = new Map<string, number>();
    for (const e of passingEdges) {
      degree.set(e.from_axiom_id, (degree.get(e.from_axiom_id) || 0) + 1);
      degree.set(e.to_axiom_id, (degree.get(e.to_axiom_id) || 0) + 1);
    }
    const axiomNodes: GraphNode[] = axioms.map((a) => ({
      id: a.id,
      kind: "axiom" as const,
      label: a.predicate,
      natural: a.natural,
      predicate: a.predicate,
      strength: a.strength,
      essay_slug: a.essay_slug,
      __degree: degree.get(a.id) || 0,
    }));
    const theoremNodes: GraphNode[] = showTheorems
      ? theorems
          .filter((t) => t.status !== "retracted")
          .map((t) => ({
            id: t.id,
            kind: "theorem" as const,
            label: `theorem · ${t.rule_id}`,
            natural: t.natural,
            predicate: `T · ${t.rule_id}`,
            strength: t.strength,
            essay_slug: "(derived)",
            rule_id: t.rule_id,
            reasoning: t.reasoning,
            retracted: t.status === "retracted",
          }))
      : [];

    const allNodes = [...axiomNodes, ...theoremNodes];
    const nodeIds = new Set(allNodes.map((n) => n.id));

    const baseLinks: GraphLink[] = passingEdges
      .filter((e) => nodeIds.has(e.from_axiom_id) && nodeIds.has(e.to_axiom_id))
      .map((e) => ({
        source: e.from_axiom_id,
        target: e.to_axiom_id,
        id: e.id,
        type: e.type,
        natural: e.natural,
      }));

    const premiseLinks: GraphLink[] = [];
    if (showTheorems) {
      for (const t of theorems) {
        if (t.status === "retracted") continue;
        for (const p of t.premises || []) {
          if (!p.id) continue;
          if (!nodeIds.has(p.id) || !nodeIds.has(t.id)) continue;
          premiseLinks.push({
            source: p.id,
            target: t.id,
            id: `prem_${t.id}_${p.id}`,
            type: "premise",
            natural: `premise of ${t.id}`,
            dashed: true,
            premise: true,
          });
        }
      }
    }

    return { nodes: allNodes, links: [...baseLinks, ...premiseLinks] };
  }, [axioms, edges, theorems, showTheorems, edgeTypes]);

  const toggleEdgeType = (t: string) => setEdgeTypes((s) => {
    const next = new Set(s);
    if (next.has(t)) next.delete(t); else next.add(t);
    return next;
  });

  const isFocusedNode = (n: GraphNode) => {
    if (n.kind === "axiom") return focusedAxiomIds.has(n.id);
    return focusedTheoremIds.has(n.id);
  };

  return (
    <div ref={containerRef} className="w-full h-full relative bg-black rounded-md overflow-hidden border border-zinc-800">
      {/* Top control strip */}
      <div className="absolute top-0 left-0 right-0 z-10 flex items-center gap-2 px-3 py-1.5 bg-zinc-950/85 border-b border-zinc-900 text-[10px]">
        <span className="text-zinc-500">{graphData.nodes.length}n · {graphData.links.length}e</span>
        <span className="ml-2 text-zinc-500">edges:</span>
        {Object.entries(EDGE_COLORS).filter(([t]) => t !== "premise").map(([t, c]) => {
          const on = edgeTypes.has(t);
          return (
            <button
              key={t}
              onClick={() => toggleEdgeType(t)}
              className={`px-1.5 py-0.5 rounded border ${on ? "border-zinc-700 bg-zinc-900" : "border-zinc-900 bg-transparent opacity-30"}`}
              style={{ color: c }}
            >
              <span className="inline-block w-2 h-2 rounded-full mr-1 align-middle" style={{ background: c }} />
              {t}
            </button>
          );
        })}
        <button
          onClick={() => setShowTheorems((v) => !v)}
          className={`ml-1 px-1.5 py-0.5 rounded border ${showTheorems ? "border-purple-700 bg-purple-950/40 text-purple-200" : "border-zinc-900 bg-transparent text-zinc-500 opacity-60"}`}
        >
          ◆ theorems
        </button>
        <button
          onClick={() => {
            const fg = fgRef.current as null | { zoomToFit: (ms: number, pad: number) => void };
            fg?.zoomToFit?.(400, 60);
          }}
          className="ml-auto px-2 py-0.5 rounded text-[10px] bg-zinc-900 hover:bg-zinc-800 text-zinc-300"
        >
          fit
        </button>
        {(focusedAxiomIds.size + focusedTheoremIds.size) > 0 && (
          <span className="px-2 py-0.5 rounded bg-amber-950/50 text-amber-300 border border-amber-700">
            focus on {focusedAxiomIds.size + focusedTheoremIds.size}
          </span>
        )}
      </div>

      <div className="absolute inset-0 pt-7">
        {graphData.nodes.length === 0 ? (
          <div className="w-full h-full flex items-center justify-center text-zinc-600 text-xs italic">
            (no axioms in graph)
          </div>
        ) : (
          <ForceGraph2D
            ref={fgRef as never}
            graphData={graphData}
            width={size.w}
            height={size.h - 28}
            backgroundColor="#000000"
            nodeRelSize={6}
            nodeLabel={(n: GraphNode) =>
              n.kind === "theorem"
                ? `Theorem (${n.rule_id})\n${n.natural}\n\n${n.reasoning || ""}`
                : `${n.predicate}\n${n.natural}`
            }
            linkLabel={(l: GraphLink) => l.premise ? "premise" : `${l.type}: ${l.natural}`}
            nodeCanvasObject={(node: GraphNode, ctx: CanvasRenderingContext2D, scale: number) => {
              const x = (node.x ?? 0); const y = (node.y ?? 0);
              const focus = isFocusedNode(node);

              if (node.kind === "theorem") {
                // Diamond
                const r = 7 + Math.min(5, (node.__degree || 0));
                ctx.save();
                ctx.translate(x, y);
                ctx.rotate(Math.PI / 4);
                ctx.fillStyle = "#a855f7"; // purple
                ctx.fillRect(-r, -r, 2 * r, 2 * r);
                ctx.strokeStyle = focus ? FOCUS_RING : "#ffffff66";
                ctx.lineWidth = (focus ? 2.5 : 1.2) / scale;
                ctx.strokeRect(-r, -r, 2 * r, 2 * r);
                ctx.restore();
                if (focus) {
                  // pulsing ring outside the diamond
                  const pulse = 1 + 0.25 * Math.sin(pulseTick * 0.4);
                  ctx.beginPath();
                  ctx.arc(x, y, r * 1.7 * pulse, 0, Math.PI * 2);
                  ctx.strokeStyle = FOCUS_RING + "AA";
                  ctx.lineWidth = 1.5 / scale;
                  ctx.stroke();
                }
                if (scale > 0.9) {
                  const fontSize = Math.max(8, 11 / scale);
                  ctx.font = `${fontSize}px ui-monospace, monospace`;
                  ctx.fillStyle = "#e9d5ff";
                  ctx.textAlign = "center";
                  ctx.textBaseline = "top";
                  ctx.fillText(`${node.rule_id}`, x, y + r + 3);
                }
              } else {
                const r = 5 + Math.min(8, (node.__degree || 0));
                ctx.beginPath();
                ctx.arc(x, y, r, 0, Math.PI * 2);
                ctx.fillStyle = STRENGTH_COLORS[node.strength] || "#71717a";
                ctx.fill();
                ctx.strokeStyle = focus ? FOCUS_RING : "#ffffff44";
                ctx.lineWidth = (focus ? 2.5 : 1) / scale;
                ctx.stroke();
                if (focus) {
                  const pulse = 1 + 0.25 * Math.sin(pulseTick * 0.4);
                  ctx.beginPath();
                  ctx.arc(x, y, r * 1.9 * pulse, 0, Math.PI * 2);
                  ctx.strokeStyle = FOCUS_RING + "AA";
                  ctx.lineWidth = 1.5 / scale;
                  ctx.stroke();
                }
                if (scale > 1.0) {
                  const fontSize = Math.max(8, 12 / scale);
                  ctx.font = `${fontSize}px ui-monospace, monospace`;
                  ctx.fillStyle = "#e4e4e7";
                  ctx.textAlign = "center";
                  ctx.textBaseline = "top";
                  const lbl = node.predicate.length > 26 ? node.predicate.slice(0, 23) + "…" : node.predicate;
                  ctx.fillText(lbl, x, y + r + 2);
                }
              }
            }}
            nodePointerAreaPaint={(node: GraphNode, color: string, ctx: CanvasRenderingContext2D) => {
              const x = (node.x ?? 0); const y = (node.y ?? 0);
              const r = (node.kind === "theorem" ? 9 : 5 + Math.min(8, node.__degree || 0)) * 2 + 6;
              ctx.fillStyle = color;
              ctx.beginPath();
              ctx.arc(x, y, r, 0, Math.PI * 2);
              ctx.fill();
            }}
            linkColor={(l: GraphLink) => {
              const focus = focusedEdgeIds.has(l.id);
              if (focus) return FOCUS_RING;
              return EDGE_COLORS[l.type] || "#52525b";
            }}
            linkWidth={(l: GraphLink) => {
              const focus = focusedEdgeIds.has(l.id);
              if (focus) return 2.5;
              if (l.premise) return 1.2;
              if (l.type === "contradicts" || l.type === "overrides") return 1.6;
              return 1.0;
            }}
            linkLineDash={(l: GraphLink) => (l.dashed ? [4, 3] : undefined)}
            linkDirectionalArrowLength={5}
            linkDirectionalArrowRelPos={0.96}
            linkDirectionalParticles={(l: GraphLink) => l.premise ? 2 : 0}
            linkDirectionalParticleSpeed={0.006}
            linkDirectionalParticleColor={() => "#c4b5fd"}
            d3AlphaDecay={0.025}
            d3VelocityDecay={0.4}
            cooldownTicks={150}
            warmupTicks={40}
            onNodeHover={(n: GraphNode | null) => setHovered(n)}
            onNodeClick={(n: GraphNode) => onSelectNode({ kind: n.kind, id: n.id })}
            onEngineStop={() => {
              const fg = fgRef.current as null | { zoomToFit: (ms: number, pad: number) => void };
              fg?.zoomToFit?.(400, 60);
            }}
          />
        )}

        {hovered && (
          <div className="absolute top-2 left-2 max-w-sm bg-zinc-900/95 border border-zinc-700 rounded p-2.5 text-[11px] shadow-lg">
            <div className="flex items-center gap-2 mb-1">
              <code className={hovered.kind === "theorem" ? "text-purple-300" : "text-zinc-400"}>{hovered.id}</code>
              <span
                className="px-1.5 py-0.5 rounded text-[10px]"
                style={{ background: STRENGTH_COLORS[hovered.strength] + "33", color: STRENGTH_COLORS[hovered.strength] }}
              >
                {hovered.strength}
              </span>
              {hovered.kind === "theorem"
                ? <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-900/60 text-purple-200">theorem · {hovered.rule_id}</span>
                : <code className="text-emerald-400">{hovered.predicate}</code>}
            </div>
            <div className="text-zinc-100 mb-1">{hovered.natural}</div>
            {hovered.kind === "theorem" && hovered.reasoning && (
              <div className="text-zinc-400 italic text-[10px]">{hovered.reasoning}</div>
            )}
            {hovered.kind === "axiom" && (
              <div className="text-zinc-500 text-[10px]">from {hovered.essay_slug}</div>
            )}
            <div className="text-amber-300 text-[10px] mt-1.5 font-bold">→ click for details</div>
          </div>
        )}
      </div>
    </div>
  );
}
