"""SYNTHESIZER agent — multi-axiom cluster-level edge proposer.

Phase 6 of AGENT_SYSTEM_DESIGN.md. The Synthesizer is the
"wide-field lens" complement to the Linker's per-axiom microscope:
it sees an entire CLUSTER of related axioms in one prompt and can
propose edges that the per-axiom Linker missed because individual
pairs looked weak in isolation.

CLUSTER GENERATION (in code, no LLM):
  We support two cluster sources:
    1. predicate_cluster(predicate)   — all axioms sharing the same
       predicate, plus near-predicate matches by token overlap. Catches
       equivalence groups and refinement chains.
    2. semantic_cluster(seed_axiom)   — semantic neighbours of a seed
       axiom across multiple essays. Catches dual-cluster patterns and
       cross-essay multi-step chains.
  Each cluster is capped at ~12 axioms (above that the LLM's
  attention degrades and we get noise edges).

WHAT THE SYNTHESIZER WILL NOT DO:
  * Will not extract new axioms.
  * Will not propose edges referencing axioms outside the cluster.
  * Will not duplicate edges that already exist between cluster
    members (we surface those in the prompt as "EXISTING EDGES" so
    the LLM can avoid them).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from ..reason import db as reason_db
from . import coordinator as coord
from . import db as adb
from . import llm as agent_llm
from . import prompts
from . import toolkit as tk


_AGENT_ROLE = "synthesizer"

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_LOOSE_JSON = re.compile(r"\{[\s\S]*\}")


def _extract_json(text: str) -> dict | None:
    m = _JSON_BLOCK.search(text)
    raw = m.group(1) if m else None
    if raw is None:
        m2 = _LOOSE_JSON.search(text)
        raw = m2.group(0) if m2 else None
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except Exception:
        try:
            return json.loads(raw.rsplit("}", 1)[0] + "}")
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Cluster generators
# ---------------------------------------------------------------------------

def predicate_cluster(predicate: str, *, cap: int = 12) -> list[dict]:
    """All axioms sharing this predicate (and near-predicate matches),
    capped at `cap`. Sorted to put cross-essay diversity first so the
    cluster spans multiple essays whenever possible.
    """
    rows = tk.predicate_neighbors(predicate=predicate, k=cap * 2)
    if not rows:
        return []
    by_essay: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_essay[r["essay_slug"]].append(r)
    out: list[dict] = []
    # Round-robin across essays so the cluster is essay-diverse.
    while len(out) < cap and any(by_essay.values()):
        for slug in list(by_essay):
            if not by_essay[slug]:
                continue
            out.append(by_essay[slug].pop(0))
            if len(out) >= cap:
                break
    return out


def semantic_cluster(seed_axiom: dict, *, cap: int = 12,
                      include_seed: bool = True) -> list[dict]:
    """Top-K cosine neighbours of a seed axiom, with the seed included
    by default. Used when the cluster source is "this axiom is
    structurally important; find its neighbourhood."
    """
    neighbours = tk.semantic_neighbors(
        text=f"{seed_axiom.get('predicate','')}: "
              f"{seed_axiom.get('natural','')}".strip(),
        k=cap, exclude_axiom_ids=[seed_axiom["id"]],
    )
    out = ([seed_axiom] if include_seed else []) + neighbours
    return out[:cap]


def existing_edges_within(cluster: list[dict]) -> list[dict]:
    """All approved edges between members of the cluster — surfaced in
    the prompt so the Synthesizer doesn't re-propose them."""
    ids = {a["id"] for a in cluster}
    out: list[dict] = []
    with reason_db.conn() as c:
        rows = c.execute(
            "SELECT * FROM edges WHERE from_axiom_id IN "
            f"({','.join('?' for _ in ids)})",
            list(ids),
        ).fetchall()
    for r in rows:
        if r["to_axiom_id"] in ids:
            out.append(dict(r))
    return out


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _format_cluster_axiom(ax: dict, marker: str | None = None) -> str:
    tag = f"  [{marker}]" if marker else ""
    return (
        f"- {ax['id']}{tag}  predicate={ax['predicate']}  "
        f"strength={ax['strength']}  modality={ax.get('modality','default')}\n"
        f"    essay:    {ax['essay_slug']}#p{ax['paragraph_idx']}\n"
        f"    natural:  {ax['natural']}\n"
        f"    verbatim: \"{(ax.get('verbatim') or '')[:280]}\""
    )


def _format_existing_edge(e: dict) -> str:
    cond = f"  condition={e['condition']!r}" if e.get("condition") else ""
    return (f"- {e['type']:11s}  {e['from_axiom_id']} -> "
            f"{e['to_axiom_id']}{cond}")


def _build_user(*, label: str, cluster: list[dict],
                 existing: list[dict], cluster_kind: str,
                 seed_id: str | None = None) -> str:
    cluster_block = "\n\n".join(
        _format_cluster_axiom(a, marker="seed" if a["id"] == seed_id else None)
        for a in cluster
    )
    if existing:
        edges_block = "\n".join(_format_existing_edge(e) for e in existing)
    else:
        edges_block = "(no edges yet between cluster members — green field)"
    n_essays = len({a["essay_slug"] for a in cluster})
    return f"""CLUSTER LABEL: {label}
CLUSTER KIND:  {cluster_kind}
CLUSTER SIZE:  {len(cluster)} axioms across {n_essays} essay(s)

══════════════════════════════════════════════════════════════════════
CLUSTER MEMBERS
══════════════════════════════════════════════════════════════════════
{cluster_block}

══════════════════════════════════════════════════════════════════════
EXISTING EDGES BETWEEN CLUSTER MEMBERS (do NOT re-propose these)
══════════════════════════════════════════════════════════════════════
{edges_block}

──────────────────────────────────────────────────────────────────────
Look for the structural patterns described in your system prompt
(multi-step chains, dual clusters, equivalence groups). Emit edges
ONLY between members of this cluster. Empty `edges` list is fine if
the existing structure already captures everything.

Both `from_axiom_id` and `to_axiom_id` MUST come from the cluster
ids above."""


# ---------------------------------------------------------------------------
# Single-cluster runner
# ---------------------------------------------------------------------------

async def synthesize_cluster(*, session_id: str, label: str,
                                cluster: list[dict], cluster_kind: str,
                                seed_id: str | None,
                                auto_apply: bool, stream: bool = False) -> dict:
    if len(cluster) < 2:
        adb.emit_event(
            session_id=session_id, type="synthesizer_cluster_skipped",
            payload={"label": label, "n_members": len(cluster),
                      "skip_reason": "cluster too small"},
            agent_role=_AGENT_ROLE,
        )
        return {"label": label, "decision": "skipped",
                "applied_edges": [], "rejected": [],
                "n_members": len(cluster),
                "llm": {"input_tokens": 0, "output_tokens": 0,
                          "cost_cents": 0, "elapsed_ms": 0}}

    existing = existing_edges_within(cluster)
    existing_pairs = {(e["from_axiom_id"], e["to_axiom_id"], e["type"])
                       for e in existing}

    adb.emit_event(
        session_id=session_id, type="synthesizer_cluster_started",
        payload={"label": label, "kind": cluster_kind,
                  "n_members": len(cluster),
                  "n_existing_edges": len(existing),
                  "member_ids": [a["id"] for a in cluster]},
        agent_role=_AGENT_ROLE,
    )

    user_prompt = _build_user(
        label=label, cluster=cluster, existing=existing,
        cluster_kind=cluster_kind, seed_id=seed_id,
    )

    async def _on_delta(delta: str) -> None:
        adb.emit_event(
            session_id=session_id, type="synthesizer_thought_delta",
            payload={"label": label, "text": delta},
            agent_role=_AGENT_ROLE,
        )

    res = await agent_llm.call_llm(
        system=prompts.SYNTHESIZER_SYS,
        user=user_prompt,
        session_id=session_id,
        agent_role=_AGENT_ROLE,
        on_delta=_on_delta if stream else None,
        label=f"synthesizer/{label}",
        max_tokens=4_500,
    )

    parsed = _extract_json(res.text)
    if not parsed:
        adb.emit_event(
            session_id=session_id, type="synthesizer_parse_error",
            payload={"label": label, "raw_chars": len(res.text)},
            agent_role=_AGENT_ROLE,
        )
        return {"label": label, "decision": "parse_error",
                "applied_edges": [],
                "rejected": [{"type": "propose_edge",
                                "invariant": "synthesizer.parse_error",
                                "notes": f"raw_chars={len(res.text)}"}],
                "n_members": len(cluster),
                "llm": _llm_dict(res)}

    valid_ids = {a["id"] for a in cluster}
    applied: list[dict] = []
    rejected: list[dict] = []
    for e in parsed.get("edges") or []:
        et = (e.get("type") or "").strip()
        from_id = (e.get("from_axiom_id") or "").strip()
        to_id = (e.get("to_axiom_id") or "").strip()
        if from_id not in valid_ids or to_id not in valid_ids:
            rejected.append({"type": "propose_edge",
                              "invariant": "synthesizer.ref_off_cluster",
                              "notes": f"from={from_id!r} to={to_id!r}"})
            continue
        if from_id == to_id:
            rejected.append({"type": "propose_edge",
                              "invariant": "synthesizer.self_loop",
                              "notes": f"both={from_id}"})
            continue
        if (from_id, to_id, et) in existing_pairs:
            rejected.append({"type": "propose_edge",
                              "invariant": "synthesizer.duplicate_edge",
                              "notes": f"{et} {from_id}->{to_id} already exists"})
            continue
        edge_payload = {
            "from_axiom_id": from_id,
            "to_axiom_id": to_id,
            "type": et,
            "natural": (e.get("natural") or "")[:500],
            "condition": (e.get("condition") or "")[:300],
            "strength": "usual",
            "extractor_reason": (e.get("extractor_reason") or "")[:1000],
            "evidence_from": (e.get("evidence_from") or "")[:300],
            "evidence_to": (e.get("evidence_to") or "")[:300],
            "synthesizer_origin": True,
            "cluster_label": label,
        }
        action = coord.propose(
            session_id=session_id, agent_role=_AGENT_ROLE,
            type="propose_edge", payload=edge_payload,
            reason=(e.get("extractor_reason") or "")[:1000],
            auto_apply=auto_apply,
        )
        if action["status"] in {"applied", "auto_applied"} and \
           action.get("applied_edge_id"):
            applied.append({
                "id": action["applied_edge_id"],
                "action_id": action["id"],
                "type": et,
                "from_axiom_id": from_id,
                "to_axiom_id": to_id,
                "evidence_from": edge_payload["evidence_from"],
                "evidence_to": edge_payload["evidence_to"],
            })
        elif action["status"] == "rejected":
            rejected.append({"action_id": action["id"],
                              "type": "propose_edge",
                              "invariant": action.get("rejection_invariant"),
                              "notes": action.get("notes")})

    summary = {
        "label": label,
        "decision": "synthesized",
        "applied_edges": applied,
        "rejected": rejected,
        "n_members": len(cluster),
        "thinking": (parsed.get("thinking") or "")[:1000],
        "raw_response_chars": len(res.text),
        "llm": _llm_dict(res),
    }
    adb.emit_event(session_id=session_id, type="synthesizer_cluster_done",
                    payload=summary, agent_role=_AGENT_ROLE)
    adb.increment_session_counters(session_id, steps=1)
    return summary


# ---------------------------------------------------------------------------
# Batch runners — convenience wrappers for typical use cases
# ---------------------------------------------------------------------------

async def run_synthesize_predicates(*, session_id: str, predicates: list[str],
                                       auto_apply: bool, stream: bool = False,
                                       cluster_cap: int = 12) -> dict:
    n_applied = 0
    n_rejected = 0
    per_cluster: list[dict] = []
    for pred in predicates:
        cluster = predicate_cluster(pred, cap=cluster_cap)
        if len(cluster) < 2:
            per_cluster.append({"label": f"predicate:{pred}",
                                  "decision": "too_small",
                                  "n_members": len(cluster)})
            continue
        try:
            per = await synthesize_cluster(
                session_id=session_id, label=f"predicate:{pred}",
                cluster=cluster, cluster_kind="predicate",
                seed_id=None, auto_apply=auto_apply, stream=stream,
            )
        except Exception as exc:
            adb.emit_event(session_id=session_id,
                            type="synthesizer_cluster_error",
                            payload={"label": f"predicate:{pred}",
                                      "error": str(exc)},
                            agent_role=_AGENT_ROLE)
            per_cluster.append({"label": f"predicate:{pred}",
                                  "decision": "error", "error": str(exc)})
            continue
        per_cluster.append(per)
        n_applied += len(per.get("applied_edges", []))
        n_rejected += len(per.get("rejected", []))
    return {"n_clusters": len(predicates),
             "n_edges_applied": n_applied,
             "n_rejected": n_rejected,
             "per_cluster": per_cluster}


async def run_synthesize_seeds(*, session_id: str, seed_ids: list[str],
                                  auto_apply: bool, stream: bool = False,
                                  cluster_cap: int = 12) -> dict:
    n_applied = 0
    n_rejected = 0
    per_cluster: list[dict] = []
    for sid in seed_ids:
        seed = reason_db.get_axiom(sid)
        if not seed:
            per_cluster.append({"label": f"seed:{sid}",
                                  "decision": "missing"})
            continue
        cluster = semantic_cluster(seed, cap=cluster_cap)
        if len(cluster) < 2:
            per_cluster.append({"label": f"seed:{sid}",
                                  "decision": "too_small",
                                  "n_members": len(cluster)})
            continue
        try:
            per = await synthesize_cluster(
                session_id=session_id, label=f"seed:{sid}",
                cluster=cluster, cluster_kind="semantic",
                seed_id=sid, auto_apply=auto_apply, stream=stream,
            )
        except Exception as exc:
            adb.emit_event(session_id=session_id,
                            type="synthesizer_cluster_error",
                            payload={"label": f"seed:{sid}",
                                      "error": str(exc)},
                            agent_role=_AGENT_ROLE)
            per_cluster.append({"label": f"seed:{sid}",
                                  "decision": "error", "error": str(exc)})
            continue
        per_cluster.append(per)
        n_applied += len(per.get("applied_edges", []))
        n_rejected += len(per.get("rejected", []))
    return {"n_clusters": len(seed_ids),
             "n_edges_applied": n_applied,
             "n_rejected": n_rejected,
             "per_cluster": per_cluster}


def _llm_dict(res: agent_llm.LLMResult) -> dict:
    return {"input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_cents": res.cost_cents,
            "elapsed_ms": res.elapsed_ms}
