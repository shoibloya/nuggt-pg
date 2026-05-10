"""The critic — emits localized natural-language gradients on lowest-scoring
items and proposes (a) targeted KG edits, (b) extraction-prompt updates, and
(c) predicate-vocabulary additions or deprecations.

Two updates are applied each iteration:
  - LOCAL: KG edits (delete/edit/merge principles, add edges).
  - GLOBAL: append guidance to the extraction prompt; extend or deprecate
    predicates in the vocabulary.
The global updates are what make the next iteration's extraction better.

Predicate vocabulary evolution is conservative:
  - ADD is fully supported.
  - DEPRECATE marks a predicate as `deprecated: true`. It is hidden from
    extraction but remains in the vocab so existing principles using it stay
    interpretable.
  - RENAME and RETYPE are NOT supported (they invalidate prior principles).
    Use deprecate-and-add-successor instead.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from . import llm
from . import state
from .config import (
    EXTRACTION_PROMPT_PATH,
    PREDICATE_VOCAB_PATH,
    KG_DB,
    MAX_OUTPUT_TOKENS,
)
from .schema import load_extraction_prompt, load_predicate_vocab
from .storage import kg as kgs
from .logbus import get_bus


CRITIC_SYS = """You are the CRITIC in an iterative knowledge-graph training loop
over Paul Graham's essays. The loop is: extract -> score (7 axes) -> CRITIC
(you) -> apply edits -> re-score -> promote/revert.

You are given:
  1. Per-axis scores for the current iteration. Headline = `application`.
  2. The lowest-scoring items per axis (by id) with reasons from the judges.
  3. A representative sample of current principles (id, name, description,
     formal_kind, anchor count, condition count, exception count).
  4. The current extraction prompt and predicate vocabulary.
  5. Summaries of the last 3 critic actions (so you don't repeat reverted
     edits or chase the same fix in circles).
  6. Coverage shortfall: essays with zero anchored principles.

YOUR JOB

Produce a "natural-language gradient" — surgical, localized changes that
plausibly raise the application axis on the next iteration. Two outputs:

LOCAL — KG edits applied immediately. Up to ~15 ops per iteration; prefer
quality over volume. Each op is one of:

  {"op": "delete_principle", "id": "P_x", "why": "..."}
      Delete a principle that the faithfulness judge marked invented or
      contradicted, OR a duplicate that is dominated by another.

  {"op": "edit_principle", "id": "P_x",
   "fields": {"description": "...", "formal": "...", "formal_kind": "asp",
              "abstraction": "tactical"},
   "why": "..."}
      Sharpen the description, add/fix a formal encoding, change abstraction
      level. (Anchors are not edited here; if anchor is bad, delete instead.)

  {"op": "merge_principles", "primary_id": "P_x",
   "secondary_ids": ["P_y", "P_z"], "why": "..."}
      Merge near-duplicates: anchors and concepts from secondaries are copied
      to primary; secondaries are deleted; edges from/to secondaries are
      rewired to primary where possible. USE THIS aggressively — duplicate
      principles inflate counts and hurt the application score.

  {"op": "add_edge",
   "edge": {"type": "defeasible_default"|"contradicts"|"refines",
            "from": "P_x", "to": "P_y",
            "except_when": "..." OR "under": "..." OR "kind": "..."},
   "why": "..."}
      Add inter-principle relationships. Defeasible_default is the most
      valuable when extractor missed a default/exception structure.

GLOBAL — improvements to the extraction process for the NEXT iteration:

  prompt_addendum: 3-7 short bullet rules to append to the extraction prompt.
    They should be specific lessons drawn from observed failure modes — for
    example, "When PG hedges with 'usually' or 'tends to', emit a
    `defeasible` formal_kind with explicit exception."  Avoid platitudes.

  new_predicates: list of {name, type, ...} predicates to add to the closed
    vocabulary because principles repeatedly hit `formal: null` in a domain
    that warrants formalization. Each entry: {"name": "FoundersAreTechnical",
    "type": "bool", "domain": "founders", "doc": "..."}.

  deprecate_predicates: list of {"name": "...", "why": "..."} for predicates
    that have proven misshapen in practice. They will be marked deprecated
    and hidden from the next extraction prompt; existing principles that
    reference them remain. (Cannot rename or retype; deprecate the old and
    add a successor.)

CALIBRATION
  - Be specific. Reference principle ids, observed scores, and what you'd
    expect the change to fix.
  - Don't repeat actions present in `prior_actions` — the loop already tried
    those.
  - When `application` is below 0.4, prioritize: (a) merging duplicates,
    (b) adding defeasible_default edges, (c) extracting from uncovered
    essays via prompt_addendum.
  - When `faithfulness` is below 0.7, prioritize delete/edit on the
    judge-flagged "invented" or "contradicted" principles.
  - When `logsound` is below 0.5, prioritize edit_principle to fix `formal`
    encodings (see syntax conventions in the extraction prompt) AND a
    prompt_addendum reinforcing those conventions.

INTERPRETING THE TWO APPLICATION SLICES
  - `application_worst_with_principles` = the consultant DID receive
    principles but the judge scored low. THIS is principle quality. Fix
    via edit_principle (sharpen description / fix formal) or merge
    near-duplicates that confused retrieval.
  - `application_coverage_gaps` = retrieval found ZERO anchored
    principles for that situation. Do NOT edit principles; the gap is
    upstream. Fix via prompt_addendum that nudges the extractor on the
    cluster/topic identified by `expected_topic` + `cluster`.
  - When a coverage_gap sample has high `ood_distance` (>0.4), the test
    essay is genuinely OUT-OF-DISTRIBUTION for the train split. Don't try
    to fix it — the corpus simply doesn't carry that topic with enough
    redundancy. Mention it in `summary` so the loop doesn't keep chasing.
  - If `coverage_gap_pct` > 0.30, coverage is the dominant problem this
    iteration; prefer global ops over local edits.

Return strict JSON:
{
  "summary": "<2-3 sentence diagnosis: what's broken, what you're fixing, what improvement you expect>",
  "local": [ ... up to 15 ops ... ],
  "global": {
    "prompt_addendum": ["...", "..."],
    "new_predicates": [ ... ],
    "deprecate_predicates": [ ... ]
  }
}
"""


async def run_critic(iteration: int, scores: dict[str, dict]) -> dict[str, Any]:
    bus = get_bus()
    principles = kgs.list_principles(KG_DB)
    sample = principles[:30]
    sample_full = []
    for p in sample:
        full = kgs.get_principle_full(KG_DB, p["id"])
        if full:
            sample_full.append({
                "id": full["id"], "name": full["name"],
                "description": full["description"][:240],
                "formal_kind": full["formal_kind"],
                "formal": (full.get("formal") or "")[:240],
                "n_anchors": len(full.get("anchors", [])),
                "n_conditions": len(full.get("conditions", [])),
                "n_exceptions": len(full.get("exceptions", [])),
                "concepts": full.get("concepts", [])[:6],
            })

    prompt = load_extraction_prompt(EXTRACTION_PROMPT_PATH)
    vocab = load_predicate_vocab(PREDICATE_VOCAB_PATH)

    s = state.load()
    prior = []
    for h in (s.get("history") or [])[-3:]:
        prior.append({
            "iteration": h.get("iteration"),
            "summary": (h.get("critic_summary") or "")[:400],
            "local_updates": h.get("local_updates"),
            "global_updates": h.get("global_updates"),
            "promoted": h.get("promoted"),
            "decision": h.get("decision"),
        })

    payload = {
        "iteration": iteration,
        "scores": {k: {kk: vv for kk, vv in v.items() if kk in ("score", "n")}
                   for k, v in scores.items()},
        "worst": {
            "faithfulness": [
                {"id": d.get("id"), "name": d.get("name"),
                 "score": round(d.get("score", 0.0), 3),
                 "failure_mode": d.get("failure_mode"),
                 "reason": d.get("reason", "")[:160]}
                for d in (scores.get("faithfulness", {}).get("worst", []) or [])
            ],
            "consistency_violations": (scores.get("consistency", {}).get("violations") or [])[:10],
            "consistency_new_contradictions":
                scores.get("consistency", {}).get("new_contradictions", []),
            "logsound_errors": (scores.get("logsound", {}).get("errors") or [])[:10],
            "application_worst": [
                {"chunk_id": d.get("chunk_id"),
                 "essay_slug": d.get("essay_slug"),
                 "cluster": d.get("cluster"),
                 "ood_distance": round(float(d.get("ood_distance", 0.0)), 3),
                 "score": round(d.get("score", 0.0), 3),
                 "same_principle": d.get("same_principle"),
                 "concrete_to_situation": d.get("concrete_to_situation"),
                 "actionable": d.get("actionable"),
                 "principles_used": d.get("principles_used", []),
                 "no_principles_retrieved": d.get("no_principles_retrieved", False),
                 "reason": d.get("reason", "")[:200]}
                for d in (scores.get("application", {}).get("worst", []) or [])
            ],
            # Worst samples that DID retrieve principles — these are pure
            # "principle quality" failures, not coverage. Critic should
            # prioritize edits to these.
            "application_worst_with_principles": [
                {"chunk_id": d.get("chunk_id"),
                 "essay_slug": d.get("essay_slug"),
                 "cluster": d.get("cluster"),
                 "ood_distance": round(float(d.get("ood_distance", 0.0)), 3),
                 "score": round(d.get("score", 0.0), 3),
                 "same_principle": d.get("same_principle"),
                 "principles_used": d.get("principles_used", []),
                 "reason": d.get("reason", "")[:200]}
                for d in (scores.get("application", {}).get("worst_with_principles", []) or [])
            ],
            # Coverage gaps surfaced by application: held-out paragraphs
            # whose situation embedding matched ZERO anchored principles.
            # Critic should target the underlying essays' topic via
            # prompt_addendum (extraction) NOT principle edits.
            "application_coverage_gaps": [
                {"chunk_id": d.get("chunk_id"),
                 "essay_slug": d.get("essay_slug"),
                 "cluster": d.get("cluster"),
                 "ood_distance": round(float(d.get("ood_distance", 0.0)), 3),
                 "expected_topic": d.get("expected_topic", ""),
                 "n_vector_hits": d.get("n_vector_hits", 0)}
                for d in (scores.get("application", {}).get("no_principles_retrieved", []) or [])
            ],
            "application_summary": {
                "n_samples": scores.get("application", {}).get("n", 0),
                "n_no_principles": scores.get("application", {}).get("n_no_principles", 0),
                "coverage_gap_pct": round(
                    float(scores.get("application", {}).get("coverage_gap_pct", 0.0)), 3
                ),
                "cluster_distribution": scores.get("application", {}).get("cluster_distribution", {}),
            },
            "uncovered_essays":
                (scores.get("coverage", {}).get("uncovered_essays") or [])[:15],
        },
        "principle_sample": sample_full,
        "current_extraction_prompt": prompt[-12000:],
        "current_predicate_vocab": vocab,
        "prior_actions": prior,
    }

    await bus.emit(level="phase", phase="critic", iteration=iteration,
                   message="critic: analyzing lowest-scoring items + prior actions")
    try:
        out = await asyncio.to_thread(
            llm.complete_json,
            system=CRITIC_SYS,
            # Hard cap raised 80k → 200k so we don't silently drop the long
            # `application_worst_with_principles` / `application_coverage_gaps`
            # arrays that the critic now relies on. Sonnet 4.6 handles 200k.
            user=json.dumps(payload, default=str)[:200000],
            # No silent output cap; critic can emit as many edits as needed.
            max_tokens=MAX_OUTPUT_TOKENS,
        )
    except Exception as e:
        await bus.emit(level="error", phase="critic", iteration=iteration,
                       message=f"critic failed: {e}")
        return {"summary": "", "local": [], "global": {}}

    summary = out.get("summary", "") if isinstance(out, dict) else ""
    local = out.get("local", []) if isinstance(out, dict) else []
    if isinstance(local, list) and len(local) > 15:
        local = local[:15]
    g = out.get("global", {}) if isinstance(out, dict) else {}
    await bus.emit(level="info", phase="critic", iteration=iteration,
                   message=f"critic summary: {summary[:200]}",
                   data={"summary": summary, "n_local": len(local),
                         "global_keys": list(g.keys())})
    return {"summary": summary, "local": local, "global": g}


# ---------------------------------------------------------------------------
# LOCAL OPS
# ---------------------------------------------------------------------------

def _merge_principles(primary_id: str, secondary_ids: list[str], iteration: int) -> dict:
    """Copy anchors+concepts from secondaries into primary, rewire edges, delete secondaries."""
    bus = get_bus()
    primary = kgs.get_principle_full(KG_DB, primary_id)
    if not primary:
        return {"merged": 0, "skipped_missing_primary": 1}
    merged_count = 0
    for sid in secondary_ids:
        if sid == primary_id:
            continue
        sec = kgs.get_principle_full(KG_DB, sid)
        if not sec:
            continue
        # union anchors and concepts onto primary
        combined = {
            "id": primary_id,
            "name": primary["name"],
            "description": primary["description"],
            "abstraction": primary["abstraction"],
            "formal": primary.get("formal"),
            "formal_kind": primary.get("formal_kind"),
            "anchors": _union_anchors(primary.get("anchors", []), sec.get("anchors", [])),
            "conditions": primary.get("conditions", []),
            "exceptions": primary.get("exceptions", []),
            "concepts": list(dict.fromkeys((primary.get("concepts") or []) + (sec.get("concepts") or []))),
        }
        kgs.upsert_principle(KG_DB, combined, iteration)
        # rewire edges: enumerate edges and recreate with primary in place of secondary
        edges = kgs.list_edges(KG_DB)
        for e in edges:
            if e.get("from") == sid or e.get("to") == sid:
                new_from = primary_id if e.get("from") == sid else e.get("from")
                new_to = primary_id if e.get("to") == sid else e.get("to")
                if new_from == new_to:
                    continue  # would be self-loop; drop
                new_edge = {"type": e["type"], "from": new_from, "to": new_to,
                            **(e.get("props") or {})}
                kgs.add_edge(KG_DB, new_edge)
        kgs.delete_principle(KG_DB, sid)
        merged_count += 1
        bus.info("update", f"MERGE {sid} -> {primary_id}", iteration=iteration)
    return {"merged": merged_count}


def _union_anchors(a: list[dict], b: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for src in (a, b):
        for item in src or []:
            pid = item.get("passage_id")
            if not pid or pid in seen:
                continue
            seen.add(pid)
            out.append({"passage_id": pid, "quote": item.get("text") or item.get("quote", ""),
                        "confidence": item.get("confidence", 1.0)})
    return out


def apply_local_updates(iteration: int, local: list[dict]) -> dict:
    bus = get_bus()
    counts = {"delete_principle": 0, "edit_principle": 0, "add_edge": 0,
              "merge_principles": 0, "skipped": 0}
    for op in local:
        if not isinstance(op, dict):
            counts["skipped"] += 1
            continue
        kind = op.get("op")
        try:
            if kind == "delete_principle" and op.get("id"):
                kgs.delete_principle(KG_DB, op["id"])
                counts["delete_principle"] += 1
                bus.info("update", f"DELETE principle {op['id']}", iteration=iteration,
                         why=(op.get("why") or "")[:200])
            elif kind == "edit_principle" and op.get("id") and isinstance(op.get("fields"), dict):
                full = kgs.get_principle_full(KG_DB, op["id"])
                if not full:
                    counts["skipped"] += 1
                    continue
                merged = {**full, **op["fields"], "id": op["id"]}
                merged["anchors"] = full.get("anchors", [])
                merged["conditions"] = merged.get("conditions") or full.get("conditions", [])
                merged["exceptions"] = merged.get("exceptions") or full.get("exceptions", [])
                merged["concepts"] = merged.get("concepts") or full.get("concepts", [])
                kgs.upsert_principle(KG_DB, merged, iteration)
                counts["edit_principle"] += 1
                bus.info("update", f"EDIT principle {op['id']}", iteration=iteration,
                         fields=list(op["fields"].keys()),
                         why=(op.get("why") or "")[:200])
            elif kind == "merge_principles" and op.get("primary_id") and isinstance(op.get("secondary_ids"), list):
                r = _merge_principles(op["primary_id"], op["secondary_ids"], iteration)
                counts["merge_principles"] += r.get("merged", 0)
            elif kind == "add_edge" and isinstance(op.get("edge"), dict):
                kgs.add_edge(KG_DB, op["edge"])
                counts["add_edge"] += 1
                bus.info("update", f"ADD edge {op['edge'].get('type')} "
                         f"{op['edge'].get('from')}->{op['edge'].get('to')}",
                         iteration=iteration,
                         why=(op.get("why") or "")[:200])
            else:
                counts["skipped"] += 1
        except Exception as e:
            counts["skipped"] += 1
            bus.warn("update", f"local op failed: {e}", iteration=iteration, op=op)
    return counts


# ---------------------------------------------------------------------------
# GLOBAL OPS
# ---------------------------------------------------------------------------

def apply_global_updates(iteration: int, g: dict) -> dict:
    bus = get_bus()
    counts = {"prompt_addendum_lines": 0, "new_predicates": 0, "deprecated_predicates": 0}
    addenda = g.get("prompt_addendum") or []
    if isinstance(addenda, list) and addenda:
        prompt = load_extraction_prompt(EXTRACTION_PROMPT_PATH)
        addition = (
            f"\n\n# LESSONS LEARNED THROUGH ITERATION {iteration}\n"
            + "\n".join(f"- {line}" for line in addenda if isinstance(line, str))
        )
        EXTRACTION_PROMPT_PATH.write_text(prompt + addition)
        counts["prompt_addendum_lines"] = len([a for a in addenda if isinstance(a, str)])
        bus.info("update", f"appended {counts['prompt_addendum_lines']} lessons to extraction prompt",
                 iteration=iteration)
    new_preds = g.get("new_predicates") or []
    deprecate_preds = g.get("deprecate_predicates") or []
    if (isinstance(new_preds, list) and new_preds) or (isinstance(deprecate_preds, list) and deprecate_preds):
        vocab = load_predicate_vocab(PREDICATE_VOCAB_PATH)
        if "predicates" not in vocab:
            vocab["predicates"] = {}
        added = []
        for np in new_preds or []:
            if not isinstance(np, dict):
                continue
            name = np.get("name")
            if not name:
                continue
            if name in vocab["predicates"]:
                # already exists; ignore (we don't retype)
                continue
            vocab["predicates"][name] = {k: v for k, v in np.items() if k != "name"}
            added.append(name)
        deprecated = []
        for dp in deprecate_preds or []:
            if not isinstance(dp, dict):
                continue
            name = dp.get("name")
            if not name or name not in vocab["predicates"]:
                continue
            vocab["predicates"][name]["deprecated"] = True
            vocab["predicates"][name]["deprecated_at_iter"] = iteration
            vocab["predicates"][name]["deprecation_reason"] = (dp.get("why") or "")[:200]
            deprecated.append(name)
        if added or deprecated:
            vocab.setdefault("deprecated", [])
            for name in deprecated:
                if name not in vocab["deprecated"]:
                    vocab["deprecated"].append(name)
            PREDICATE_VOCAB_PATH.write_text(json.dumps(vocab, indent=2))
            counts["new_predicates"] = len(added)
            counts["deprecated_predicates"] = len(deprecated)
            if added:
                bus.info("update", f"added predicates: {', '.join(added)}", iteration=iteration)
            if deprecated:
                bus.info("update", f"deprecated predicates: {', '.join(deprecated)}",
                         iteration=iteration)
    return counts
