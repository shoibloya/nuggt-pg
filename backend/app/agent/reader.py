"""READER agent — per-paragraph axiom extractor.

Phase 3 of AGENT_SYSTEM_DESIGN.md. The Reader's contract:
  * Takes ONE paragraph at a time.
  * Calls Sonnet with the literal /reason extractor prompt (so quality
    is guaranteed equivalent to today's pipeline; see prompts.py).
  * Parses the JSON response (axiom + edge proposals).
  * Forwards each axiom proposal as a `propose_axiom` action to the
    coordinator. The coordinator validates (verbatim anchoring,
    schema, etc.) and applies if mode=auto.
  * Forwards each edge proposal as a `propose_edge` action AFTER all
    this-passage axioms are applied (so we can resolve `this:N` refs
    to real applied IDs).
  * Emits stream-friendly events throughout so the UI can render PG-
    voice narration in real time.

Critical: the Reader does NOT do the dedicated cross-essay structural
sweep. That's the LINKER's job (Phase 4). Today's extractor already
proposes some cross-essay edges via the RELEVANT block; we keep that
behaviour here for parity. The LINKER then does the focused
per-axiom cross-essay scan on top.
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from ..ingest import parse_essay, chunk_essay
from ..reason import db as reason_db
from ..reason.extractor import (
    _build_user_prompt as _legacy_build_user_prompt,
)
from ..config import ESSAYS_DIR
from . import coordinator as coord
from . import db as adb
from . import llm as agent_llm
from . import prompts


_AGENT_ROLE = "reader"


# ---------------------------------------------------------------------------
# JSON parsing — same tolerant rules as the legacy extractor
# ---------------------------------------------------------------------------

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
# Per-paragraph runner
# ---------------------------------------------------------------------------

async def read_paragraph(*, session_id: str, passage: dict,
                          existing_axioms: list[dict],
                          existing_predicates: list[dict],
                          auto_apply: bool,
                          stream: bool = True) -> dict:
    """Extract axioms + edges from ONE paragraph.

    Returns a per-paragraph summary:
      {
        "passage": {...},
        "decision": "extract" | "skip",
        "skip_reason": "...",
        "applied_axioms": [{"id": A_xxx, "this_n": 0, "natural": ...}, ...],
        "applied_edges":  [{"id": E_xxx, ...}, ...],
        "rejected": [{action_id, invariant, ...}, ...],
        "raw_response_chars": int,
        "llm": {input_tokens, output_tokens, cost_cents, elapsed_ms},
      }

    If `stream` is True, the LLM call streams `thought_delta` events to
    the agent event log so the UI's SSE consumer can render the PG-
    voice narration live.
    """
    user_prompt = _legacy_build_user_prompt(
        passage=passage,
        existing_axioms=existing_axioms,
        existing_predicates=existing_predicates,
    )
    adb.emit_event(
        session_id=session_id,
        type="reader_paragraph_started",
        payload={"essay_slug": passage["essay_slug"],
                  "paragraph_idx": passage["paragraph_idx"],
                  "n_existing_axioms": len(existing_axioms),
                  "n_existing_predicates": len(existing_predicates)},
        agent_role=_AGENT_ROLE,
    )

    async def _on_delta(delta: str) -> None:
        adb.emit_event(
            session_id=session_id,
            type="thought_delta",
            payload={"essay_slug": passage["essay_slug"],
                      "paragraph_idx": passage["paragraph_idx"],
                      "text": delta},
            agent_role=_AGENT_ROLE,
        )

    res = await agent_llm.call_llm(
        system=prompts.READER_SYS,
        user=user_prompt,
        session_id=session_id,
        agent_role=_AGENT_ROLE,
        on_delta=_on_delta if stream else None,
        label=f"reader/{passage['essay_slug']}/p{passage['paragraph_idx']}",
    )

    parsed = _extract_json(res.text)
    if not parsed:
        adb.emit_event(
            session_id=session_id,
            type="reader_parse_error",
            payload={"essay_slug": passage["essay_slug"],
                      "paragraph_idx": passage["paragraph_idx"],
                      "raw_chars": len(res.text)},
            agent_role=_AGENT_ROLE,
        )
        return {"passage": passage, "decision": "parse_error",
                "applied_axioms": [], "applied_edges": [], "rejected": [],
                "raw_response_chars": len(res.text),
                "llm": _llm_dict(res)}

    decision = parsed.get("decision") or "skip"
    if decision == "skip":
        adb.emit_event(
            session_id=session_id,
            type="reader_paragraph_skipped",
            payload={"essay_slug": passage["essay_slug"],
                      "paragraph_idx": passage["paragraph_idx"],
                      "skip_reason": parsed.get("skip_reason") or ""},
            agent_role=_AGENT_ROLE,
        )
        return {"passage": passage, "decision": "skip",
                "skip_reason": parsed.get("skip_reason"),
                "applied_axioms": [], "applied_edges": [], "rejected": [],
                "raw_response_chars": len(res.text),
                "llm": _llm_dict(res)}

    # ----- Axioms first ------------------------------------------------
    applied_axioms: list[dict] = []
    rejected: list[dict] = []
    this_n_to_axiom_id: dict[int, str] = {}
    for n, ax in enumerate(parsed.get("axioms") or []):
        payload = _normalise_axiom_payload(ax, passage)
        action = coord.propose(
            session_id=session_id,
            agent_role=_AGENT_ROLE,
            type="propose_axiom",
            payload=payload,
            reason=(ax.get("extractor_reason") or "")[:1000],
            auto_apply=auto_apply,
        )
        if action["status"] in {"applied", "auto_applied"} and \
           action.get("applied_axiom_id"):
            this_n_to_axiom_id[n] = action["applied_axiom_id"]
            applied_axioms.append({
                "id": action["applied_axiom_id"],
                "action_id": action["id"],
                "this_n": n,
                "natural": payload["natural"],
                "predicate": payload["predicate"],
            })
        elif action["status"] == "rejected":
            rejected.append({
                "action_id": action["id"],
                "type": "propose_axiom",
                "invariant": action.get("rejection_invariant"),
                "notes": action.get("notes"),
            })
        else:
            # pending (manual mode) — UI will pick it up. Don't try to
            # resolve `this:N` to an applied id; defer the per-passage
            # edge-proposal step to after manual approval. For Phase 3
            # we surface this as an open action; UI surfaces it.
            applied_axioms.append({
                "id": None,
                "action_id": action["id"],
                "this_n": n,
                "natural": payload["natural"],
                "predicate": payload["predicate"],
                "pending": True,
            })

    # ----- Edges (after axioms so `this:N` references can resolve) -----
    applied_edges: list[dict] = []
    for e in parsed.get("edges") or []:
        try:
            from_id = _resolve_axiom_ref(e.get("from"), this_n_to_axiom_id)
            to_id = _resolve_axiom_ref(e.get("to"), this_n_to_axiom_id)
        except _UnresolvedRef as exc:
            rejected.append({
                "type": "propose_edge",
                "invariant": "ref.unresolved",
                "notes": str(exc),
            })
            continue
        if not from_id or not to_id:
            rejected.append({
                "type": "propose_edge",
                "invariant": "ref.unresolved",
                "notes": f"from={e.get('from')!r} to={e.get('to')!r}",
            })
            continue
        edge_payload = {
            "from_axiom_id": from_id,
            "to_axiom_id": to_id,
            "type": e.get("type") or "supports",
            "natural": (e.get("natural") or "")[:500],
            "condition": e.get("condition") or "",
            "strength": e.get("strength") or "usual",
            "extractor_reason": (e.get("extractor_reason") or "")[:1000],
        }
        # Strip empty optional fields that the validator's
        # _VALID_EDGE_STRENGTHS doesn't recognise.
        if edge_payload["strength"] not in {
            "near-universal", "strong", "usual", "sometimes", "rare", None,
        }:
            edge_payload["strength"] = "usual"
        action = coord.propose(
            session_id=session_id,
            agent_role=_AGENT_ROLE,
            type="propose_edge",
            payload=edge_payload,
            reason=(e.get("extractor_reason") or "")[:1000],
            auto_apply=auto_apply,
        )
        if action["status"] in {"applied", "auto_applied"} and \
           action.get("applied_edge_id"):
            applied_edges.append({
                "id": action["applied_edge_id"],
                "action_id": action["id"],
                "type": edge_payload["type"],
                "from_axiom_id": from_id,
                "to_axiom_id": to_id,
            })
        elif action["status"] == "rejected":
            rejected.append({
                "action_id": action["id"],
                "type": "propose_edge",
                "invariant": action.get("rejection_invariant"),
                "notes": action.get("notes"),
            })

    summary = {
        "passage": {"essay_slug": passage["essay_slug"],
                     "paragraph_idx": passage["paragraph_idx"]},
        "decision": "extract",
        "applied_axioms": applied_axioms,
        "applied_edges": applied_edges,
        "rejected": rejected,
        "raw_response_chars": len(res.text),
        "llm": _llm_dict(res),
    }
    adb.emit_event(
        session_id=session_id,
        type="reader_paragraph_done",
        payload=summary,
        agent_role=_AGENT_ROLE,
    )
    adb.increment_session_counters(session_id, steps=1)
    return summary


# ---------------------------------------------------------------------------
# Multi-paragraph runner — sequential by paragraph order
# ---------------------------------------------------------------------------

async def run_extract_essay(*, session_id: str, essay_slug: str,
                              auto_apply: bool, stream: bool = True,
                              start_idx: int = 0,
                              limit: int | None = None) -> dict:
    """Run the Reader over an entire essay, sequentially.

    Reads existing axioms + predicates ONCE at the start. After each
    paragraph we extend the in-memory existing-axioms list with whatever
    we just applied — that way subsequent paragraphs can propose edges
    to axioms from earlier paragraphs in the same essay (matches the
    legacy extractor's behaviour).

    Returns a session-level summary.
    """
    path = ESSAYS_DIR / f"{essay_slug}.txt"
    if not path.exists():
        raise FileNotFoundError(f"essay not found: {path}")
    essay = parse_essay(path)
    chunks = chunk_essay(essay)
    passages = [{"essay_slug": essay.slug, "paragraph_idx": c.paragraph_idx,
                 "text": c.text} for c in chunks]
    end_idx = len(passages) if limit is None else min(len(passages),
                                                       start_idx + limit)
    passages = passages[start_idx:end_idx]

    existing_axioms = reason_db.list_axioms(limit=20000)
    with reason_db.conn() as c:
        existing_predicates = [dict(r) for r in c.execute(
            "SELECT * FROM predicates").fetchall()]

    summary = {
        "essay_slug": essay_slug,
        "n_paragraphs_total": len(chunks),
        "n_paragraphs_processed": 0,
        "n_axioms_applied": 0,
        "n_edges_applied": 0,
        "n_rejected": 0,
        "n_skipped": 0,
        "n_parse_errors": 0,
        "paragraphs": [],
    }

    for passage in passages:
        try:
            per = await read_paragraph(
                session_id=session_id, passage=passage,
                existing_axioms=existing_axioms,
                existing_predicates=existing_predicates,
                auto_apply=auto_apply, stream=stream,
            )
        except Exception as exc:
            adb.emit_event(
                session_id=session_id,
                type="reader_paragraph_error",
                payload={"essay_slug": essay_slug,
                          "paragraph_idx": passage["paragraph_idx"],
                          "error": str(exc)},
                agent_role=_AGENT_ROLE,
            )
            summary["paragraphs"].append({"passage": passage,
                                            "decision": "error",
                                            "error": str(exc)})
            continue
        summary["n_paragraphs_processed"] += 1
        if per["decision"] == "skip":
            summary["n_skipped"] += 1
        elif per["decision"] == "parse_error":
            summary["n_parse_errors"] += 1
        else:
            summary["n_axioms_applied"] += sum(
                1 for a in per["applied_axioms"]
                if a.get("id") and not a.get("pending"))
            summary["n_edges_applied"] += len(per["applied_edges"])
        summary["n_rejected"] += len(per["rejected"])
        summary["paragraphs"].append(per)
        # Refresh existing_axioms from DB so subsequent passages see
        # what we just applied. Cheap: list_axioms is one indexed read.
        if auto_apply:
            existing_axioms = reason_db.list_axioms(limit=20000)
    return summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _UnresolvedRef(Exception):
    pass


def _resolve_axiom_ref(ref: Any, this_n_to_axiom_id: dict[int, str]) -> str | None:
    """Map a Reader's axiom reference (`this:N` or an existing axiom
    id like `A_xxx`) to a real axiom id. Returns None if the reference
    is missing or doesn't resolve to an applied axiom."""
    if not ref:
        return None
    s = str(ref).strip()
    if s.startswith("this:"):
        try:
            n = int(s.split(":", 1)[1])
        except ValueError as exc:
            raise _UnresolvedRef(f"bad this-ref: {s}") from exc
        return this_n_to_axiom_id.get(n)
    if s.startswith("A_"):
        return s
    raise _UnresolvedRef(f"unrecognised axiom ref: {s!r}")


def _normalise_axiom_payload(ax: dict, passage: dict) -> dict:
    """Coerce the LLM's axiom dict into the agent_actions/payload
    schema the coordinator validator expects. Defaults match what the
    legacy extractor's apply layer applied."""
    return {
        "predicate": ax.get("predicate") or "unknown",
        "natural": ax.get("natural") or "",
        "formal": ax.get("formal") or "",
        "verbatim": ax.get("verbatim") or "",
        "essay_slug": passage["essay_slug"],
        "paragraph_idx": int(passage["paragraph_idx"]),
        "strength": ax.get("strength") or "usual",
        "modality": ax.get("modality") or "observed",
        "scope": ax.get("scope") or "generic",
        "frame": ax.get("frame") or "",
        "extractor_reason": ax.get("extractor_reason") or "",
    }


def _llm_dict(res: agent_llm.LLMResult) -> dict:
    return {"input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "cost_cents": res.cost_cents,
            "elapsed_ms": res.elapsed_ms}
