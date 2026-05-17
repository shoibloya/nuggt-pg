"""The curator loop.

ONE driver. THREE modes. SAME principles.

The curator runs in three modes — bootstrap, incremental, rebalance —
that differ ONLY in the candidate set they evaluate per turn:

  bootstrap     scope = {} (everything)
                Phase 1: walk every candidate cluster, decide
                  create_concept / split / skip.
                Phase 2: assign unassigned axioms to existing concepts
                  (or propose new concepts for orphaned axioms).
                Phase 3: propose concept_edges based on cross-cluster
                  axiom-edge bridges (≥ 2 supporting edges required).

  incremental   scope = {essay_slug, new_axiom_ids}
                Phase 1: build candidate clusters over the new axioms
                  (with existing-axiom anchors pulled in via edges).
                Phase 2: for each cluster, the curator chooses
                  add_membership to an existing concept OR
                  create_concept for genuinely new patterns. (Same
                  decision principles as bootstrap.)
                Phase 3: propose new/modified concept_edges where the
                  new axioms create or strengthen bridges.

  rebalance     scope = {flagged_concept_ids?}
                If flagged_concept_ids present, the curator visits
                each flagged concept (definition drift, low coherence,
                stale members). Otherwise, it walks the WHOLE concept
                catalogue looking for merges/splits/relabels.
                Same decision rules; different starting set.

Turn-level shape (identical across modes):
  1. Build the user prompt: scope, queue, current candidate, existing
     concepts, next-phase hint, history.
  2. Stream the curator LLM call (Sonnet) — token-by-token to the SSE
     bus.
  3. Parse the JSON action block.
  4. Persist as a pending concept_action row.
  5. In auto mode → apply immediately. In manual mode → wait for the
     user's approve/reject decision (polled at 250ms).
  6. Advance the queue.

Anti-drift discipline: every per-turn LLM call uses the same CURATOR_SYS
system prompt. The build_user_prompt builder is allowed to vary by mode
ONLY in terms of what scope/queue/candidate it surfaces. There is no
mode-specific decision logic anywhere in this file.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
import uuid
from collections import defaultdict
from typing import Any, Iterable

import anthropic

from ...config import ANTHROPIC_MODEL
from ... import embeddings
from .. import db as base_db
from . import db as cdb
from . import clustering, prompts


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# Per-turn LLM token budget. Curator turns are smaller than refiner
# turns (one decision, no whole-essay context), so this can be tighter.
MAX_OUTPUT_TOKENS = 4500

# Per-axiom membership cap (curator-rule #3). Hard ceiling enforced
# before action is applied; prompt also reminds the curator.
MAX_MEMBERSHIPS_PER_AXIOM = 3

# Bootstrap / incremental walk through the queue with this budget.
# Rebalance has no fixed budget — it stops when the curator says done
# or when 3 successive no-op turns happen.
DEFAULT_STEP_BUDGET = {
    "bootstrap": 600,
    "incremental": 200,
    "rebalance": 0,  # no budget; relies on done + no-op streak
}

# Safety valves split into two distinct failure modes:
#
#   ERROR_BUDGET — successive turns where the LLM produced *no usable
#   output*: parse_error, step_error (network/timeout/Anthropic 5xx),
#   invalid_action. Three of these in a row almost always means the
#   stream is genuinely broken; bail out.
#
#   SKIP_BUDGET — successive turns where the LLM produced clean,
#   well-formed JSON saying "this candidate is fine, skip". A skip is
#   correct work in rebalance mode (most candidates are already
#   well-placed) and common in late-pass bootstrap (axioms already
#   covered by an existing concept). The original implementation
#   collapsed skips into the no-action bucket, which killed legitimate
#   rebalance / late-bootstrap runs after 3 correct decisions in a
#   row. We now track skips separately with a much larger ceiling so
#   only a *truly* silent run (40 consecutive skips) trips it.
#
# Both budgets are per-mode so rebalance can be more permissive than
# bootstrap (bootstrap doing 8 errors in a row is more suspicious than
# rebalance doing the same; in practice the bootstrap default is also
# raised slightly because legitimate skip streaks happen during the
# Phase-1 → Phase-2 → Phase-3 transitions).
ERROR_BUDGET = {
    "bootstrap": 4,
    "incremental": 4,
    "rebalance": 4,
}
SKIP_BUDGET = {
    "bootstrap": 25,    # late bootstrap can have long runs of "axioms already covered"
    "incremental": 15,  # incremental scope is narrow; ~15 skips means truly nothing to do
    "rebalance": 40,    # rebalance is mostly "this concept is fine"; 40 ≈ ~25% of 159 concepts
}

# When sampling the candidate's pairwise sim, anything below this is
# annotated as "low-coherence" in the prompt so the curator is more
# likely to skip / split.
LOW_COHERENCE_FLOOR = 0.65


# ---------------------------------------------------------------------------
# In-memory session bus (mirrors extractor's pattern)
# ---------------------------------------------------------------------------

_buses: dict[str, list[asyncio.Queue]] = defaultdict(list)
_running_tasks: dict[str, asyncio.Task] = {}
_loops: dict[str, asyncio.AbstractEventLoop] = {}


def subscribe(session_id: str) -> asyncio.Queue:
    q: asyncio.Queue = asyncio.Queue(maxsize=2048)
    _buses[session_id].append(q)
    return q


def unsubscribe(session_id: str, q: asyncio.Queue) -> None:
    if session_id in _buses and q in _buses[session_id]:
        _buses[session_id].remove(q)


async def emit(session_id: str, type: str, payload: dict) -> None:
    """Persist + publish."""
    cdb.append_event(session_id, type, payload)
    for q in list(_buses.get(session_id, [])):
        try:
            q.put_nowait({"type": type, "payload": payload, "ts": time.time()})
        except asyncio.QueueFull:
            pass


# ---------------------------------------------------------------------------
# LLM streaming
# ---------------------------------------------------------------------------

_anthropic: anthropic.Anthropic | None = None


def _ac() -> anthropic.Anthropic:
    global _anthropic
    if _anthropic is None:
        _anthropic = anthropic.Anthropic()
    return _anthropic


async def _stream_curator(session_id: str, system: str, user: str,
                            *, max_tokens: int = MAX_OUTPUT_TOKENS) -> str:
    """Stream a curator turn to the bus."""
    loop = asyncio.get_running_loop()
    _loops[session_id] = loop

    def _do_stream() -> str:
        out: list[str] = []
        with _ac().messages.stream(
            model=ANTHROPIC_MODEL,
            max_tokens=max_tokens,
            temperature=0.2,
            system=system,
            messages=[{"role": "user", "content": user}],
        ) as stream:
            for delta in stream.text_stream:
                out.append(delta)
                _push_curator_delta(session_id, delta)
        return "".join(out)

    return await asyncio.to_thread(_do_stream)


def _push_curator_delta(session_id: str, delta: str) -> None:
    loop = _loops.get(session_id)
    if loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(
            emit(session_id, "thought_delta", {"text": delta}),
            loop,
        )
    except RuntimeError:
        pass


# ---------------------------------------------------------------------------
# JSON parse (same tolerance as extractor / refiner)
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
# Apply layer — translates a queued concept_action into DB writes
# ---------------------------------------------------------------------------

class CuratorViolation(RuntimeError):
    """Raised when an action breaks a curator-level invariant (e.g.
    membership cap, missing supporting edges, granularity-rule
    violation that the prompt couldn't catch). Routed to the UI as
    `action_invariant_rejected`."""


def _validate_pattern_sentence(sent: str) -> None:
    sent = (sent or "").strip()
    if not sent:
        raise CuratorViolation("pattern_sentence is empty")
    words = sent.split()
    if len(words) > 28:
        raise CuratorViolation(
            f"pattern_sentence has {len(words)} words; cap is ≤ 25-ish "
            "(soft limit 28). Tighten it."
        )
    if "concept of" in sent.lower() or "concept that" in sent.lower():
        raise CuratorViolation(
            "pattern_sentence is self-referential ('the concept of...'). "
            "It must state the regularity directly, not describe a concept."
        )


def _validate_membership(axiom_id: str, concept_id: str, confidence: float,
                          *, allow_existing_for_count: bool = True) -> None:
    if not (0.0 <= confidence <= 1.0):
        raise CuratorViolation(f"confidence {confidence} out of range [0, 1]")
    if confidence < 0.55:
        raise CuratorViolation(
            f"confidence {confidence:.2f} below the curator-rule floor 0.55 — "
            "do not propose memberships you wouldn't stand behind."
        )
    counts = cdb.membership_count_per_axiom()
    cur_count = counts.get(axiom_id, 0)
    # If already a member of this concept, the action is an UPSERT not
    # a new membership; don't double-count.
    existing = bool([m for m in cdb.list_memberships_for_axiom(axiom_id)
                     if m["concept_id"] == concept_id]) if allow_existing_for_count else False
    effective = cur_count if existing else cur_count + 1
    # The cap is a SOFT guard at the apply layer; the curator can
    # override by passing `force_extra_membership=true` in the payload
    # along with a cap_override_reason. We don't expose that field in
    # the prompt though — escalation is via prompt + manual approval.
    if effective > MAX_MEMBERSHIPS_PER_AXIOM:
        raise CuratorViolation(
            f"axiom {axiom_id} would have {effective} memberships "
            f"(cap is {MAX_MEMBERSHIPS_PER_AXIOM}). Either drop one of "
            f"its existing memberships first or justify the exception "
            "(rare)."
        )


def _resolve_axiom_or_raise(axiom_id: str) -> dict:
    a = base_db.get_axiom(axiom_id)
    if not a:
        raise CuratorViolation(f"unknown axiom: {axiom_id}")
    if a.get("status") != "approved":
        raise CuratorViolation(f"axiom {axiom_id} is not approved (status={a.get('status')})")
    return a


def _resolve_concept_or_raise(concept_id: str) -> dict:
    c = cdb.get_concept(concept_id)
    if not c:
        raise CuratorViolation(f"unknown concept: {concept_id}")
    if c.get("status") != "approved":
        raise CuratorViolation(f"concept {concept_id} is not approved")
    return c


def _check_supporting_axiom_edges(edge_ids: list[str], from_cid: str,
                                    to_cid: str) -> list[str]:
    """Validate that the supplied axiom edges actually CROSS between
    the two concepts (one endpoint a member of from_cid, other a
    member of to_cid). Returns the validated subset."""
    if len(edge_ids) < 2:
        raise CuratorViolation(
            "concept edge requires ≥ 2 supporting_axiom_edges (anti-inflation guard)"
        )
    from_axiom_ids = {m["axiom_id"]
                       for m in cdb.list_memberships_for_concept(from_cid)}
    to_axiom_ids = {m["axiom_id"]
                     for m in cdb.list_memberships_for_concept(to_cid)}
    valid: list[str] = []
    for eid in edge_ids:
        e = base_db.get_edge(eid)
        if not e or e.get("status") != "approved":
            continue
        f, t = e["from_axiom_id"], e["to_axiom_id"]
        crosses = ((f in from_axiom_ids and t in to_axiom_ids) or
                    (t in from_axiom_ids and f in to_axiom_ids))
        if crosses:
            valid.append(eid)
    if len(valid) < 2:
        raise CuratorViolation(
            f"only {len(valid)} of the supplied supporting edges actually "
            "cross between the two concepts. The concept-edge gate "
            "requires ≥ 2 cross-membership axiom-edges; either add more "
            "or fix the membership assignments first."
        )
    return valid


def apply_concept_action(action_id: str, *, decision: str) -> dict:
    """Apply a concept-action to the database.

    Returns a result dict with whatever ids/counts the action produced.
    Raises CuratorViolation when the action breaks an invariant that
    couldn't be enforced at proposal time.
    """
    action = cdb.get_action(action_id)
    if not action:
        raise RuntimeError(f"concept action {action_id} not found")
    if action["status"] != "pending":
        return {"already": action["status"]}

    typ = action["type"]
    payload = action["payload"] or {}
    sess_id = action["session_id"]

    try:
        result = _dispatch_apply(typ, payload, sess_id)
    except CuratorViolation:
        raise
    except Exception as e:
        # Mark the action errored so it doesn't sit pending forever.
        cdb.update_action_status(
            action_id, status="rejected", decision="error",
            notes=f"apply failed: {e}",
        )
        raise

    cdb.update_action_status(action_id, status="applied", decision=decision)
    return result


def _dispatch_apply(typ: str, p: dict, sess_id: str) -> dict:
    if typ == "create_concept":
        return _apply_create_concept(p, sess_id)
    if typ == "modify_concept":
        return _apply_modify_concept(p, sess_id)
    if typ == "merge_concepts":
        return _apply_merge_concepts(p, sess_id)
    if typ == "split_concept":
        return _apply_split_concept(p, sess_id)
    if typ == "delete_concept":
        return _apply_delete_concept(p, sess_id)
    if typ == "set_importance":
        return _apply_set_importance(p, sess_id)
    if typ == "add_membership":
        return _apply_add_membership(p, sess_id)
    if typ == "modify_membership":
        return _apply_modify_membership(p, sess_id)
    if typ == "remove_membership":
        return _apply_remove_membership(p, sess_id)
    if typ == "add_concept_edge":
        return _apply_add_concept_edge(p, sess_id)
    if typ == "modify_concept_edge":
        return _apply_modify_concept_edge(p, sess_id)
    if typ == "remove_concept_edge":
        return _apply_remove_concept_edge(p, sess_id)
    raise CuratorViolation(f"unknown action type: {typ}")


def _apply_create_concept(p: dict, sess_id: str) -> dict:
    # Mode guard: rebalance is for consolidation, not expansion.
    # Belt-and-suspenders against the LLM ignoring the rebalance
    # phase hint and trying to invent new concepts mid-cleanup.
    sess = cdb.get_session(sess_id)
    if sess and sess.get("mode") == "rebalance":
        raise CuratorViolation(
            "create_concept is forbidden in rebalance mode. Rebalance "
            "consolidates the catalogue (merge/split/modify/importance/"
            "membership tweaks). New concepts come from bootstrap or "
            "incremental runs, not from cleanup passes. If you found a "
            "genuinely missed pattern, file it for the next bootstrap "
            "pass — do not create it here."
        )
    label = (p.get("label") or "").strip()
    if not label:
        raise CuratorViolation("create_concept: label required")
    pattern = (p.get("pattern_sentence") or "").strip()
    _validate_pattern_sentence(pattern)
    definition = (p.get("definition") or "").strip()
    inclusion = (p.get("inclusion_criteria") or "").strip()
    exclusion = (p.get("exclusion_criteria") or "").strip()
    if not definition or not inclusion or not exclusion:
        raise CuratorViolation(
            "create_concept: definition, inclusion_criteria, and "
            "exclusion_criteria are all required"
        )
    importance = (p.get("importance") or "useful").strip()
    if importance not in ("pivotal", "strong", "useful", "peripheral"):
        raise CuratorViolation(f"create_concept: invalid importance {importance!r}")

    members = p.get("memberships") or []
    if not isinstance(members, list) or len(members) < 1:
        raise CuratorViolation(
            "create_concept: at least one membership required"
        )

    # Pre-validate ALL memberships so we don't half-create a concept.
    validated: list[dict] = []
    for m in members:
        aid = m.get("axiom_id")
        _ = _resolve_axiom_or_raise(aid)
        conf = float(m.get("confidence", 0.0))
        role = m.get("role") or "member"
        if role not in ("primary", "member", "tangential"):
            raise CuratorViolation(f"invalid membership role {role!r}")
        just = (m.get("justification") or "").strip()
        if not just:
            raise CuratorViolation(
                f"membership for {aid} missing justification"
            )
        # We'll validate the cap AFTER the concept is created (and we
        # record memberships) since the cap considers post-state.
        validated.append({"axiom_id": aid, "confidence": conf,
                            "role": role, "justification": just})

    cid = cdb.insert_concept(
        label=label, pattern_sentence=pattern, definition=definition,
        inclusion_criteria=inclusion, exclusion_criteria=exclusion,
        importance=importance, source_session_id=sess_id,
    )

    for m in validated:
        # Validate cap as we go (each upsert may push axiom over).
        _validate_membership(m["axiom_id"], cid, m["confidence"])
        cdb.upsert_membership(
            axiom_id=m["axiom_id"], concept_id=cid,
            role=m["role"], confidence=m["confidence"],
            justification=m["justification"],
            source_session_id=sess_id,
        )
    return {"concept_id": cid, "n_memberships": len(validated)}


def _apply_modify_concept(p: dict, sess_id: str) -> dict:
    cid = p.get("concept_id")
    cur = _resolve_concept_or_raise(cid)
    changes = p.get("changes") or {}
    if not changes:
        raise CuratorViolation("modify_concept: no changes supplied")
    allowed = {"label", "pattern_sentence", "definition",
                "inclusion_criteria", "exclusion_criteria", "importance"}
    bad = [k for k in changes if k not in allowed]
    if bad:
        raise CuratorViolation(f"modify_concept: invalid fields {bad}")
    if "pattern_sentence" in changes:
        _validate_pattern_sentence(changes["pattern_sentence"])
    if "importance" in changes and changes["importance"] not in (
            "pivotal", "strong", "useful", "peripheral"):
        raise CuratorViolation(
            f"modify_concept: invalid importance {changes['importance']!r}")
    reason = (p.get("version_reason") or "").strip() or "curator update"
    cdb.update_concept(
        cid, version_bump=True, reason=reason,
        source_session_id=sess_id, **changes,
    )
    return {"concept_id": cid, "fields": list(changes.keys())}


def _apply_merge_concepts(p: dict, sess_id: str) -> dict:
    winner = p.get("winner_id")
    loser = p.get("loser_id")
    if winner == loser:
        raise CuratorViolation("merge_concepts: winner and loser must differ")
    w = _resolve_concept_or_raise(winner)
    l = _resolve_concept_or_raise(loser)
    new_label = (p.get("merged_label") or w["label"]).strip()
    new_pattern = (p.get("merged_pattern_sentence") or w["pattern_sentence"]).strip()
    _validate_pattern_sentence(new_pattern)
    new_def = (p.get("merged_definition") or w["definition"]).strip()
    keep = set(p.get("memberships_to_keep") or [])

    # Move loser's memberships to winner (skipping ones not in `keep`).
    loser_members = cdb.list_memberships_for_concept(loser)
    transferred = 0
    for m in loser_members:
        aid = m["axiom_id"]
        if keep and aid not in keep:
            cdb.remove_membership(axiom_id=aid, concept_id=loser)
            continue
        # Use the higher of the two confidences if axiom already in winner.
        existing = [x for x in cdb.list_memberships_for_axiom(aid)
                     if x["concept_id"] == winner]
        new_conf = m["confidence"]
        if existing:
            new_conf = max(new_conf, existing[0]["confidence"])
        _validate_membership(aid, winner, new_conf, allow_existing_for_count=True)
        cdb.upsert_membership(
            axiom_id=aid, concept_id=winner,
            role=m["role"], confidence=new_conf,
            justification=f"transferred from merged concept "
                          f"{loser} ({l['label']!r}); orig: {m['justification']}",
            source_session_id=sess_id,
        )
        cdb.remove_membership(axiom_id=aid, concept_id=loser)
        transferred += 1

    cdb.update_concept(
        winner, version_bump=True,
        reason=f"merged with {loser} ({l['label']!r})",
        source_session_id=sess_id,
        label=new_label, pattern_sentence=new_pattern,
        definition=new_def,
    )
    cdb.supersede_concept(loser, reason=f"merged into {winner}",
                            source_session_id=sess_id)
    return {"winner_id": winner, "loser_id": loser, "transferred": transferred}


def _apply_split_concept(p: dict, sess_id: str) -> dict:
    cid = p.get("concept_id")
    cur = _resolve_concept_or_raise(cid)
    splits = p.get("splits") or []
    if len(splits) < 2:
        raise CuratorViolation("split_concept: need at least 2 splits")
    cur_members = cdb.list_memberships_for_concept(cid)
    cur_axiom_set = {m["axiom_id"] for m in cur_members}
    new_concepts: list[str] = []
    for s in splits:
        label = (s.get("label") or "").strip()
        pattern = (s.get("pattern_sentence") or "").strip()
        _validate_pattern_sentence(pattern)
        definition = (s.get("definition") or "").strip()
        inclusion = (s.get("inclusion_criteria") or "").strip()
        exclusion = (s.get("exclusion_criteria") or "").strip()
        importance = (s.get("importance") or "useful").strip()
        if importance not in ("pivotal", "strong", "useful", "peripheral"):
            raise CuratorViolation(f"invalid importance {importance!r}")
        axiom_ids = s.get("axiom_ids") or []
        if not axiom_ids:
            raise CuratorViolation(
                f"split: each split must claim at least one axiom"
            )
        if any(aid not in cur_axiom_set for aid in axiom_ids):
            raise CuratorViolation(
                "split: every split axiom must currently belong to the "
                "concept being split"
            )
        new_cid = cdb.insert_concept(
            label=label, pattern_sentence=pattern, definition=definition,
            inclusion_criteria=inclusion, exclusion_criteria=exclusion,
            importance=importance, source_session_id=sess_id,
        )
        new_concepts.append(new_cid)
        for aid in axiom_ids:
            mem = next((m for m in cur_members if m["axiom_id"] == aid), None)
            conf = mem["confidence"] if mem else 0.7
            role = mem["role"] if mem else "member"
            _validate_membership(aid, new_cid, conf)
            cdb.upsert_membership(
                axiom_id=aid, concept_id=new_cid,
                role=role, confidence=conf,
                justification=f"transferred from split of {cid}",
                source_session_id=sess_id,
            )
    cdb.supersede_concept(cid, reason=f"split into {new_concepts}",
                            source_session_id=sess_id)
    return {"split_from": cid, "new_concept_ids": new_concepts}


def _apply_delete_concept(p: dict, sess_id: str) -> dict:
    cid = p.get("concept_id")
    cur = _resolve_concept_or_raise(cid)
    n_members = len(cdb.list_memberships_for_concept(cid))
    if n_members > 5:
        raise CuratorViolation(
            f"delete_concept: concept has {n_members} memberships — "
            "deleting will orphan them. Either remove the memberships "
            "first (one per turn) or merge into another concept."
        )
    cdb.supersede_concept(cid, reason=p.get("reason") or "curator delete",
                            source_session_id=sess_id)
    return {"concept_id": cid, "members_orphaned": n_members}


def _apply_set_importance(p: dict, sess_id: str) -> dict:
    cid = p.get("concept_id")
    cur = _resolve_concept_or_raise(cid)
    imp = p.get("importance")
    if imp not in ("pivotal", "strong", "useful", "peripheral"):
        raise CuratorViolation(f"invalid importance {imp!r}")
    if cur["importance"] == imp:
        return {"concept_id": cid, "importance": imp, "changed": False}
    cdb.update_concept(
        cid, version_bump=True,
        reason=f"importance: {cur['importance']} → {imp}",
        source_session_id=sess_id, importance=imp,
    )
    return {"concept_id": cid, "importance": imp, "changed": True}


def _apply_add_membership(p: dict, sess_id: str) -> dict:
    aid = p.get("axiom_id"); cid = p.get("concept_id")
    _resolve_axiom_or_raise(aid); _resolve_concept_or_raise(cid)
    role = p.get("role") or "member"
    if role not in ("primary", "member", "tangential"):
        raise CuratorViolation(f"invalid membership role {role!r}")
    conf = float(p.get("confidence", 0.0))
    just = (p.get("justification") or "").strip()
    if not just:
        raise CuratorViolation("add_membership: justification required")
    _validate_membership(aid, cid, conf)
    cdb.upsert_membership(axiom_id=aid, concept_id=cid, role=role,
                            confidence=conf, justification=just,
                            source_session_id=sess_id)
    return {"axiom_id": aid, "concept_id": cid}


def _apply_modify_membership(p: dict, sess_id: str) -> dict:
    aid = p.get("axiom_id"); cid = p.get("concept_id")
    _resolve_axiom_or_raise(aid); _resolve_concept_or_raise(cid)
    existing = [m for m in cdb.list_memberships_for_axiom(aid)
                 if m["concept_id"] == cid]
    if not existing:
        raise CuratorViolation(
            "modify_membership: no current membership — use add_membership"
        )
    role = p.get("role") or existing[0]["role"]
    conf = float(p.get("confidence", existing[0]["confidence"]))
    just = (p.get("justification") or existing[0]["justification"]).strip()
    if role not in ("primary", "member", "tangential"):
        raise CuratorViolation(f"invalid membership role {role!r}")
    cdb.upsert_membership(axiom_id=aid, concept_id=cid, role=role,
                            confidence=conf, justification=just,
                            source_session_id=sess_id)
    return {"axiom_id": aid, "concept_id": cid}


def _apply_remove_membership(p: dict, sess_id: str) -> dict:
    aid = p.get("axiom_id"); cid = p.get("concept_id")
    cdb.remove_membership(axiom_id=aid, concept_id=cid)
    return {"axiom_id": aid, "concept_id": cid}


def _apply_add_concept_edge(p: dict, sess_id: str) -> dict:
    f = p.get("from_concept_id"); t = p.get("to_concept_id")
    if f == t:
        raise CuratorViolation("add_concept_edge: self-loop not allowed")
    _resolve_concept_or_raise(f); _resolve_concept_or_raise(t)
    typ = p.get("type")
    if typ not in cdb.CONCEPT_EDGE_TYPES:
        raise CuratorViolation(f"invalid concept edge type {typ!r}")
    nat = (p.get("natural") or "").strip()
    if not nat:
        raise CuratorViolation("add_concept_edge: natural required")
    strength = p.get("strength") or "usual"
    supporting = p.get("supporting_axiom_edges") or []
    valid = _check_supporting_axiom_edges(supporting, f, t)
    eid = cdb.insert_concept_edge(
        from_concept_id=f, to_concept_id=t, type=typ,
        natural=nat, strength=strength,
        supporting_axiom_edges=valid,
        source_session_id=sess_id,
    )
    return {"edge_id": eid}


def _apply_modify_concept_edge(p: dict, sess_id: str) -> dict:
    eid = p.get("edge_id")
    edges = cdb.list_concept_edges()
    cur = next((e for e in edges if e["id"] == eid), None)
    if not cur:
        raise CuratorViolation(f"unknown concept edge: {eid}")
    changes = p.get("changes") or {}
    nat = changes.get("natural", cur["natural"])
    typ = changes.get("type", cur["type"])
    if typ not in cdb.CONCEPT_EDGE_TYPES:
        raise CuratorViolation(f"invalid concept edge type {typ!r}")
    strength = changes.get("strength", cur["strength"])
    supporting = changes.get("supporting_axiom_edges", cur["supporting_axiom_edges"])
    if "supporting_axiom_edges" in changes:
        supporting = _check_supporting_axiom_edges(
            supporting, cur["from_concept_id"], cur["to_concept_id"],
        )
    cdb.remove_concept_edge(eid)
    new_eid = cdb.insert_concept_edge(
        from_concept_id=cur["from_concept_id"],
        to_concept_id=cur["to_concept_id"],
        type=typ, natural=nat, strength=strength,
        supporting_axiom_edges=supporting,
        source_session_id=sess_id,
    )
    return {"old_edge_id": eid, "new_edge_id": new_eid}


def _apply_remove_concept_edge(p: dict, sess_id: str) -> dict:
    eid = p.get("edge_id")
    cdb.remove_concept_edge(eid)
    return {"edge_id": eid}


# ---------------------------------------------------------------------------
# Per-step waiter (mirrors extractor / refiner)
# ---------------------------------------------------------------------------

async def _wait_for_step_resolution(session_id: str, action_id: str) -> None:
    """Block until the step's action is resolved."""
    while True:
        sess = cdb.get_session(session_id)
        if not sess or sess["status"] in ("paused", "stopped", "done"):
            return
        action = cdb.get_action(action_id)
        if not action:
            return
        if action["status"] in ("applied", "rejected"):
            return
        if sess["approval_mode"] == "auto" and action["status"] == "pending":
            try:
                result = apply_concept_action(action_id, decision="auto")
                await emit(session_id, "action_applied",
                           {"action_id": action_id, "result": result, "by": "auto"})
            except CuratorViolation as cv:
                cdb.update_action_status(
                    action_id, status="rejected",
                    decision="invariant", notes=str(cv),
                )
                await emit(session_id, "action_invariant_rejected",
                           {"action_id": action_id, "reason": str(cv)})
            except Exception as e:
                await emit(session_id, "action_error",
                           {"action_id": action_id, "error": str(e)})
            return
        await asyncio.sleep(0.25)


# ---------------------------------------------------------------------------
# Queue construction (per-mode candidate ordering)
# ---------------------------------------------------------------------------

def _build_queue(mode: str, scope: dict) -> tuple[list[dict], list[dict]]:
    """Build the candidate queue for this mode.

    Returns (clusters, bridges).

    The CLUSTER queue feeds Phase 1 (concept creation/extension/skip).
    The BRIDGE queue feeds Phase 3 (concept-edge proposal). Phase 2
    (assigning unassigned axioms) is handled implicitly: after Phase 1
    drains, the curator gets `unassigned_axioms` in the prompt with a
    next-phase hint to work through them.

    Same builder for all modes — only the input axiom set varies.
    """
    if mode == "bootstrap":
        clusters = clustering.generate_candidate_clusters()
    elif mode == "incremental":
        scope_axiom_ids = scope.get("new_axiom_ids") or []
        if not scope_axiom_ids and scope.get("essay_slug"):
            # If only an essay slug is given, take all axioms from that
            # essay that have NO concept membership yet.
            essay_axioms = base_db.list_axioms(
                essay_slug=scope["essay_slug"], limit=2000,
            )
            mem_counts = cdb.membership_count_per_axiom()
            scope_axiom_ids = [a["id"] for a in essay_axioms
                                 if mem_counts.get(a["id"], 0) == 0]
        clusters = clustering.generate_candidate_clusters(
            axiom_ids=scope_axiom_ids,
        )
    elif mode == "rebalance":
        # Rebalance walks the EXISTING concept catalogue. We seed
        # candidates from clusters BUT also surface concepts that look
        # bloated (>= 8 members and avg pairwise sim < 0.7) or stale
        # (no edits since last bootstrap, divergent from member axiom
        # distribution). For now, we surface clusters of every concept's
        # members so the curator can decide split/merge/relabel.
        clusters = []
        for c in cdb.list_concepts():
            members = cdb.list_memberships_for_concept(c["id"])
            if not members:
                continue
            # Wrap the concept's current members as a "candidate" so
            # the curator sees them in the same shape as bootstrap.
            cluster = clustering.generate_candidate_clusters(
                axiom_ids=[m["axiom_id"] for m in members],
            )
            for cl in cluster:
                cl["seed_concept_id"] = c["id"]
                cl["seed_concept_label"] = c["label"]
            clusters.extend(cluster)
    else:
        raise ValueError(f"unknown curator mode: {mode}")

    edges = base_db.list_edges(limit=20_000)
    bridges = clustering.cross_cluster_bridge_candidates(
        clusters=clusters, edges=edges, min_axiom_edges=2,
    )
    return clusters, bridges


# ---------------------------------------------------------------------------
# Per-turn prompt assembly
# ---------------------------------------------------------------------------

def _format_history(history: list[dict], cap: int = 8) -> str:
    if not history:
        return "(no actions yet — this is your first turn)"
    lines = []
    for h in history[-cap:]:
        status = h.get("status", "?")
        notes = h.get("notes") or ""
        lines.append(
            f"  - {h['id']}  type={h['type']}  status={status}\n"
            f"      reason: {h.get('reason', '')[:200]}"
            + (f"\n      notes: {notes[:240]}" if status in ("rejected",) and notes else "")
        )
    return "\n".join(lines)


_MMR_LAMBDA = 0.7


def _seed_text_for(current: dict | None,
                    axioms_by_id: dict[str, dict]) -> str | None:
    """Build a short signature string for the LLM's current candidate.

    The signature is what we embed to rank existing concepts by relevance.

      * Rebalance: the seed concept's label + pattern_sentence + definition
        (the canonical signature of the concept being reviewed).
      * Bootstrap / incremental: the concatenated naturals of the candidate
        cluster's first few axioms (no concept exists yet for the cluster).

    Returns None if we have nothing to embed (curator falls back to the
    deterministic alphabetical ordering).
    """
    if not current:
        return None
    seed_cid = current.get("seed_concept_id")
    if seed_cid:
        seed_concept = cdb.get_concept(seed_cid)
        if seed_concept:
            label = (seed_concept.get("label") or "").strip()
            ps = (seed_concept.get("pattern_sentence") or "").strip()
            defn = (seed_concept.get("definition") or "").strip()
            txt = ". ".join(p for p in (label, ps, defn) if p)
            return txt or None
    parts: list[str] = []
    for aid in (current.get("axiom_ids") or [])[:6]:
        a = axioms_by_id.get(aid)
        if a and a.get("natural"):
            parts.append(a["natural"])
    return " | ".join(parts) if parts else None


def _hybrid_select_concepts(*, concepts: list[dict], seed_text: str,
                              top_similar: int, random_extra: int,
                              step_seed: int) -> list[dict]:
    """Return concepts most useful for the curator THIS turn.

    Two layers:

      1. Top-N most semantically similar to `seed_text`, picked with MMR
         so the list isn't 15 paraphrases of the same concept. This is
         where merge candidates surface — the alphabetical-only ordering
         hid them behind ~6x average alphabetical distance, so the LLM
         almost never saw a duplicate of its seed and produced ~0 merges.

      2. Stratified-random extras across the importance ladder
         (pivotal/strong/useful/peripheral) so the curator keeps
         peripheral vision of the catalogue. Without this layer pure
         semantic ranking creates an echo chamber inside one topic
         neighborhood and the curator over-merges.

    The random layer is seeded by `(seed_text, step_seed)` so the same
    turn is reproducible (debuggable A/B), but different turns sample
    different extras (full-coverage over the run).
    """
    seed_vec = embeddings.embed_one(seed_text)

    def _concept_text(c: dict) -> str:
        return (c.get("pattern_sentence")
                or f"{c.get('label', '')} — {c.get('definition', '')}")

    texts = [_concept_text(c) for c in concepts]
    vecs = embeddings.embed_batch(texts)
    if len(vecs) != len(concepts):
        return concepts[: top_similar + random_extra]

    sims = [embeddings.cosine(seed_vec, v) for v in vecs]
    order = sorted(range(len(concepts)), key=lambda i: sims[i], reverse=True)

    head = order[: max(top_similar * 4, 40)]
    selected: list[int] = []
    while head and len(selected) < top_similar:
        best_idx = None
        best_score = -1e9
        for i in head:
            if i in selected:
                continue
            relevance = sims[i]
            if not selected:
                redundancy = 0.0
            else:
                redundancy = max(embeddings.cosine(vecs[i], vecs[j])
                                  for j in selected)
            score = _MMR_LAMBDA * relevance - (1 - _MMR_LAMBDA) * redundancy
            if score > best_score:
                best_score = score
                best_idx = i
        if best_idx is None:
            break
        selected.append(best_idx)
        head = [i for i in head if i != best_idx]

    chosen_set = set(selected)
    remaining = [i for i in range(len(concepts)) if i not in chosen_set]
    rng = random.Random((hash(seed_text) ^ step_seed) & 0xFFFFFFFF)

    buckets: dict[str, list[int]] = {
        "pivotal": [], "strong": [], "useful": [], "peripheral": [],
    }
    for i in remaining:
        b = (concepts[i].get("importance") or "useful").lower()
        if b not in buckets:
            b = "useful"
        buckets[b].append(i)
    for b in buckets:
        rng.shuffle(buckets[b])

    extras: list[int] = []
    bucket_order = ["pivotal", "strong", "useful", "peripheral"]
    while len(extras) < random_extra:
        added = False
        for b in bucket_order:
            if len(extras) >= random_extra:
                break
            if buckets[b]:
                extras.append(buckets[b].pop())
                added = True
        if not added:
            break

    return [concepts[i] for i in selected + extras]


def _format_existing_concepts(*, seed_text: str | None = None,
                                top_similar: int = 15,
                                random_extra: int = 10,
                                step_seed: int = 0) -> str:
    """Render the existing-concepts block the LLM sees each turn.

    With `seed_text` supplied, returns a hybrid selection — top
    semantically-relevant concepts (MMR-de-duplicated) plus a stratified
    sample across the importance ladder. Without it, falls back to the
    original alphabetical slice (safe default for tests / dry runs).
    """
    concepts = cdb.list_concepts()
    if not concepts:
        return "  (none yet — the catalogue is empty; expect to create_concept this turn)"

    target = min(top_similar + random_extra, len(concepts))
    if len(concepts) <= target or not seed_text:
        chosen = concepts[:target]
        suffix_note = ""
    else:
        try:
            chosen = _hybrid_select_concepts(
                concepts=concepts,
                seed_text=seed_text,
                top_similar=top_similar,
                random_extra=random_extra,
                step_seed=step_seed,
            )
            suffix_note = (
                f"  … and {len(concepts) - len(chosen)} more (omitted; "
                f"selection = top {top_similar} most semantically "
                f"similar to the current candidate, de-duplicated by MMR, "
                f"plus {random_extra} sampled across the importance ladder "
                f"so you keep peripheral vision of the catalogue)"
            )
        except Exception:
            chosen = concepts[:target]
            suffix_note = (f"  … and {len(concepts) - len(chosen)} more "
                            "(omitted; semantic ranking unavailable, "
                            "falling back to alphabetical)")

    lines = []
    for c in chosen:
        members = cdb.list_memberships_for_concept(c["id"])
        lines.append(prompts.format_concept_for_prompt(c, members[:5]))
    if suffix_note:
        lines.append(suffix_note)
    return "\n\n".join(lines)


def _format_unassigned_block(unassigned: list[dict], cap: int = 15) -> str:
    if not unassigned:
        return "  (every approved axiom currently has at least one concept membership)"
    by_id = {a["id"]: a for a in unassigned}
    lines = ["The following axioms have NO concept membership yet. After "
             "the candidate queue is drained, work through these by either "
             "add_membership (to a fitting existing concept) or create_concept "
             "(if a new pattern emerges from the unassigned set):\n"]
    for a in unassigned[:cap]:
        lines.append(prompts.format_axiom_for_prompt(by_id[a["id"]]))
    if len(unassigned) > cap:
        lines.append(f"  … and {len(unassigned) - cap} more (omitted)")
    return "\n".join(lines)


def _format_bridge_queue(bridges: list[dict],
                          concepts_by_seed: dict[str, dict],
                          axiom_to_concepts: dict[str, list[str]],
                          cap: int = 12) -> str:
    """Format the BRIDGE queue (Phase 3 — concept edges).

    Each bridge becomes "concept A ↔ concept B, supported by N
    axiom-edges". The curator picks an edge type and proposes
    add_concept_edge with the supporting list.
    """
    if not bridges:
        return "  (no cross-cluster bridges with ≥ 2 supporting axiom-edges)"

    lines = []
    for b in bridges[:cap]:
        # Map candidate clusters to concept ids via the axioms that
        # ended up in them. A bridge is meaningful only when both
        # candidates have a real concept to point to.
        from_axioms = [aid for aid in concepts_by_seed.get(b["from_candidate_id"], {}).get("axiom_ids", [])]
        to_axioms = [aid for aid in concepts_by_seed.get(b["to_candidate_id"], {}).get("axiom_ids", [])]
        from_cids = sorted({cid for aid in from_axioms
                              for cid in axiom_to_concepts.get(aid, [])})
        to_cids = sorted({cid for aid in to_axioms
                            for cid in axiom_to_concepts.get(aid, [])})
        et = ", ".join(f"{k}={v}" for k, v in b["edge_type_counts"].items())
        lines.append(
            f"  bridge candidate ({b['from_candidate_id']} → "
            f"{b['to_candidate_id']})  axiom-edges={len(b['axiom_edge_ids'])}  ({et})\n"
            f"      from-side concept candidates: {from_cids or '(none yet — Phase 1 must finish first)'}\n"
            f"      to-side   concept candidates: {to_cids or '(none yet)'}\n"
            f"      supporting edge ids: {b['axiom_edge_ids'][:8]}"
            + (f" + {len(b['axiom_edge_ids']) - 8} more" if len(b['axiom_edge_ids']) > 8 else "")
        )
    return "\n\n".join(lines)


def _phase_hint(*, queue_remaining: int, unassigned_remaining: int,
                  bridges_remaining: int, mode: str) -> str:
    """Tell the curator which TACTICAL action menu applies right now.

    The phase hint is mode-aware. The underlying decision principles
    (granularity rule, multi-membership cap, evidence gates, etc.) all
    live in CURATOR_SYS and never change. The hint only narrows the
    *menu of actions* the curator should choose from this turn:

      * bootstrap / incremental Phase 1 → catalogue is being built or
        extended. Menu: create_concept / add_membership / split / skip.
      * rebalance Phase 1 → catalogue exists; we are here to
        CONSOLIDATE, not expand. Menu: merge_concepts / split_concept /
        modify_concept / set_importance / remove_membership /
        add_membership / skip. create_concept is forbidden in
        rebalance — that mode never adds new concepts (if the curator
        finds a genuinely new pattern that was missed, the right call
        is to file it for the next bootstrap/incremental run, not to
        invent a concept during cleanup).

    This split is the difference between "the catalogue is empty,
    fill it in" (bootstrap) and "the catalogue exists, clean it up"
    (rebalance). Without it the rebalance LLM treats every candidate
    as a fresh-creation opportunity and the catalogue inflates instead
    of consolidating — which is exactly the failure that motivated
    this guard.
    """
    if queue_remaining > 0:
        if mode == "rebalance":
            return ("Rebalance Phase 1 (catalogue cleanup, NOT expansion): "
                    "the current candidate is a sub-cluster of axioms "
                    "drawn from an EXISTING concept (the seed_concept_id "
                    "shown in the candidate block above). Your job is to "
                    "evaluate the SEED CONCEPT and decide whether the "
                    "catalogue would be cleaner after one of these "
                    "actions:\n"
                    "  • merge_concepts — the seed concept overlaps so "
                    "much with another existing concept that they should "
                    "be one (look at the EXISTING CONCEPTS block; this is "
                    "the most common rebalance action).\n"
                    "  • split_concept — the seed concept lumps two "
                    "distinct patterns and should become two concepts.\n"
                    "  • modify_concept — the label, pattern_sentence, "
                    "definition, or criteria need refinement (e.g. "
                    "wording is vague, criteria miss a nuance).\n"
                    "  • set_importance — current importance is wrong "
                    "(too many 'useful' concepts that should be 'strong' "
                    "or 'pivotal'; trivial concepts that should be "
                    "'peripheral').\n"
                    "  • remove_membership — a current member doesn't "
                    "actually fit the seed concept's pattern.\n"
                    "  • add_membership — the candidate exposes a "
                    "missed multi-membership opportunity to ANOTHER "
                    "existing concept (not to the seed).\n"
                    "  • skip — the seed concept is well-formed, all "
                    "members fit, importance is right, no overlap with "
                    "another concept. This is a perfectly valid "
                    "outcome and is expected to be the most common.\n"
                    "FORBIDDEN this turn: create_concept. Rebalance "
                    "consolidates, it does not expand. ONE action.")
        return ("Phase 1 (concept creation/extension): the candidate "
                "queue still has work. Address the current candidate "
                "with create_concept, add_membership (to an existing "
                "concept that already covers the pattern), split, or "
                "skip. ONE action this turn.")
    if unassigned_remaining > 0:
        return ("Phase 2 (assign unassigned axioms): the cluster queue "
                "is empty. Now work through the UNASSIGNED AXIOMS "
                "block. Prefer add_membership to an existing concept "
                "if one fits the pattern; create_concept only when an "
                "axiom genuinely starts a new pattern. ONE action.")
    if bridges_remaining > 0:
        return ("Phase 3 (concept edges): all axioms are assigned. Now "
                "consider the BRIDGE QUEUE — propose add_concept_edge "
                "for situational relations between concepts that have "
                "≥ 2 supporting axiom-edges. ONE edge per turn.")
    if mode == "rebalance":
        return ("Rebalance pass: every concept's members have been "
                "reviewed. If you can still see a clear merge/split/"
                "relabel/importance change that improves the catalogue, "
                "propose it. Otherwise emit decision=done with a "
                "one-sentence summary of the changes made.")
    return ("All three phases drained. Emit decision=done with a "
            "one-sentence summary of what was accomplished.")


def _scope_summary(mode: str, scope: dict) -> str:
    if mode == "bootstrap":
        return ("BOOTSTRAP — clean-slate run over the entire approved "
                "axiom set. Build the initial concept catalogue.")
    if mode == "incremental":
        bits = []
        if scope.get("essay_slug"):
            bits.append(f"essay = {scope['essay_slug']}")
        if scope.get("new_axiom_ids"):
            bits.append(f"new axiom set = {len(scope['new_axiom_ids'])} ids")
        s = ", ".join(bits) if bits else "(no scope filter)"
        return ("INCREMENTAL — extending the existing concept catalogue. "
                "Scope: " + s + ". Strongly prefer add_membership to an "
                "existing concept BEFORE creating a new one — this is "
                "the anti-fragmentation guard. The same granularity rule "
                "still applies to any new concept you create.")
    if mode == "rebalance":
        flagged = scope.get("flagged_concept_ids") or []
        return ("REBALANCE — periodic catalogue review. " + (
            f"Flagged concepts: {flagged}." if flagged else
            "No specific flagged set; reviewing the whole catalogue."
        ) + " Look for merge/split/relabel/importance updates that "
            "improve coherence. The granularity rule still applies — "
            "a clean rebalance leaves every surviving concept passing "
            "the pattern-sentence test.")
    return mode


# ---------------------------------------------------------------------------
# Action proposal — translate JSON to a queued action
# ---------------------------------------------------------------------------

def _propose_action(*, action_dict: dict, session_id: str,
                     candidate_id: str | None) -> dict | None:
    typ = (action_dict.get("type") or "").strip()
    if typ not in cdb.VALID_ACTION_TYPES:
        return None
    payload = action_dict.get("payload") or {}
    reason = action_dict.get("reason") or "(no reason given)"
    return cdb.create_action(
        type=typ, payload=payload, reason=reason,
        session_id=session_id, candidate_id=candidate_id,
    )


# ---------------------------------------------------------------------------
# Session driver — the loop
# ---------------------------------------------------------------------------

async def run_session(session_id: str) -> None:
    sess = cdb.get_session(session_id)
    if not sess:
        return
    mode = sess["mode"]
    scope = sess.get("scope") or {}
    step_budget = sess["step_budget"] or 0

    clusters, bridges = _build_queue(mode, scope)
    cdb.update_session(session_id, candidate_count=len(clusters))

    await emit(session_id, "session_started", {
        "mode": mode,
        "scope": scope,
        "candidate_count": len(clusters),
        "bridge_count": len(bridges),
        "approval_mode": sess["approval_mode"],
        "step_budget": step_budget,
        "corpus_stats_pre": cdb.corpus_stats(),
    })

    # Index clusters & bridges so we can advance pointers cheaply.
    cluster_queue = list(clusters)
    bridge_queue = list(bridges)

    # Two distinct safety counters — see ERROR_BUDGET / SKIP_BUDGET above
    # for why we no longer collapse skips into the no-action bucket.
    error_streak = 0
    skip_streak = 0
    error_budget = ERROR_BUDGET.get(mode, 4)
    skip_budget = SKIP_BUDGET.get(mode, 25)
    step = 0
    addressed_candidates: set[str] = set()
    skipped_candidates: set[str] = set()

    # Lookup fillable each turn — concept & membership state changes.
    while True:
        # Hard-stop conditions.
        if step_budget and step >= step_budget:
            await emit(session_id, "session_budget_exhausted",
                       {"step": step, "budget": step_budget})
            break

        sess = cdb.get_session(session_id)
        if not sess or sess["status"] == "stopped":
            await emit(session_id, "session_stopped", {"at_step": step})
            return
        while sess and sess["status"] == "paused":
            await emit(session_id, "session_paused", {"at_step": step})
            await asyncio.sleep(0.5)
            sess = cdb.get_session(session_id)
            if sess and sess["status"] == "running":
                await emit(session_id, "session_resumed", {"at_step": step})
                break
            if sess and sess["status"] == "stopped":
                return

        cdb.update_session(session_id, step_count=step + 1)

        # Refresh queue/state each turn.
        all_axioms = base_db.list_axioms(limit=10_000)
        axioms_by_id = {a["id"]: a for a in all_axioms}
        unassigned = cdb.list_unassigned_axioms(limit=2000)
        history = cdb.list_actions(session_id=session_id, limit=200)

        # Drop any candidates whose axioms are now FULLY assigned (the
        # incremental case after Phase 2). Stable iteration order.
        cluster_queue = [c for c in cluster_queue
                          if c["candidate_id"] not in addressed_candidates
                          and c["candidate_id"] not in skipped_candidates]

        current = cluster_queue[0] if cluster_queue else None

        # Concept ↔ axiom indexes for the bridge queue formatter.
        concepts_by_seed: dict[str, dict] = {}
        for c in clusters:
            concepts_by_seed[c["candidate_id"]] = c
        axiom_to_concepts: dict[str, list[str]] = defaultdict(list)
        for c_row in cdb.list_concepts():
            for m in cdb.list_memberships_for_concept(c_row["id"]):
                axiom_to_concepts[m["axiom_id"]].append(c_row["id"])

        candidate_block = (
            prompts.format_candidate_for_prompt(current, axioms_by_id)
            + (f"\n      coherence flag: avg_pairwise_sim={current['avg_pairwise_sim']:.3f} "
                "(< 0.65 — consider split or skip)" if current["avg_pairwise_sim"] < LOW_COHERENCE_FLOOR else "")
            + (f"\n      seed concept (rebalance): "
                f"{current.get('seed_concept_id')} ({current.get('seed_concept_label')})"
                if current.get("seed_concept_id") else "")
        ) if current else None

        # Phase logic — what does the curator look at next?
        queue_remaining = len(cluster_queue)
        unassigned_remaining = len(unassigned)
        bridges_remaining = len(bridge_queue)
        phase_hint = _phase_hint(
            queue_remaining=queue_remaining,
            unassigned_remaining=unassigned_remaining,
            bridges_remaining=bridges_remaining,
            mode=mode,
        )

        # Decide what extra signal block to include this turn.
        extras: list[str] = []
        if queue_remaining == 0 and unassigned_remaining > 0:
            extras.append("UNASSIGNED AXIOMS (next phase target):\n"
                          + _format_unassigned_block(unassigned, cap=15))
        if queue_remaining == 0 and unassigned_remaining == 0 and bridges_remaining > 0:
            extras.append("BRIDGE QUEUE (concept-edge candidates with "
                          "≥ 2 supporting axiom-edges):\n"
                          + _format_bridge_queue(bridge_queue,
                                                   concepts_by_seed,
                                                   axiom_to_concepts))
        # Always include corpus stats so the curator can self-pace.
        stats = cdb.corpus_stats()
        extras.append(
            f"CORPUS COVERAGE\n"
            f"  concepts: {stats['n_concepts']}  memberships: {stats['n_memberships']}  "
            f"concept_edges: {stats['n_concept_edges']}\n"
            f"  axiom coverage: {stats['n_axioms_assigned']} / "
            f"{stats['n_axioms_total']} "
            f"({100 * stats['axiom_coverage_fraction']:.1f}%)\n"
            f"  avg memberships/assigned axiom: "
            f"{stats['avg_memberships_per_assigned_axiom']:.2f}  (cap 3)\n"
            f"  importance dist: {stats['importance_dist']}\n"
            f"  edge type dist:  {stats['edge_type_dist']}"
        )

        queue_summary = (
            f"  cluster queue: {queue_remaining} remaining "
            f"(addressed: {len(addressed_candidates)}, "
            f"skipped: {len(skipped_candidates)})\n"
            f"  unassigned axioms: {unassigned_remaining}\n"
            f"  bridge candidates: {bridges_remaining}"
        )

        seed_text = _seed_text_for(current, axioms_by_id)
        user_prompt = prompts.build_user_prompt(
            mode=mode,
            scope_summary=_scope_summary(mode, scope),
            queue_summary=queue_summary,
            candidate_block=candidate_block,
            existing_concepts_block=_format_existing_concepts(
                seed_text=seed_text,
                top_similar=15,
                random_extra=10,
                step_seed=step,
            ),
            phase_hint=phase_hint,
            history_block=_format_history(history, cap=8),
            step_idx=step, step_budget=step_budget,
            extra_signals="\n\n".join(extras),
        )

        await emit(session_id, "step_start",
                   {"step": step + 1, "phase_hint": phase_hint,
                    "queue_remaining": queue_remaining,
                    "unassigned_remaining": unassigned_remaining,
                    "bridges_remaining": bridges_remaining})
        try:
            text = await _stream_curator(session_id, prompts.CURATOR_SYS,
                                          user_prompt)
        except Exception as e:
            await emit(session_id, "step_error",
                       {"step": step + 1, "error": str(e)})
            error_streak += 1
            step += 1
            if error_streak >= error_budget:
                await emit(session_id, "session_error_budget_exhausted",
                           {"step": step, "budget": error_budget,
                            "reason": "consecutive step_error / network failures"})
                break
            continue
        await emit(session_id, "step_end",
                   {"step": step + 1, "chars": len(text)})

        parsed = _extract_json(text)
        if not parsed:
            await emit(session_id, "parse_error",
                       {"step": step + 1, "head": text[:400]})
            error_streak += 1
            step += 1
            if error_streak >= error_budget:
                await emit(session_id, "session_error_budget_exhausted",
                           {"step": step, "budget": error_budget,
                            "reason": "consecutive parse_error"})
                break
            continue

        decision = parsed.get("decision")
        addressed_id = parsed.get("addressed_candidate_id")

        if decision == "done":
            await emit(session_id, "done_called", {
                "step": step + 1,
                "reason": parsed.get("done_reason") or "(no reason given)",
            })
            break

        if decision == "skip":
            cand_id = addressed_id or (current["candidate_id"] if current else None)
            if cand_id:
                skipped_candidates.add(cand_id)
            await emit(session_id, "candidate_skipped", {
                "candidate_id": cand_id,
                "reason": parsed.get("skip_reason") or "(no reason)",
            })
            # A skip is correct work, not an error. It only ends the
            # session if we see an *uninterrupted* run of skip_budget
            # of them — meaning the curator has decided every recent
            # candidate is fine. error_streak is independently reset
            # because the LLM produced clean parseable output.
            error_streak = 0
            skip_streak += 1
            step += 1
            if skip_streak >= skip_budget:
                await emit(session_id, "session_skip_budget_exhausted",
                           {"step": step, "budget": skip_budget,
                            "reason": "long uninterrupted run of clean skips — "
                                      "catalogue is likely fully addressed"})
                break
            continue

        action_dict = parsed.get("action") or {}
        cand_id = addressed_id or (current["candidate_id"] if current else None)
        action = _propose_action(action_dict=action_dict,
                                  session_id=session_id,
                                  candidate_id=cand_id)
        if not action:
            await emit(session_id, "invalid_action",
                       {"step": step + 1, "raw": action_dict})
            error_streak += 1
            step += 1
            if error_streak >= error_budget:
                await emit(session_id, "session_error_budget_exhausted",
                           {"step": step, "budget": error_budget,
                            "reason": "consecutive invalid_action"})
                break
            continue
        # Real action proposed — reset BOTH counters.
        error_streak = 0
        skip_streak = 0
        if cand_id and cand_id != "tail":
            addressed_candidates.add(cand_id)
        await emit(session_id, "action_proposed", action)

        # Auto vs manual.
        if sess["approval_mode"] == "auto":
            try:
                result = apply_concept_action(action["id"], decision="auto")
                await emit(session_id, "action_applied",
                           {"action_id": action["id"], "result": result, "by": "auto"})
            except CuratorViolation as cv:
                cdb.update_action_status(
                    action["id"], status="rejected",
                    decision="invariant", notes=str(cv),
                )
                await emit(session_id, "action_invariant_rejected",
                           {"action_id": action["id"], "reason": str(cv)})
            except Exception as e:
                await emit(session_id, "action_error",
                           {"action_id": action["id"], "error": str(e)})
        else:
            await _wait_for_step_resolution(session_id, action["id"])

        step += 1

    # Wrap up.
    cdb.update_session(session_id, status="done", finished_at=time.time())
    await emit(session_id, "session_done", {
        "step_count": step,
        "addressed_candidates": len(addressed_candidates),
        "skipped_candidates": len(skipped_candidates),
        "corpus_stats_post": cdb.corpus_stats(),
    })


def start_in_background(session_id: str) -> None:
    if session_id in _running_tasks and not _running_tasks[session_id].done():
        return
    task = asyncio.create_task(run_session(session_id))
    _running_tasks[session_id] = task

    def _on_done(t: asyncio.Task) -> None:
        _running_tasks.pop(session_id, None)
        if t.exception():
            import traceback
            tb = "".join(traceback.format_exception(t.exception()))
            try:
                asyncio.create_task(emit(session_id, "fatal", {"trace": tb[-2000:]}))
            except RuntimeError:
                pass

    task.add_done_callback(_on_done)
