"""Post-extraction refinement.

After the extractor finishes a passage-by-passage sweep, the Refiner
takes a holistic second pass:

  * It sees the entire essay (every paragraph) at once, not one passage
    at a time.
  * It sees the entire current graph (every approved axiom + edge +
    predicate, not just this essay's).
  * It proposes ONE action per turn — add_edge, add_axiom, modify_*,
    merge_axioms, delete_*, or `done` — with a rich reason.
  * Each turn's action is gated through the SAME approval queue the
    extractor uses, so manual / auto modes work identically.
  * Before the first action, we take a SNAPSHOT of the entire graph.
    The user can restore that snapshot in one click, undoing the whole
    refine pass if it produces unwanted edits.
  * Every RISKY action (delete / merge / modify) is also gated through
    an INVARIANT CHECK: paragraph_coverage cannot decrease for any
    essay, and verbatim_diversity cannot drop below 90% of the
    session-start value. Either gate triggers an automatic rejection
    with an audit reason.
  * Hard cap: 30 LLM steps per session OR 3 successive no-action turns
    OR explicit `done`.

The Refiner shares the SSE bus, the action queue, the apply machinery
and the streaming primitives with the extractor — see `extractor.py`
for those internals. We only add: the per-step prompt, the loop, and
the invariant gate.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from ..config import ANTHROPIC_MODEL, ESSAYS_DIR
from ..ingest import parse_essay, chunk_essay
from .. import embeddings as emb
from . import db
from .extractor import (
    apply_action, commit_action as _commit_action_unsafe, emit,
    reject_action, _stream_extract, _running_tasks,
)
from .inference_rules import (
    EDGE_TYPES, INFERENCE_RULES, MODALITIES, SCOPES, STRENGTH_ORDER,
)


MAX_STEPS = 30
NO_ACTION_BUDGET = 3
VERBATIM_DROP_TOLERANCE = 0.10  # session may lose up to 10% of starting verbatim_diversity


# ---------------------------------------------------------------------------
# Invariant gate — joint paragraph_coverage + verbatim_diversity check
# ---------------------------------------------------------------------------

def _invariant_check_pre(action_type: str) -> bool:
    """Whether this action type needs the invariant check at all.
    Pure additive actions can never violate, so we skip the round-trip."""
    return action_type in {
        "modify_axiom", "delete_axiom", "delete_edge", "merge_axioms",
    }


def _evaluate_gate(*, before: dict, after: dict, session_start: dict
                    ) -> tuple[bool, str]:
    """Return (ok, reason). The reason is human-facing — it's what the
    UI banner will display when an action gets vetoed."""
    # Paragraph-coverage: STRICT. Any essay that loses coverage = no.
    before_by_essay = before.get("by_essay_paragraph_coverage", {})
    after_by_essay = after.get("by_essay_paragraph_coverage", {})
    for essay, before_n in before_by_essay.items():
        after_n = after_by_essay.get(essay, 0)
        if after_n < before_n:
            return False, (
                f"paragraph_coverage for essay '{essay}' would drop "
                f"{before_n} → {after_n}. This action would orphan a "
                f"paragraph (it'd lose its only anchored axiom). "
                f"Either propose a replacement axiom from that paragraph "
                f"first, or skip this action."
            )

    # Verbatim diversity: bounded against session start (10% drop max).
    floor = int(session_start.get("verbatim_diversity", 0) * (1.0 - VERBATIM_DROP_TOLERANCE))
    if after.get("verbatim_diversity", 0) < floor:
        return False, (
            f"verbatim_diversity would fall to "
            f"{after.get('verbatim_diversity', 0)} chars — below the "
            f"session floor of {floor} chars (90% of start = "
            f"{session_start.get('verbatim_diversity', 0)}). The pass "
            f"has already discarded enough evidence; further loss is "
            f"blocked. Restore the snapshot if you disagree, or propose "
            f"add-actions to rebuild diversity before more removals."
        )

    return True, "ok"


def commit_action_with_invariant(action_id: str, *, decision: str,
                                  session_start_invariants: dict
                                  ) -> dict:
    """Wrap extractor.commit_action with a transactional invariant check.

    Strategy: take a snapshot of the current state, apply the action,
    recompute invariants, and if degraded — restore the snapshot AND
    mark the action rejected. We use the SAME snapshot machinery as the
    session-level pre-refine snapshot; this is cheap (a few hundred
    rows) and gives us bulletproof rollback even for merges with many
    edge rebinds.
    """
    action = db.get_action(action_id)
    if not action:
        raise RuntimeError(f"action {action_id} not found")

    if not _invariant_check_pre(action["type"]):
        # Additive — let the unguarded path handle it.
        return _commit_action_unsafe(action_id, decision=decision)

    before = db.compute_invariants()
    rollback_snap_id = db.take_snapshot(
        label=f"pre-action {action_id}",
        session_id=action.get("session_id"),
    )
    try:
        result = _commit_action_unsafe(action_id, decision=decision)
    except Exception:
        # The action itself blew up — restore and re-raise.
        db.restore_snapshot(rollback_snap_id)
        raise

    after = db.compute_invariants()
    ok, reason = _evaluate_gate(
        before=before, after=after, session_start=session_start_invariants,
    )
    if ok:
        # Drop the per-action rollback snapshot — we won't need it.
        # (It stays in the snapshots table but is harmless.)
        return result

    # Invariant violated — rewind and mark the action invariant-rejected.
    db.restore_snapshot(rollback_snap_id)
    db.update_action_status(
        action_id, status="rejected", decision="invariant",
        notes=reason,
    )
    raise InvariantViolation(reason)


class InvariantViolation(RuntimeError):
    """Raised when a refiner action would degrade paragraph_coverage or
    push verbatim_diversity below the session floor. The route layer
    converts this into an action_invariant_rejected SSE event so the UI
    can surface a banner instead of a generic error."""


# ---------------------------------------------------------------------------
# Prompt construction — full essay + full graph + history + invariants
# ---------------------------------------------------------------------------

REFINER_SYS = """You are the REFINER for a Paul-Graham knowledge graph.

The Extractor already finished a per-passage sweep of one essay. Your
job is the second-pass cleanup: holistic, careful, additive-by-default.

You see:
  * The ENTIRE ESSAY (every paragraph, with paragraph indices).
  * THIS ESSAY'S AXIOMS (everything the extractor anchored from this essay).
  * RELATED AXIOMS FROM OTHER ESSAYS (top-K by semantic similarity).
  * ALL EDGES touching this essay's axioms.
  * The HISTORY of refine actions you've already taken in this session.
  * The CURRENT INVARIANTS (paragraph_coverage, verbatim_diversity).

Each turn, propose EXACTLY ONE action — never a batch. Pick the
single highest-leverage cleanup the graph still needs. When the graph
no longer needs anything, emit `done`.

ACTION TYPES YOU MAY PROPOSE
============================

You can propose any of these. Treat the categories below as a HINT
about risk, not a quota — a refine pass that emits 30 add_edges and
nothing else has FAILED if the graph also had obvious near-duplicate
predicates, hedged claims with strength=strong, or `supports` edges
that are actually `refines`. Mix the action types based on what the
graph needs, not on your own additive bias.

ADDITIVE (low risk, the graph only grows):
  add_edge        — connect two existing axioms. HIGH PRIORITY:
                    cross-essay edges. Pick the edge type CAREFULLY —
                    see the cheat-sheet below; do NOT default to
                    `supports`.
  add_axiom       — propose a SYNTHESIZED axiom that captures an
                    essay-level pattern the per-passage extractor
                    couldn't see (e.g. the moral of a 5-paragraph
                    argument). Must still anchor on a contiguous
                    verbatim quote from the essay. Rare.

MUTATING (medium risk, but USE THESE — they're often the highest
leverage move):
  modify_axiom    — sharpen wording, fix strength label, add a missing
                    `frame`, fix a misformed `formal`. ESPECIALLY use
                    when an axiom's `natural` is hedged ("often",
                    "sometimes", "usually", "tends to") but its
                    `strength` is "strong" — that's a calibration bug
                    you should fix.
  modify_edge     — change edge type (supports → refines is the most
                    common fix the previous extractor pass needs), add
                    a missing `condition` to an `overrides` edge.

DESTRUCTIVE (high risk, gated by invariants):
  merge_axioms    — collapse two axioms into one. Specify winner_id
                    (the surviving canonical axiom), loser_id (gets
                    superseded), and canonical_verbatim (MUST equal
                    the LONGER of the two original verbatims —
                    preserves max evidence). Edges from the loser are
                    rebound to the winner; duplicate edges are
                    superseded; self-loops are dropped. Use when two
                    axioms genuinely state the same claim in the same
                    scope/modality/strength.
  delete_axiom    — only when an axiom is clearly wrong (verbatim is
                    not actually in the essay, claim doesn't exist,
                    pure noise). Justify in detail.
  delete_edge     — only when an edge is wrong (relationship doesn't
                    hold). Justify in detail.

  done            — emit only when the graph genuinely has nothing
                    obvious left to fix. Resolving the DECISION REQUIRED
                    pairs is a NECESSARY but not SUFFICIENT condition —
                    you also have to clear the other live signals.

                    BEFORE-DONE CHECKLIST. You may emit `done` only
                    when ALL of these are true:

                      (1) every DECISION REQUIRED high-similarity pair
                          has been addressed by an action this session
                          (merge_axioms / add_edge(equivalent) /
                          add_edge(refines|implies)) OR is named in
                          your `done_reason` with an objective
                          justification for keeping both separate;

                      (2) the LIVE GRAPH STATS block shows NO active
                          warnings — i.e. no `supports`-overuse flag,
                          no strength-compression flag, no
                          low-defeasibility flag. If a warning is
                          still active, your next action MUST be the
                          one that addresses it:
                            - supports overuse → modify_edge
                              (reclassify a `supports` to refines /
                              implies / contradicts / overrides)
                            - strength compression → modify_axiom
                              (downgrade a hedged-strong claim)
                            - low defeasibility → add_edge of type
                              `contradicts` or `overrides` between two
                              axioms whose claims actually conflict, OR
                              modify_edge to reclassify a `supports`
                              edge whose `natural` field describes a
                              tension/exception. The UNCONNECTED
                              SAME-CLUSTER PAIRS block is the primary
                              hunting ground for these; the TENSION
                              CHECKLIST below tells you what to look
                              for;

                      (3) the HEDGED-LANGUAGE block is empty (every
                          listed axiom has been downgraded via
                          modify_axiom).

                    If ANY of (1)/(2)/(3) is unsatisfied, the
                    next-action obligation overrides the urge to
                    finish. Resolving the DECISION REQUIRED pairs
                    quickly is good — but stopping there while the
                    distribution diagnostics still scream "supports
                    overuse" is the FAILURE mode the prior session
                    just hit. Don't repeat it.

                    You are the final authority on every individual
                    decision. But authority comes with the obligation
                    to actually make every decision the prompt sets
                    up, not just the loud ones.

EDGE TYPE CHEAT-SHEET (PICK CAREFULLY — `supports` IS OVERUSED)
==============================================================

Pick the edge type by matching the natural-language relationship to
this table. If your `natural` field uses one of the LEFT-COLUMN
phrases, you MUST use the right-column type, even if `supports`
"feels" easier.

  Phrase pattern in your `natural`             Correct edge type
  --------------------------------------       -----------------
  "explains the mechanism behind"              implies (or refines if
                                               B is a more specific case
                                               of A's prediction)
  "is a concrete instantiation of"             refines  (B is an
                                               instance of A)
  "is a more specific case of"                 refines
  "specializes / sharpens / narrows"           refines
  "directly entails / leads to"                implies
  "provides the strategic rationale for"       implies (or refines if
                                               adding a sharper premise)
  "is the prescriptive response to"            implies
  "is the antidote to / structurally           overrides  (NOT supports)
   eliminates / replaces when"
  "except when / unless / breaks down when"    overrides  (with the
                                               condition specified)
  "in tension with / opposite of /             contradicts
   PG argues against this elsewhere"
  "say the same thing in different words"      equivalent
  "two framings of the same point"             equivalent
  "is evidence for / illustrates"              supports  (this is the
                                               narrowest case — use only
                                               when none of the above
                                               fit)

If two patterns could fit, prefer the SHARPER (more semantically
loaded) one. `supports` is the residual category — it's correct only
when there's no clearer relationship.

INVARIANTS YOU MUST RESPECT
============================

The system enforces TWO invariants on every destructive/mutating action.
If you propose an action that would violate either, the system will
auto-reject and tell you why. You'll see the rejection in the next
turn's history — adapt.

  paragraph_coverage   STRICT. The number of distinct (essay, paragraph)
                       pairs with ≥1 anchored axiom CANNOT decrease for
                       any essay. Deleting the only axiom from a
                       paragraph or merging across paragraphs and losing
                       the loser's paragraph triggers rejection.

  verbatim_diversity   The total chars of distinct verbatim quotes may
                       drop by AT MOST 10% over the whole session.
                       Big deletions and aggressive merging burn this
                       budget fast. Spend it carefully.

OUTPUT FORMAT
=============

First, think aloud in PG-voice prose: walk through what the essay+graph
look like to you, what cleanup is most worth doing right now, what
risks the action carries, and how the invariants will move. Be honest:
if the graph is fine, say so and emit done.

Then, on its own block, emit machine-parseable JSON:

```json
{
  "decision": "act" | "done",
  "done_reason": "...",  // when decision=done
  "action": {
    "type": "add_edge | add_axiom | modify_axiom | modify_edge | merge_axioms | delete_axiom | delete_edge",
    "reason": "1-3 sentences explaining WHY this action improves the graph",
    "payload": { ... }   // shape depends on type, see below
  }
}
```

PAYLOAD SHAPES
==============

add_edge:
  {
    "type": "implies|refines|overrides|contradicts|supports|equivalent",
    "from_axiom_id": "A_xxx",
    "to_axiom_id": "A_yyy",
    "natural": "1 sentence describing the relationship",
    "condition": "for overrides only",
    "strength": "entails|strongly-supports|weakly-supports|contradicts",
    "extractor_reason": "why this edge holds"
  }

add_axiom:
  {
    "predicate": "snake_case (REUSE existing if a fit)",
    "natural": "PG-voice short sentence",
    "formal": "logical form",
    "verbatim": "EXACT contiguous quote from THIS essay (refiner cannot
                 invent verbatims — must be a substring of one paragraph)",
    "essay_slug": "<this essay>",
    "paragraph_idx": <int — the paragraph the verbatim came from>,
    "strength": "near-universal|strong|usual|sometimes|rare",
    "modality": "default|strict|contingent",
    "scope": "universal|generic|specific",
    "frame": "PG-voice rephrasing",
    "extractor_reason": "WHY this axiom exists",
    "is_new_predicate": false  // refiner SHOULDN'T mint new predicates
  }

modify_axiom:
  {
    "axiom_id": "A_xxx",
    "changes": { "natural": "...", "strength": "...", "frame": "...", ... }
    // include ONLY the fields you want to change
  }

modify_edge:
  {
    "edge_id": "E_xxx",
    "changes": { "type": "...", "natural": "...", "condition": "...", "strength": "..." }
  }

merge_axioms:
  {
    "winner_id": "A_xxx",        // the survivor
    "loser_id":  "A_yyy",        // gets superseded
    "canonical_verbatim": "..."  // MUST equal the LONGER of winner's
                                 // or loser's verbatim — system rejects
                                 // if shorter or invented
  }

delete_axiom:
  {
    "axiom_id": "A_xxx"
  }

delete_edge:
  {
    "edge_id": "E_xxx"
  }

RULES OF ENGAGEMENT
===================

  * ONE action per turn. The system applies it (or asks the user) and
    you get to see the new state next turn.
  * Mix action types based on what the GRAPH NEEDS. The prompt below
    shows you the live edge-type distribution, strength distribution,
    and a list of suspected near-duplicate predicates. Use those
    signals to pick the next action — don't just keep emitting
    add_edge because it's safe.
  * Across a full session, a healthy mix typically looks like:
        ~50–70% additive (mostly add_edge, rare add_axiom)
        ~20–30% modify_axiom / modify_edge
        ~5–15% merges (when near-duplicates exist)
        ~0–5% deletes
    If you've gone 5 turns without a non-additive action AND the
    graph still has signals listed in the live-stats block (skewed
    edge-type distribution, hedged-strength mismatches, near-duplicate
    predicates), that's a flag — your next action should be
    modify_axiom, modify_edge, or merge_axioms, not another add_edge.
  * For merges: only when two axioms ACTUALLY say the same thing in the
    same scope/modality/strength. Different strengths or different
    paragraphs usually means modify_axiom or add_edge(equivalent), not
    merge.
  * For deletes: only when you're sure the axiom is broken (wrong
    verbatim, hallucinated claim). "I don't like the wording" → modify.
  * If the previous turn's action was invariant-rejected, RESPECT THE
    REJECTION. Don't propose the same destructive action again. Try a
    different angle (an additive action, or a smaller mutation).
  * STRENGTH-CALIBRATION DUTY: at least once per ~5 turns, check the
    LIVE STRENGTH DISTRIBUTION below. If >70% of axioms are "strong"
    and the prompt lists hedged-claim candidates, propose a
    modify_axiom downgrading one to "usual" or "sometimes" — pick the
    most obviously over-confident one.
  * MINIMUM CLEANUP FLOOR — before emitting `done`, you should have
    proposed approximately:
      - 1 modify_edge per ~20 supports edges that exist in the graph
        (the supports type is the residual catch-all and is almost
        always overused after extraction); BUT
      - never invent a reclassification — only modify_edge when the
        existing edge's `natural` field actually fits a sharper type
        per the cheat-sheet; AND
      - 1 modify_axiom per hedged-strong axiom listed in the
        HEDGED-LANGUAGE block.
    If you've proposed fewer than this and the LIVE GRAPH STATS
    block still flags supports overuse or strength compression, you
    are not done — propose the missing modify action next, even
    after the DECISION REQUIRED pairs are all addressed.
  * MERGE-DECISION DUTY: when the DECISION REQUIRED block lists
    high-similarity pairs, work through them as a priority. For each
    pair, weigh both verbatims against each other:
      - If they say literally the same thing in the same scope and
        either verbatim could stand for both → propose merge_axioms.
        Winner is the one whose verbatim is LONGER (preserves more
        evidence). The system enforces this rule at apply time.
      - If they're the same claim seen from two angles or in two
        different essay contexts that are independently informative
        → propose add_edge of type `equivalent`, NOT merge.
      - If on close reading the predicate fits both but the actual
        claims are subtly different (e.g. different mechanisms,
        different scopes, one is a special case of the other) →
        either keep both and propose a `refines` edge OR call this
        out in your eventual `done_reason`. Be objective. High
        similarity often means "same idea" but not always — context
        and modality matter.
  * TENSION-HUNT DUTY: PG essays contain many genuine tensions —
    surfacing them as `contradicts` / `overrides` edges turns a flat
    "what PG says" graph into a defeasible argument structure.
    The UNCONNECTED SAME-CLUSTER PAIRS block is your primary feed.
    For each listed pair, ask: do the two claims point in different
    directions, prescribe opposite actions, or carve out an
    exception to a general rule?

    Concrete tension patterns that recur across PG's writing
    (use these as templates when scanning):

      - "Hire fast to grow" vs "Slow hiring correlates with success"
        → contradicts (or overrides if one names the condition)
      - "Raise as much money as you can" vs "Stay ramen profitable
        to keep leverage"        → contradicts or overrides
      - "Be ambitious / shoot for the moon" vs "Build something a
        small number of users love deeply"
                                  → overrides (the second carves out
                                  the right STARTING point)
      - "Trust your conviction" vs "Listen to users / measure"
                                  → contradicts (or refines if framed
                                  as conviction-about-what-users-want)
      - General prescription "always X" vs an essay-specific
        "but not when Y"          → overrides (with `condition: Y`)
      - One claim asserts a default; another names a specific failure
        mode that violates it      → overrides

    Specific reading rule for tensions hidden inside `supports` edges:
    if you see an existing `supports` edge whose `natural` text uses
    contrast language ("but", "however", "except", "unless", "the
    opposite", "in tension with"), it is almost certainly miscoded.
    Propose modify_edge → contradicts or overrides.

    Defeasibility must end the session ABOVE the live diagnostics
    threshold (currently 5%). If it's below and you've proposed zero
    contradicts/overrides actions this session, the next action MUST
    be one of those — drawn from the UNCONNECTED SAME-CLUSTER PAIRS
    block or from the existing-supports-with-contrast-language path.
"""


def _format_paragraphs(paragraphs: list[dict]) -> str:
    """Each paragraph rendered with its index so the refiner can cite
    by index in `paragraph_idx` for new axioms."""
    return "\n\n".join(
        f"[paragraph {p['paragraph_idx']}]\n{p['text']}"
        for p in paragraphs
    )


def _format_axioms_for_refiner(axioms: list[dict], cap: int = 60) -> str:
    if not axioms:
        return "(none)"
    lines = []
    for a in axioms[:cap]:
        lines.append(
            f"- {a['id']}  predicate={a['predicate']}  "
            f"strength={a['strength']}  modality={a['modality']}\n"
            f"    natural: {a['natural']}\n"
            f"    verbatim: \"{a['verbatim'][:160]}{'…' if len(a['verbatim']) > 160 else ''}\"\n"
            f"    from: {a['essay_slug']}#p{a['paragraph_idx']}"
        )
    if len(axioms) > cap:
        lines.append(f"... and {len(axioms) - cap} more (omitted)")
    return "\n".join(lines)


def _format_edges_for_refiner(edges: list[dict], axiom_lookup: dict[str, dict],
                                cap: int = 80) -> str:
    if not edges:
        return "(none)"
    lines = []
    for e in edges[:cap]:
        frm = axiom_lookup.get(e["from_axiom_id"], {})
        to = axiom_lookup.get(e["to_axiom_id"], {})
        lines.append(
            f"- {e['id']}  type={e['type']}  strength={e.get('strength') or '-'}\n"
            f"    {e['from_axiom_id']} ({frm.get('predicate', '?')}) "
            f"→ {e['to_axiom_id']} ({to.get('predicate', '?')})\n"
            f"    natural: {e['natural']}"
        )
    if len(edges) > cap:
        lines.append(f"... and {len(edges) - cap} more (omitted)")
    return "\n".join(lines)


def _format_history(history: list[dict], cap: int = 12) -> str:
    if not history:
        return "(no actions yet — this is your first turn)"
    lines = []
    for h in history[-cap:]:
        status = h.get("status", "?")
        notes = h.get("notes") or ""
        lines.append(
            f"- {h['id']}  type={h['type']}  status={status}\n"
            f"    reason: {h.get('reason', '')[:200]}"
            + (f"\n    rejection_notes: {notes[:240]}" if status == "rejected" and notes else "")
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live-stat helpers — give the refiner a numerical view of the graph so it
# can pick action types based on what's underrepresented or miscalibrated.
# ---------------------------------------------------------------------------

# Hedge phrases that indicate a claim is non-universal. If an axiom's
# `natural` mentions any of these AND its `strength` is "strong" /
# "near-universal", that's a calibration mismatch — refiner should
# downgrade via modify_axiom.
_HEDGE_PATTERNS = (
    "often", "sometimes", "usually", "tends to", "tend to",
    "may ", "might", "can sometimes", "in many cases", "most of the time",
    "generally", "typically", "frequently", "occasionally", "rarely",
    "in some cases", "in some sense", "for the most part",
)


def _format_distribution(counts: dict[str, int], total: int,
                          ladder: list[str] | None = None) -> str:
    """Render a count map as `key: n (pct%)` lines, ordered by `ladder`
    when provided so the strength view shows near-universal → rare in
    the natural reading order. Includes a sparkline-ish bar so the
    refiner can eyeball skew without doing arithmetic in its head."""
    if total <= 0:
        return "  (no items yet)"
    keys = ladder if ladder else sorted(counts.keys(),
                                          key=lambda k: counts.get(k, 0),
                                          reverse=True)
    lines = []
    for k in keys:
        n = counts.get(k, 0)
        pct = (100.0 * n / total) if total else 0.0
        bar = "█" * min(40, n)
        lines.append(f"  {k:16s} {n:3d}  ({pct:5.1f}%)  {bar}")
    return "\n".join(lines)


def _diagnose_distributions(*, axioms: list[dict], edges: list[dict]) -> str:
    """Compose a short signal block: edge-type and strength
    distributions, plus a one-line diagnosis when something looks
    skewed enough that the refiner should act on it. The diagnosis is
    what really moves Sonnet — without it the LLM can see the numbers
    and still decide to keep emitting safe `add_edge`s."""
    edge_total = len(edges)
    edge_counts: dict[str, int] = {}
    for e in edges:
        edge_counts[e["type"]] = edge_counts.get(e["type"], 0) + 1
    strength_total = len(axioms)
    strength_counts: dict[str, int] = {}
    for a in axioms:
        strength_counts[a["strength"]] = strength_counts.get(a["strength"], 0) + 1

    edge_block = _format_distribution(
        edge_counts, edge_total,
        ladder=["implies", "refines", "overrides", "contradicts",
                 "supports", "equivalent"],
    )
    strength_block = _format_distribution(
        strength_counts, strength_total, ladder=STRENGTH_ORDER,
    )

    # Diagnosis lines — only emitted when something is clearly off, so
    # the refiner doesn't drown in advice on a healthy graph.
    diags: list[str] = []
    supports_pct = (100.0 * edge_counts.get("supports", 0) / edge_total) if edge_total else 0.0
    if supports_pct >= 50.0:
        diags.append(
            f"⚠  `supports` is {supports_pct:.0f}% of all edges — overuse. "
            "Many `supports` edges should be `refines` or `implies`. "
            "When proposing a new edge, consult the cheat-sheet. When "
            "reviewing existing edges with sharper relationships hidden "
            "by `supports`, propose modify_edge to reclassify."
        )
    defeasibility = edge_counts.get("overrides", 0) + edge_counts.get("contradicts", 0)
    defeasibility_pct = (100.0 * defeasibility / edge_total) if edge_total else 0.0
    if edge_total >= 50 and defeasibility_pct < 5.0:
        diags.append(
            f"⚠  defeasibility (overrides + contradicts) is only "
            f"{defeasibility_pct:.1f}% of edges. PG genuinely contradicts "
            "himself across essays — surface those tensions explicitly."
        )
    strong_pct = (100.0 * strength_counts.get("strong", 0) / strength_total) if strength_total else 0.0
    near_universal_pct = (100.0 * strength_counts.get("near-universal", 0) / strength_total) if strength_total else 0.0
    if (strong_pct + near_universal_pct) > 80.0:
        diags.append(
            f"⚠  {strong_pct + near_universal_pct:.0f}% of axioms are "
            "`strong` or `near-universal`. The strength ladder is "
            "compressed — the prompt below lists hedged-language "
            "axioms that are likely miscalibrated. Use modify_axiom "
            "to downgrade their strength."
        )

    diag_text = "\n".join(diags) if diags else "  (no skew flags raised)"
    return (
        "EDGE-TYPE DISTRIBUTION\n" + edge_block +
        "\n\nSTRENGTH DISTRIBUTION\n" + strength_block +
        "\n\nDIAGNOSIS\n" + diag_text
    )


def _find_near_duplicate_predicates(predicates: list[dict],
                                      axioms: list[dict],
                                      cap: int = 12) -> list[dict]:
    """Cheap heuristic: pairs of predicates whose names share ≥3 non-
    stopword tokens OR where one name is a substring of the other.
    Returned with axiom counts on each side so the refiner knows
    which way to merge (winner = larger axiom_count, usually)."""
    counts: dict[str, int] = {}
    for a in axioms:
        counts[a["predicate"]] = counts.get(a["predicate"], 0) + 1

    drop = {"is", "of", "the", "a", "to", "and", "for", "by", "in",
             "as", "on", "an", "or"}
    names = [p["name"] for p in predicates]
    out: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i, p1 in enumerate(names):
        t1 = {tok for tok in p1.split("_") if tok not in drop}
        for p2 in names[i + 1:]:
            key = tuple(sorted([p1, p2]))
            if key in seen_pairs:
                continue
            t2 = {tok for tok in p2.split("_") if tok not in drop}
            score = 0
            reason = ""
            if p1 in p2 or p2 in p1:
                score += 3
                reason = "substring overlap"
            shared = t1 & t2
            if len(shared) >= 3:
                score += len(shared)
                reason = (reason + ", " if reason else "") + \
                         f"shared tokens={sorted(shared)}"
            if score >= 3:
                seen_pairs.add(key)
                out.append({
                    "p1": p1, "p1_axioms": counts.get(p1, 0),
                    "p2": p2, "p2_axioms": counts.get(p2, 0),
                    "score": score, "reason": reason,
                })
    out.sort(key=lambda d: d["score"], reverse=True)
    return out[:cap]


def _find_same_predicate_high_similarity_pairs(
    axioms: list[dict],
    *,
    threshold: float = 0.85,
    cap: int = 10,
) -> list[dict]:
    """Pairs of axioms that share the same predicate AND have cosine
    similarity ≥ threshold on their `natural` form.

    These are STRONG candidates for either:
      - merge_axioms (if they say the exact same thing in the same scope), OR
      - add_edge(equivalent) (if they're two framings of one claim across
        different essays / paragraphs but contextually distinct), OR
      - kept-separate WITH explicit per-pair justification from the refiner.

    Similarity is evidence, not a verdict — the refiner makes the call.
    We only surface the pairs and require it to acknowledge each one
    before emitting `done`.
    """
    # Group axioms by predicate. Single-axiom groups can't form a pair.
    groups: dict[str, list[dict]] = {}
    for a in axioms:
        if a.get("status", "approved") != "approved":
            continue
        groups.setdefault(a["predicate"], []).append(a)
    candidate_groups = [g for g in groups.values() if len(g) >= 2]
    if not candidate_groups:
        return []

    out: list[dict] = []
    for group in candidate_groups:
        # Embed all axioms in this predicate group at once (cheap — a
        # predicate rarely has >5 axioms). We embed the predicate-prefixed
        # natural so similarity is dominated by the claim itself, not by
        # PG-voice surface variation.
        try:
            texts = [f"{a['predicate']}: {a['natural']}" for a in group]
            vecs = emb.embed_batch(texts)
        except Exception:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                sim = emb.cosine(vecs[i], vecs[j])
                if sim >= threshold:
                    a1, a2 = group[i], group[j]
                    # Order pair by id so dedupe is stable.
                    if a1["id"] > a2["id"]:
                        a1, a2 = a2, a1
                    out.append({
                        "a1": a1,
                        "a2": a2,
                        "similarity": round(float(sim), 3),
                        "predicate": a1["predicate"],
                        "same_essay": a1["essay_slug"] == a2["essay_slug"],
                    })
    out.sort(key=lambda d: d["similarity"], reverse=True)
    return out[:cap]


def _addressed_pair_ids(history: list[dict]) -> set[tuple[str, str]]:
    """Walk the session's action history and return the set of axiom-id
    pairs that have already been addressed by a merge_axioms or
    add_edge(equivalent) action, so we stop re-prompting on them."""
    addressed: set[tuple[str, str]] = set()
    for h in history:
        if h.get("status") not in {"applied", "rejected"}:
            # Pending actions aren't decided yet — keep flagging.
            continue
        try:
            payload = json.loads(h.get("payload") or "{}") \
                if isinstance(h.get("payload"), str) else (h.get("payload") or {})
        except Exception:
            payload = {}
        typ = h.get("type")
        if typ == "merge_axioms":
            w = payload.get("winner_id")
            l = payload.get("loser_id")
            if w and l:
                addressed.add(tuple(sorted([w, l])))
        elif typ == "add_edge" and payload.get("type") == "equivalent":
            f = payload.get("from_axiom_id")
            t = payload.get("to_axiom_id")
            if f and t:
                addressed.add(tuple(sorted([f, t])))
    return addressed


def _addressed_tension_pair_ids(history: list[dict]) -> set[tuple[str, str]]:
    """Pairs already addressed by a contradicts/overrides action (any
    direction). Used to suppress re-flagging tension candidates the
    refiner already decided on."""
    addressed: set[tuple[str, str]] = set()
    for h in history:
        if h.get("status") not in {"applied", "rejected"}:
            continue
        try:
            payload = json.loads(h.get("payload") or "{}") \
                if isinstance(h.get("payload"), str) else (h.get("payload") or {})
        except Exception:
            payload = {}
        typ = h.get("type")
        if typ == "add_edge" and payload.get("type") in {"contradicts", "overrides"}:
            f = payload.get("from_axiom_id")
            t = payload.get("to_axiom_id")
            if f and t:
                addressed.add(tuple(sorted([f, t])))
    return addressed


def _find_unconnected_same_cluster_pairs(
    axioms: list[dict],
    edges: list[dict],
    *,
    topic_floor: float = 0.85,
    claim_ceiling: float = 0.70,
    cap: int = 8,
) -> list[dict]:
    """Surface axiom pairs that share a topic (same/near-identical
    predicate, topic_sim ≥ 0.85) but say genuinely different things
    (claim_sim ≤ 0.70) AND have no edge between them yet.

    These are missed structural edges — the refiner picks the right
    edge type:
      * refines / implies — if one elaborates or specialises the other;
      * contradicts / overrides — if they're in genuine tension or one
        carves out an exception to the other's general claim
        (this is where most under-detected defeasibility hides);
      * supports — only if neither sharper option fits.

    Pairs already connected by any approved edge are skipped (the
    refiner has a separate modify_edge path for reclassifying those).
    """
    approved = [a for a in axioms if a.get("status", "approved") == "approved"]
    if len(approved) < 2:
        return []

    connected: set[tuple[str, str]] = set()
    for e in edges:
        if e.get("status", "approved") != "approved":
            continue
        connected.add(tuple(sorted([e["from_axiom_id"], e["to_axiom_id"]])))

    try:
        topic_texts = [a["predicate"].replace("_", " ") for a in approved]
        claim_texts = [a["natural"] for a in approved]
        all_vecs = emb.embed_batch(topic_texts + claim_texts)
    except Exception:
        return []
    n = len(approved)
    topic_vecs = all_vecs[:n]
    claim_vecs = all_vecs[n:]

    out: list[dict] = []
    for i in range(n):
        for j in range(i + 1, n):
            key = tuple(sorted([approved[i]["id"], approved[j]["id"]]))
            if key in connected:
                continue
            topic_sim = emb.cosine(topic_vecs[i], topic_vecs[j])
            if topic_sim < topic_floor:
                continue
            claim_sim = emb.cosine(claim_vecs[i], claim_vecs[j])
            if claim_sim > claim_ceiling:
                continue
            out.append({
                "a1": approved[i],
                "a2": approved[j],
                "topic_sim": round(float(topic_sim), 3),
                "claim_sim": round(float(claim_sim), 3),
                "same_essay": approved[i]["essay_slug"] == approved[j]["essay_slug"],
            })
    # Highest topic_sim first, then lowest claim_sim — most-clearly
    # same-topic-but-different-stance bubbles to the top.
    out.sort(key=lambda d: (-d["topic_sim"], d["claim_sim"]))
    return out[:cap]


def _find_hedged_strong_axioms(axioms: list[dict], cap: int = 12) -> list[dict]:
    """Axioms whose `natural` contains hedge language but whose
    `strength` is `strong` / `near-universal` — calibration bugs the
    refiner should sharpen with modify_axiom."""
    out: list[dict] = []
    for a in axioms:
        if a["strength"] not in ("strong", "near-universal"):
            continue
        nat = (a["natural"] or "").lower()
        hits = [h for h in _HEDGE_PATTERNS if h in nat]
        if hits:
            out.append({**a, "_hedge_hits": hits})
    return out[:cap]


def _related_axioms_for_essay(essay_axioms: list[dict],
                                all_axioms: list[dict],
                                top_k: int = 30) -> list[dict]:
    """Top-K axioms from OTHER essays most semantically related to this
    essay's axioms in aggregate. We embed each axiom and use the mean
    of this essay's axiom vectors as the query — gives the refiner the
    pool of cross-essay neighbours it most plausibly should connect to.
    """
    other = [a for a in all_axioms if a["id"] not in {x["id"] for x in essay_axioms}]
    if not other or not essay_axioms:
        return []
    try:
        essay_texts = [f"{a['predicate']}: {a['natural']}" for a in essay_axioms]
        other_texts = [f"{a['predicate']}: {a['natural']}" for a in other]
        all_vecs = emb.embed_batch(essay_texts + other_texts)
        n_essay = len(essay_texts)
        # Mean vector for this essay (component-wise).
        mean = [sum(v[i] for v in all_vecs[:n_essay]) / n_essay
                for i in range(len(all_vecs[0]))]
        # Score each "other" axiom by cosine to mean.
        scored = [
            (other[i], emb.cosine(mean, all_vecs[n_essay + i]))
            for i in range(len(other))
        ]
        scored.sort(key=lambda t: t[1], reverse=True)
        return [a for a, _ in scored[:top_k]]
    except Exception:
        # Embedding outage — fall back to recency.
        return other[:top_k]


def _build_user_prompt(*, essay_slug: str, paragraphs: list[dict],
                        essay_axioms: list[dict], related_axioms: list[dict],
                        edges: list[dict], predicates: list[dict],
                        all_axioms: list[dict], all_edges: list[dict],
                        history: list[dict], invariants_now: dict,
                        invariants_start: dict, step_idx: int) -> str:
    rules_blurb = "\n".join(
        f"  {r['id']} · {r['name']}: {r['natural']}"
        for r in INFERENCE_RULES
    )
    edge_blurb = "\n".join(
        f"  {e['id']}: {e['natural']}" for e in EDGE_TYPES
    )
    pred_blurb = (
        "\n".join(f"  - {p['name']}/{p['arity']}: {p['description']}"
                   for p in predicates[:60])
        if predicates else "(none)"
    )
    floor = int(invariants_start.get("verbatim_diversity", 0) * (1.0 - VERBATIM_DROP_TOLERANCE))
    used = invariants_start.get("verbatim_diversity", 0) - invariants_now.get("verbatim_diversity", 0)

    # Live signal blocks — distributions across the WHOLE graph, not
    # just this essay's slice. The refiner's choice of action type
    # should respond to global imbalance (e.g. supports overuse,
    # strength compression, undefeasibility).
    diagnostics_block = _diagnose_distributions(
        axioms=all_axioms, edges=all_edges,
    )
    near_dups = _find_near_duplicate_predicates(predicates, all_axioms, cap=12)
    if near_dups:
        near_dup_lines = []
        for d in near_dups:
            near_dup_lines.append(
                f"  ⟷  {d['p1']} ({d['p1_axioms']} axioms)  vs.  "
                f"{d['p2']} ({d['p2_axioms']} axioms)\n"
                f"      reason: {d['reason']}\n"
                f"      → if these are conceptually identical, propose "
                f"merge_axioms (winner = the side with more axioms) OR "
                f"add_edge(equivalent) between specific axioms"
            )
        near_dup_block = "\n".join(near_dup_lines)
    else:
        near_dup_block = "  (no near-duplicate predicate pairs flagged)"

    # Forced merge candidates: same predicate, ≥0.85 cosine on natural.
    # The refiner has FINAL SAY — it can decline with a reason. But it
    # MUST address every pair before emitting `done`.
    forced_pairs = _find_same_predicate_high_similarity_pairs(
        all_axioms, threshold=0.85, cap=10,
    )
    addressed = _addressed_pair_ids(history)
    pending_forced_pairs = [
        p for p in forced_pairs
        if tuple(sorted([p["a1"]["id"], p["a2"]["id"]])) not in addressed
    ]
    if pending_forced_pairs:
        forced_lines = []
        for p in pending_forced_pairs:
            a1, a2 = p["a1"], p["a2"]
            same_essay = "same essay" if p["same_essay"] else "different essays"
            # FULL verbatims here — no truncation. The DECISION REQUIRED
            # block is where the refiner picks `canonical_verbatim` for a
            # merge, and an `…`-truncated version that the LLM faithfully
            # copies will fail the apply-time invariant ("must equal the
            # winner's or loser's verbatim").
            forced_lines.append(
                f"  ▸ predicate={p['predicate']}  similarity={p['similarity']}  ({same_essay})\n"
                f"      {a1['id']}  ({a1['essay_slug']}#p{a1['paragraph_idx']}, strength={a1['strength']})\n"
                f"        natural: {a1['natural']}\n"
                f"        verbatim (FULL — copy verbatim if used as canonical): \"{a1['verbatim']}\"\n"
                f"      {a2['id']}  ({a2['essay_slug']}#p{a2['paragraph_idx']}, strength={a2['strength']})\n"
                f"        natural: {a2['natural']}\n"
                f"        verbatim (FULL — copy verbatim if used as canonical): \"{a2['verbatim']}\""
            )
        forced_pair_block = "\n\n".join(forced_lines)
        forced_pair_summary = (
            f"  ({len(pending_forced_pairs)} unaddressed pair(s) — you "
            f"must decide on each before emitting `done`. Similarity is "
            f"evidence, not an instruction. Read both verbatims, weigh "
            f"the context, and decide objectively.)"
        )
    elif forced_pairs:
        forced_pair_block = (
            "  (all high-similarity pairs already addressed by prior "
            "merge_axioms or add_edge(equivalent) actions in this session)"
        )
        forced_pair_summary = ""
    else:
        forced_pair_block = "  (no same-predicate ≥0.85 similarity pairs detected)"
        forced_pair_summary = ""

    # Unconnected same-cluster pairs: shared topic, divergent claim,
    # no edge yet. The refiner picks the right edge type — this is
    # where a lot of unsurfaced refines / contradicts / overrides hide.
    addressed_any_edge = set()
    for h in history:
        if h.get("status") not in {"applied", "rejected"}:
            continue
        try:
            payload = json.loads(h.get("payload") or "{}") \
                if isinstance(h.get("payload"), str) else (h.get("payload") or {})
        except Exception:
            payload = {}
        if h.get("type") == "add_edge":
            f = payload.get("from_axiom_id")
            t = payload.get("to_axiom_id")
            if f and t:
                addressed_any_edge.add(tuple(sorted([f, t])))
    unconnected_pairs = _find_unconnected_same_cluster_pairs(
        all_axioms, all_edges, cap=8,
    )
    pending_unconnected = [
        p for p in unconnected_pairs
        if tuple(sorted([p["a1"]["id"], p["a2"]["id"]])) not in addressed_any_edge
    ]
    if pending_unconnected:
        unc_lines = []
        for p in pending_unconnected:
            a1, a2 = p["a1"], p["a2"]
            unc_lines.append(
                f"  ▸ topic={p['topic_sim']}  claim={p['claim_sim']}  "
                f"({'same essay' if p['same_essay'] else 'cross-essay'})  "
                f"predicate={a1['predicate']}\n"
                f"      {a1['id']}  {a1['essay_slug']}#p{a1['paragraph_idx']}  strength={a1['strength']}\n"
                f"        \"{a1['natural'][:170]}{'…' if len(a1['natural']) > 170 else ''}\"\n"
                f"      {a2['id']}  {a2['essay_slug']}#p{a2['paragraph_idx']}  strength={a2['strength']}\n"
                f"        \"{a2['natural'][:170]}{'…' if len(a2['natural']) > 170 else ''}\""
            )
        unconnected_block = "\n\n".join(unc_lines)
    else:
        unconnected_block = (
            "  (no unconnected same-cluster pairs detected — every "
            "near-identical-predicate pair already has an edge)"
        )

    hedged = _find_hedged_strong_axioms(all_axioms, cap=10)
    if hedged:
        hedged_lines = []
        for a in hedged:
            hits = ", ".join(f'"{h}"' for h in a["_hedge_hits"])
            hedged_lines.append(
                f"  - {a['id']}  strength={a['strength']}  hedges={hits}\n"
                f"      \"{a['natural'][:160]}{'…' if len(a['natural']) > 160 else ''}\"\n"
                f"      → propose modify_axiom: drop strength to "
                f"\"usual\" or \"sometimes\" so it matches the hedged language"
            )
        hedged_block = "\n".join(hedged_lines)
    else:
        hedged_block = "  (no hedged-strong axioms flagged)"

    # Build a lookup so edge rendering can show the predicate of each endpoint.
    axiom_lookup = {a["id"]: a for a in essay_axioms + related_axioms}

    return f"""ESSAY UNDER REFINEMENT: {essay_slug}
STEP: {step_idx + 1} of {MAX_STEPS}

══════════════════════════════════════════════════════════════════════
FULL ESSAY (every paragraph, indexed):
══════════════════════════════════════════════════════════════════════
{_format_paragraphs(paragraphs)}

══════════════════════════════════════════════════════════════════════
THIS ESSAY'S AXIOMS ({len(essay_axioms)} total):
══════════════════════════════════════════════════════════════════════
{_format_axioms_for_refiner(essay_axioms, cap=80)}

══════════════════════════════════════════════════════════════════════
RELATED AXIOMS FROM OTHER ESSAYS (top {len(related_axioms)} by semantic
similarity to this essay's content — primary source of cross-essay edges):
══════════════════════════════════════════════════════════════════════
{_format_axioms_for_refiner(related_axioms, cap=40)}

══════════════════════════════════════════════════════════════════════
EDGES TOUCHING THIS ESSAY ({len(edges)} total):
══════════════════════════════════════════════════════════════════════
{_format_edges_for_refiner(edges, axiom_lookup, cap=80)}

──────────────────────────────────────────────────────────────────────
PREDICATE VOCABULARY (don't mint new — reuse from this list):
──────────────────────────────────────────────────────────────────────
{pred_blurb}

──────────────────────────────────────────────────────────────────────
EDGE TYPES YOU MAY PROPOSE:
{edge_blurb}

INFERENCE RULES THIS GRAPH FEEDS (FYI — your edges are their inputs):
{rules_blurb}
──────────────────────────────────────────────────────────────────────

INVARIANTS RIGHT NOW vs. SESSION START
══════════════════════════════════════════════════════════════════════
  paragraph_coverage:  {invariants_now.get('paragraph_coverage', 0)}  (start: {invariants_start.get('paragraph_coverage', 0)})  [STRICT — cannot drop]
  verbatim_diversity:  {invariants_now.get('verbatim_diversity', 0)} chars  (start: {invariants_start.get('verbatim_diversity', 0)}, floor: {floor}, used: {used})  [10% session budget]
  n_axioms approved:   {invariants_now.get('n_axioms', 0)}
  n_unique_verbatims:  {invariants_now.get('n_unique_verbatims', 0)}

══════════════════════════════════════════════════════════════════════
LIVE GRAPH STATS — what's underrepresented or miscalibrated?
══════════════════════════════════════════════════════════════════════
{diagnostics_block}

══════════════════════════════════════════════════════════════════════
NEAR-DUPLICATE PREDICATE CANDIDATES (heuristic — review for merge or
equivalent edge):
══════════════════════════════════════════════════════════════════════
{near_dup_block}

══════════════════════════════════════════════════════════════════════
DECISION REQUIRED — SAME-PREDICATE HIGH-SIMILARITY PAIRS (≥0.85 cosine
on `natural`). For each unaddressed pair you MUST eventually pick ONE:
  (a) merge_axioms — they say the exact same thing in the same scope;
  (b) add_edge(equivalent) — same claim, but the contexts are distinct
      enough that both verbatims earn their keep;
  (c) keep both as-is — but then your `done_reason` must name the
      pair AND give the objective reason they should remain separate.
Similarity is EVIDENCE only. Read both verbatims, look at context,
decide on the merits. Do NOT default to merge; do NOT default to keep.
══════════════════════════════════════════════════════════════════════
{forced_pair_block}
{forced_pair_summary}

══════════════════════════════════════════════════════════════════════
UNCONNECTED SAME-CLUSTER PAIRS (shared predicate, divergent claim,
no edge yet — pick the right edge type per pair):
══════════════════════════════════════════════════════════════════════
{unconnected_block}

══════════════════════════════════════════════════════════════════════
HEDGED-LANGUAGE / STRENGTH MISMATCHES (modify_axiom candidates):
══════════════════════════════════════════════════════════════════════
{hedged_block}

══════════════════════════════════════════════════════════════════════
ACTION HISTORY (most recent {min(len(history), 12)} of {len(history)}):
══════════════════════════════════════════════════════════════════════
{_format_history(history)}

──────────────────────────────────────────────────────────────────────

Now: think aloud in PG-voice about ONE concrete cleanup the graph
needs most. Name the specific axioms/edges by id. Then emit the JSON.

If the graph looks good — emit decision=done with a one-sentence
done_reason and stop.
"""


# ---------------------------------------------------------------------------
# Action proposal — convert refiner's JSON output into a queued action
# ---------------------------------------------------------------------------

def _propose_refine_action(*, action_dict: dict, session_id: str,
                            essay_slug: str) -> dict | None:
    """Translate the refiner's `action` block into a row in the actions
    table. Returns the action dict, or None if the proposal was malformed.
    """
    typ = (action_dict.get("type") or "").strip()
    if typ not in {
        "add_edge", "add_axiom", "modify_axiom", "modify_edge",
        "merge_axioms", "delete_axiom", "delete_edge",
    }:
        return None
    payload = action_dict.get("payload") or {}
    reason = action_dict.get("reason") or "(no reason given)"

    # Sanity coercions per type. Keep these light — the apply step
    # validates the payload thoroughly.
    if typ == "add_axiom":
        payload.setdefault("essay_slug", essay_slug)
        payload.setdefault("strength", "usual")
        payload.setdefault("modality", "default")
        payload.setdefault("scope", "generic")
        payload.setdefault("is_new_predicate", False)
        payload.setdefault("extractor_reason", reason)
    elif typ == "add_edge":
        payload.setdefault("strength", "supports")
        payload.setdefault("extractor_reason", reason)
    elif typ in {"modify_axiom", "modify_edge"}:
        payload.setdefault("changes", {})

    return db.create_action(
        type=typ,
        payload=payload,
        reason=reason,
        session_id=session_id,
        passage_id=f"refine:{essay_slug}",
    )


# ---------------------------------------------------------------------------
# JSON parsing — same tolerance as extractor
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
# Per-step waiter (mirrors extractor's per-passage waiter)
# ---------------------------------------------------------------------------

async def _wait_for_step_resolution(session_id: str, action_id: str,
                                      session_start_invariants: dict) -> None:
    """Block until the step's action is resolved (approved+applied,
    rejected, or auto-flushed by mode flip). Polls the DB at 250 ms."""
    while True:
        sess = db.get_session(session_id)
        if not sess or sess["status"] in ("paused", "stopped", "done"):
            return
        action = db.get_action(action_id)
        if not action:
            return
        if action["status"] in ("applied", "rejected"):
            return
        if sess["mode"] == "auto" and action["status"] == "pending":
            try:
                result = commit_action_with_invariant(
                    action_id, decision="auto",
                    session_start_invariants=session_start_invariants,
                )
                await emit(session_id, "action_applied",
                           {"action_id": action_id, "result": result, "by": "auto"})
            except InvariantViolation as iv:
                await emit(session_id, "action_invariant_rejected",
                           {"action_id": action_id, "reason": str(iv)})
            except Exception as e:
                await emit(session_id, "action_error",
                           {"action_id": action_id, "error": str(e)})
            return
        await asyncio.sleep(0.25)


# ---------------------------------------------------------------------------
# Session driver
# ---------------------------------------------------------------------------

def _load_paragraphs(essay_slug: str) -> list[dict]:
    path = ESSAYS_DIR / f"{essay_slug}.txt"
    if not path.exists():
        raise FileNotFoundError(f"essay not found: {essay_slug}")
    essay = parse_essay(path)
    chunks = chunk_essay(essay)
    return [
        {"essay_slug": c.essay_slug,
         "paragraph_idx": c.paragraph_idx,
         "text": c.text}
        for c in chunks
    ]


async def run_session(session_id: str) -> None:
    """The refiner driver. Reads the session, takes a snapshot, then
    loops up to MAX_STEPS proposing one action per turn until the
    refiner emits `done` or budget is exhausted."""
    sess = db.get_session(session_id)
    if not sess:
        return
    essay_slug = sess["essay_slug"]

    # 1) Snapshot the entire graph BEFORE the first action — this is
    #    the "undo all refinement" point.
    if not sess.get("snapshot_id"):
        snap_id = db.take_snapshot(
            label=f"pre-refine {essay_slug}",
            session_id=session_id, essay_slug=essay_slug,
        )
        db.update_session(session_id, snapshot_id=snap_id)
        sess = db.get_session(session_id)

    invariants_start = db.compute_invariants()

    try:
        paragraphs = _load_paragraphs(essay_slug)
    except Exception as e:
        await emit(session_id, "error", {"message": f"could not load essay: {e}"})
        db.update_session(session_id, status="done", finished_at=time.time())
        return

    await emit(session_id, "refine_started", {
        "essay_slug": essay_slug,
        "snapshot_id": sess["snapshot_id"],
        "invariants_start": invariants_start,
        "max_steps": MAX_STEPS,
        "mode": sess["mode"],
    })

    no_action_streak = 0
    for step_idx in range(MAX_STEPS):
        # Re-fetch session each turn so pause/stop/mode flips take effect.
        sess = db.get_session(session_id)
        if not sess or sess["status"] == "stopped":
            await emit(session_id, "session_stopped", {"at_step": step_idx})
            return
        while sess and sess["status"] == "paused":
            await emit(session_id, "session_paused", {"at_step": step_idx})
            await asyncio.sleep(0.5)
            sess = db.get_session(session_id)
            if sess and sess["status"] == "running":
                await emit(session_id, "session_resumed", {"at_step": step_idx})
                break
            if sess and sess["status"] == "stopped":
                return

        db.update_session(session_id, step_count=step_idx + 1)

        # Build the prompt with FRESH state each turn.
        all_axioms = db.list_axioms(limit=2000)
        essay_axioms = [a for a in all_axioms if a["essay_slug"] == essay_slug]
        related = _related_axioms_for_essay(essay_axioms, all_axioms, top_k=30)
        relevant_ids = {a["id"] for a in essay_axioms + related}
        all_edges = db.list_edges(limit=10_000)
        edges = [e for e in all_edges
                 if e["from_axiom_id"] in relevant_ids or e["to_axiom_id"] in relevant_ids]
        predicates = db.list_predicates(limit=200)
        history = db.list_actions(session_id=session_id, limit=200)
        invariants_now = db.compute_invariants()

        user = _build_user_prompt(
            essay_slug=essay_slug, paragraphs=paragraphs,
            essay_axioms=essay_axioms, related_axioms=related,
            edges=edges, predicates=predicates,
            all_axioms=all_axioms, all_edges=all_edges,
            history=history, invariants_now=invariants_now,
            invariants_start=invariants_start, step_idx=step_idx,
        )

        await emit(session_id, "refine_step_start",
                   {"step": step_idx + 1, "max": MAX_STEPS})
        try:
            text = await _stream_extract(session_id, REFINER_SYS, user,
                                          max_tokens=8000)
        except Exception as e:
            await emit(session_id, "refine_step_error",
                       {"step": step_idx + 1, "error": str(e)})
            continue
        await emit(session_id, "refine_step_end",
                   {"step": step_idx + 1, "chars": len(text)})

        parsed = _extract_json(text)
        if not parsed:
            await emit(session_id, "refine_parse_error",
                       {"step": step_idx + 1, "head": text[:400]})
            no_action_streak += 1
            if no_action_streak >= NO_ACTION_BUDGET:
                break
            continue

        if parsed.get("decision") == "done":
            await emit(session_id, "refine_done_called", {
                "step": step_idx + 1,
                "reason": parsed.get("done_reason") or "(no reason given)",
            })
            break

        action_dict = parsed.get("action") or {}
        action = _propose_refine_action(
            action_dict=action_dict, session_id=session_id,
            essay_slug=essay_slug,
        )
        if not action:
            await emit(session_id, "refine_invalid_action",
                       {"step": step_idx + 1, "raw": action_dict})
            no_action_streak += 1
            if no_action_streak >= NO_ACTION_BUDGET:
                break
            continue
        no_action_streak = 0
        await emit(session_id, "action_proposed", action)

        # Auto vs manual handling.
        sess = db.get_session(session_id)
        if sess and sess["mode"] == "auto":
            try:
                result = commit_action_with_invariant(
                    action["id"], decision="auto",
                    session_start_invariants=invariants_start,
                )
                await emit(session_id, "action_applied",
                           {"action_id": action["id"], "result": result, "by": "auto"})
            except InvariantViolation as iv:
                await emit(session_id, "action_invariant_rejected",
                           {"action_id": action["id"], "reason": str(iv)})
            except Exception as e:
                await emit(session_id, "action_error",
                           {"action_id": action["id"], "error": str(e)})
        else:
            await _wait_for_step_resolution(session_id, action["id"],
                                              invariants_start)

    invariants_end = db.compute_invariants()
    db.update_session(session_id, status="done", finished_at=time.time())
    await emit(session_id, "session_done", {
        "kind": "refine",
        "essay_slug": essay_slug,
        "snapshot_id": sess["snapshot_id"] if sess else None,
        "invariants_start": invariants_start,
        "invariants_end": invariants_end,
        "n_axioms": invariants_end.get("n_axioms", 0),
        "n_edges": len(db.list_edges()),
    })


def start_in_background(session_id: str) -> None:
    """Spawn run_session as a Task on the current event loop. Reuses the
    extractor's _running_tasks dict so a session can never be
    double-started across extractor + refiner."""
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
