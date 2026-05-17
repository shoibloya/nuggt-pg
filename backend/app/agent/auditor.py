"""AUDITOR agent — pure-code structural-health check + ticket producer.

Phase 5 of AGENT_SYSTEM_DESIGN.md. The Auditor never calls an LLM.
It runs invariant probes + diagnostic computations from the toolkit
and translates structural deficits into typed work tickets that other
agents (Linker, Adjudicator, Refiner) consume.

WHY PURE-CODE: the Auditor is the system's accountant. Letting an LLM
decide what's "wrong" with the graph would re-introduce the same
context-budget pathology the multi-agent system is designed to avoid.
Structural deficits are observable from a few SQL queries; we use
them.

DEFICITS THIS AUDITOR LOOKS FOR (each maps 1-to-1 to a ticket type):

  * SYNTHESIS_LOW   — synthesis_density < target_synthesis (0.70)
                      → tickets for the K most under-connected
                        axioms; target_agent=linker
  * TENSION_LOW     — tension_coverage < target_tension (0.80)
                      → tickets for prescriptive axioms with no
                        override/contradicts partner;
                        target_agent=adjudicator
  * ISLAND_AXIOMS   — axioms with zero cross-essay edges
                      → tickets for the top-N by "cross-essay-relevant
                        but unlinked" score; target_agent=linker
  * VERBATIM_DUPS   — verbatim_diversity < 0.90
                      → tickets per duplicate cluster;
                        target_agent=refiner (or manual review)
  * COVERAGE_GAP    — paragraph_coverage < 1.0 (invariant violation;
                      should never happen for new agent-system writes
                      but useful as a regression detector for legacy
                      data)
                      → tickets per uncovered paragraph;
                        target_agent=reader

STOP CONDITIONS (the Auditor gives the COORDINATOR a yes/no):
  * stop_when_clean       — no deficit tickets remain above threshold
  * stop_when_step_budget — session steps >= step_budget
  * stop_when_no_progress — three consecutive Auditor runs produced
                            zero new tickets AND the metric vector
                            didn't move

By design the Auditor produces tickets but doesn't dispatch them. The
coordinator (or a UI human) picks tickets off the queue and runs the
appropriate agent. This separation keeps the audit trail clean: every
agent run is traceable to the ticket that motivated it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import db as adb
from . import toolkit as tk


# ---------------------------------------------------------------------------
# Targets (the values we want the corpus to hit). Lifted from
# AGENT_SYSTEM_DESIGN.md and KG_EVALUATION_RUBRIC.md so the audit
# produces actionable deficits, not vibes.
# ---------------------------------------------------------------------------

TARGETS = {
    "synthesis_density": 0.70,
    "tension_coverage": 0.80,
    "verbatim_diversity": 0.90,  # invariant
    "paragraph_coverage": 1.00,  # invariant
}


# ---------------------------------------------------------------------------
# Deficit dataclass
# ---------------------------------------------------------------------------

@dataclass
class Deficit:
    """One structural problem the Auditor found.

    `severity` is "info | warn | block":
      * info: track it but don't stop work
      * warn: emit a ticket but don't stop the session
      * block: emit ticket AND stop the session until resolved
    """
    code: str           # e.g. "SYNTHESIS_LOW", "ISLAND_AXIOMS"
    severity: str       # "info" | "warn" | "block"
    summary: str        # human-readable headline
    target_value: Any   # the threshold we're missing
    actual_value: Any   # what the corpus is at
    target_agent: str   # who should handle the resulting tickets
    candidates: list[dict] = field(default_factory=list)
    # `candidates` are the specific axioms / paragraphs / pairs the
    # Auditor wants the target_agent to examine. Each carries enough
    # info for the agent to start work without re-running the audit.

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "summary": self.summary,
            "target_value": self.target_value,
            "actual_value": self.actual_value,
            "target_agent": self.target_agent,
            "n_candidates": len(self.candidates),
        }


# ---------------------------------------------------------------------------
# Audit runner
# ---------------------------------------------------------------------------

def run_audit(*, session_id: str | None = None,
               targets: dict[str, float] | None = None,
               island_top_n: int = 50,
               coverage_top_n: int = 50,
               emit_tickets: bool = True) -> dict:
    """Run all health checks and return a structured report.

    If `session_id` is provided AND `emit_tickets` is True, every
    deficit produces real `agent_tickets` rows attributed to this
    session. The session_started/session_done snapshot already
    captured pre/post metrics; the tickets are durable WIP for the
    next agent to pick up.

    Returns:
      {
        "metrics": {...},                # current metric snapshot
        "deficits": [{code, severity, ...}],
        "tickets": [{id, target_agent, payload}],
        "stop_recommendation": {
            "should_stop": bool,
            "reason": str,
            "blocking_deficits": [...],
        },
      }
    """
    targets = {**TARGETS, **(targets or {})}

    # --- 1. Compute current metric snapshot --------------------------------
    metrics = {
        "paragraph_coverage": tk.paragraph_coverage(),
        "verbatim_diversity": tk.verbatim_diversity(),
        "synthesis_density": tk.synthesis_density(),
        "tension_coverage": tk.tension_coverage(),
        "cross_essay_edge_matrix": tk.cross_essay_edge_matrix(),
    }

    # --- 2. Deficit detection ---------------------------------------------
    deficits: list[Deficit] = []

    # COVERAGE_GAP — invariant; only fires if legacy data is broken.
    pc = metrics["paragraph_coverage"]
    pc_frac = float(pc.get("fraction", 1.0))
    if pc_frac < targets["paragraph_coverage"]:
        # Not all paragraphs that need coverage are covered. We surface
        # the specific covered/uncovered counts; the actual list of
        # uncovered paragraphs is too long to enumerate per ticket
        # (would dwarf the action queue), so we put the count in the
        # payload and rely on the Reader's per-paragraph runner to
        # pick up uncovered paragraphs in essay order.
        deficits.append(Deficit(
            code="COVERAGE_GAP",
            severity="block",
            summary=f"paragraph_coverage={pc_frac:.3f} below 1.0 "
                     f"(invariant violation; legacy data likely)",
            target_value=targets["paragraph_coverage"],
            actual_value=pc_frac,
            target_agent="reader",
            candidates=[{"covered": pc.get("covered"),
                          "total": pc.get("total"),
                          "missing": pc.get("total") - pc.get("covered")}],
        ))

    # VERBATIM_DUPS — invariant breach.
    vd = metrics["verbatim_diversity"]
    vd_ratio = float(vd.get("ratio", 1.0))
    if vd_ratio < targets["verbatim_diversity"]:
        deficits.append(Deficit(
            code="VERBATIM_DUPS",
            severity="warn",
            summary=f"verbatim_diversity={vd_ratio:.3f} below "
                     f"{targets['verbatim_diversity']:.2f}",
            target_value=targets["verbatim_diversity"],
            actual_value=vd_ratio,
            target_agent="adjudicator",
            candidates=[{"distinct_verbatims": vd.get("distinct"),
                          "n_axioms": vd.get("n_axioms")}],
        ))

    # SYNTHESIS_LOW — too few cross-essay edges.
    sd = metrics["synthesis_density"]
    sd_frac = float(sd.get("fraction", sd if isinstance(sd, float) else 0.0))
    if sd_frac < targets["synthesis_density"]:
        # Pull the K most under-connected axioms — these are the focal
        # set the Linker should sweep next.
        underconnected = _underconnected_axioms(top_n=island_top_n)
        deficits.append(Deficit(
            code="SYNTHESIS_LOW",
            severity="warn",
            summary=f"synthesis_density={sd_frac:.3f} below "
                     f"{targets['synthesis_density']:.2f}",
            target_value=targets["synthesis_density"],
            actual_value=sd_frac,
            target_agent="linker",
            candidates=underconnected,
        ))

    # TENSION_LOW — prescriptive axioms missing override/contradicts.
    tc = metrics["tension_coverage"]
    tc_frac = float(tc.get("fraction", 0.0))
    if tc_frac < targets["tension_coverage"]:
        missing = _prescriptive_without_tension(top_n=island_top_n)
        deficits.append(Deficit(
            code="TENSION_LOW",
            severity="warn",
            summary=f"tension_coverage={tc_frac:.3f} below "
                     f"{targets['tension_coverage']:.2f}",
            target_value=targets["tension_coverage"],
            actual_value=tc_frac,
            target_agent="adjudicator",
            candidates=missing,
        ))

    # ISLAND_AXIOMS — separate diagnostic; some islands are healthy
    # (e.g. axioms about a topic only one essay covers), so this is
    # info-level unless very large.
    islands = tk.island_axioms()
    if islands:
        sev = "warn" if len(islands) > 0.30 * _n_axioms() else "info"
        deficits.append(Deficit(
            code="ISLAND_AXIOMS",
            severity=sev,
            summary=f"{len(islands)} axioms have zero cross-essay "
                     f"edges ({100*len(islands)/max(1,_n_axioms()):.1f}% "
                     f"of corpus)",
            target_value=0,
            actual_value=len(islands),
            target_agent="linker",
            candidates=[{"id": a["id"], "predicate": a["predicate"],
                          "essay_slug": a["essay_slug"],
                          "natural": (a.get("natural") or "")[:200]}
                         for a in islands[:island_top_n]],
        ))

    # --- 3. Optionally persist tickets ------------------------------------
    tickets: list[dict] = []
    if session_id and emit_tickets:
        for d in deficits:
            tic = adb.create_ticket(
                session_id=session_id,
                origin="auditor",
                target_agent=d.target_agent,
                payload={
                    "code": d.code,
                    "severity": d.severity,
                    "summary": d.summary,
                    "target_value": d.target_value,
                    "actual_value": d.actual_value,
                    "candidates": d.candidates[:island_top_n],
                },
                reason=d.summary,
            )
            tickets.append({"id": tic["id"], "code": d.code,
                            "target_agent": d.target_agent,
                            "severity": d.severity,
                            "n_candidates": len(d.candidates)})
        adb.emit_event(
            session_id=session_id,
            type="auditor_run",
            payload={"n_deficits": len(deficits),
                     "n_tickets": len(tickets),
                     "deficits": [d.to_dict() for d in deficits],
                     "metrics": metrics},
            agent_role="auditor",
        )

    # --- 4. Stop recommendation -------------------------------------------
    blocking = [d.to_dict() for d in deficits if d.severity == "block"]
    warnings = [d.to_dict() for d in deficits if d.severity == "warn"]
    if blocking:
        stop = {"should_stop": True,
                "reason": f"{len(blocking)} blocking deficit(s) detected",
                "blocking_deficits": blocking}
    elif not warnings:
        stop = {"should_stop": True,
                "reason": "no deficits above warn threshold; corpus is clean",
                "blocking_deficits": []}
    else:
        stop = {"should_stop": False,
                "reason": f"{len(warnings)} warn-level deficit(s); "
                          "more agent work would help",
                "blocking_deficits": []}

    return {
        "metrics": metrics,
        "deficits": [d.to_dict() for d in deficits],
        "tickets": tickets,
        "stop_recommendation": stop,
    }


# ---------------------------------------------------------------------------
# Stop-decision helpers
# ---------------------------------------------------------------------------

def should_stop(*, session_id: str, step_budget: int = 0,
                 history_window: int = 3) -> dict:
    """Decide whether the coordinator should stop a running session.

    Combines three signals:
      * step budget exhausted (if step_budget > 0)
      * no_progress: last `history_window` Auditor runs all produced
        ZERO new tickets AND the metric vector didn't move
      * all deficits cleared (run_audit returns no warns/blocks)
    """
    sess = adb.get_session(session_id)
    if not sess:
        return {"should_stop": True, "reason": "session not found",
                 "signals": {}}
    signals = {}

    # Budget check
    steps = int(sess.get("step_count") or 0)
    if step_budget > 0 and steps >= step_budget:
        signals["budget_exhausted"] = True
        return {"should_stop": True,
                 "reason": f"step_count={steps} >= budget={step_budget}",
                 "signals": signals}

    # Audit check (does NOT emit tickets — non-mutating preview)
    audit = run_audit(session_id=session_id, emit_tickets=False)
    rec = audit["stop_recommendation"]
    signals["audit"] = rec
    if rec["should_stop"]:
        return {"should_stop": True, "reason": rec["reason"],
                 "signals": signals}

    # No-progress check — look at recent auditor_run events.
    events = adb.list_events(session_id=session_id, limit=200)
    recent_audits = [e for e in events if e["type"] == "auditor_run"]
    if len(recent_audits) >= history_window:
        recent = recent_audits[-history_window:]
        ticket_counts = [int((e.get("payload") or {}).get("n_tickets") or 0)
                          for e in recent]
        if all(c == 0 for c in ticket_counts):
            signals["no_progress"] = {"last_n_ticket_counts": ticket_counts}
            return {"should_stop": True,
                     "reason": "no new tickets across last "
                               f"{history_window} audits",
                     "signals": signals}

    return {"should_stop": False,
             "reason": "session has actionable deficits and progress",
             "signals": signals}


# ---------------------------------------------------------------------------
# Internal helpers — produce candidate sets that match each ticket
# ---------------------------------------------------------------------------

def _n_axioms() -> int:
    from ..reason import db as reason_db
    return len(reason_db.list_axioms(limit=20000))


def _underconnected_axioms(*, top_n: int) -> list[dict]:
    """Approved axioms with the FEWEST cross-essay edges, ranked by
    semantic-richness proxy (longer natural text first — those are
    likely the load-bearing claims that should bridge to other essays).
    """
    from ..reason import db as reason_db
    axs = reason_db.list_axioms(limit=20000)
    # Build a per-axiom cross-essay edge count.
    counts: dict[str, int] = {a["id"]: 0 for a in axs}
    by_id = {a["id"]: a for a in axs}
    with reason_db.conn() as c:
        edges = c.execute(
            "SELECT from_axiom_id, to_axiom_id FROM edges").fetchall()
    for row in edges:
        f = by_id.get(row["from_axiom_id"])
        t = by_id.get(row["to_axiom_id"])
        if not f or not t:
            continue
        if f["essay_slug"] != t["essay_slug"]:
            counts[f["id"]] = counts.get(f["id"], 0) + 1
            counts[t["id"]] = counts.get(t["id"], 0) + 1
    ranked = sorted(
        axs,
        key=lambda a: (counts.get(a["id"], 0), -len(a.get("natural") or "")),
    )
    return [{"id": a["id"], "predicate": a["predicate"],
              "essay_slug": a["essay_slug"],
              "natural": (a.get("natural") or "")[:200],
              "cross_essay_edge_count": counts.get(a["id"], 0)}
             for a in ranked[:top_n]]


def _prescriptive_without_tension(*, top_n: int) -> list[dict]:
    """Prescriptive-flavoured axioms that have zero `overrides` /
    `contradicts` edges. The Adjudicator's primary work queue."""
    from ..reason import db as reason_db
    axs = reason_db.list_axioms(limit=20000)
    out: list[dict] = []
    for a in axs:
        if not tk._is_prescriptive(a):
            continue
        edges = tk.find_tensions_for(a["id"])
        if edges:
            continue
        out.append({"id": a["id"], "predicate": a["predicate"],
                     "essay_slug": a["essay_slug"],
                     "natural": (a.get("natural") or "")[:200]})
        if len(out) >= top_n:
            break
    return out
