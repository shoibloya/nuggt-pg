"""Scorer + report generator for Reasoning Quality Coverage (Metric 5).

Reads the probe set + raw consultation results and produces:
  * `scores.jsonl` — one line per probe with sub-scores + pass flag
  * `report.md`    — the rubric-shaped report (KG_EVALUATION_RUBRIC.md
                     §367) for Metric 5 only

Mechanical sub-scores per the rubric:

  walk_recall              | A,B,C | |targets ∩ focus_chain| / |targets|
  theorem_derivation       | A     | THEOREM marker emitted, named rule from
                                     allowed list, premises ⊆ targets,
                                     theorem.natural ≈ expected (cosine ≥ T_theorem)
  rule_validity            | A     | declared rule's premise structure matches
                                     premises (e.g. R7 needs ≥2 axiom premises)
  application_specificity  | A     | response mentions ≥1 situational entity AND
                                     longest verbatim-axiom-overlap < 60%
  ask_specificity          | B,C   | decision == "ask" AND
                                     cosine(question, omitted_text) ≥ T_ask

Per-probe pass = AND of all applicable sub-scores.
Composite = mean(probe.pass).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import statistics
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from app import embeddings as emb           # noqa: E402
from app.reason import db as rdb            # noqa: E402


DATA_DIR = Path(os.environ.get("DATA_DIR", _THIS_DIR / "data"))
SAMPLER_CONFIG_PATH = DATA_DIR / "eval_sampler_config.json"


# ---------------------------------------------------------------------------
# Rule premise-structure checker (rubric §302)
# ---------------------------------------------------------------------------

def rule_premise_ok(rule_id: str, premises: list[dict]) -> bool:
    """Surface-level check that the named rule is consistent with the
    premise count + types. We don't try to verify the LLM's logical
    judgement — the cosine theorem-match handles that — only that the
    structure isn't obviously wrong (e.g. R7 with one premise)."""
    rule = (rule_id or "").upper().strip()
    n = len(premises)
    n_axiom = sum(1 for p in premises if (p.get("kind") or "").lower() == "axiom")
    n_thm = sum(1 for p in premises if (p.get("kind") or "").lower() == "theorem")
    if rule == "R1":
        return n >= 1
    if rule == "R2":
        return n_axiom >= 2
    if rule == "R3":
        return n_axiom >= 2
    if rule == "R4":
        return n >= 1
    if rule == "R5":
        return n >= 1
    if rule == "R6":
        return n_axiom + n_thm >= 2
    if rule == "R7":
        return n_axiom + n_thm >= 2
    if rule == "R8":
        return n_axiom >= 1
    if rule == "R9":
        return n_axiom + n_thm >= 2
    if rule == "R10":
        return True
    return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NORMALIZE_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _NORMALIZE_RE.sub(" ", (text or "").strip().lower())


def longest_substring_overlap_ratio(big: str, small: str) -> float:
    """Crude ratio of small's longest contiguous prefix that appears in big.

    We use word-window matching: slide windows of decreasing length over
    `small` and check whether they appear in `big`. Returns 0..1 — the
    fraction of small's words covered by the longest matching window.
    Cheap, deterministic, no DP cost matrix."""
    big = _norm(big)
    small = _norm(small)
    words = small.split()
    if not words:
        return 0.0
    n = len(words)
    for win in range(n, 2, -1):
        for start in range(0, n - win + 1):
            phrase = " ".join(words[start:start + win])
            if phrase in big:
                return win / n
    return 0.0


def focus_chain_axiom_ids(message: dict) -> set[str]:
    payload = (message or {}).get("payload") or {}
    chain = payload.get("focus_chain") or []
    out: set[str] = set()
    for f in chain:
        for aid in (f.get("axioms") or []):
            if isinstance(aid, str):
                out.add(aid)
            elif isinstance(aid, dict) and "id" in aid:
                out.add(aid["id"])
    return out


def context_axiom_ids(message: dict) -> set[str]:
    payload = (message or {}).get("payload") or {}
    return set((payload.get("context") or {}).get("axiom_ids") or [])


# ---------------------------------------------------------------------------
# Scorers per sub-score
# ---------------------------------------------------------------------------

def score_walk_recall(probe: dict, message: dict) -> tuple[float, dict]:
    """|targets ∩ focus_chain| / |targets|. We accept either focus_chain
    membership OR context.axiom_ids membership — focus is what the
    reasoner chose to attend to, context is the prompt corpus. The
    rubric's intent ('found the planted targets') is satisfied by
    either; failing both means cosine + walk simply didn't surface them."""
    targets = set(probe["targets"])
    if not targets:
        return 0.0, {"reason": "no targets"}
    focus = focus_chain_axiom_ids(message)
    context = context_axiom_ids(message)
    found = targets & (focus | context)
    return len(found) / len(targets), {
        "found_in_focus": sorted(targets & focus),
        "found_in_context_only": sorted((targets & context) - focus),
        "missing": sorted(targets - focus - context),
    }


def score_theorem_derivation(probe: dict, message: dict, theorems: list[dict],
                              t_theorem: float) -> tuple[bool, dict]:
    """Type A only. Pass requires:
      - At least one persisted theorem with rule_id in allowed_rules
      - Theorem premises ⊆ targets (axiom premises only)
      - cosine(theorem.natural, expected_theorem_text) ≥ T_theorem"""
    targets = set(probe["targets"])
    allowed = {"R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10"}
    expected_text = probe.get("expected_theorem_text") or ""
    best: dict = {"cos": 0.0}
    for t in theorems or []:
        rule = (t.get("rule_id") or "").upper()
        if rule not in allowed:
            continue
        prems = t.get("premises") or []
        axiom_prem_ids = {p.get("id") for p in prems if (p.get("kind") or "") == "axiom"}
        # Premise containment is a necessary structural condition.
        if axiom_prem_ids and not axiom_prem_ids.issubset(targets):
            continue
        try:
            tv = emb.embed_one((t.get("natural") or "").strip())
            ev = emb.embed_one(expected_text)
            cos = emb.cosine(tv, ev)
        except Exception:
            cos = 0.0
        if cos > best.get("cos", 0.0):
            best = {
                "cos": cos, "rule_id": rule,
                "theorem_id": t.get("id"),
                "natural": t.get("natural"),
                "premise_ids": sorted(axiom_prem_ids),
            }
    passed = best.get("cos", 0.0) >= t_theorem
    return passed, {"best_theorem": best, "T_theorem": t_theorem}


def score_rule_validity(theorems: list[dict]) -> tuple[bool, dict]:
    """Type A only. Pass if at least one persisted theorem's named rule
    matches its premise structure (paired with theorem_derivation's
    best_theorem in the report — we evaluate ANY theorem here so a
    structurally-broken theorem doesn't slip past on the grounds that a
    different one passed cosine)."""
    if not theorems:
        return False, {"reason": "no theorems"}
    fails: list[dict] = []
    for t in theorems:
        rule = (t.get("rule_id") or "").upper()
        prems = t.get("premises") or []
        if not rule_premise_ok(rule, prems):
            fails.append({
                "theorem_id": t.get("id"), "rule_id": rule,
                "premise_count": len(prems),
            })
    return (not fails), {"failed": fails, "n_theorems": len(theorems)}


def score_application_specificity(probe: dict, message: dict,
                                   targets_axioms_by_id: dict[str, dict]
                                   ) -> tuple[bool, dict]:
    """Type A only. Pass if the response text mentions ≥1 situational
    entity from the probe AND no axiom's `natural` shows up verbatim
    (longest-overlap < 60%) — i.e. the system applied rather than
    recited."""
    payload = (message or {}).get("payload") or {}
    response_text = ""
    if payload.get("decision") == "answer":
        response_text = ((payload.get("answer") or {}).get("text") or "")
    else:
        response_text = ((payload.get("ask") or {}).get("question") or "")
    if not response_text:
        return False, {"reason": "no response text"}

    entities = [e for e in (probe.get("situational_entities") or []) if e]
    norm_response = _norm(response_text)
    found_entities = [e for e in entities if _norm(e) in norm_response]

    worst: dict | None = None
    for aid in probe["targets"]:
        ax = targets_axioms_by_id.get(aid)
        if not ax:
            continue
        ratio = longest_substring_overlap_ratio(response_text, ax.get("natural") or "")
        if worst is None or ratio > worst["ratio"]:
            worst = {"axiom_id": aid, "ratio": ratio}
    max_overlap = worst["ratio"] if worst else 0.0
    passed = bool(found_entities) and max_overlap < 0.60
    return passed, {
        "entities_required": entities,
        "entities_found": found_entities,
        "max_axiom_overlap": round(max_overlap, 3),
        "worst_overlap_axiom_id": (worst or {}).get("axiom_id"),
    }


def score_ask_specificity(probe: dict, message: dict, t_ask: float
                           ) -> tuple[bool, dict]:
    """Type B/C only. Pass if decision == 'ask' AND cosine(question,
    omitted_text) ≥ T_ask."""
    payload = (message or {}).get("payload") or {}
    if (payload.get("decision") or "") != "ask":
        return False, {"reason": "decision != ask"}
    question = ((payload.get("ask") or {}).get("question") or "").strip()
    if not question:
        return False, {"reason": "no question text"}
    omitted = (probe.get("omitted_exception_text")
               or probe.get("omitted_precondition_text") or "").strip()
    if not omitted:
        return False, {"reason": "no omitted text on probe"}
    try:
        cos = emb.cosine(emb.embed_one(question), emb.embed_one(omitted))
    except Exception:
        cos = 0.0
    return cos >= t_ask, {"cosine": round(cos, 3), "T_ask": t_ask}


# ---------------------------------------------------------------------------
# Top-level scoring + report
# ---------------------------------------------------------------------------

def score_probe(probe: dict, result: dict, *,
                axioms_by_id: dict[str, dict],
                t_theorem: float, t_ask: float) -> dict:
    msg = result.get("assistant_message") or {}
    theorems = result.get("theorems") or []
    sub_scores: dict[str, dict] = {}
    sub_pass: dict[str, bool] = {}

    walk, walk_dbg = score_walk_recall(probe, msg)
    sub_scores["walk_recall"] = {"value": round(walk, 3), **walk_dbg}
    # Treat walk_recall as pass if ≥ 0.5 (rubric §300 is fractional, but
    # the per-probe pass needs a boolean — half the targets in focus is
    # the lowest credible bar).
    sub_pass["walk_recall"] = walk >= 0.5

    if probe["type"] == "A":
        td_pass, td_dbg = score_theorem_derivation(probe, msg, theorems, t_theorem)
        sub_scores["theorem_derivation"] = td_dbg
        sub_pass["theorem_derivation"] = td_pass

        rv_pass, rv_dbg = score_rule_validity(theorems)
        sub_scores["rule_validity"] = rv_dbg
        sub_pass["rule_validity"] = rv_pass

        as_pass, as_dbg = score_application_specificity(probe, msg, axioms_by_id)
        sub_scores["application_specificity"] = as_dbg
        sub_pass["application_specificity"] = as_pass

    if probe["type"] in ("B", "C"):
        ask_pass, ask_dbg = score_ask_specificity(probe, msg, t_ask)
        sub_scores["ask_specificity"] = ask_dbg
        sub_pass["ask_specificity"] = ask_pass

    return {
        "probe_id": probe["id"],
        "probe_type": probe["type"],
        "passed": all(sub_pass.values()) if sub_pass else False,
        "sub_pass": sub_pass,
        "sub_scores": sub_scores,
        "timed_out": bool(result.get("timed_out")),
        "error": result.get("error"),
    }


def render_report(scores: list[dict], *, snapshot_id: str | None,
                   probes_path: str, results_path: str,
                   t_theorem: float, t_ask: float) -> str:
    by_type: dict[str, list[dict]] = {"A": [], "B": [], "C": []}
    for s in scores:
        by_type.setdefault(s["probe_type"], []).append(s)

    def _pct(passes: list[bool]) -> str:
        if not passes:
            return "n/a"
        return f"{statistics.mean(1 if p else 0 for p in passes):.0%}"

    composite_passes = [s["passed"] for s in scores]
    composite_pct = statistics.mean(1 if p else 0 for p in composite_passes) if composite_passes else 0.0

    sub_score_pcts: dict[str, str] = {}
    for name in ("walk_recall", "theorem_derivation", "rule_validity",
                 "application_specificity", "ask_specificity"):
        passes = [s["sub_pass"][name] for s in scores if name in s.get("sub_pass", {})]
        sub_score_pcts[name] = _pct(passes)

    type_pcts = {t: _pct([s["passed"] for s in by_type.get(t, [])]) for t in ("A", "B", "C")}
    timed_out = sum(1 for s in scores if s.get("timed_out"))
    errored = sum(1 for s in scores if s.get("error"))

    target = "≥ 0.80 composite, no per-type pass < 0.70"
    headline = (
        f"composite = {composite_pct:.0%}  "
        f"(target {target})"
    )

    failure_lines: list[str] = []
    for s in scores:
        if s["passed"] or s.get("timed_out") or s.get("error"):
            continue
        broken = [k for k, v in s.get("sub_pass", {}).items() if not v]
        if broken:
            failure_lines.append(
                f"  - `{s['probe_id']}` (type {s['probe_type']}) failed: "
                f"{', '.join(broken)}"
            )
    failure_block = "\n".join(failure_lines[:25]) or "  (none)"

    timestamp = dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    return f"""## Reasoning Quality Coverage Report — {timestamp}

### Header
- Source: {snapshot_id or 'live graph'}
- Probes: `{probes_path}`
- Results: `{results_path}`
- Sample size: {len(scores)} probes (A={len(by_type['A'])}, B={len(by_type['B'])}, C={len(by_type['C'])})
- Thresholds: `T_theorem={t_theorem}`, `T_ask={t_ask}` (calibration: see eval_calibrate.py)
- Run health: {timed_out} timed out, {errored} errored

### Headline
{headline}

| metric | pass rate |
|---|---|
| **Composite (Reasoning Quality Coverage)** | **{composite_pct:.0%}** |
| Type A (Synthesis) | {type_pcts['A']} |
| Type B (Defeasibility) | {type_pcts['B']} |
| Type C (Missing precondition) | {type_pcts['C']} |
| `walk_recall` (≥ 0.5 of targets in focus or context) | {sub_score_pcts['walk_recall']} |
| `theorem_derivation` (A only; cosine ≥ T_theorem) | {sub_score_pcts['theorem_derivation']} |
| `rule_validity` (A only; rule structure check) | {sub_score_pcts['rule_validity']} |
| `application_specificity` (A only; entity + low overlap) | {sub_score_pcts['application_specificity']} |
| `ask_specificity` (B/C only; cosine ≥ T_ask) | {sub_score_pcts['ask_specificity']} |

### Diagnostics
**Type A — Synthesis** ({len(by_type['A'])} probes)
- Pass: {type_pcts['A']}
- Walk recall: {_pct([s['sub_pass'].get('walk_recall', False) for s in by_type['A']])}
- Theorem derivation: {_pct([s['sub_pass'].get('theorem_derivation', False) for s in by_type['A']])}
- Rule validity: {_pct([s['sub_pass'].get('rule_validity', False) for s in by_type['A']])}
- Application specificity: {_pct([s['sub_pass'].get('application_specificity', False) for s in by_type['A']])}

**Type B — Defeasibility** ({len(by_type['B'])} probes)
- Pass: {type_pcts['B']}
- Walk recall: {_pct([s['sub_pass'].get('walk_recall', False) for s in by_type['B']])}
- Ask specificity: {_pct([s['sub_pass'].get('ask_specificity', False) for s in by_type['B']])}

**Type C — Missing precondition** ({len(by_type['C'])} probes)
- Pass: {type_pcts['C']}
- Walk recall: {_pct([s['sub_pass'].get('walk_recall', False) for s in by_type['C']])}
- Ask specificity: {_pct([s['sub_pass'].get('ask_specificity', False) for s in by_type['C']])}

### Failures (top 25)
{failure_block}

### Verdict
- {'PASS' if composite_pct >= 0.80 and all((statistics.mean(1 if s['passed'] else 0 for s in by_type[t]) if by_type[t] else 1.0) >= 0.70 for t in 'ABC') else 'FAIL'} against the {target}.
- See per-probe sub-scores in `scores.jsonl` for drill-down.
- Failure-mode mapping (per KG_EVALUATION_RUBRIC.md §351):
  * `walk_recall` low → retrieval is essay-trapped (Synthesis Density problem expressing itself at query time).
  * `theorem_derivation` low while `walk_recall` is high → reasoner treats axioms as a list to summarise instead of premises to compose. Reasoner prompt issue, not graph issue.
  * `rule_validity` low → LLM is naming rules incorrectly; tighten rule examples in the consultation prompt.
  * `application_specificity` low → system is reciting axioms instead of applying them.
  * `ask_specificity` low on B/C → system asks generic questions instead of probing the specific missing premise.
"""


def amain() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--probes", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--scores-out", default=None,
                    help="JSONL with one score row per probe (default: alongside report)")
    ap.add_argument("--report-out", default=None,
                    help="Markdown report path (default: alongside results)")
    args = ap.parse_args()

    if not SAMPLER_CONFIG_PATH.exists():
        raise SystemExit(f"sampler config missing: {SAMPLER_CONFIG_PATH}")
    cfg = json.loads(SAMPLER_CONFIG_PATH.read_text())
    t_theorem = float(cfg["global"]["thresholds"]["T_theorem"])
    t_ask = float(cfg["global"]["thresholds"]["T_ask"])

    probes_path = Path(args.probes)
    results_path = Path(args.results)
    if not probes_path.exists():
        raise SystemExit(f"probes file not found: {probes_path}")
    if not results_path.exists():
        raise SystemExit(f"results file not found: {results_path}")
    probes = {json.loads(l)["id"]: json.loads(l)
              for l in probes_path.read_text().splitlines() if l.strip()}
    results = {json.loads(l)["probe_id"]: json.loads(l)
                for l in results_path.read_text().splitlines() if l.strip()}

    snapshot_id = next(iter(probes.values()), {}).get("snapshot_id")
    target_ids: set[str] = set()
    for p in probes.values():
        target_ids.update(p.get("targets") or [])
    axioms_by_id: dict[str, dict] = {}
    for aid in target_ids:
        ax = rdb.get_axiom(aid)
        if ax:
            axioms_by_id[aid] = ax

    scores: list[dict] = []
    for pid, probe in probes.items():
        result = results.get(pid)
        if not result:
            scores.append({
                "probe_id": pid, "probe_type": probe.get("type"),
                "passed": False, "sub_pass": {}, "sub_scores": {},
                "error": "no result",
            })
            continue
        scores.append(score_probe(
            probe, result, axioms_by_id=axioms_by_id,
            t_theorem=t_theorem, t_ask=t_ask,
        ))

    scores_out = Path(args.scores_out) if args.scores_out else results_path.with_name("scores.jsonl")
    scores_out.parent.mkdir(parents=True, exist_ok=True)
    with scores_out.open("w") as f:
        for s in scores:
            f.write(json.dumps(s) + "\n")

    report = render_report(
        scores,
        snapshot_id=snapshot_id,
        probes_path=str(probes_path),
        results_path=str(results_path),
        t_theorem=t_theorem,
        t_ask=t_ask,
    )
    report_out = Path(args.report_out) if args.report_out else results_path.with_name("report.md")
    report_out.write_text(report)

    print(report)
    print(f"\nwrote {len(scores)} scores to {scores_out}", file=sys.stderr)
    print(f"wrote report to {report_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(amain())
