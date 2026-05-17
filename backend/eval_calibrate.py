"""One-time threshold calibration helper for Reasoning Quality Coverage.

Per KG_EVALUATION_RUBRIC.md §622 — calibrates `T_theorem` and `T_ask`
empirically against human judgement before pass/fail can be trusted.

Workflow:

  1. Generate ~20 type-A probes + ~20 type-B/C probes:
       python eval_probe_sampler.py --n-per-type 20 \
           --types A,B,C --out backend/data/eval_runs/calib/probes.jsonl

  2. Run them through the consultation API:
       python eval_reasoning.py \
           --probes backend/data/eval_runs/calib/probes.jsonl \
           --out    backend/data/eval_runs/calib/results.jsonl

  3. Run THIS script to extract the (theorem_text, expected_text) and
     (asked_question, omitted_text) pairs into a JSON workbook
     (`calibration_pairs.json`) with cosine values pre-filled. The
     human opens the workbook and adds a `match: true|false` field
     for each row based on independent reading of the two texts (NOT
     based on the cosine value).

  4. Run THIS script with --judge to consume the human-marked
     workbook, compute the F1-optimal threshold, and emit a
     `calibration_<date>.md` log.

  5. The user then manually edits `eval_sampler_config.json` to lock
     the new thresholds and bumps `version` (per rubric § governance).
     We do NOT auto-overwrite the locked config — locking is a human
     decision per rubric.

Usage:
    # step 3 — emit blank workbook
    python eval_calibrate.py prepare \
        --probes backend/data/eval_runs/calib/probes.jsonl \
        --results backend/data/eval_runs/calib/results.jsonl \
        --out backend/data/eval_runs/calib/calibration_pairs.json

    # step 4 — judge a filled workbook
    python eval_calibrate.py judge \
        --workbook backend/data/eval_runs/calib/calibration_pairs.json \
        --out backend/data/eval_runs/calib/calibration_<date>.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from app import embeddings as emb  # noqa: E402


DATA_DIR = Path(os.environ.get("DATA_DIR", _THIS_DIR / "data"))


# ---------------------------------------------------------------------------
# Step 3: prepare workbook
# ---------------------------------------------------------------------------

def _emit_pair(probe: dict, result: dict) -> dict | None:
    msg = result.get("assistant_message") or {}
    payload = msg.get("payload") or {}
    if probe["type"] == "A":
        theorems = result.get("theorems") or []
        if not theorems:
            return None
        # Use the highest-cosine theorem as the candidate (matches scorer).
        expected = (probe.get("expected_theorem_text") or "").strip()
        if not expected:
            return None
        ev = emb.embed_one(expected)
        best = None
        for t in theorems:
            tv = emb.embed_one((t.get("natural") or "").strip())
            cos = emb.cosine(tv, ev)
            if best is None or cos > best["cos"]:
                best = {"cos": cos, "theorem": t}
        if best is None:
            return None
        return {
            "kind": "T_theorem",
            "probe_id": probe["id"],
            "expected_text": expected,
            "candidate_text": (best["theorem"].get("natural") or "").strip(),
            "cosine": round(best["cos"], 4),
            "match": None,
        }
    if probe["type"] in ("B", "C"):
        if (payload.get("decision") or "") != "ask":
            return None
        question = ((payload.get("ask") or {}).get("question") or "").strip()
        omitted = (probe.get("omitted_exception_text")
                    or probe.get("omitted_precondition_text") or "").strip()
        if not (question and omitted):
            return None
        cos = emb.cosine(emb.embed_one(question), emb.embed_one(omitted))
        return {
            "kind": "T_ask",
            "probe_id": probe["id"],
            "expected_text": omitted,
            "candidate_text": question,
            "cosine": round(cos, 4),
            "match": None,
        }
    return None


def cmd_prepare(args: argparse.Namespace) -> int:
    probes = {json.loads(l)["id"]: json.loads(l)
              for l in Path(args.probes).read_text().splitlines() if l.strip()}
    results = {json.loads(l)["probe_id"]: json.loads(l)
                for l in Path(args.results).read_text().splitlines() if l.strip()}

    rows: list[dict] = []
    for pid, probe in probes.items():
        result = results.get(pid)
        if not result:
            continue
        row = _emit_pair(probe, result)
        if row:
            rows.append(row)

    workbook = {
        "_instructions": (
            "Open this file. For each row, READ candidate_text and "
            "expected_text and decide whether they convey the same "
            "claim/question. Set `match` to true or false. Do NOT look "
            "at the cosine value while judging."
        ),
        "_locked_at": None,
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(workbook, indent=2))
    by_kind: dict[str, int] = {"T_theorem": 0, "T_ask": 0}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    print(f"wrote {len(rows)} pairs to {out} (T_theorem={by_kind['T_theorem']}, "
          f"T_ask={by_kind['T_ask']})", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# Step 4: judge filled workbook → optimal thresholds
# ---------------------------------------------------------------------------

def _f1_optimal_threshold(rows: list[dict]) -> tuple[float, dict]:
    """Pick T that maximises F1 over the rows' (cosine, match) pairs.

    Sweeps thresholds from each unique cosine value (no scan-grid bias).
    Returns (best_T, debug)."""
    if not rows:
        return 0.0, {"reason": "no rows"}
    pos = [r for r in rows if r.get("match") is True]
    neg = [r for r in rows if r.get("match") is False]
    if not pos or not neg:
        return 0.0, {"reason": "need both positive and negative judgments"}

    candidates = sorted({r["cosine"] for r in rows})
    best = {"T": candidates[0], "f1": -1.0, "tp": 0, "fp": 0, "fn": 0}
    for t in candidates:
        tp = sum(1 for r in pos if r["cosine"] >= t)
        fn = sum(1 for r in pos if r["cosine"] < t)
        fp = sum(1 for r in neg if r["cosine"] >= t)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall / (precision + recall))
        if f1 > best["f1"]:
            best = {"T": t, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
                    "precision": precision, "recall": recall}
    return best["T"], best


def cmd_judge(args: argparse.Namespace) -> int:
    workbook = json.loads(Path(args.workbook).read_text())
    rows = workbook.get("rows") or []
    judged = [r for r in rows if r.get("match") in (True, False)]
    unjudged = [r for r in rows if r.get("match") not in (True, False)]
    if unjudged:
        print(f"WARN: {len(unjudged)}/{len(rows)} rows still unjudged "
              "(skipping)", file=sys.stderr)

    by_kind = {"T_theorem": [], "T_ask": []}
    for r in judged:
        by_kind.setdefault(r["kind"], []).append(r)

    t_theorem, t_theorem_dbg = _f1_optimal_threshold(by_kind["T_theorem"])
    t_ask, t_ask_dbg = _f1_optimal_threshold(by_kind["T_ask"])

    today = dt.datetime.utcnow().strftime("%Y-%m-%d")
    md = f"""# Threshold calibration log — {today}

Per KG_EVALUATION_RUBRIC.md §614.

## Sample
- Total pairs judged: {len(judged)}
- T_theorem pairs: {len(by_kind['T_theorem'])} ({sum(1 for r in by_kind['T_theorem'] if r['match'])} positive)
- T_ask pairs: {len(by_kind['T_ask'])} ({sum(1 for r in by_kind['T_ask'] if r['match'])} positive)

## T_theorem (theorem-text vs expected-text cosine)
- Optimal T: **{t_theorem:.2f}**
- F1: {t_theorem_dbg.get('f1', 0.0):.2f}
- TP={t_theorem_dbg.get('tp', 0)} FP={t_theorem_dbg.get('fp', 0)} FN={t_theorem_dbg.get('fn', 0)}
- Precision={t_theorem_dbg.get('precision', 0.0):.2f} Recall={t_theorem_dbg.get('recall', 0.0):.2f}

## T_ask (asked-question vs omitted-text cosine)
- Optimal T: **{t_ask:.2f}**
- F1: {t_ask_dbg.get('f1', 0.0):.2f}
- TP={t_ask_dbg.get('tp', 0)} FP={t_ask_dbg.get('fp', 0)} FN={t_ask_dbg.get('fn', 0)}
- Precision={t_ask_dbg.get('precision', 0.0):.2f} Recall={t_ask_dbg.get('recall', 0.0):.2f}

## Lock action
Edit `backend/data/eval_sampler_config.json`:
- `global.thresholds.T_theorem` → {t_theorem:.2f}
- `global.thresholds.T_ask`     → {t_ask:.2f}
- bump `version`
- update `locked_at` to {today}

The agent system NEVER reads thresholds — only the scorer does. The
config update affects future scoring runs only.
"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(md)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--probes", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prepare)
    j = sub.add_parser("judge")
    j.add_argument("--workbook", required=True)
    j.add_argument("--out", required=True)
    j.set_defaults(func=cmd_judge)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
