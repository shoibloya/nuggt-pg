"""Iteration orchestration: extract → score (7 axes) → critic → update → validate → promote/revert."""
from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import Any

from . import state
from . import extractor, critic
from .config import KG_DB, LOSS_WEIGHTS, DATA_DIR
from .losses import (
    faithfulness, coverage, compression, consistency, logsound, application, invariance
)
from .storage import kg as kgs
from .storage import passages as ps
from .logbus import get_bus


SNAPSHOTS_DIR = DATA_DIR / "snapshots"


def composite_loss(scores: dict[str, dict]) -> float:
    total = 0.0
    for axis, weight in LOSS_WEIGHTS.items():
        s = scores.get(axis, {}).get("score", 0.0)
        total += weight * (1.0 - float(s))
    return total


def snapshot_kg(iteration: int) -> Path:
    """Durable snapshot: CHECKPOINT first (flushes WAL into the main file),
    then copy the main file. Without the checkpoint, snapshots are 4 KB stubs
    because all real data lives in the .wal until close.
    """
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    target = SNAPSHOTS_DIR / f"kg-iter{iteration}"
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    kgs.checkpoint(KG_DB)
    if KG_DB.exists():
        if KG_DB.is_dir():
            shutil.copytree(str(KG_DB), str(target))
        else:
            shutil.copy2(str(KG_DB), str(target))
    # If a tiny .wal remains (e.g. checkpoint partially failed), copy it too.
    src_wal = KG_DB.with_name(KG_DB.name + ".wal")
    if src_wal.exists():
        shutil.copy2(str(src_wal), str(target.with_name(target.name + ".wal")))
    return target


def restore_kg(snapshot_path: Path) -> None:
    """Replace the live KG with a snapshot. Closes the active connection so
    the OS releases the mmap before we overwrite the inode."""
    if not snapshot_path.exists():
        return
    kgs.close_kg(KG_DB)
    live_wal = KG_DB.with_name(KG_DB.name + ".wal")
    if live_wal.exists():
        try:
            live_wal.unlink()
        except Exception:
            pass
    if KG_DB.exists():
        if KG_DB.is_dir():
            shutil.rmtree(KG_DB)
        else:
            KG_DB.unlink()
    if snapshot_path.is_dir():
        shutil.copytree(str(snapshot_path), str(KG_DB))
    else:
        shutil.copy2(str(snapshot_path), str(KG_DB))
    snap_wal = snapshot_path.with_name(snapshot_path.name + ".wal")
    if snap_wal.exists():
        shutil.copy2(str(snap_wal), str(live_wal))
    # Force the next _conn() to open a fresh Database against the new file.
    kgs.init_kg(KG_DB)


async def score_all(iteration: int) -> dict[str, dict]:
    """Run all 7 axes concurrently. Updates runtime progress as each axis
    completes so the UI can show "score · 3/7 axes done"."""
    bus = get_bus()
    await bus.emit(level="phase", phase="score", iteration=iteration,
                   message="BEGIN scoring (7 axes)")
    state.set_runtime(phase="score", iteration=iteration, current=0, total=7,
                      label="0/7 axes done")
    axis_tasks = {
        "coverage": asyncio.create_task(coverage.compute(iteration)),
        "consistency": asyncio.create_task(consistency.compute(iteration)),
        "logsound": asyncio.create_task(logsound.compute(iteration)),
        "faithfulness": asyncio.create_task(faithfulness.compute(iteration)),
        "invariance": asyncio.create_task(invariance.compute(iteration)),
        "compression": asyncio.create_task(compression.compute(iteration)),
        "application": asyncio.create_task(application.compute(iteration)),
    }
    pending = set(axis_tasks.values())
    task_to_name = {t: n for n, t in axis_tasks.items()}
    scores: dict[str, dict] = {}
    done_count = 0
    while pending:
        finished, pending = await asyncio.wait(
            pending, return_when=asyncio.FIRST_COMPLETED
        )
        for t in finished:
            name = task_to_name[t]
            try:
                scores[name] = await t
            except Exception as e:
                await bus.emit(level="error", phase="score", iteration=iteration,
                               message=f"axis {name} failed: {e}")
                scores[name] = {"score": 0.0, "error": str(e)}
            done_count += 1
            state.set_runtime(phase="score", iteration=iteration,
                              current=done_count, total=7,
                              label=f"{done_count}/7 axes done ({name})")
            await bus.emit(level="info", phase="score", iteration=iteration,
                           message=f"axis '{name}' done ({done_count}/7) "
                                   f"score={scores[name].get('score', 0):.3f}",
                           data={"axis": name, "current": done_count, "total": 7,
                                 "score": scores[name].get("score", 0)})
    loss = composite_loss(scores)
    await bus.emit(level="phase", phase="score", iteration=iteration,
                   message=f"END scoring | composite loss = {loss:.4f}",
                   data={"composite_loss": loss,
                         "axes": {k: v.get("score") for k, v in scores.items()}})
    return scores


async def run_iteration(iteration: int, *, fresh_extract: bool = True,
                        concurrency: int = 4,
                        switched: bool = False) -> dict[str, Any]:
    """One full iteration. Returns scores + critic + decision.

    `switched=True` indicates this iteration is the first one after a
    mid-chain model swap. We use that to (a) tag the history entry and
    (b) explain the auto-promote in `decision_reason` so the user
    understands why no comparison happened.
    """
    bus = get_bus()
    s = state.load()
    s["iteration"] = iteration
    s["phase"] = "running"
    state.save(s)

    train_slugs = s["split"]["train"]
    if not train_slugs:
        raise RuntimeError("Corpus not ingested. Run /api/ingest first.")

    # Snapshot the model that's about to do all the LLM work this iter, so
    # the history record matches reality even if the user switches
    # providers again before this iteration finishes (the dispatcher reads
    # state on every call, but history should reflect what actually ran).
    iter_provider = state.get_active_provider()
    iter_model_name = state.get_active_model_name()

    t0 = time.time()
    if fresh_extract:
        state.set_runtime(phase="extract", iteration=iteration, current=0,
                          total=len(train_slugs), label="resetting KG")
        await bus.emit(level="phase", phase="extract", iteration=iteration,
                       message="resetting KG and re-extracting from scratch (fresh extract)")
        kgs.reset_kg(KG_DB)
        await _seed_essays_into_kg()
        await extractor.extract_corpus(iteration=iteration, slugs=train_slugs,
                                       concurrency=concurrency)
    else:
        await bus.emit(level="phase", phase="extract", iteration=iteration,
                       message="incremental update — keeping existing KG, applying critic patches only")

    scores = await score_all(iteration)
    composite = composite_loss(scores)
    application_score = scores["application"]["score"]

    state.set_runtime(phase="snapshot", iteration=iteration, current=0, total=1,
                      label="snapshotting KG")
    snap = snapshot_kg(iteration)
    await bus.emit(level="info", phase="snapshot", iteration=iteration,
                   message=f"snapshot saved at {snap}")

    state.set_runtime(phase="critic", iteration=iteration, current=0, total=1,
                      label="running critic")
    crit = await critic.run_critic(iteration, scores)
    state.set_runtime(phase="update", iteration=iteration, current=0, total=2,
                      label="applying local edits")
    local_counts = critic.apply_local_updates(iteration, crit.get("local", []))
    state.set_runtime(phase="update", iteration=iteration, current=1, total=2,
                      label="applying global edits")
    global_counts = critic.apply_global_updates(iteration, crit.get("global", {}))
    state.set_runtime(phase="update", iteration=iteration, current=2, total=2,
                      label="finalizing")

    promoted = True
    if switched:
        # baseline was reset on the swap; promotion is mechanical, not a comparison
        decision_reason = (f"first iteration after model switch — "
                           f"{iter_model_name} becomes the new comparison anchor")
    else:
        decision_reason = "first iteration"
    if iteration > 0 and s.get("best_application", -1) >= 0:
        if application_score >= s["best_application"]:
            decision_reason = (f"application improved {s['best_application']:.3f} → "
                               f"{application_score:.3f}")
        else:
            decision_reason = (f"application regressed {s['best_application']:.3f} → "
                               f"{application_score:.3f}; reverting KG")
            promoted = False

    if promoted:
        s["best_iteration"] = iteration
        s["best_application"] = application_score
    else:
        prev = SNAPSHOTS_DIR / f"kg-iter{s['best_iteration']}"
        if prev.exists():
            restore_kg(prev)

    s["phase"] = "idle"
    # Flush the WAL before reading stats — defends against the rare case
    # where the binder's view of node tables drifts from the WAL contents.
    kgs.checkpoint(KG_DB)
    try:
        n_principles = kgs.kg_stats(KG_DB).get("principles", 0)
    except Exception as e:
        await bus.emit(level="warn", phase="iteration", iteration=iteration,
                       message=f"kg_stats failed when recording history: {e}")
        n_principles = 0
    s["history"].append({
        "iteration": iteration,
        "elapsed_s": round(time.time() - t0, 1),
        "composite_loss": composite,
        "axes": {k: v.get("score") for k, v in scores.items()},
        "n_principles": n_principles,
        "critic_summary": crit.get("summary", "")[:500],
        "local_updates": local_counts,
        "global_updates": global_counts,
        "promoted": promoted,
        "decision": decision_reason,
        # Stamp the model that judged + critiqued this iteration so the
        # UI can render comparisons honestly: scores from different
        # judges are not directly comparable.
        "model_provider": iter_provider,
        "model_name": iter_model_name,
        "post_switch": switched,
    })
    state.save(s)
    # Final checkpoint AFTER writing state.json so on-disk KG and on-disk
    # history are consistent — even an immediate SIGKILL won't lose this iter.
    kgs.checkpoint(KG_DB)

    await bus.emit(level="phase", phase="iteration", iteration=iteration,
                   message=f"END iteration {iteration} | loss={composite:.4f} | "
                           f"app={application_score:.3f} | {decision_reason}",
                   data={"composite": composite, "promoted": promoted,
                         "decision": decision_reason,
                         "local_updates": local_counts,
                         "global_updates": global_counts})

    return {
        "iteration": iteration,
        "composite_loss": composite,
        "axes": {k: v.get("score") for k, v in scores.items()},
        "scores": scores,
        "critic": crit,
        "local_updates": local_counts,
        "global_updates": global_counts,
        "promoted": promoted,
        "decision": decision_reason,
    }


async def _seed_essays_into_kg() -> None:
    """After reset, repopulate Essay + Passage nodes into the KG (train split only)."""
    from .config import PASSAGES_DB
    bus = get_bus()
    train_essays = ps.all_essays(PASSAGES_DB, split="train")
    train_slugs = {e["slug"] for e in train_essays}
    chunks = ps.all_chunks(PASSAGES_DB)
    n_e = 0
    n_p = 0
    for e in train_essays:
        kgs.upsert_essay(KG_DB, e["slug"], e.get("title", ""), e.get("date", ""), e.get("url", ""))
        n_e += 1
    for c in chunks:
        if c["essay_slug"] not in train_slugs:
            continue
        kgs.upsert_passage(KG_DB, c)
        n_p += 1
    await bus.emit(level="info", phase="extract", iteration=-1,
                   message=f"seeded KG with {n_e} essays and {n_p} passages (train split)")
