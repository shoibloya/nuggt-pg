"""Probe runner for Reasoning Quality Coverage (Metric 5).

Streams every probe through the live consultation API
(`/api/reason/consult`) and captures the full assistant message payload —
focus chain, theorems, decision, ask/answer text, citations — for the
scorer to mark.

The runner uses HTTP, NOT in-process imports, so it exercises the same
code path as a real user. It expects the backend dev server on
http://127.0.0.1:8000 by default; override with --api.

Concurrency: probes run with bounded asyncio concurrency (default 3) to
avoid hammering the consultation loop's background queue.

Usage:
  python eval_reasoning.py \
      --probes backend/data/eval_runs/<run_id>/probes.jsonl \
      --out    backend/data/eval_runs/<run_id>/results.jsonl \
      [--api http://127.0.0.1:8000] \
      [--snapshot <snap_id>] [--concurrency 3] [--timeout 240]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx


DEFAULT_API = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SEC = 240
DEFAULT_POLL_INTERVAL_SEC = 1.5


async def run_probe(client: httpx.AsyncClient, probe: dict, *,
                    snapshot_id: str | None,
                    timeout_sec: int) -> dict:
    """Create a chat → submit the probe query → poll until the assistant
    message is finalised. Returns the assistant message dict."""
    started = time.time()
    chat_resp = await client.post("/api/reason/consult/chats", json={
        "title": f"eval:{probe['id']}",
        "base_snapshot_id": snapshot_id,
        "meta": {"eval": True, "probe_id": probe["id"], "probe_type": probe["type"]},
    })
    chat_resp.raise_for_status()
    chat_id = chat_resp.json()["chat"]["id"]

    turn_resp = await client.post(
        f"/api/reason/consult/chats/{chat_id}/turns",
        json={"text": probe["query"]},
    )
    turn_resp.raise_for_status()
    user_msg_id = turn_resp.json()["user_message"]["id"]

    deadline = started + timeout_sec
    last_assistant: dict | None = None
    chat_detail: dict | None = None
    while time.time() < deadline:
        await asyncio.sleep(DEFAULT_POLL_INTERVAL_SEC)
        detail = await client.get(f"/api/reason/consult/chats/{chat_id}")
        detail.raise_for_status()
        chat_detail = detail.json()
        for m in chat_detail.get("messages", []):
            if m["role"] != "assistant":
                continue
            payload = m.get("payload") or {}
            if (payload.get("decision") or "pending") == "pending":
                continue
            last_assistant = m
            break
        if last_assistant is not None:
            break

    theorems = (chat_detail or {}).get("theorems") or []
    elapsed = int(time.time() - started)
    return {
        "probe_id": probe["id"],
        "probe_type": probe["type"],
        "chat_id": chat_id,
        "user_message_id": user_msg_id,
        "assistant_message": last_assistant,
        "theorems": theorems,
        "elapsed_sec": elapsed,
        "timed_out": last_assistant is None,
    }


async def amain() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api", default=DEFAULT_API)
    ap.add_argument("--snapshot", default=None,
                    help="snapshot id to pin every chat to (recommended for reproducibility)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SEC)
    args = ap.parse_args()

    probes_path = Path(args.probes)
    if not probes_path.exists():
        raise SystemExit(f"probes file not found: {probes_path}")
    probes = [json.loads(line) for line in probes_path.read_text().splitlines() if line.strip()]
    if not probes:
        raise SystemExit("no probes to run")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_handle = out_path.open("w")

    sem = asyncio.Semaphore(args.concurrency)
    started = time.time()
    completed = 0

    print(f"running {len(probes)} probes via {args.api} "
          f"concurrency={args.concurrency} timeout={args.timeout}s",
          file=sys.stderr)

    async with httpx.AsyncClient(base_url=args.api, timeout=args.timeout + 30) as client:
        async def _one(probe: dict) -> None:
            nonlocal completed
            async with sem:
                try:
                    res = await run_probe(client, probe, snapshot_id=args.snapshot,
                                          timeout_sec=args.timeout)
                except Exception as e:
                    res = {
                        "probe_id": probe["id"],
                        "probe_type": probe["type"],
                        "error": f"{type(e).__name__}: {e}",
                    }
                out_handle.write(json.dumps(res) + "\n")
                out_handle.flush()
                completed += 1
                eta = ""
                if completed > 0:
                    rate = completed / max(1, time.time() - started)
                    if rate > 0:
                        eta = f" eta={int((len(probes) - completed)/rate)}s"
                print(f"  [{completed}/{len(probes)}] {probe['id']} "
                      f"({probe['type']}) elapsed={res.get('elapsed_sec', '?')}s"
                      f"{' TIMEOUT' if res.get('timed_out') else ''}"
                      f"{' ERROR' if res.get('error') else ''}{eta}",
                      file=sys.stderr)

        await asyncio.gather(*[_one(p) for p in probes])

    out_handle.close()
    print(f"\nwrote {len(probes)} results to {out_path} in "
          f"{int(time.time() - started)}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
