"""Smoke test for the new /reason/refine flow.

Walks through the public surface step by step and prints each
checkpoint as PASS/FAIL. Intended as a fast manual sanity check;
exits non-zero if any step fails.
"""
from __future__ import annotations

import json
import sys
import time
from urllib.request import urlopen, Request
from urllib.error import HTTPError

BASE = "http://127.0.0.1:8002/api/reason"


def http(method: str, path: str, body: dict | None = None) -> tuple[int, dict | str]:
    data = json.dumps(body).encode() if body is not None else None
    req = Request(f"{BASE}{path}", method=method, data=data,
                   headers={"Content-Type": "application/json"} if body else {})
    try:
        with urlopen(req, timeout=30) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw
    except HTTPError as e:
        body = e.read().decode()
        return e.code, body


def step(name: str, ok: bool, detail: str = "") -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        sys.exit(1)


def main():
    print("=== /reason/refine smoke test ===")

    # 1. Inference rules — basic plumbing.
    code, d = http("GET", "/inference-rules")
    step("GET /inference-rules", code == 200 and len(d.get("rules", [])) == 10,
         f"rules={len(d.get('rules', []))}")

    # 2. List essays — pick the one with the most existing axioms (so
    #    refine has something to chew on).
    code, d = http("GET", "/essays")
    step("GET /essays", code == 200 and len(d.get("essays", [])) > 0)
    populated = [e for e in d["essays"] if e["n_axioms"] > 0]
    if not populated:
        step("essay with axioms exists", False,
             "no essay has axioms — extract one first, then re-run")
    populated.sort(key=lambda e: e["n_axioms"], reverse=True)
    target = populated[0]
    print(f"  → using essay '{target['slug']}' ({target['n_axioms']} axioms)")

    # 3. Reject a refine on an unextracted essay (sanity check the guard).
    code, body = http("POST", "/refine/start", {"essay_slug": "__nope__", "mode": "manual"})
    step("POST /refine/start rejects missing essay", code == 404)

    # 4. Snapshot/invariant baseline before we touch anything.
    code, inv0 = http("GET", "/sessions/__none__/invariants")
    # ^ should 404
    step("invariants endpoint requires real session", code == 404)

    # 5. Start a manual refine session for the target essay.
    code, sess = http("POST", "/refine/start",
                      {"essay_slug": target["slug"], "mode": "manual"})
    step("POST /refine/start (manual)", code == 200,
         f"session={sess.get('id')} kind={sess.get('kind')}")
    step("session is kind=refine", sess.get("kind") == "refine")
    sid = sess["id"]

    # 6. Wait briefly for the snapshot + first thoughts to land.
    print("  → letting refiner run a few seconds…")
    time.sleep(8)

    # 7. Check invariants endpoint reports start + now and the snapshot.
    code, inv = http("GET", f"/sessions/{sid}/invariants")
    step("GET /sessions/{id}/invariants", code == 200 and "now" in inv,
         f"now.paragraph_coverage={inv['now'].get('paragraph_coverage')}")
    step("invariants includes session-start values", "start" in inv,
         f"start.verbatim_diversity={inv.get('start', {}).get('verbatim_diversity')}")
    step("session has snapshot_id", bool(inv.get("snapshot_id")))
    snap_id = inv["snapshot_id"]

    # 8. Snapshot list filtered by session id.
    code, snaps = http("GET", f"/snapshots?session_id={sid}")
    step("GET /snapshots filtered by session", code == 200,
         f"snaps={len(snaps['snapshots'])}")
    step("snapshot label mentions essay", any(target["slug"] in s.get("label", "")
                                                for s in snaps["snapshots"]))

    # 9. Stop the session so we don't burn LLM tokens forever.
    code, _ = http("POST", f"/sessions/{sid}/stop")
    step("POST /sessions/{id}/stop", code == 200)

    # 10. Wait briefly for the loop to notice and finish.
    time.sleep(2)
    code, info = http("GET", f"/sessions/{sid}")
    step("session ends with status stopped or done",
         info["session"]["status"] in ("stopped", "done"),
         f"status={info['session']['status']} actions={len(info.get('actions', []))}")

    # 11. Restore snapshot — should be a no-op on a freshly-stopped
    #     session that didn't apply anything destructive, but proves the
    #     endpoint is wired up and returns counts.
    code, restore = http("POST", f"/snapshots/{snap_id}/restore")
    step("POST /snapshots/{id}/restore", code == 200,
         f"restored axioms={restore.get('restored_axioms')} edges={restore.get('restored_edges')}")

    # 12. Confirm invariants didn't change after restore (since we
    #     didn't apply destructive actions, restore should be idempotent).
    code, inv2 = http("GET", f"/sessions/{sid}/invariants")
    step("invariants stable post-restore",
         inv2["now"]["paragraph_coverage"] == inv["start"]["paragraph_coverage"],
         f"now={inv2['now']['paragraph_coverage']}, expected={inv['start']['paragraph_coverage']}")

    # 13. Essay paragraphs endpoint (used by FullEssayPanel).
    code, ep = http("GET", f"/essays/{target['slug']}/paragraphs")
    step("GET /essays/{slug}/paragraphs", code == 200 and len(ep.get("paragraphs", [])) > 0,
         f"paragraphs={len(ep.get('paragraphs', []))}")

    print("\n=== ALL CHECKS PASSED ===")
    print(f"   refine session id: {sid}")
    print(f"   pre-refine snapshot id: {snap_id}")


if __name__ == "__main__":
    main()
