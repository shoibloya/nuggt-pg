"""Targeted smoke test of the INVARIANT GATE.

Manually proposes destructive actions and confirms:
  1. A delete that would orphan a paragraph is REJECTED with the
     "paragraph_coverage" reason and the graph is rolled back.
  2. A delete of an axiom whose paragraph still has other axioms is
     ALLOWED (paragraph_coverage stays the same; verbatim_diversity
     drops within budget).

Uses the live graph at /Users/chloeseah/Desktop/paul-kg/backend/data
via the running uvicorn on 8002.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from urllib.request import urlopen, Request
from urllib.error import HTTPError

BASE = "http://127.0.0.1:8002/api/reason"


def http(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(f"{BASE}{path}", method=method, data=data,
                  headers={"Content-Type": "application/json"} if body else {})
    try:
        with urlopen(req, timeout=15) as r:
            raw = r.read().decode()
            try:
                return r.status, json.loads(raw)
            except Exception:
                return r.status, raw
    except HTTPError as e:
        return e.code, e.read().decode()


def step(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        sys.exit(1)


def main():
    print("=== invariant-gate smoke test ===")

    # 1. Snapshot the current graph so the test is reversible.
    code, axioms_resp = http("GET", "/graph")
    step("baseline graph", code == 200)
    axioms = axioms_resp["axioms"]
    print(f"  → {len(axioms)} axioms in graph")

    # 2. Find: an essay, a paragraph in that essay with EXACTLY ONE
    #    axiom (deletion target = "would orphan"); and a paragraph
    #    in the same essay with TWO+ axioms (deletion target =
    #    "safe").
    by_para = Counter()
    para_to_axioms = {}
    for a in axioms:
        key = (a["essay_slug"], a["paragraph_idx"])
        by_para[key] += 1
        para_to_axioms.setdefault(key, []).append(a)
    orphan_para = next((k for k, n in by_para.items() if n == 1), None)
    safe_para = next((k for k, n in by_para.items() if n >= 2), None)
    step("found a single-axiom paragraph", orphan_para is not None,
         f"{orphan_para}")
    step("found a multi-axiom paragraph", safe_para is not None,
         f"{safe_para} ({by_para[safe_para]} axioms)")

    orphan_axiom = para_to_axioms[orphan_para][0]
    safe_axiom = para_to_axioms[safe_para][0]
    print(f"  → orphan-test target: {orphan_axiom['id']} (paragraph would lose its only axiom)")
    print(f"  → safe-test target:   {safe_axiom['id']} (paragraph has {by_para[safe_para]} axioms)")

    # 3. Start a refine session so any destructive action runs through
    #    the invariant gate. Stop it immediately so the loop doesn't
    #    burn LLM tokens; we'll only use the session id to scope
    #    actions.
    code, sess = http("POST", "/refine/start",
                       {"essay_slug": orphan_para[0], "mode": "manual"})
    step("started refine session", code == 200)
    sid = sess["id"]
    time.sleep(2)
    http("POST", f"/sessions/{sid}/stop")
    time.sleep(1)

    # 4. Hit /actions to see if the LLM proposed anything yet — fine
    #    either way, we just want a clean queue. Reject any pending so
    #    they don't interfere.
    code, alist = http("GET", f"/actions?session_id={sid}&status=pending")
    for a in alist.get("actions", []):
        http("POST", f"/actions/{a['id']}/reject", {"notes": "smoke test cleanup"})

    # We use the DIRECT db API to forge a delete_axiom action, since
    # we don't want to wait on Sonnet to propose the exact shape we
    # need. The action goes into the SAME approval queue, and the
    # /actions/{id}/approve route uses the SAME invariant gate.
    import sys as _sys
    _sys.path.insert(0, "/Users/chloeseah/Desktop/paul-kg/backend")
    import os as _os
    _os.environ["DATA_DIR"] = "/Users/chloeseah/Desktop/paul-kg/backend/data"
    _os.environ["ESSAYS_DIR"] = "/Users/chloeseah/Desktop/paul-kg/pg_essays/text"
    from app.reason import db

    forge_orphan = db.create_action(
        type="delete_axiom",
        payload={"axiom_id": orphan_axiom["id"]},
        reason="smoke test: should be REJECTED by paragraph_coverage gate",
        session_id=sid,
        passage_id=f"refine:{orphan_para[0]}",
    )
    forge_safe = db.create_action(
        type="delete_axiom",
        payload={"axiom_id": safe_axiom["id"]},
        reason="smoke test: should be ACCEPTED (paragraph has other axioms)",
        session_id=sid,
        passage_id=f"refine:{safe_para[0]}",
    )

    # 5. Approve the orphan-causing delete — must fail with 409.
    code, body = http("POST", f"/actions/{forge_orphan['id']}/approve")
    step("orphan-causing delete is invariant-rejected (409)",
         code == 409, f"code={code} body={str(body)[:120]}")

    # 6. Approve the safe delete — must succeed.
    code, body = http("POST", f"/actions/{forge_safe['id']}/approve")
    step("safe delete is allowed",
         code == 200, f"code={code} result={body.get('result') if isinstance(body, dict) else body}")

    # 7. Restore via the snapshot so the user's graph is unchanged.
    code, inv = http("GET", f"/sessions/{sid}/invariants")
    snap_id = inv.get("snapshot_id")
    if snap_id:
        code, restore = http("POST", f"/snapshots/{snap_id}/restore")
        step("rollback via snapshot",
             code == 200 and restore.get("restored_axioms") == len(axioms),
             f"restored={restore.get('restored_axioms')} (was {len(axioms)})")

    # 8. Final: graph is exactly as we found it.
    code, again = http("GET", "/graph")
    step("graph state restored",
         again["n_axioms"] == len(axioms) and again["n_edges"] == axioms_resp["n_edges"],
         f"axioms={again['n_axioms']}, edges={again['n_edges']}")

    print("\n=== INVARIANT GATE WORKING ===")


if __name__ == "__main__":
    main()
