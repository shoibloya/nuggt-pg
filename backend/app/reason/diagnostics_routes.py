"""HTTP routes for `/api/reason/diagnostics/*`.

Currently exposes one endpoint: POST /retrieve, which runs the consultation
loop's retrieval step against a query and returns the retrieved axioms plus
the connected-component subgraph(s) those axioms live in. Used by the
`/diagnostics` UI to inspect what the reasoner would actually see.
"""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from .diagnostics import run_retrieval_diagnostics


router = APIRouter(prefix="/api/reason/diagnostics", tags=["reason-diagnostics"])


class RetrieveBody(BaseModel):
    user_message: str
    base_snapshot_id: str | None = None
    history_messages: list[dict] | None = None  # rare; for follow-up retrieval tests
    neighbor_depth: int = 1  # how many hops out to expand from each retrieved seed


@router.post("/retrieve")
async def retrieve(body: RetrieveBody):
    return await run_retrieval_diagnostics(
        user_message=body.user_message,
        base_snapshot_id=body.base_snapshot_id,
        history_messages=body.history_messages,
        neighbor_depth=max(1, min(5, body.neighbor_depth)),
    )
