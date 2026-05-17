"""HTTP surface for the consultation layer (mounted under /api/reason/consult).

Endpoints:

  GET    /chats                      list chats (newest first)
  POST   /chats                      create a new chat
  GET    /chats/{chat_id}            full chat detail (messages + theorems)
  DELETE /chats/{chat_id}            delete a chat (and its theorems)
  POST   /chats/{chat_id}/close      mark chat closed
  POST   /chats/{chat_id}/turns      submit a user message; reasoning runs async
  GET    /chats/{chat_id}/stream     SSE: replays history then streams live events

  GET    /chats/{chat_id}/theorems   list theorems for a chat (live or all)

The design mirrors /api/reason/sessions for symmetry: long work is
backgrounded, the SSE stream is the primary live surface, and every
event is also persisted so a refresh replays cleanly.
"""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from .. import db as base_db
from . import db as cdb
from . import loop


router = APIRouter(prefix="/api/reason/consult", tags=["reason-consult"])


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class CreateChatBody(BaseModel):
    title: str | None = None
    base_snapshot_id: str | None = None
    reply_model: str = "sonnet"
    reasoner_mode: str = "default"        # "default" | "strict" | "apply"
    meta: dict | None = None


class TurnBody(BaseModel):
    text: str


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

@router.get("/chats")
def list_chats(limit: int = Query(50, ge=1, le=200)):
    return {"chats": cdb.list_chats(limit=limit)}


@router.post("/chats")
def create_chat(body: CreateChatBody):
    chat = cdb.create_chat(
        title=body.title,
        base_snapshot_id=body.base_snapshot_id,
        reply_model=body.reply_model,
        reasoner_mode=body.reasoner_mode,
        meta=body.meta,
    )
    return {"chat": chat}


@router.get("/chats/{chat_id}")
def get_chat(chat_id: str):
    chat = cdb.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    messages = cdb.list_messages(chat_id)
    theorems = cdb.list_theorems(chat_id, include_retracted=True)
    return {"chat": chat, "messages": messages, "theorems": theorems}


@router.delete("/chats/{chat_id}")
def delete_chat(chat_id: str):
    chat = cdb.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    cdb.delete_chat(chat_id)
    return {"ok": True}


@router.post("/chats/{chat_id}/close")
def close_chat(chat_id: str):
    chat = cdb.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    cdb.close_chat(chat_id)
    return {"ok": True}


# ---------------------------------------------------------------------------
# Theorems
# ---------------------------------------------------------------------------

@router.get("/chats/{chat_id}/theorems")
def list_theorems(chat_id: str, include_retracted: bool = False):
    chat = cdb.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    return {"theorems": cdb.list_theorems(chat_id, include_retracted=include_retracted)}


# ---------------------------------------------------------------------------
# Turns
# ---------------------------------------------------------------------------

@router.post("/chats/{chat_id}/turns")
async def submit_turn(chat_id: str, body: TurnBody):
    chat = cdb.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")
    if chat["status"] == "closed":
        raise HTTPException(400, "chat is closed")
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(400, "text is required")

    user_msg = cdb.insert_message(chat_id=chat_id, role="user", text=text)
    loop.start_in_background(chat_id, user_msg["id"], text)
    return {"user_message": user_msg, "queued": True}


# ---------------------------------------------------------------------------
# SSE stream
# ---------------------------------------------------------------------------

@router.get("/chats/{chat_id}/stream")
async def stream_chat(chat_id: str, after_id: int = 0):
    chat = cdb.get_chat(chat_id)
    if not chat:
        raise HTTPException(404, "chat not found")

    q = loop.subscribe(chat_id)

    async def event_gen():
        for e in cdb.list_events(chat_id, after_id=after_id, limit=5000):
            yield {"event": "msg", "data": json.dumps(e)}
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield {"event": "msg", "data": json.dumps(msg)}
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            loop.unsubscribe(chat_id, q)

    return EventSourceResponse(event_gen())


# ---------------------------------------------------------------------------
# Bootstrap data
# ---------------------------------------------------------------------------

@router.get("/snapshots")
def list_snapshots(limit: int = 50, starred_only: bool = False):
    """Used by the chat picker to let the user pin a chat to a specific
    snapshot of the base graph (so reproducible runs don't drift when
    refinement keeps changing the graph). The chat creation form filters
    to starred_only so the dropdown stays a curated short list."""
    return {
        "snapshots": base_db.list_snapshots(limit=limit, starred_only=starred_only),
    }


class StarSnapshotBody(BaseModel):
    name: str | None = None


@router.post("/snapshots/{snapshot_id}/star")
def star_snapshot(snapshot_id: str, body: StarSnapshotBody | None = None):
    name = body.name if body else None
    snap = base_db.star_snapshot(snapshot_id, name=name)
    if not snap:
        raise HTTPException(404, "snapshot not found")
    return {"snapshot": snap}


@router.post("/snapshots/{snapshot_id}/unstar")
def unstar_snapshot(snapshot_id: str):
    snap = base_db.unstar_snapshot(snapshot_id)
    if not snap:
        raise HTTPException(404, "snapshot not found")
    return {"snapshot": snap}
