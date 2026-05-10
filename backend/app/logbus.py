"""Structured log bus.

Every part of the pipeline writes events here. The web app subscribes via SSE.
Events are also persisted to disk (one JSONL per run) so they're copy-pasteable
even if the browser disconnects.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, AsyncIterator


@dataclass
class LogEvent:
    ts: float
    seq: int
    level: str            # "info" | "warn" | "error" | "metric" | "phase" | "delta"
    phase: str            # "ingest" | "extract" | "score" | "critic" | "update" | "validate" | ...
    iteration: int        # -1 for non-iteration events (ingestion, etc.)
    message: str
    data: dict[str, Any] = field(default_factory=dict)


class LogBus:
    def __init__(self, persist_dir: Path):
        self._subscribers: list[asyncio.Queue[LogEvent]] = []
        self._lock = asyncio.Lock()
        self._seq = 0
        self._persist_dir = persist_dir
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        self._persist_path = self._persist_dir / f"run-{int(time.time())}.jsonl"
        self._history: list[LogEvent] = []
        self._max_history = 5000

    async def emit(
        self,
        *,
        level: str,
        phase: str,
        message: str,
        iteration: int = -1,
        data: dict[str, Any] | None = None,
    ) -> LogEvent:
        async with self._lock:
            self._seq += 1
            ev = LogEvent(
                ts=time.time(),
                seq=self._seq,
                level=level,
                phase=phase,
                iteration=iteration,
                message=message,
                data=data or {},
            )
            self._history.append(ev)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]
            try:
                with self._persist_path.open("a") as f:
                    f.write(json.dumps(asdict(ev)) + "\n")
            except Exception:
                pass
            dead: list[asyncio.Queue[LogEvent]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    dead.append(q)
            for d in dead:
                if d in self._subscribers:
                    self._subscribers.remove(d)
            return ev

    def info(self, phase: str, message: str, **data: Any) -> asyncio.Task:
        return asyncio.create_task(self.emit(level="info", phase=phase, message=message, data=data))

    def warn(self, phase: str, message: str, **data: Any) -> asyncio.Task:
        return asyncio.create_task(self.emit(level="warn", phase=phase, message=message, data=data))

    def error(self, phase: str, message: str, **data: Any) -> asyncio.Task:
        return asyncio.create_task(self.emit(level="error", phase=phase, message=message, data=data))

    async def subscribe(self) -> AsyncIterator[LogEvent]:
        q: asyncio.Queue[LogEvent] = asyncio.Queue(maxsize=1000)
        async with self._lock:
            for ev in self._history[-200:]:
                try:
                    q.put_nowait(ev)
                except asyncio.QueueFull:
                    break
            self._subscribers.append(q)
        try:
            while True:
                ev = await q.get()
                yield ev
        finally:
            async with self._lock:
                if q in self._subscribers:
                    self._subscribers.remove(q)

    def history(self) -> list[LogEvent]:
        return list(self._history)


_BUS: LogBus | None = None


def get_bus() -> LogBus:
    global _BUS
    if _BUS is None:
        data_dir = Path(os.environ.get("DATA_DIR", "./data"))
        _BUS = LogBus(persist_dir=data_dir / "logs")
    return _BUS
