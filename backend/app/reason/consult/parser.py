"""Streaming marker parser.

The reasoner LLM produces a stream of tokens. Most of the stream is
prose — first-person PG-voice monologue — but it's interleaved with
machine-readable lines that begin with `>> `. Each such line carries a
marker name (FOCUS / THEOREM / BACKTRACK / ASK / ANSWER) and a JSON
payload.

We feed the raw stream through `MarkerStreamParser.feed()` chunk by
chunk. The parser:
  * yields plain prose chunks immediately (so the UI can stream PG's
    monologue in real time), with a `_strip_marker_lines` pass so the
    user-facing transcript never contains the raw `>>` lines;
  * detects complete marker lines (terminated by a newline) and yields
    structured events with the parsed payload;
  * is forgiving — malformed JSON yields a `marker_error` event with
    the raw line, instead of crashing the loop.

Output events have shape:
  {"kind": "prose",         "text": "..."}                 # streamed token chunk (sanitized)
  {"kind": "marker",        "name": "FOCUS"|"THEOREM"|...,
                            "payload": {...}, "raw": "..."}
  {"kind": "marker_error",  "raw": "...", "error": "..."}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterator


MARKER_NAMES = {"FOCUS", "THEOREM", "BACKTRACK", "ASK", "ANSWER"}

# Match a complete marker line:  >> NAME { ... }   (rest is the JSON object)
_MARKER_RE = re.compile(r"^>>\s+([A-Z_]+)\s*(.*)$")


@dataclass
class MarkerStreamParser:
    """Stateful, streaming parser for `>>`-prefixed marker lines.

    Usage:
        parser = MarkerStreamParser()
        for event in parser.feed(token_chunk):
            yield event
        for event in parser.flush():
            yield event
    """
    buffer: str = ""
    # When we've seen the start of `>> ` mid-stream, hold prose tokens
    # back until we know whether this is actually a marker line. We
    # don't want to flash "> > FO" into the user's transcript.
    _suppress_prose: bool = False

    def feed(self, chunk: str) -> Iterator[dict]:
        """Append the next chunk of raw LLM text. Yields events.

        We accumulate into `self.buffer` and process line by line. The
        last (possibly partial) line stays in the buffer until it gets
        a newline (or `flush()` is called).
        """
        self.buffer += chunk
        while True:
            nl = self.buffer.find("\n")
            if nl < 0:
                # No complete line yet. Decide whether the partial
                # content is potentially a marker line; if so, hold it
                # back. Otherwise, it's safe to emit as prose.
                if self._partial_is_marker_candidate(self.buffer):
                    return
                if self.buffer:
                    yield {"kind": "prose", "text": self.buffer}
                    self.buffer = ""
                return
            line, self.buffer = self.buffer[:nl], self.buffer[nl + 1:]
            yield from self._process_line(line + "\n")

    def flush(self) -> Iterator[dict]:
        """Drain whatever is left in the buffer at end-of-stream."""
        if self.buffer:
            yield from self._process_line(self.buffer)
            self.buffer = ""

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _partial_is_marker_candidate(self, s: str) -> bool:
        """True if the (incomplete) line could still resolve to a `>>`
        marker. Used to suppress mid-stream emission of marker text into
        the user-facing prose."""
        # strip leading whitespace conservatively, but not trailing — we
        # care about the start.
        stripped = s.lstrip()
        if not stripped:
            return False
        # Definitely not a marker.
        if not (">>".startswith(stripped[:2]) or stripped.startswith(">>")):
            return False
        # A line that doesn't start with > / >> should pass through.
        if not stripped.startswith(">"):
            return False
        return True

    def _process_line(self, line: str) -> Iterator[dict]:
        """A complete (newline-terminated) line. Either marker or prose."""
        stripped = line.lstrip()
        if not stripped.startswith(">>"):
            # Pure prose line. Pass through as-is, preserving original
            # leading whitespace.
            yield {"kind": "prose", "text": line}
            return

        m = _MARKER_RE.match(stripped.rstrip("\n").rstrip("\r"))
        if not m:
            # Looks like `>> ...` but didn't match the pattern. Emit
            # error; don't pass to prose so the user's transcript stays
            # clean.
            yield {
                "kind": "marker_error",
                "raw": line.rstrip("\n"),
                "error": "could not parse marker prefix",
            }
            return

        name = m.group(1).upper()
        rest = m.group(2).strip()
        if name not in MARKER_NAMES:
            yield {
                "kind": "marker_error",
                "raw": line.rstrip("\n"),
                "error": f"unknown marker name: {name}",
            }
            return

        payload, err = _safe_json_parse(rest)
        if err is not None:
            yield {
                "kind": "marker_error",
                "raw": line.rstrip("\n"),
                "error": f"json parse failed: {err}",
            }
            return

        yield {
            "kind": "marker",
            "name": name,
            "payload": payload,
            "raw": line.rstrip("\n"),
        }


def _safe_json_parse(s: str) -> tuple[Any, str | None]:
    """Best-effort JSON parse for marker payloads.

    The LLM occasionally leaves trailing prose on the same line after
    a JSON object closes (rare with our prompt, but be defensive). We
    try a strict parse first; on failure, scan for the largest balanced
    brace block and try that.
    """
    s = s.strip()
    if not s:
        return ({}, None)
    try:
        return (json.loads(s), None)
    except Exception as e1:
        # Fallback: find the first { and the matching closing }.
        if "{" in s and "}" in s:
            start = s.find("{")
            depth = 0
            end = -1
            in_str = False
            escape = False
            for i in range(start, len(s)):
                ch = s[i]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            if end > start:
                try:
                    return (json.loads(s[start:end]), None)
                except Exception as e2:
                    return (None, f"{e1!s} / fallback: {e2!s}")
        return (None, str(e1))


# ---------------------------------------------------------------------------
# Final-payload extraction (post-stream)
# ---------------------------------------------------------------------------

def split_markers(raw_text: str) -> tuple[str, list[dict]]:
    """Run the full text through the parser non-streamingly.

    Returns (clean_prose, markers) where `markers` is a list of
    {name, payload, raw} dicts in stream order. Prose is the human-
    readable narration without the `>>` lines.
    """
    parser = MarkerStreamParser()
    prose_parts: list[str] = []
    markers: list[dict] = []
    for ev in list(parser.feed(raw_text)) + list(parser.flush()):
        if ev["kind"] == "prose":
            prose_parts.append(ev["text"])
        elif ev["kind"] == "marker":
            markers.append({
                "name": ev["name"],
                "payload": ev["payload"],
                "raw": ev["raw"],
            })
    return ("".join(prose_parts), markers)


def collect_terminal_decision(markers: list[dict]) -> dict:
    """Find the LAST ASK or ANSWER in the stream. The reasoner is
    instructed to emit exactly one and then stop, but be defensive: if
    multiple are present, the last one wins; if neither is present,
    return a synthesized `incomplete` decision so the loop can recover."""
    last_ask = None
    last_answer = None
    for m in markers:
        if m["name"] == "ASK":
            last_ask = m["payload"] or {}
        elif m["name"] == "ANSWER":
            last_answer = m["payload"] or {}
    if last_answer is not None:
        return {"decision": "answer", "payload": last_answer}
    if last_ask is not None:
        return {"decision": "ask", "payload": last_ask}
    return {"decision": "incomplete", "payload": {}}


def collect_theorems(markers: list[dict]) -> list[dict]:
    return [m["payload"] for m in markers if m["name"] == "THEOREM"]


def collect_backtracks(markers: list[dict]) -> list[dict]:
    return [m["payload"] for m in markers if m["name"] == "BACKTRACK"]


def collect_focuses(markers: list[dict]) -> list[dict]:
    return [m["payload"] for m in markers if m["name"] == "FOCUS"]
