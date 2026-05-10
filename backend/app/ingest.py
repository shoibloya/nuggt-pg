"""Essay ingestion: parse files into paragraph chunks with metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator


@dataclass
class Essay:
    slug: str
    title: str
    date: str
    url: str
    body: str


@dataclass
class Chunk:
    id: str                # e.g. "aord:p4"
    essay_slug: str
    title: str
    date: str
    paragraph_idx: int
    char_start: int
    char_end: int
    text: str


_URL_RE = re.compile(r"https?://\S+")


def parse_essay(path: Path) -> Essay:
    raw = path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    # Format observed:
    # line 0: title
    # line 2: source URL
    # line 4: date
    # line 6+: body
    title = (lines[0] if lines else path.stem).strip()
    url = ""
    date = ""
    body_start = 0
    for i, line in enumerate(lines[1:8], start=1):
        s = line.strip()
        if s.startswith("http"):
            url = s
        elif re.match(r"^[A-Z][a-z]+ \d{4}$", s) or re.match(r"^\d{4}$", s):
            date = s
            body_start = i + 1
            break
    if not body_start:
        body_start = 6 if len(lines) > 6 else 1
    body = "\n".join(lines[body_start:]).strip()
    body = _strip_inline_links(body)
    return Essay(slug=path.stem, title=title, date=date, url=url, body=body)


def _strip_inline_links(text: str) -> str:
    """Drop bracketed URL annotations the scraper inserts inline."""
    text = re.sub(r"\s*\[\s*https?://[^\]]+\]", "", text)
    return text


def chunk_essay(essay: Essay) -> list[Chunk]:
    """Split into paragraphs, keeping char offsets relative to the cleaned body."""
    paras: list[Chunk] = []
    body = essay.body
    cursor = 0
    raw_paras = re.split(r"\n\s*\n", body)
    for idx, p in enumerate(raw_paras):
        p_stripped = p.strip()
        if not p_stripped:
            continue
        start = body.find(p_stripped, cursor)
        if start < 0:
            start = cursor
        end = start + len(p_stripped)
        cursor = end
        if len(p_stripped) < 30 and idx > 0:
            continue
        paras.append(
            Chunk(
                id=f"{essay.slug}:p{len(paras)}",
                essay_slug=essay.slug,
                title=essay.title,
                date=essay.date,
                paragraph_idx=len(paras),
                char_start=start,
                char_end=end,
                text=p_stripped,
            )
        )
    return paras


def iter_essays(essays_dir: Path) -> Iterator[Essay]:
    for path in sorted(essays_dir.glob("*.txt")):
        try:
            yield parse_essay(path)
        except Exception:
            continue


def chunk_to_dict(c: Chunk) -> dict:
    return asdict(c)
