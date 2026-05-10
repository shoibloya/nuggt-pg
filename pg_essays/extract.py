#!/usr/bin/env python3
"""Extract Paul Graham essays as plain-text files.

Pipeline:
  1. Read essay list from articles.html (already saved in raw/articles.html).
  2. Download each linked essay HTML (cached in raw/<slug>.html).
  3. Convert each to a text file in text/<slug>.txt with:
       - Title at top
       - Date line
       - Paragraphs separated by blank lines
       - Inline links rendered as "anchor text [absolute-url]"
       - Footnote markers preserved as [N]
       - "Notes" section preserved
       - "Thanks ..." block dropped
       - YC "Want to start a startup?" banner dropped
"""

from __future__ import annotations

import html
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
TEXT = ROOT / "text"
RAW.mkdir(exist_ok=True)
TEXT.mkdir(exist_ok=True)

BASE = "https://www.paulgraham.com/"

# ---------- index ----------

def fetch(url: str, retries: int = 3) -> str:
    """Fetch via curl — avoids SSL trust-store issues on macOS Python."""
    last = None
    for _ in range(retries):
        try:
            r = subprocess.run(
                [
                    "curl",
                    "-sSL",
                    "--max-time",
                    "30",
                    "-A",
                    "Mozilla/5.0 essay-archive",
                    url,
                ],
                capture_output=True,
                check=True,
            )
            try:
                return r.stdout.decode("utf-8")
            except UnicodeDecodeError:
                return r.stdout.decode("latin-1")
        except subprocess.CalledProcessError as e:
            last = e
            time.sleep(1)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def load_index() -> list[tuple[str, str]]:
    p = RAW / "articles.html"
    if not p.exists():
        p.write_text(fetch(BASE + "articles.html"))
    text = p.read_text()
    # Restrict to the essay listing block.
    start = text.find("greatwork.html")
    start = text.rfind("<a ", 0, start)
    end = text.find('<a href="rss.html"')
    section = text[start:end]
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for href, raw_text in re.findall(
        r'<a href="([^"]+\.html)"[^>]*>(.*?)</a>', section, re.DOTALL
    ):
        if href.startswith("http") or href in seen:
            continue
        seen.add(href)
        title = re.sub(r"<[^>]+>", "", raw_text).strip()
        title = html.unescape(title)
        out.append((href, title))
    return out


# ---------- HTML -> text ----------

THANKS_RE = re.compile(r"^\s*thanks\b", re.IGNORECASE)


def is_thanks(node: Tag) -> bool:
    """Detect the 'Thanks to ...' acknowledgements block.

    Variants seen on the site:
      <font color="888888"><b>Thanks</b> to ...
      <b>Thanks</b> to ...
    """
    if not isinstance(node, Tag):
        return False
    if node.name == "font" and (node.get("color") or "").lower() in {
        "888888",
        "#888888",
    }:
        b = node.find("b")
        if b and THANKS_RE.match(b.get_text(" ", strip=True)):
            return True
    if node.name == "b":
        if THANKS_RE.match(node.get_text(" ", strip=True)):
            return True
    return False


def is_yc_banner(node: Tag) -> bool:
    if not isinstance(node, Tag) or node.name != "table":
        return False
    txt = node.get_text(" ", strip=True).lower()
    if not txt:
        return False
    if "want to start a startup" in txt:
        return True
    if "like to build things" in txt:
        return True
    if "y combinator" in txt and len(txt) < 200:
        return True
    if "hacker news" in txt and len(txt) < 200:
        return True
    return False


def absolutize(href: str) -> str:
    if not href:
        return href
    if href.startswith("#"):
        return href
    if href.startswith(("http://", "https://", "mailto:")):
        return href
    return urllib.parse.urljoin(BASE, href)


class Stop(Exception):
    """Raised internally to abort walking once a Thanks block is hit."""


def render(node, buf: list[str]) -> None:
    for child in list(node.children):
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            buf.append(str(child))
            continue
        if not isinstance(child, Tag):
            continue
        name = child.name.lower()
        if is_thanks(child):
            raise Stop()
        if name in {"script", "style", "img", "map", "area", "form", "input"}:
            continue
        if name == "table" and is_yc_banner(child):
            continue
        if name == "br":
            buf.append("\n")
            continue
        if name == "hr":
            buf.append("\n\n---\n\n")
            continue
        if name == "p":
            buf.append("\n\n")
            render(child, buf)
            buf.append("\n\n")
            continue
        if name in {"blockquote"}:
            inner: list[str] = []
            render(child, inner)
            quoted = "".join(inner).strip()
            buf.append("\n\n")
            for line in quoted.splitlines():
                buf.append("    " + line + "\n")
            buf.append("\n")
            continue
        if name == "li":
            buf.append("\n- ")
            render(child, buf)
            continue
        if name in {"ul", "ol"}:
            buf.append("\n")
            render(child, buf)
            buf.append("\n")
            continue
        if name == "a":
            inner = []
            render(child, inner)
            text = "".join(inner)
            href = child.get("href")
            name_attr = child.get("name")
            if href:
                href = absolutize(href)
                # Footnote back-reference like [1] linking to #f1n: keep text only.
                if href.startswith("#"):
                    buf.append(text)
                elif text.strip():
                    buf.append(f"{text} [{href}]")
                else:
                    buf.append(f"[{href}]")
            else:
                # named anchor: just emit inner text (footnote marker number)
                buf.append(text)
            continue
        # default: recurse, ignoring the wrapper tag itself.
        render(child, buf)


def normalize(text: str) -> str:
    text = html.unescape(text)
    # Collapse runs of spaces/tabs (but not newlines).
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ blank lines into 2.
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def find_essay_node(soup: BeautifulSoup) -> Tag | None:
    """Pick the verdana <font> that holds the actual essay body."""
    best: Tag | None = None
    best_len = 0
    for font in soup.find_all("font"):
        if font.get("size") not in {"2", 2}:
            continue
        if (font.get("face") or "").lower() != "verdana":
            continue
        text = font.get_text(" ", strip=True)
        if len(text) > best_len:
            best_len = len(text)
            best = font
    return best


def extract(slug: str, title: str, raw_html: str) -> str:
    soup = BeautifulSoup(raw_html, "lxml")
    page_title = (
        soup.title.get_text(strip=True) if soup.title else title
    ) or title
    essay = find_essay_node(soup)
    if essay is None:
        raise RuntimeError(f"could not find essay body in {slug}")
    buf: list[str] = []
    try:
        render(essay, buf)
    except Stop:
        pass
    body = normalize("".join(buf))
    return f"{page_title}\n\nhttps://www.paulgraham.com/{slug}\n\n{body}"


# ---------- driver ----------

def download(slug: str) -> Path:
    p = RAW / slug
    if p.exists() and p.stat().st_size > 500:
        return p
    p.write_text(fetch(BASE + slug))
    return p


def main() -> int:
    essays = load_index()
    print(f"Index: {len(essays)} essays", file=sys.stderr)

    # Download in parallel.
    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = {ex.submit(download, slug): (slug, title) for slug, title in essays}
        for fut in as_completed(futures):
            slug, title = futures[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                failures.append((slug, f"download: {e}"))

    # Extract.
    written = 0
    for slug, title in essays:
        raw_path = RAW / slug
        if not raw_path.exists():
            failures.append((slug, "no raw file"))
            continue
        try:
            text = extract(slug, title, raw_path.read_text(errors="replace"))
        except Exception as e:  # noqa: BLE001
            failures.append((slug, f"extract: {e}"))
            continue
        out = TEXT / (slug.replace(".html", ".txt"))
        out.write_text(text)
        written += 1

    print(f"Wrote {written} text files to {TEXT}", file=sys.stderr)
    if failures:
        print(f"{len(failures)} failures:", file=sys.stderr)
        for slug, why in failures:
            print(f"  {slug}: {why}", file=sys.stderr)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
