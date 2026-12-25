"""Chunking strategies.

* fixed_chunks  - the usual tutorial approach: split each page into ~1000-character pieces.
                  Cuts sections in half and mixes the table of contents in with the law.
* section_chunks - splits at section headings ("১০০। দৈনিক কর্মঘণ্টা।—"), keeps each ধারা
                  together, windows long sections on sentence boundaries (danda), prefixes
                  every piece with its section header, and drops the table of contents.
Both keep exact page numbers for every chunk, including chunks that cross a page break.
"""
from __future__ import annotations

import re
from itertools import groupby

from .configs import PipelineConfig
from .normalize import normalize
from .schema import Chunk, Page

# A section heading at the start of a line: Bangla number (optionally ক/খ/গ/ঘ) then a danda.
SECTION_RE = re.compile(r"(?m)^[ \t]*(?:(?:[0-9]{1,3}\s*)?\[[ \t]*)?([০-৯]{1,3}[ক-ঘ]?)[ \t]*।")
# bdlaws puts the marginal title on its own line just above the heading.
_TITLE_LINE = re.compile(r"\n([^\n।;:,(\[\]{}0-9০-৯][^\n।;:]{0,58}[^\n।;:,\-—])\s*$")
_TITLE_RE = re.compile(r"\s*([^।\n—:]{1,80})")
_SENT_END = re.compile(r"[।?!\n]+")


def make_chunks(pages: list[Page], cfg: PipelineConfig) -> list[Chunk]:
    if cfg.normalize_text:
        pages = [Page(p.source, p.page, normalize(p.text), p.section) for p in pages]
    if cfg.chunker == "fixed":
        return fixed_chunks(pages, cfg.chunk_size, cfg.chunk_overlap)
    if cfg.chunker == "section":
        return section_chunks(pages, max_chars=cfg.chunk_size, drop_toc=cfg.drop_toc)
    raise ValueError(f"unknown chunker {cfg.chunker}")


# --- baseline ----------------------------------------------------------------------------
def fixed_chunks(pages: list[Page], size: int = 1000, overlap: int = 100) -> list[Chunk]:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        split = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text
    except ImportError:  # pragma: no cover
        def split(t: str) -> list[str]:
            return [t[i:i + size] for i in range(0, max(len(t), 1), size - overlap)]

    out: list[Chunk] = []
    for p in pages:
        for t in split(p.text):
            if t.strip():
                out.append(Chunk(chunk_id=f"{p.source}:{len(out)}", text=t, source=p.source,
                                 pages=[p.page] if p.page is not None else [], section=p.section))
    return out


# --- section-aware -------------------------------------------------------------------------
def _join_pages(pages: list[Page]) -> tuple[str, list[tuple[int, int, int | None]]]:
    parts, spans, pos = [], [], 0
    for p in pages:
        t = p.text.rstrip() + "\n"
        spans.append((pos, pos + len(t), p.page))
        parts.append(t)
        pos += len(t)
    return "".join(parts), spans


def _pages_for(spans, s: int, e: int) -> list[int]:
    return [pg for a, b, pg in spans if a < e and b > s and pg is not None]


def _sentence_spans(full: str, s: int, e: int) -> list[tuple[int, int]]:
    text, out, start = full[s:e], [], 0
    for m in _SENT_END.finditer(text):
        if text[start:m.end()].strip():
            out.append((s + start, s + m.end()))
        start = m.end()
    if text[start:].strip():
        out.append((s + start, e))
    return out


def _windows(sents: list[tuple[int, int]], max_chars: int, overlap: int = 1):
    i, n = 0, len(sents)
    while i < n:
        j, size = i, 0
        while j < n and (j == i or size + (sents[j][1] - sents[j][0]) <= max_chars):
            size += sents[j][1] - sents[j][0]
            j += 1
        yield sents[i][0], sents[j - 1][1]
        if j >= n:
            break
        i = max(j - overlap, i + 1)


def section_chunks(pages: list[Page], max_chars: int = 1200, min_section_chars: int = 60,
                   drop_toc: bool = True) -> list[Chunk]:
    out: list[Chunk] = []

    def emit(full, spans, source, s, e, section=None, title=None):
        header = f"ধারা {section}" + (f" — {title}" if title else "") if section else None
        for k, (ws, we) in enumerate(_windows(_sentence_spans(full, s, e), max_chars)):
            body = full[ws:we].strip()
            text = f"{header}\n{body}" if header and (k > 0 or (title and title not in body[:120])) else body
            out.append(Chunk(chunk_id=f"{source}:{len(out)}", text=text, source=source,
                             pages=_pages_for(spans, ws, we), section=section, title=title))

    for source, group in groupby(pages, key=lambda p: p.source):
        full, spans = _join_pages(list(group))
        matches = list(SECTION_RE.finditer(full))
        if not matches:
            emit(full, spans, source, 0, len(full))
            continue
        if matches[0].start() > 0 and not drop_toc:
            emit(full, spans, source, 0, matches[0].start())
        for i, m in enumerate(matches):
            s = m.start()
            e = matches[i + 1].start() if i + 1 < len(matches) else len(full)
            # a short title line right above the next heading belongs to the next section
            above = _TITLE_LINE.search(full, s, e)
            if i + 1 < len(matches) and above:
                e = above.start() + 1
            body = full[s:e].strip()
            # Table-of-contents lines ("১০০। দৈনিক কর্মঘণ্টা") look like headings but have no body.
            if drop_toc and len(body) < min_section_chars:
                continue
            prev = _TITLE_LINE.search(full, max(0, s - 80), s)
            if prev:
                title = prev.group(1).strip()
            else:
                t = _TITLE_RE.match(full, m.end())
                title = t.group(1).strip() if t else None
            emit(full, spans, source, s, e, section=m.group(1), title=title)
    return out
