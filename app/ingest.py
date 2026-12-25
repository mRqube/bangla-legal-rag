"""Load PDFs, saved HTML pages and text files into Page objects."""
from __future__ import annotations

import logging
from pathlib import Path

from .normalize import looks_like_legacy_encoding, normalize
from .schema import Page

log = logging.getLogger(__name__)


def load_pdf(path: str | Path, ocr_fallback: bool = True) -> list[Page]:
    import fitz  # PyMuPDF

    path = Path(path)
    pages: list[Page] = []
    ocr_used = 0
    with fitz.open(path) as doc:
        for i, pg in enumerate(doc, start=1):
            text = pg.get_text("text")
            if ocr_fallback and (len(text.strip()) < 30 or looks_like_legacy_encoding(text)):
                ocr = _ocr_page(pg)
                if ocr:
                    text, ocr_used = ocr, ocr_used + 1
            pages.append(Page(source=path.name, page=i, text=text))

    legacy = sum(looks_like_legacy_encoding(p.text) for p in pages)
    if legacy > 0.3 * len(pages):
        log.warning(
            "%s: %d/%d pages look like legacy Bijoy/SutonnyMJ encoding. Extracted text will be "
            "garbage. Install Tesseract with the 'ben' language pack, or use a Unicode copy "
            "(e.g. print the bdlaws.minlaw.gov.bd page to PDF).", path.name, legacy, len(pages))
    if ocr_used:
        log.info("%s: OCR used on %d pages", path.name, ocr_used)
    return pages


def _ocr_page(pg) -> str | None:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    pix = pg.get_pixmap(dpi=300, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    try:
        return pytesseract.image_to_string(img, lang="ben")
    except Exception as e:  # tesseract binary or 'ben' data missing
        log.warning("OCR failed: %s", e)
        return None


def load_html(path: str | Path) -> list[Page]:
    """A saved web page (e.g. an act on bdlaws.minlaw.gov.bd). No page numbers, so the
    section-aware chunker cites by ধারা instead."""
    from bs4 import BeautifulSoup

    path = Path(path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    # bdlaws amendment footnotes: inline number markers, and the list at the end that quotes the
    # OLD, replaced wording (e.g. "'৬০ (ষাট) দিনের' replaced 'আট সপ্তাহের'"). Indexing them
    # lets superseded law answer questions, so drop them.
    for tag in soup.select(".footnoteListAll, .footnoteList, .footnote"):
        tag.decompose()
    text = normalize(soup.get_text("\n"))
    # One Page per section, so every chunker (the fixed baseline too) knows each chunk's ধারা.
    from .chunking import SECTION_RE

    marks = list(SECTION_RE.finditer(text))
    if not marks:
        return [Page(source=path.name, page=None, text=text)]
    pages = [Page(source=path.name, page=None, text=text[: marks[0].start()])]
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        pages.append(Page(source=path.name, page=None, text=text[m.start():end], section=m.group(1)))
    return pages


def load_txt(path: str | Path) -> list[Page]:
    """Plain text; form feeds (\\f) mark page breaks, as `pdftotext` writes them."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    parts = raw.split("\f")
    if len(parts) == 1:
        return [Page(source=path.name, page=None, text=raw)]
    return [Page(source=path.name, page=i, text=t) for i, t in enumerate(parts, start=1)]


LOADERS = {".pdf": load_pdf, ".html": load_html, ".htm": load_html, ".txt": load_txt}


def load_directory(directory: str | Path) -> list[Page]:
    pages: list[Page] = []
    files = sorted(p for p in Path(directory).iterdir() if p.suffix.lower() in LOADERS)
    if not files:
        raise SystemExit(f"No .pdf/.html/.txt files in {directory}")
    for f in files:
        loaded = LOADERS[f.suffix.lower()](f)
        log.info("Loaded %s: %d pages", f.name, len(loaded))
        pages.extend(loaded)
    return pages
