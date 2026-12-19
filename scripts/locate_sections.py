"""Fill `gold_pages` in the test set by finding where each gold section starts in your PDF.

    python -m scripts.locate_sections --pdf data/raw/labour_act_2006.pdf

Gold pages make the retrieval metric fair: baseline chunks know their page but not their
section, so comparing on pages treats every config the same way.

The script picks the *last* page where a heading like "১০০।" opens a line with real text
after it, which skips the table of contents. It also adds the page the section ends on when
the section crosses a page break. Always open the PDF and check a sample by hand, then set
"verified": true on the items you have checked.
"""
from __future__ import annotations

import argparse
import json
import re

from app.ingest import load_pdf
from app.normalize import normalize


def find_section_pages(pages, section: str) -> list[int]:
    pat = re.compile(rf"(?m)^[ \t]*(?:[0-9]{{1,3}}\[[ \t]*)?{re.escape(section)}[ \t]*।(.{{0,200}})", re.S)
    hits = []
    for p in pages:
        for m in pat.finditer(p.text):
            if len(m.group(1).strip()) >= 60:  # a body, not a table-of-contents line
                hits.append(p.page)
    if not hits:
        return []
    start = hits[-1]
    # does the section continue on the next page? (no new heading before the next page's text)
    nxt = next((p for p in pages if p.page == start + 1), None)
    head = re.compile(r"(?m)^[ \t]*(?:[0-9]{1,3}\[[ \t]*)?[০-৯]{1,3}[ক-ঘ]?[ \t]*।")
    if nxt is not None:
        cur = next(p for p in pages if p.page == start)
        tail = cur.text[cur.text.rfind(f"{section}।"):] if f"{section}।" in cur.text else ""
        if tail and not head.search(tail[len(section) + 1:]):
            first = head.search(nxt.text)
            if first is None or first.start() > 40:
                return [start, start + 1]
    return [start]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--testset", default="evaluation/testset.jsonl")
    ap.add_argument("--out", default=None, help="defaults to overwriting --testset")
    ap.add_argument("--force", action="store_true", help="also overwrite gold_pages already set")
    args = ap.parse_args()

    pages = [type(p)(p.source, p.page, normalize(p.text)) for p in load_pdf(args.pdf)]
    items = [json.loads(line) for line in open(args.testset, encoding="utf-8") if line.strip()]
    missing = []
    for it in items:
        if not it.get("gold_sections") or (it.get("gold_pages") and not args.force):
            continue
        found = sorted({pg for s in it["gold_sections"] for pg in find_section_pages(pages, s)})
        it["gold_pages"] = found
        if not found:
            missing.append((it["id"], it["gold_sections"]))
        print(f"{it['id']}: ধারা {', '.join(it['gold_sections'])} -> pages {found or '??'}")

    with open(args.out or args.testset, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    if missing:
        print(f"\n{len(missing)} items not found; fill these by hand: {missing}")


if __name__ == "__main__":
    main()
