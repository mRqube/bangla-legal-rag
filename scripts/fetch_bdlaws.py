"""Download an act from bdlaws.minlaw.gov.bd (official, Unicode Bangla, kept up to date with amendments).

    python -m scripts.fetch_bdlaws                      # Bangladesh Labour Act 2006 (act 952)
    python -m scripts.fetch_bdlaws --act 952 --name bangladesh_labour_act_2006

Citations from HTML point to the section (ধারা). For page-number citations, also save the
page as PDF from your browser (Print -> Save as PDF) and put that in data/raw instead.
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="952")
    ap.add_argument("--name", default="bangladesh_labour_act_2006")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    url = f"http://bdlaws.minlaw.gov.bd/act-details-{args.act}.html"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (bangla-legal-rag)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("utf-8", errors="ignore")
    out = Path(args.out) / f"{args.name}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"Saved {url} -> {out} ({len(html):,} chars)")


if __name__ == "__main__":
    main()
