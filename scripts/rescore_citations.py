"""Recompute citation accuracy from saved answers, with no model calls.

    python -m scripts.rescore_citations --configs baseline improved

Needed once: the first full run's parser didn't recognise gpt-oss's 【১】 citation brackets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.normalize import to_ascii_digits
from app.prompts import _BRACKET, _PAGE_MENTION
from evaluation.evaluate import load_testset, write_report
from evaluation.metrics import mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["baseline", "improved"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--testset", default="evaluation/testset.jsonl")
    args = ap.parse_args()
    gold = {it["id"]: it for it in load_testset(args.testset)}
    summaries = []
    for name in args.configs:
        p = Path(args.results) / f"{name}.jsonl"
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        for r in rows:
            if r["type"] == "unanswerable" or "answer" not in r:
                continue
            retrieved = r.get("retrieved") or []  # per chunk: pages list, or section
            cited = set()
            for m in _BRACKET.finditer(r["answer"]):
                for n in to_ascii_digits(m.group(1)).replace(",", " ").split():
                    if n.isdigit() and 1 <= int(n) <= len(retrieved):
                        x = retrieved[int(n) - 1]
                        cited.update(x if isinstance(x, list) else [x])
            g = gold[r["id"]]
            if g.get("gold_pages"):
                pages = {int(to_ascii_digits(m.group(1))) for m in _PAGE_MENTION.finditer(r["answer"])}
                r["citation_correct"] = float(bool(set(g["gold_pages"]) & (pages | {c for c in cited if isinstance(c, int)})))
            else:
                r["citation_correct"] = float(bool({to_ascii_digits(str(s)) for s in g["gold_sections"]}
                                                   & {to_ascii_digits(str(c)) for c in cited}))
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        sp = Path(args.results) / f"{name}_summary.json"
        s = json.loads(sp.read_text(encoding="utf-8"))
        s["citation_accuracy"] = mean([r.get("citation_correct") for r in rows if r["type"] != "unanswerable"])
        sp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append(s)
        print(f"{name}: citation accuracy {100 * s['citation_accuracy']:.1f}%")
    write_report(summaries, Path(args.results) / "REPORT.md", retrieval_only=False)


if __name__ == "__main__":
    main()
