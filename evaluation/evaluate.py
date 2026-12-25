"""Run the test set through one or more pipeline configs and write a comparison report.

    # free: retrieval metrics only, no LLM calls
    python -m evaluation.evaluate --configs baseline improved --retrieval-only

    # full: answers + LLM judge  (answers: LLM_PROVIDER, judge: JUDGE_PROVIDER)
    python -m evaluation.evaluate --configs baseline improved

    # ablation: what each improvement is worth
    python -m evaluation.evaluate --configs baseline v1_section v2_bge_m3 v3_hybrid v4_rerank improved
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

from app.configs import get_config
from app.llm import DailyLimitReached
from app.retriever import load_retriever

from .metrics import citation_correct, first_hit_rank, mean, number_recall, relevance_key, token_f1

log = logging.getLogger("evaluate")


JUDGE_BATCH = 6


def load_testset(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_config(name: str, items: list[dict], index_root: str, retrieval_only: bool,
                    llm=None, judge_llm=None) -> tuple[list[dict], dict]:
    cfg = get_config(name)
    retriever = load_retriever(cfg, index_root)
    pipeline = None
    if not retrieval_only:
        from app.rag import RAGPipeline
        pipeline = RAGPipeline(cfg, retriever, llm)

    rows = []
    for i, item in enumerate(items, start=1):
        unans = item.get("type") == "unanswerable"
        row = {"id": item["id"], "type": item.get("type"), "question": item["question"],
               "gold": item["answer"], "relevance_key": relevance_key(item)}
        if pipeline is None:
            chunks = retriever.retrieve(item["question"])
            retrieved = [{"chunk_id": c.chunk_id, "pages": c.pages, "section": c.section} for c in chunks]
        else:
            res = pipeline.answer(item["question"])
            retrieved = res["retrieved"]
            pred = res["answer_text"]
            row.update(answer=res["answer"], abstained=res["abstained"], cited_pages=res["cited_pages"])
            if unans:
                row["score"] = 1.0 if res["abstained"] else 0.0
            else:
                row["number_recall"] = number_recall(item["answer"], pred)
                row["token_f1"] = token_f1(item["answer"], pred)
                row["citation_correct"] = citation_correct(
                    item, res["cited_pages"], [c["section"] for c in res["citations"]])
                if res["abstained"]:
                    row.update(score=0.0, verdict="incorrect", reason="abstained")
                elif judge_llm is not None:
                    row["_pred"] = pred
        if not unans:
            rank = first_hit_rank(item, retrieved)
            row.update(hit_rank=rank, retrieved=[r.get("pages") or r.get("section") for r in retrieved])
        rows.append(row)
        log.info("[%s] %d/%d %s", name, i, len(items), item["id"])

    if judge_llm is not None:
        from .judge import judge_batch
        todo = [r for r in rows if "_pred" in r]
        for j in range(0, len(todo), JUDGE_BATCH):
            group = todo[j:j + JUDGE_BATCH]
            verdicts = judge_batch(judge_llm, [{"id": r["id"], "question": r["question"], "gold": r["gold"],
                                                "pred": r["_pred"]} for r in group])
            for r in group:
                r.update(verdicts[r["id"]])
            log.info("[%s] graded %d/%d", name, min(j + JUDGE_BATCH, len(todo)), len(todo))
        for r in rows:
            r.pop("_pred", None)
    return rows, summarize(name, rows, cfg.k, retrieval_only)


def summarize(name: str, rows: list[dict], k: int, retrieval_only: bool) -> dict:
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    graded = [r for r in ans if r["relevance_key"] != "none"]
    s = {
        "config": name, "k": k, "n": len(rows), "n_answerable": len(ans), "n_unanswerable": len(una),
        "retrieval_basis": sorted({r["relevance_key"] for r in graded}),
        "hit@1": mean([float(r["hit_rank"] == 1) for r in graded]),
        f"hit@k": mean([float(r["hit_rank"] is not None) for r in graded]),
        "mrr": mean([1.0 / r["hit_rank"] if r["hit_rank"] else 0.0 for r in graded]),
    }
    if not retrieval_only:
        s.update({
            "accuracy": mean([r.get("score") for r in ans]),
            "n_graded": sum(r.get("score") is not None for r in ans),
            "number_recall": mean([r.get("number_recall") for r in ans]),
            "token_f1": mean([r.get("token_f1") for r in ans]),
            "citation_accuracy": mean([r.get("citation_correct") for r in ans]),
            "abstain_correct": mean([r.get("score") for r in una]),
            "false_abstain": mean([float(bool(r.get("abstained"))) for r in ans]),
            "overall": mean([r.get("score") for r in rows]),
        })
        by_type = defaultdict(list)
        for r in ans:
            by_type[r["type"]].append(r.get("score"))
        s["accuracy_by_type"] = {t: mean(v) for t, v in sorted(by_type.items())}
    return s


def _fmt(v) -> str:
    return "—" if v is None else f"{100 * v:.1f}%"


def write_report(summaries: list[dict], out: Path, retrieval_only: bool) -> None:
    cols = [("hit@1", "Hit@1"), ("hit@k", "Hit@k"), ("mrr", "MRR")]
    if not retrieval_only:
        cols = [("accuracy", "Answer accuracy"), ("citation_accuracy", "Citation accuracy"),
                ("number_recall", "Number recall"), ("abstain_correct", "Abstains when it should"),
                ("false_abstain", "Wrongly abstains")] + cols
    lines = [f"# Evaluation report ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"Test set: {summaries[0]['n']} questions "
             f"({summaries[0]['n_answerable']} answerable, {summaries[0]['n_unanswerable']} unanswerable).",
             f"Retrieval judged against gold **{', '.join(summaries[0]['retrieval_basis']) or 'n/a'}**.", "",
             "| Config | k | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for s in summaries:
        lines.append(f"| {s['config']} | {s['k']} | " + " | ".join(_fmt(s.get(c[0])) for c in cols) + " |")
    if not retrieval_only:
        types = sorted({t for s in summaries for t in s.get("accuracy_by_type", {})})
        lines += ["", "#### Accuracy by question type", "",
                  "| Config | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        for s in summaries:
            lines.append(f"| {s['config']} | " + " | ".join(_fmt(s["accuracy_by_type"].get(t)) for t in types) + " |")
    if len(summaries) >= 2:
        key = "accuracy" if not retrieval_only else "hit@k"
        a, b = summaries[0].get(key), summaries[-1].get(key)
        if a is not None and b is not None:
            lines += ["", f"**{key}: {summaries[0]['config']} {_fmt(a)} → {summaries[-1]['config']} "
                          f"{_fmt(b)} ({100 * (b - a):+.1f} points)**"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["baseline", "improved"])
    ap.add_argument("--testset", default="evaluation/testset.jsonl")
    ap.add_argument("--index-root", default="indexes")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--retrieval-only", action="store_true", help="no LLM calls")
    ap.add_argument("--no-judge", action="store_true", help="answers, but skip the LLM judge")
    ap.add_argument("--update-readme", action="store_true",
                    help="copy the report's tables into README.md between the RESULTS markers")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    items = load_testset(args.testset)[: args.limit]
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    llm = judge_llm = None
    if not args.retrieval_only:
        from app.llm import LLMClient
        llm = LLMClient()
        if not args.no_judge:
            judge_llm = LLMClient(provider=os.getenv("JUDGE_PROVIDER", "groq"),
                                  model=os.getenv("JUDGE_MODEL") or None,
                                  rpm=int(os.getenv("JUDGE_RPM", "8")), role="judge")

    summaries = []
    suffix = "_retrieval" if args.retrieval_only else ""
    for name in args.configs:
        try:
            rows, summary = evaluate_config(name, items, args.index_root, args.retrieval_only, llm, judge_llm)
        except DailyLimitReached as e:
            print(f"\n{e}\nEverything answered so far is saved in .cache/llm.sqlite. "
                  "Run the same command again later and it continues where it stopped.")
            sys.exit(2)
        with open(out / f"{name}{suffix}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / f"{name}{suffix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    report = out / f"REPORT{suffix}.md"
    write_report(summaries, report, args.retrieval_only)
    print(f"\nReport written to {report}")
    if args.update_readme:
        update_readme(report, "RETRIEVAL" if args.retrieval_only else "RESULTS")


def update_readme(report: Path, tag: str, readme: Path = Path("README.md")) -> None:
    start, end = f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        print(f"README has no {start} ... {end} markers; skipped")
        return
    body = report.read_text(encoding="utf-8").split("\n", 2)[2].strip()  # drop the H1
    pre, rest = text.split(start, 1)
    post = rest.split(end, 1)[1]
    readme.write_text(f"{pre}{start}\n{body}\n{end}{post}", encoding="utf-8")
    print(f"README.md updated ({tag})")


if __name__ == "__main__":
    main()
