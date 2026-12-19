"""Check the LLM judge against your own grading.

    python -m scripts.hand_grade --config improved --n 20

Shows random answered questions with the gold answer and the system's answer, asks you to
grade each one, then prints how often the judge agreed with you. Report that number in the
README: it is what makes the accuracy figure trustworthy.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

KEYS = {"c": "correct", "p": "partial", "i": "incorrect"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="improved")
    ap.add_argument("--results", default="results")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(Path(args.results) / f"{args.config}.jsonl", encoding="utf-8")]
    rows = [r for r in rows if r.get("verdict") and r.get("reason") != "abstained"]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]

    agree, graded = 0, []
    for i, r in enumerate(rows, 1):
        print(f"\n[{i}/{len(rows)}] {r['question']}\n  GOLD:   {r['gold']}\n  SYSTEM: {r['answer']}")
        mine = ""
        while mine not in KEYS:
            mine = input("  your grade: (c)orrect / (p)artial / (i)ncorrect > ").strip().lower()[:1]
        same = KEYS[mine] == r["verdict"]
        agree += same
        graded.append({"id": r["id"], "human": KEYS[mine], "judge": r["verdict"]})
        print(f"  judge said: {r['verdict']}  {'(agree)' if same else '(DISAGREE)'}")

    out = Path(args.results) / f"{args.config}_hand_grades.json"
    out.write_text(json.dumps({"agreement": agree / max(len(rows), 1), "items": graded}, indent=2))
    print(f"\nJudge agreed with you on {agree}/{len(rows)} answers. Saved {out}")


if __name__ == "__main__":
    main()
