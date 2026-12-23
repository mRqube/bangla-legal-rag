"""LLM-as-judge for answer correctness against the gold answer.

Use a different model family from the one that generates answers (default: answers from
Groq gpt-oss-120b, grades from Groq Qwen). Several answers are graded per request to fit free
quotas. Check the judge against your own grading with `python -m scripts.hand_grade`.
"""
from __future__ import annotations

import json
import re

RUBRIC = """Grade each SYSTEM ANSWER against its GOLD ANSWER for its QUESTION. All are in Bangla.

- "correct": every fact the question needs matches the gold answer, especially numbers,
  durations, percentages and conditions. Extra correct detail is fine. Wording may differ;
  Bangla digits and number words are equivalent (৮ = আট = 8).
- "partial": some required facts are right, but one is missing or a minor condition is wrong.
- "incorrect": a key number or fact is wrong, missing or contradicts the gold answer, or the
  system said it could not find the answer."""

JUDGE_SYSTEM = f"""You grade answers from a Bangla legal question-answering system.
{RUBRIC}

Reply with JSON only: {{"verdict": "correct|partial|incorrect", "reason": "<one short English sentence>"}}"""

BATCH_SYSTEM = f"""You grade answers from a Bangla legal question-answering system.
{RUBRIC}

Grade every item independently. Reply with a JSON array only, one object per item, in order:
[{{"id": "<item id>", "verdict": "correct|partial|incorrect", "reason": "<one short English sentence>"}}]"""

SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def _verdict(d: dict) -> dict | None:
    v = str(d.get("verdict", "")).lower().strip()
    return {"verdict": v, "score": SCORES[v], "reason": str(d.get("reason", ""))} if v in SCORES else None


def judge(llm, question: str, gold: str, pred: str) -> dict:
    raw = llm.complete(JUDGE_SYSTEM, f"QUESTION: {question}\n\nGOLD ANSWER: {gold}\n\nSYSTEM ANSWER: {pred}")
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try:
            v = _verdict(json.loads(m.group(0)))
            if v:
                return v
        except json.JSONDecodeError:
            pass
    return {"verdict": None, "score": None, "reason": f"unparseable judge output: {raw[:120]}"}


def judge_batch(llm, items: list[dict]) -> dict[str, dict]:
    """items: [{"id", "question", "gold", "pred"}] -> {id: verdict}. Ids it misses are graded singly."""
    blocks = [f'ITEM id="{it["id"]}"\nQUESTION: {it["question"]}\nGOLD ANSWER: {it["gold"]}\n'
              f'SYSTEM ANSWER: {it["pred"]}' for it in items]
    raw = llm.complete(BATCH_SYSTEM, "\n\n---\n\n".join(blocks))
    out: dict[str, dict] = {}
    m = re.search(r"\[.*\]", raw, re.S)
    if m:
        try:
            for d in json.loads(m.group(0)):
                v = _verdict(d) if isinstance(d, dict) else None
                if v and str(d.get("id")) in {it["id"] for it in items}:
                    out[str(d["id"])] = v
        except json.JSONDecodeError:
            pass
    for it in items:
        if it["id"] not in out:
            out[it["id"]] = judge(llm, it["question"], it["gold"], it["pred"])
    return out
