"""LLM-as-judge for answer correctness against the gold answer.

Use a different model from the one that generates answers (e.g. answer with Groq Llama,
judge with Gemini Flash): it reduces self-preference bias and spreads the free quota.
Spot-check ~20 verdicts by hand and report the agreement rate in the README.
"""
from __future__ import annotations

import json
import re

JUDGE_SYSTEM = """You grade answers from a Bangla legal question-answering system.
Compare the SYSTEM ANSWER with the GOLD ANSWER for the QUESTION. Both are in Bangla.

Grade:
- "correct": every fact needed by the question matches the gold answer, especially numbers,
  durations, percentages and conditions. Extra correct detail is fine. Wording may differ;
  Bangla digits and number words (৮ = আট) are equivalent.
- "partial": some required facts are right but one is missing, or a minor condition is wrong.
- "incorrect": a key number or fact is wrong, missing, contradicts the gold answer, or the
  system said it could not find the answer.

Reply with JSON only: {"verdict": "correct|partial|incorrect", "reason": "<one short English sentence>"}"""

SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge(llm, question: str, gold: str, pred: str) -> dict:
    user = f"QUESTION: {question}\n\nGOLD ANSWER: {gold}\n\nSYSTEM ANSWER: {pred}"
    raw = llm.complete(JUDGE_SYSTEM, user)
    m = re.search(r"\{.*\}", raw, re.S)
    verdict, reason = "incorrect", f"unparseable judge output: {raw[:120]}"
    if m:
        try:
            d = json.loads(m.group(0))
            v = str(d.get("verdict", "")).lower().strip()
            if v in SCORES:
                verdict, reason = v, d.get("reason", "")
        except json.JSONDecodeError:
            pass
    return {"verdict": verdict, "score": SCORES[verdict], "reason": reason}
