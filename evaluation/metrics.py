"""Metrics that need no LLM: retrieval hit/MRR, number recall, token F1, citation accuracy."""
from __future__ import annotations

from collections import Counter

from app.normalize import extract_numbers, to_ascii_digits, tokenize


def _sec(s: str) -> str:
    return to_ascii_digits(str(s)).strip()


def relevance_key(item: dict) -> str:
    """Pages are used when the test item has them (fair to every chunker); sections otherwise."""
    return "pages" if item.get("gold_pages") else ("sections" if item.get("gold_sections") else "none")


def is_relevant(item: dict, chunk: dict) -> bool:
    key = relevance_key(item)
    if key == "pages":
        return bool(set(item["gold_pages"]) & set(chunk.get("pages") or []))
    if key == "sections":
        return chunk.get("section") is not None and _sec(chunk["section"]) in {_sec(s) for s in item["gold_sections"]}
    return False


def first_hit_rank(item: dict, retrieved: list[dict]) -> int | None:
    for rank, c in enumerate(retrieved, start=1):
        if is_relevant(item, c):
            return rank
    return None


def number_recall(gold: str, pred: str) -> float | None:
    """Share of the numbers in the gold answer that also appear in the prediction.
    Legal answers live or die on numbers (৮ ঘণ্টা, ১২০ দিন, ৫%)."""
    g = extract_numbers(gold)
    if not g:
        return None
    return len(g & extract_numbers(pred)) / len(g)


def token_f1(gold: str, pred: str) -> float:
    g, p = Counter(tokenize(gold)), Counter(tokenize(pred))
    common = sum((g & p).values())
    if not common:
        return 0.0
    prec, rec = common / sum(p.values()), common / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def citation_correct(item: dict, cited_pages: list[int], cited_sections: list[str]) -> float | None:
    """1 if the answer cites at least one gold page (or section), 0 if it cites none or only wrong ones."""
    if item.get("type") == "unanswerable":
        return None
    if item.get("gold_pages"):
        return float(bool(set(item["gold_pages"]) & set(cited_pages)))
    if item.get("gold_sections"):
        gold = {_sec(s) for s in item["gold_sections"]}
        return float(bool(gold & {_sec(s) for s in cited_sections if s}))
    return None


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None
