"""Prompts, context formatting, citation parsing and abstention detection."""
from __future__ import annotations

import re

from .normalize import to_ascii_digits, to_bn_digits
from .schema import Chunk

ABSTAIN = "প্রদত্ত নথিতে এই প্রশ্নের উত্তর পাওয়া যায়নি।"

# The naive prompt most tutorials use.
BASELINE_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using the context below. "
    "Answer in Bangla and mention the page number you used."
)

STRICT_SYSTEM = f"""আপনি বাংলাদেশের আইন ও সরকারি নথি বিষয়ে একজন সতর্ক তথ্য-সহকারী।
শুধু নিচের "প্রসঙ্গ" অংশে দেওয়া নথির অংশগুলো ব্যবহার করে বাংলায় উত্তর দিন।

নিয়ম:
১. প্রসঙ্গে উত্তর না থাকলে শুধু এই বাক্যটি লিখুন: "{ABSTAIN}"
২. প্রতিটি তথ্যের পরে বর্গবন্ধনীতে প্রসঙ্গ-অংশের নম্বর দিন, যেমন [১] বা [২][৩]। নম্বর ছাড়া অন্য কোনো পৃষ্ঠা বা উৎস নিজে লিখবেন না।
৩. সংখ্যা, সময়সীমা, শতাংশ ও শর্ত হুবহু প্রসঙ্গ থেকে নিন; অনুমান করবেন না, নিজের জ্ঞান যোগ করবেন না।
৪. উত্তর সংক্ষিপ্ত রাখুন: ১ থেকে ৪টি বাক্য। প্রশ্নে তুলনা চাইলে দুই পক্ষের সংখ্যা দিয়ে তুলনা করুন।
৫. এটি আইনি পরামর্শ নয়; তবে প্রতিটি উত্তরে এ কথা লেখার দরকার নেই।"""


def build_context(chunks: list[Chunk], style: str) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        if style == "strict":
            head = f"[{to_bn_digits(str(i))}] (উৎস: {c.cite_label()})"
        else:
            pg = ", ".join(str(p) for p in c.pages) or "?"
            head = f"(page {pg})"
        blocks.append(f"{head}\n{c.text.strip()}")
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, chunks: list[Chunk], style: str) -> tuple[str, str]:
    ctx = build_context(chunks, style)
    if style == "strict":
        return STRICT_SYSTEM, f"প্রসঙ্গ:\n{ctx}\n\nপ্রশ্ন: {question}\n\nউত্তর:"
    return BASELINE_SYSTEM, f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"


_BRACKET = re.compile(r"[\[【]([০-৯0-9,\s]+)[\]】]")  # gpt-oss writes 【১】
_PAGE_MENTION = re.compile(r"(?:পৃষ্ঠা|পাতা|page|p\.)\s*(?:নং|নম্বর|no\.?)?\s*[:#]?\s*([০-৯0-9]+)", re.I)


def parse_citations(answer: str, chunks: list[Chunk], style: str) -> tuple[list[Chunk], set[int]]:
    """Return (cited chunks, cited pages).

    strict  : the model cites [n]; we map n -> chunk -> pages, so page numbers can't be invented.
    baseline: the model writes page numbers itself; we just read them (they may be wrong).
    """
    if style == "strict":
        cited: list[Chunk] = []
        for m in _BRACKET.finditer(answer):
            for n in re.split(r"[,\s]+", to_ascii_digits(m.group(1)).strip()):
                if n.isdigit() and 1 <= int(n) <= len(chunks) and chunks[int(n) - 1] not in cited:
                    cited.append(chunks[int(n) - 1])
        return cited, {p for c in cited for p in c.pages}
    pages = {int(to_ascii_digits(m.group(1))) for m in _PAGE_MENTION.finditer(answer)}
    return [c for c in chunks if pages & set(c.pages)], pages


_ABSTAIN_PATTERNS = [
    "উত্তর পাওয়া যায়নি", "পাওয়া যায় নি", "তথ্য নেই", "উল্লেখ নেই", "উল্লেখ করা হয়নি",
    "উল্লেখ করা নেই", "তথ্য পাওয়া যায়নি", "জানা নেই", "দেওয়া নেই", "প্রসঙ্গে নেই",
    "not mentioned", "does not contain", "not provided", "no information", "cannot find",
]


def is_abstention(answer: str) -> bool:
    from .normalize import nfc

    a = nfc(answer).lower()
    return any(nfc(p).lower() in a for p in _ABSTAIN_PATTERNS)
