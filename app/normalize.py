"""Bangla text normalisation and tokenisation.

Why this matters for retrieval:
* PDFs and websites mix the real danda (U+0964) with U+09F7, which bdlaws uses as a danda.
* The same word can arrive as different code-point sequences (য় vs য + nukta); NFC fixes that.
* Legal text spells numbers in words ("আটচল্লিশ ঘণ্টা") while users type digits ("৪৮ ঘণ্টা").
* Bangla inflects heavily (শ্রমিক, শ্রমিকের, শ্রমিকদের), so BM25 needs a light stemmer.
"""
from __future__ import annotations

import re
import unicodedata

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_TO_ASCII = str.maketrans(BN_DIGITS, "0123456789")
_TO_BN = str.maketrans("0123456789", BN_DIGITS)

_INVISIBLE = re.compile("[\u200b\ufeff\u00ad]")
_ZW_JOINERS = re.compile("[\u200c\u200d]")
_SPACES = re.compile(r"[ \t\u00a0]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")
# bdlaws marks amended text as "61[(১) ...]" and repealed text as "63[***]".
_FOOTNOTE_OPEN = re.compile(r"(?:(?<![0-9])[0-9]{1,3}\s*\[|(?:(?<=\s)|^)\[(?=\s*[\u0980-\u09FF(“‘\"]))\s*", re.M)
_REPEALED = re.compile(r"\[\s*\*+\s*\]")
# Bangla letters/marks (U+0980–U+09FF), Latin letters and digits. Python's \w alone would
# split words at vowel signs (e.g. 'া' is category Mc), so the class is explicit.
_TOKEN = re.compile(r"[\u0980-\u09FFa-zA-Z0-9.]+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def to_ascii_digits(s: str) -> str:
    return s.translate(_TO_ASCII)


def to_bn_digits(s: str) -> str:
    return s.translate(_TO_BN)


def normalize(text: str) -> str:
    """Normalisation for text that is stored and shown (keeps ZWJ/ZWNJ so it renders)."""
    t = nfc(text)
    t = t.replace("\u09f7", "\u0964")  # ৷ -> ।
    t = t.replace("\u0965", "\u0964 ")  # double danda
    t = t.replace("ত\u09cd\u200d", "ৎ")  # legacy khanda-ta
    t = _INVISIBLE.sub("", t)
    t = _REPEALED.sub("", t)
    t = _FOOTNOTE_OPEN.sub("", t)
    t = re.sub(r"(?<=[\u0964)\s])\](?=\s|$)", "", t)  # closing bracket of an amendment
    t = _SPACES.sub(" ", t)
    t = _BLANK_LINES.sub("\n\n", t)
    return t.strip()


def bangla_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha() or "\u0980" <= c <= "\u09ff"]
    if not letters:
        return 0.0
    return sum("\u0980" <= c <= "\u09ff" for c in letters) / len(letters)


_LEGACY_MARKERS = set("‡†ˆ©®¨Ö×ÿ¯¤¢£¥¦§«»¬°±²³µ¶·¸¹º¼½¾")


def looks_like_legacy_encoding(text: str) -> bool:
    """Heuristic for Bijoy/SutonnyMJ PDFs: Bangla glyphs stored as Latin-1 characters.

    Extracted text then looks like 'evsjv‡`k kÖg AvBb'. Such pages must be OCR'd or converted.
    """
    sample = text[:4000]
    if len(sample.strip()) < 40:
        return False
    if bangla_ratio(sample) > 0.3:
        return False
    markers = sum(c in _LEGACY_MARKERS for c in sample)
    return markers / max(len(sample), 1) > 0.01


# --- numbers written as words ---------------------------------------------------------
_NUM_WORDS_RAW = {
    "এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6, "সাত": 7, "আট": 8,
    "দশ": 10, "এগার": 11, "এগারো": 11, "বারো": 12, "তের": 13, "তেরো": 13, "চৌদ্দ": 14,
    "পনের": 15, "পনেরো": 15, "ষোল": 16, "ষোলো": 16, "সতের": 17, "আঠার": 18, "আঠারো": 18,
    "উনিশ": 19, "বিশ": 20, "একুশ": 21, "বাইশ": 22, "ত্রিশ": 30, "চল্লিশ": 40,
    "পঁয়তাল্লিশ": 45, "আটচল্লিশ": 48, "পঞ্চাশ": 50, "ছাপ্পান্ন": 56, "ষাট": 60,
    "সত্তর": 70, "আশি": 80, "নব্বই": 90, "একশত": 100, "একশ": 100, "একশো": 100,
}
# "নয়" (nine) is left out on purpose: it also means "not".
NUM_WORDS = {nfc(k): v for k, v in _NUM_WORDS_RAW.items()}
NUM_WORDS.update({k.replace("ী", "ি").replace("ূ", "ু"): v for k, v in list(NUM_WORDS.items())})

# --- light stemmer ---------------------------------------------------------------------
_SUFFIXES = sorted(
    (nfc(s) for s in ["গুলোর", "গুলির", "গুলো", "গুলি", "দের", "েরা", "ের", "কে", "তে",
                      "টির", "টি", "টা", "য়", "র", "ে", "ও"]),
    key=len, reverse=True,
)
_STOPWORDS = {nfc(w) for w in """
এবং ও বা কি কী কত যে এই সেই এ সে তার তাহার তাঁর হবে হইবে হয় হইয়া করা করে করিয়া করিবে করবেন
জন্য থেকে হতে হইতে কোন কোনো কোনও একজন যদি তবে তাহা উক্ত পর্যন্ত মধ্যে সহ দিয়ে দিয়া
""".split()}


# --- spelling variants and everyday-vs-legal vocabulary ---------------------------------
# The Act uses older spellings (মজুরী, চাকুরী, ঘন্টা); people type মজুরি, চাকরি, ঘণ্টা.
_FOLD = [("ী", "ি"), ("ূ", "ু"), ("ণ্ট", "ন্ট"), ("চাকুরি", "চাকরি"), ("কেরানি", "করণিক")]

# Everyday word -> the term the Act uses. Applied to queries only (expand=True).
_GLOSSARY_RAW = {
    "ওভারটাইম": "অধিকাল", "বেতন": "মজুরি", "স্যালারি": "মজুরি", "বাচ্চা": "সন্তান",
    "মাতৃত্ব": "প্রসূতি", "ম্যাটারনিটি": "প্রসূতি", "জ্বর": "পীড়া", "অসুস্থ": "পীড়া",
    "অসুখ": "পীড়া", "ঈদ": "উৎসব", "পূজা": "উৎসব", "চাকরিচ্যুত": "অবসান",
    "রিজাইন": "ইস্তফা", "পদত্যাগ": "ইস্তফা", "ছাঁটাই": "ছাঁটাই", "ক্লার্ক": "করণিক",
    "অফিস": "প্রতিষ্ঠান", "কোম্পানি": "প্রতিষ্ঠান", "ফ্যাক্টরি": "কারখানা",
}


def fold(s: str) -> str:
    for a, b in _FOLD:
        s = s.replace(a, b)
    return s


GLOSSARY = {fold(nfc(k)): fold(nfc(v)) for k, v in _GLOSSARY_RAW.items() if k != v}


def stem(token: str) -> str:
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[: -len(suf)]
    return token


def tokenize(text: str, stem_tokens: bool = True, drop_stopwords: bool = True,
             expand: bool = False) -> list[str]:
    """Tokens for BM25 and lexical metrics. Number words and Bangla digits become ASCII digits.
    With stem_tokens, spelling variants are folded (মজুরী = মজুরি). With expand (queries only),
    everyday words also add the Act's term (ওভারটাইম -> অধিকাল)."""
    t = to_ascii_digits(normalize(text)).lower()
    t = _ZW_JOINERS.sub("", t)
    if stem_tokens:
        t = fold(t)
    out: list[str] = []
    for tok in _TOKEN.findall(t):
        tok = tok.strip(".")
        if not tok:
            continue
        if tok in NUM_WORDS:
            out.append(str(NUM_WORDS[tok]))
            continue
        if drop_stopwords and tok in _STOPWORDS:
            continue
        if expand and tok in GLOSSARY:
            out.append(stem(GLOSSARY[tok]))
        if stem_tokens and not tok[0].isdigit():
            tok = stem(tok)
            if tok in NUM_WORDS:
                tok = str(NUM_WORDS[tok])
            elif expand and tok in GLOSSARY:
                out.append(stem(GLOSSARY[tok]))
        out.append(tok)
    return out


def extract_numbers(text: str) -> set[str]:
    """All numbers in a text, digits or Bangla words, as canonical strings ('48', '1.5').

    'একশত বিশ' (one hundred twenty) is combined into '120'.
    """
    toks = tokenize(text, stem_tokens=True, drop_stopwords=False)
    nums: list[float] = []
    for tok in toks:
        tok = tok.replace(",", "")
        if re.fullmatch(r"\d+(\.\d+)?", tok):
            val = float(tok)
            if nums and nums[-1] in (100.0,) and val < 100 and _was_word(text):
                nums[-1] += val
            else:
                nums.append(val)
    return {str(int(n)) if n == int(n) else str(n) for n in nums}


def _was_word(text: str) -> bool:
    return any(w in nfc(text) for w in ("একশত", "একশ", "একশো"))
