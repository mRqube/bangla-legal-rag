"""Offline tests: no models, no API keys. Run:  pytest -q"""
from app.chunking import fixed_chunks, section_chunks
from app.configs import BASELINE, IMPROVED, PipelineConfig
from app.normalize import extract_numbers, looks_like_legacy_encoding, normalize, tokenize
from app.prompts import ABSTAIN, is_abstention, parse_citations
from app.rag import RAGPipeline
from app.retriever import BM25Index, Retriever, rrf
from app.schema import Chunk, Page
from evaluation.metrics import citation_correct, first_hit_rank, number_recall, token_f1

PAGES = [
    Page("act.pdf", 1, "সূচিপত্র\n১০০৷ দৈনিক কর্মঘণ্টা\n১০২৷ সাপ্তাহিক কর্মঘণ্টা\n১১৫৷ নৈমিত্তিক ছুটি\n"),
    Page("act.pdf", 2, "১০০৷ দৈনিক কর্মঘণ্টা৷—কোন প্রাপ্তবয়স্ক শ্রমিক কোন প্রতিষ্ঠানে সাধারণতঃ দৈনিক "
                       "আট ঘণ্টার অধিক সময় কাজ করিবেন না বা তাহাকে দিয়া কাজ করানো যাইবে না৷\n"
                       "১০২৷ সাপ্তাহিক কর্মঘণ্টা৷—কোন প্রাপ্তবয়স্ক শ্রমিক কোন প্রতিষ্ঠানে সাধারণতঃ "),
    Page("act.pdf", 3, "সপ্তাহে আটচল্লিশ ঘণ্টার অধিক সময় কাজ করিবেন না বা তাহাকে দিয়া কাজ করানো যাইবে না৷\n"
                       "১১৫৷ নৈমিত্তিক ছুটি৷—প্রত্যেক শ্রমিক প্রতি পঞ্জিকা বৎসরে পূর্ণ মজুরীসহ দশ দিনের "
                       "নৈমিত্তিক ছুটি পাইবার অধিকারী হইবেন, এবং এই ছুটি জমা থাকিবে না৷\n"),
]


# --- normalisation ------------------------------------------------------------------------
def test_normalize_danda_and_spaces():
    assert normalize("কাজ  করিবেন৷") == "কাজ করিবেন।"


def test_tokenize_keeps_vowel_signs_and_maps_numbers():
    toks = tokenize("শ্রমিকের দৈনিক আট ঘণ্টা, সপ্তাহে ৪৮ ঘণ্টা")
    assert "শ্রমিক" in toks           # stemmed, not split at the vowel sign
    assert "8" in toks and "48" in toks  # number word and Bangla digits both canonical


def test_extract_numbers():
    assert extract_numbers("আটচল্লিশ ঘণ্টা") == {"48"}
    assert extract_numbers("একশত বিশ দিনের নোটিশ") == {"120"}
    assert extract_numbers("১২০ দিন") == {"120"}


def test_legacy_encoding_detected():
    bijoy = "evsjv‡`k kÖg AvBb, 2006 ‡gvU ‡h †Kvb kÖwgK ‡Kvb cÖwZôv‡b ˆ`wbK AvU N›Uvi AwaK " * 3
    assert looks_like_legacy_encoding(bijoy)
    assert not looks_like_legacy_encoding(PAGES[1].text)


# --- chunking -----------------------------------------------------------------------------
def test_section_chunks_drop_toc_and_track_pages():
    chunks = section_chunks([Page(p.source, p.page, normalize(p.text)) for p in PAGES])
    secs = {c.section: c for c in chunks}
    assert set(secs) == {"১০০", "১০২", "১১৫"}      # TOC lines dropped
    assert secs["১০০"].pages == [2]
    assert secs["১০২"].pages == [2, 3]             # crosses a page break
    assert "আটচল্লিশ" in secs["১০২"].text           # ...and stays in one piece
    assert secs["১১৫"].title == "নৈমিত্তিক ছুটি"


def test_long_section_is_windowed_with_header():
    long_text = "১০০। দৈনিক কর্মঘণ্টা।—" + "এটি একটি দীর্ঘ বাক্য যা পরীক্ষার জন্য লেখা হয়েছে। " * 60
    chunks = section_chunks([Page("a.pdf", 1, long_text)], max_chars=400)
    assert len(chunks) > 3
    assert all(c.section == "১০০" for c in chunks)
    assert chunks[1].text.startswith("ধারা ১০০ — দৈনিক কর্মঘণ্টা")


def test_fixed_chunks_keep_page():
    chunks = fixed_chunks(PAGES, size=80, overlap=10)
    assert {p for c in chunks for p in c.pages} == {1, 2, 3}


# --- retrieval ----------------------------------------------------------------------------
def test_bm25_number_word_matches_digits():
    chunks = section_chunks([Page(p.source, p.page, normalize(p.text)) for p in PAGES])
    top = BM25Index(chunks).search("সপ্তাহে ৪৮ ঘণ্টা", 1)[0][0]
    assert top.section == "১০২"


def test_rrf_prefers_items_ranked_high_in_both():
    a, b, c = (Chunk(x, x, "s") for x in "abc")
    assert rrf([[a, b, c], [b, a, c]])[-1] is c


# --- pipeline with a fake LLM --------------------------------------------------------------
class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


def _pipeline(reply):
    cfg = PipelineConfig(name="test", chunker="section", normalize_text=True, drop_toc=True,
                         use_dense=False, use_bm25=True, bm25_stem=True, k=2, prompt="strict")
    chunks = section_chunks([Page(p.source, p.page, normalize(p.text)) for p in PAGES])
    return RAGPipeline(cfg, Retriever(cfg, chunks, bm25=BM25Index(chunks)), FakeLLM(reply))


def test_strict_citations_map_to_real_pages():
    res = _pipeline("বছরে ১০ দিন নৈমিত্তিক ছুটি পাওয়া যায় [১]।").answer("বছরে কত দিন নৈমিত্তিক ছুটি?")
    assert res["citations"][0]["section"] == "১১৫"
    assert res["cited_pages"] == [3]
    assert not res["abstained"]
    assert "[১]" not in res["answer_text"]


def test_out_of_range_citation_ignored():
    res = _pipeline("উত্তর [৯]").answer("নৈমিত্তিক ছুটি")
    assert res["citations"] == []


def test_abstention_detected():
    assert is_abstention(ABSTAIN)
    assert _pipeline(ABSTAIN).answer("ভর্তি ফি কত?")["abstained"]


def test_baseline_page_parsing():
    chunks = [Chunk("x", "t", "a.pdf", pages=[7])]
    cited, pages = parse_citations("উত্তর ১০ দিন (পৃষ্ঠা ৭)", chunks, "baseline")
    assert pages == {7} and cited == chunks


# --- metrics ------------------------------------------------------------------------------
def test_metrics():
    item = {"gold_pages": [3], "gold_sections": ["১১৫"], "type": "numeric"}
    assert first_hit_rank(item, [{"pages": [2]}, {"pages": [3]}]) == 2
    assert number_recall("পূর্ণ মজুরিসহ বছরে ১০ দিন", "দশ দিন") == 1.0
    assert number_recall("১২০ দিন", "৬০ দিন") == 0.0
    assert token_f1("বছরে ১০ দিন", "বছরে ১০ দিন") == 1.0
    assert citation_correct(item, [3], []) == 1.0
    assert citation_correct(item, [9], []) == 0.0
    sec_item = {"gold_sections": ["১১৫"], "type": "numeric"}
    assert first_hit_rank(sec_item, [{"pages": [3], "section": "১১৫"}]) == 1


def test_configs_differ_where_expected():
    assert BASELINE.index_key() != IMPROVED.index_key()
    assert IMPROVED.use_bm25 and IMPROVED.use_rerank and IMPROVED.prompt == "strict"


def test_lenticular_brackets_count_as_citations():
    res = _pipeline("বছরে ১০ দিন নৈমিত্তিক ছুটি পাওয়া যায়【১】।").answer("বছরে কত দিন নৈমিত্তিক ছুটি?")
    assert res["citations"][0]["section"] == "১১৫" and "【" not in res["answer_text"]
