# বাংলা আইনি নথি সহকারী: Bangla Legal RAG, with evaluation

A chatbot that answers questions **in Bangla** from real legal documents (starting with the
Bangladesh Labour Act 2006, বাংলাদেশ শ্রম আইন ২০০৬) and cites the **exact page and section** for
every claim. It comes with a 72-question Bangla test set and an evaluation harness that measures
accuracy before and after each improvement.

> **Status:** fill in the Results table below after your first evaluation run. Don't publish
> numbers you haven't measured.

## Results

| Config | Answer accuracy | Citation accuracy | Hit@5 | Abstains when it should |
|---|---|---|---|---|
| baseline | _run it_ | | | |
| improved | | | | |

`python -m evaluation.evaluate` writes this table to `results/REPORT.md`, along with an
ablation and per-question-type breakdown. Per-question outputs are in `results/<config>.jsonl`;
read the failures, since that is where the next improvement comes from.

## Architecture

```mermaid
flowchart LR
  A[PDF / HTML] --> B[Extract + Bijoy check + OCR fallback]
  B --> C[Normalise Bangla]
  C --> D[Section-aware chunks<br/>page numbers kept]
  D --> E[(ChromaDB<br/>bge-m3)]
  D --> F[BM25<br/>Bangla stemmer]
  Q[Question] --> E & F
  E & F --> G[RRF fusion] --> H[Cross-encoder rerank]
  H --> I[LLM, strict Bangla prompt<br/>cite as 1, 2]
  I --> J[Map cite to chunk to page]
  J --> K[FastAPI /ask]
```

## What the improvements are (and why each one should help)

Each config in `app/configs.py` changes one thing, so the ablation shows what each step is worth.

| Step | Change | The Bangla-specific problem it targets |
|---|---|---|
| `baseline` | Per-page 1000-char chunks, multilingual MiniLM, top-4, naive prompt | What a typical tutorial does |
| `v1_section` | Split at section headings (`১০০। …`), sentence windows on the danda, drop the table of contents, normalise text | Fixed chunks cut sections in half; TOC lines (`১০০। দৈনিক কর্মঘণ্টা`) match questions but contain no answer; bdlaws uses `৷` (U+09F7) instead of `।` |
| `v2_bge_m3` | `BAAI/bge-m3` embeddings | Small multilingual embedders are weak on Bangla |
| `v3_hybrid` | + BM25 with a light Bangla stemmer and number-word mapping, fused with RRF | The law writes "আটচল্লিশ ঘণ্টা"; users type "৪৮ ঘণ্টা". Inflections (শ্রমিক / শ্রমিকের / শ্রমিকদের) break exact matching |
| `v4_rerank` | + `bge-reranker-v2-m3` cross-encoder over the top 20 | Good chunk retrieved at rank 8 never reaches the LLM |
| `improved` | + strict Bangla prompt: cite `[n]`, fixed abstain sentence, copy numbers verbatim | The model invents page numbers; it answers from its own memory when the context is silent |

The citation design matters most: the model never writes page numbers. It cites `[২]`, and the
code maps that to the chunk and its page, so a citation can be wrong but it can't be invented.

## Evaluation methodology

**Test set:** `evaluation/testset.jsonl`, 72 questions on the Labour Act:
43 numeric (hours, days, percentages), 16 factual, 3 comparison (two sections at once),
4 paraphrase (everyday wording: "জ্বর হলে কত দিন ছুটি?"), and 6 unanswerable questions that
check whether the bot refuses to make something up.

**Metrics** (`evaluation/metrics.py`, `evaluation/judge.py`):

- **Answer accuracy:** an LLM judge (different provider from the answer model) grades each answer
  correct / partial / incorrect against the gold answer (1 / 0.5 / 0). Abstaining on an
  answerable question counts as incorrect.
- **Number recall:** share of numbers in the gold answer that appear in the prediction (digits
  and Bangla number words treated as equal). Cheap, deterministic, and closely tied to legal correctness.
- **Citation accuracy:** does the answer cite at least one gold page?
- **Hit@1 / Hit@k / MRR:** is a gold page among the retrieved chunks? Measured against gold
  **pages**, not sections, so the baseline (which doesn't know sections) is judged fairly.
- **Abstention:** refuses on unanswerable questions; doesn't refuse on answerable ones.

**Validate the judge:** hand-grade 20 random answers and report how often you agree with the judge.
One line in the README ("judge agreed with manual grading on 18/20") makes the numbers credible.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY and GOOGLE_API_KEY (both free)
pytest -q                       # offline tests, no keys needed
```

### 1. Get the document

Put the Act in `data/raw/`. **Check the text layer first:** many Bangladesh government PDFs use
legacy Bijoy/SutonnyMJ fonts, so extracted text comes out as `evsjv‡`k kÖg AvBb`. The loader
detects this and warns you. Options, best first:

1. Open the act on **bdlaws.minlaw.gov.bd** (Unicode Bangla) and print it to PDF from your browser.
   You get Unicode text *and* page numbers.
2. Use an official Unicode PDF if you find one.
3. Install Tesseract with the `ben` language pack and `pytesseract`: the loader OCRs bad pages.

Saved HTML pages also work (`.html`), but they have no pages, so citations fall back to sections.

### 2. Make the test set's gold pages match your PDF

The gold answers cite **sections**. Page numbers depend on which PDF you use, so fill them in:

```bash
python -m scripts.locate_sections --pdf data/raw/labour_act_2006.pdf
```

Then **verify every item against the official text** and set `"verified": true`.
The questions and answers were drafted from the Act as amended up to 2018. Items marked
`"confidence": "medium"` touch amended provisions (compensation amounts, union thresholds,
death benefit) and need the closest check. A wrong gold answer silently corrupts your accuracy numbers.

### 3. Build indexes and evaluate

```bash
python -m scripts.build_index --config baseline improved

# free: retrieval metrics only, no API calls. Iterate on retrieval here.
python -m evaluation.evaluate --configs baseline improved --retrieval-only

# full: answers + judge
python -m evaluation.evaluate --configs baseline improved

# ablation (build with --all first)
python -m evaluation.evaluate --configs baseline v1_section v2_bge_m3 v3_hybrid v4_rerank improved
```

**Quota budget:** one full run of 72 questions uses about 72 answer calls and 66 judge calls per
config. Groq's free tier allows roughly 1,000 requests a day, so baseline + improved fits easily;
the six-config ablation is about 830 calls, so split answer (Groq) and judge (Gemini) as
`.env.example` does. All calls are cached in `.cache/llm.sqlite`, so re-runs are free unless a
prompt changes.

No GPU? `bge-m3` + the reranker run on CPU but are slow to index. Use the `improved_light`
config (multilingual-e5-base + a small mMiniLM reranker).

### 4. Run the app

```bash
uvicorn app.api:app --reload      # http://localhost:8000
python -m scripts.ask "বছরে কত দিন উৎসব ছুটি পাওয়া যায়?"
```

`POST /ask {"question": "..."}` returns the answer, the citations (file, page, section, snippet),
the retrieved chunks and an `abstained` flag.

## Project layout

```
app/
  normalize.py   Bangla NFC, danda fix, digits, number words, stemmer, Bijoy detection
  ingest.py      PDF (PyMuPDF + OCR fallback), HTML, TXT loaders
  chunking.py    fixed (baseline) and section-aware chunkers with page tracking
  retriever.py   ChromaDB dense, BM25, RRF, cross-encoder rerank, index build/load
  llm.py         Groq / Gemini via LangChain, throttling, retries, disk cache
  prompts.py     baseline and strict prompts, citation parsing, abstention detection
  rag.py         the pipeline
  api.py         FastAPI + a small Bangla web UI (static/index.html)
  configs.py     baseline, ablation steps, improved
evaluation/
  testset.jsonl  72 Bangla questions with gold answers and sections
  metrics.py     hit@k, MRR, number recall, token F1, citation accuracy
  judge.py       LLM-as-judge
  evaluate.py    runner + markdown report
scripts/         build_index, locate_sections, ask
tests/           offline tests (fake LLM, no downloads)
```

## Extending it

- **More documents:** drop DIU rules or government circulars into `data/raw/`, write 20–30
  questions per document, and report accuracy per document. Circulars without numbered sections
  fall back to sentence-window chunks automatically.
- **Next improvements to measure:** query rewriting for colloquial Bangla, answer
  self-verification (does every number appear in a cited chunk?), and a Banglish
  (romanised Bangla) question subset.
- **Deploy:** Hugging Face Spaces or Render free tier; build the index at startup or commit it.

## Disclaimer

Not legal advice. The Act has been amended several times (2009, 2010, 2013, 2018); always check
the current official text.
