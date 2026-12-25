# বাংলা আইনি নথি সহকারী: Bangla Legal RAG, with evaluation

A chatbot that answers questions **in Bangla** from official legal text (starting with the
Bangladesh Labour Act 2006, বাংলাদেশ শ্রম আইন ২০০৬, as amended) and cites the **exact section
(ধারা), and the page when the source is a PDF**, for every claim. It ships with a 72-question
Bangla test set checked against the official text, and an evaluation harness that measures each
improvement separately.

## Results

### Retrieval, keyword search only (measured)

Measured on the full Act from bdlaws.minlaw.gov.bd (367 sections, amendment footnotes removed), 66 answerable questions.
These configs need no model downloads and no API calls, so anyone can reproduce them in seconds.

<!-- RETRIEVAL:START -->
Test set: 72 questions (66 answerable, 6 unanswerable).
Retrieval judged against gold **sections**.

| Config | k | Hit@1 | Hit@k | MRR |
|---|---|---|---|---|
| kw_baseline | 4 | 51.5% | 78.8% | 63.5% |
| kw_improved | 4 | 71.2% | 89.4% | 78.8% |

**hit@k: kw_baseline 78.8% → kw_improved 89.4% (+10.6 points)**
<!-- RETRIEVAL:END -->

`kw_baseline` is per-page 1000-character chunks with plain BM25. `kw_improved` adds section-aware
chunks with titles, Bangla normalisation, spelling-variant folding, a light stemmer, number-word
mapping and a small everyday-to-legal glossary. The 7 questions it still misses need matching
by meaning (e.g. "'শিশু' কাকে বলে?" against the definitions section), which is what the
embedding and reranker steps below are for.

### Full pipeline: answer accuracy (measured)

<!-- RESULTS:START -->
Test set: 72 questions (66 answerable, 6 unanswerable).
Retrieval judged against gold **sections**.

| Config | k | Answer accuracy | Citation accuracy | Number recall | Abstains when it should | Wrongly abstains | Hit@1 | Hit@k | MRR |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 4 | 12.1% | 0.0% | 12.3% | 66.7% | 63.6% | 1.5% | 1.5% | 1.5% |
| improved | 5 | 85.6% | 100.0% | 90.3% | 100.0% | 0.0% | 89.4% | 100.0% | 94.4% |

#### Accuracy by question type

| Config | comparison | factual | numeric | paraphrase |
|---|---|---|---|---|
| baseline | 0.0% | 17.6% | 9.5% | 25.0% |
| improved | 33.3% | 97.1% | 83.3% | 100.0% |

**accuracy: baseline 12.1% → improved 85.6% (+73.5 points)**
<!-- RESULTS:END -->

Answers: Groq `openai/gpt-oss-120b`, temperature 0. Grades: Groq Qwen (a different model family),
6 answers per call. Run on 2026-12-25 on a laptop CPU; every answer and grade is in
`results/baseline.jsonl` and `results/improved.jsonl`.

**How to read these numbers**

- **The baseline embedder can't read Bangla.** `paraphrase-multilingual-MiniLM-L12-v2` found the
  right section for 1 of 66 questions, so most baseline answers either said "not in the
  document" (64%) or guessed. That makes the +73.5-point jump look bigger than a fair fight. For
  a fairer comparison, see the keyword-only table above: a plain BM25 baseline already finds the
  right section 80% of the time, and the improved keyword pipeline reaches 89%.
- **Hallucination on out-of-scope questions:** the baseline invented answers to 2 of 6
  unanswerable questions (it called the income-tax rate "zero" and named a minister as having
  introduced the Act; neither is in the Act). The improved pipeline refused all 6, and never
  refused an answerable question.
- **Citation accuracy** counts an answer as correctly cited when at least one cited chunk is from a
  gold section. The baseline scores 0% because its prompt asks for page numbers and the HTML
  source has no pages. After the run, the citation parser was fixed to accept gpt-oss's `【১】`
  brackets, and citation accuracy was recomputed from the saved answers
  (`scripts/rescore_citations.py`, no new model calls).
- **Judge check:** _pending — run `python -m scripts.hand_grade --config improved` and report
  agreement here._ I already spotted one judge error: q041's answer ("the worker gives the
  employer 60 days' notice") is correct but was graded incorrect.

**Found after the run, while testing the app:** bdlaws lists every amendment as a footnote that
quotes the *replaced* wording (e.g. "'৬০ (ষাট) দিনের' replaced 'আট সপ্তাহের'"), and the loader had
indexed those footnotes as part of the last section. A question worded the old way ("কত সপ্তাহ?")
could then retrieve superseded law. The loader now drops the footnotes (`app/ingest.py`). The
full-pipeline numbers above were measured before this fix; the keyword-only table was re-measured
after it. To re-measure the full pipeline, run `run_windows.bat` again (it rebuilds the indexes).

**What the improved pipeline still gets wrong** (6 incorrect, 7 partial, out of 66)

- **Number words:** in q015 and q062 the model read the Act's "আঠার" (18) as "আট" (8); in q061 it
  turned "একশত বিশ" (120) into 101. All three had the right section retrieved.
- **Multi-step procedure:** for the grievance process (q059) it gave the last step (Labour Court)
  instead of the first (written complaint to the employer).
- **Comparisons** are the weakest type (33%, only 3 questions): each needs two sections and arithmetic.
- **Next fix to measure:** write numbers as digits in the context shown to the LLM
  ("আঠার (১৮)"); the tokenizer already does this for search.

**A note on honesty:** the title-header fix, the spelling folding and the glossary were found by
reading retrieval failures on this same test set. For an unbiased final number, write 20 new
questions you haven't looked at during development and report accuracy on those separately.

## Architecture

```mermaid
flowchart LR
  A[bdlaws HTML / PDF] --> B[Extract + Bijoy check + OCR fallback]
  B --> C[Normalise Bangla<br/>strip amendment markers]
  C --> D[Section-aware chunks<br/>title + ধারা + page kept]
  D --> E[(ChromaDB<br/>bge-m3)]
  D --> F[BM25<br/>folding + stemmer + glossary]
  Q[Question] --> E & F
  E & F --> G[RRF fusion] --> H[Cross-encoder rerank]
  H --> I[LLM, strict Bangla prompt<br/>cite as 1, 2]
  I --> J[Map cite to chunk to ধারা/page]
  J --> K[FastAPI /ask]
```

## What the improvements are

Each config in `app/configs.py` changes one thing, so the ablation shows what each step is worth.

| Step | Change | The Bangla-specific problem it targets |
|---|---|---|
| `baseline` | 1000-char chunks, multilingual MiniLM, top-4, naive prompt | What a typical tutorial does |
| `v1_section` | Split at section headings, sentence windows on the danda, keep the section title in every chunk, drop the table of contents, normalise text | Fixed chunks cut sections in half; bdlaws puts titles on a separate line and marks amendments as `61[...]`, which hides headings like `138[৯০ক।` |
| `v2_bge_m3` | `BAAI/bge-m3` embeddings | Small multilingual embedders are weak on Bangla |
| `v3_hybrid` | + BM25 with spelling folding, stemmer, number words and glossary, fused with RRF | The Act writes মজুরী, চাকুরী, আটচল্লিশ, অধিকাল; people type মজুরি, চাকরি, ৪৮, ওভারটাইম |
| `v4_rerank` | + `bge-reranker-v2-m3` over the top 20 | The right section retrieved at rank 8 never reaches the LLM |
| `improved` | + strict Bangla prompt: cite `[n]`, fixed abstain sentence, copy numbers verbatim | The model invents page numbers; it answers from memory when the context is silent |

The model never writes page or section numbers itself. It cites `[২]`, and the code maps that to
the chunk, so a citation can be wrong but it can't be invented.

## Test set

`evaluation/testset.jsonl`: 72 questions, every answer checked against the official text on
bdlaws.minlaw.gov.bd on 2026-12-20 (`"verified": true`). 43 numeric, 16 factual,
3 comparison, 4 everyday-wording paraphrases, and 6 unanswerable questions that check whether
the bot refuses to make things up.

The checking mattered: 13 answers drafted from memory were out of date. The Act has since been
amended, so maternity benefit is now 60 + 60 days (it used to be 8 + 8 weeks), festival leave is
13 days (it used to be 11), lay-off compensation needs 3 months' service, and trade-union
registration uses a fixed member count by workplace size. **If the Act changes again, re-check
the answers.**

## Metrics

- **Answer accuracy:** an LLM judge (Qwen, a different model family from the gpt-oss answer model) grades each
  answer correct / partial / incorrect against the gold answer (1 / 0.5 / 0). Abstaining on an
  answerable question counts as incorrect. Check the judge with `scripts/hand_grade.py`.
- **Number recall:** share of the gold answer's numbers found in the prediction (৮ = আট = 8).
- **Citation accuracy:** does the answer cite a gold section (or page)?
- **Hit@1 / Hit@k / MRR:** is a gold section among the retrieved chunks? Every config, the
  baseline included, knows each chunk's section, so the comparison is fair.
- **Abstention:** refuses on unanswerable questions; doesn't refuse on answerable ones.

## Quick start

**Windows, one click:** put a free Groq key (console.groq.com/keys) in `.env`, then double-click
`run_windows.bat`. It creates a virtual environment, installs everything, runs the tests, checks
the key and models, downloads the Act, builds the indexes, runs both evaluations and writes the
results into this README.

**Free-tier budget:** Groq's free plan allows about 100 requests a day per model. A full run is
144 answers (72 questions × 2 configs) from the answer model plus about 24 batched grading calls
from the judge model, so it finishes in two sessions: when the daily limit is hit the run stops
with a clear message, and running it again later continues where it stopped (every reply is
cached in `.cache/llm.sqlite`).

**Step by step (any OS):**

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY and GOOGLE_API_KEY (both free)
pytest -q                       # offline tests, no keys needed

# 1. get the official text (Unicode Bangla, includes all amendments)
python -m scripts.fetch_bdlaws

# 2. keyword-only check: seconds, no downloads, no API calls
python -m scripts.build_index --config kw_baseline kw_improved
python -m evaluation.evaluate --configs kw_baseline kw_improved --retrieval-only

# 3. full pipeline (downloads ~3 GB of models the first time)
python -m scripts.build_index --config baseline improved
python -m evaluation.evaluate --configs baseline improved --update-readme

# 4. check the judge on 20 answers, and put the agreement rate in this README
python -m scripts.hand_grade --config improved

# 5. run the app
uvicorn app.api:app --reload      # http://localhost:8000
```

**Ablation:** `python -m scripts.build_index --all`, then evaluate
`baseline v1_section v2_bge_m3 v3_hybrid v4_rerank improved`. That's about 430 answers, so about
five days on the free plan (or set `LLM_MODEL` to another model for a separate quota, keeping it
the same for every config). Configs that retrieve the same chunks reuse cached answers.

**No GPU?** Use the `improved_light` config (multilingual-e5-base + a small mMiniLM reranker).

**Page-number citations:** the bdlaws HTML has sections but no pages. For page citations, save
the act as PDF (browser → Print → Save as PDF) into `data/raw/` instead, then run
`python -m scripts.locate_sections --pdf data/raw/<file>.pdf` to fill each question's gold pages.
Many government PDFs use legacy Bijoy fonts; the loader detects this and falls back to OCR if
Tesseract with the `ben` language pack is installed.

## Try it yourself

- **Chat in the browser (Windows):** double-click `run_app.bat`; it opens http://localhost:8000.
  Type a question in Bangla, and the answer shows its section citations underneath.
  The launcher uses a fast mode (reranks 10 sections at 384 tokens, short gpt-oss reasoning); the
  evaluation uses the full settings. Each question uses one request of the free Groq quota.
- **One question from the terminal:** `.venv\Scripts\python -m scripts.ask "প্রসূতি কল্যাণ সুবিধা কত দিনের?"`
- **Code tests (no keys, no internet):** `.venv\Scripts\python -m pytest -q`

## API

`POST /ask {"question": "..."}` returns the answer, the citations (source, section, title,
page, snippet), the retrieved chunks and an `abstained` flag.

## Project layout

```
app/
  normalize.py   Bangla NFC, danda, amendment markers, digits, number words, spelling folding,
                 glossary, stemmer, Bijoy detection
  ingest.py      HTML (split by section), PDF (PyMuPDF + OCR fallback), TXT loaders
  chunking.py    fixed (baseline) and section-aware chunkers, keeping titles, sections and pages
  retriever.py   ChromaDB dense, BM25, RRF, cross-encoder rerank, index build/load
  llm.py         Groq / Gemini via LangChain, throttling, retries, disk cache
  prompts.py     baseline and strict prompts, citation parsing, abstention detection
  rag.py         the pipeline
  api.py         FastAPI + a small Bangla web UI (static/index.html)
  configs.py     baseline, ablation steps, improved, keyword-only pair
evaluation/      testset.jsonl, metrics, LLM judge, runner + report
scripts/         fetch_bdlaws, build_index, locate_sections, hand_grade, ask
tests/           offline tests, including real bdlaws formatting
```

## Extending it

- **More documents:** add DIU rules or government circulars to `data/raw/`, write 20–30
  questions per document, and report accuracy per document.
- **Next improvements to measure:** query rewriting for colloquial Bangla, checking that every
  number in an answer appears in a cited chunk, and a Banglish (romanised) question subset.
- **Deploy:** Hugging Face Spaces or Render free tier.

## Disclaimer

Not legal advice. Always check the current official text.
