# বাংলা আইনি নথি সহকারী: Bangla Legal RAG, with evaluation

A chatbot that answers questions **in Bangla** from official legal text (starting with the
Bangladesh Labour Act 2006, বাংলাদেশ শ্রম আইন ২০০৬, as amended) and cites the **exact section
(ধারা), and the page when the source is a PDF**, for every claim. It ships with a 72-question
Bangla test set checked against the official text, and an evaluation harness that measures each
improvement separately.

## Results

### Retrieval, keyword search only (measured)

Measured on the full Act from bdlaws.minlaw.gov.bd (367 sections), 66 answerable questions.
These configs need no model downloads and no API calls, so anyone can reproduce them in seconds.

<!-- RETRIEVAL:START -->
Test set: 72 questions (66 answerable, 6 unanswerable).
Retrieval judged against gold **sections**.

| Config | k | Hit@1 | Hit@k | MRR |
|---|---|---|---|---|
| kw_baseline | 4 | 51.5% | 80.3% | 63.9% |
| kw_improved | 4 | 71.2% | 89.4% | 78.4% |

**hit@k: kw_baseline 80.3% → kw_improved 89.4% (+9.1 points)**
<!-- RETRIEVAL:END -->

`kw_baseline` is per-page 1000-character chunks with plain BM25. `kw_improved` adds section-aware
chunks with titles, Bangla normalisation, spelling-variant folding, a light stemmer, number-word
mapping and a small everyday-to-legal glossary. The 7 questions it still misses need matching
by meaning (e.g. "'শিশু' কাকে বলে?" against the definitions section), which is what the
embedding and reranker steps below are for.

### Full pipeline: answer accuracy (run `evaluation.evaluate --update-readme` to fill)

<!-- RESULTS:START -->
_Not run yet. Needs a Groq and a Gemini API key (both free). See Quick start._
<!-- RESULTS:END -->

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
