# Task 05 — NCERT Retrieval Evaluation (`text-v1`)

Reproducible lexical retrieval and Method B Page Recall evaluation pipeline for the 60-question NCERT Biology benchmark (`ncert-bio-v1` / `text-v1`).

## Overview & Retrieval Architecture

The Task 05 pipeline builds on Task 04 by adding Unicode/biological text normalization, an inverted-index **Okapi BM25** ranker (`Bm25Librarian`) with exact-bigram phrase boosting, atomic UTF-8 JSONL I/O, bounded extraction timeouts, and automated validation/evaluation integration.

```text
NCERT PDFs (32 files, 480 pages)
  -> scripts/extract_pages.py (atomic output, bounded timeout)
  -> generated/task05-passages.jsonl
  -> Bm25Librarian (NFKC + dehyphenation + inverted index + BM25 + bigram boost)
  -> benchmarks/text/v1/questions.jsonl (60 queries; zero qrels/metadata access)
  -> generated/task05-results.jsonl (top <= 10 distinct passage IDs, [] on no match)
  -> scripts/validate_retrieval.py
  -> scripts/evaluate_retrieval.py (text-v1)
  -> generated/task05-report.json
```

### Algorithm Selection: BM25 vs. TF-IDF

Both lexical rankers are supported (`--method bm25` and `--method tfidf`) and use **only** question text and passage text:

| Method | Page Recall@1 | Page Recall@3 | Page Recall@5 | Page Recall@10 | 60-Query Search Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF (`TfidfLibrarian`) | 0.6383 | 0.7850 | 0.8817 | 0.9483 | 0.2900s |
| **BM25 (`Bm25Librarian`, default)** | **0.6583** | **0.8467** | **0.9167** | **0.9500** | **0.2406s** |

`Bm25Librarian` (`k1=1.5`, `b=0.75`, `phrase_weight=0.25`) outperforms TF-IDF across every cutoff—most notably **+6.17 percentage points at Recall@3**—because BM25 term-frequency saturation prevents long repetitive passages from dominating, document-length normalization balances short vs. dense pages, and bigram boosting rewards exact biological phrases (e.g., `"gross primary productivity"`). Ties are broken deterministically by `passage_id` ascending, and queries with no matching tokens return `[]`.

## Setup (Python 3.12.10)

```powershell
uv venv --python 3.12.10 .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-task04.txt
```

Installed dependencies: `PyMuPDF==1.28.2`, `scikit-learn==1.10.0`, `pytest==9.2.0`.

## Exact Reproduction Commands (Windows PowerShell)

### 1. Synthetic Evaluation Sanity Check

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --questions examples/evaluation/questions.jsonl --qrels examples/evaluation/qrels.jsonl --passages examples/evaluation/passages.jsonl --results examples/evaluation/results.jsonl --benchmark-version synthetic-v1
```

Expected: `Recall@1: 0.3750`, `Recall@3: 0.5000`, `Recall@5: 0.5000`, `Recall@10: 0.5000`.

### 2. Full End-to-End NCERT Pipeline (60 Questions)

```powershell
.\.venv\Scripts\python.exe scripts/run_task05_pipeline.py
```

Or run each step individually:

```powershell
.\.venv\Scripts\python.exe scripts/extract_pages.py --dataset-root NCERT_RAG_DATA/NCERT_RAG_DATA --output generated/task05-passages.jsonl
.\.venv\Scripts\python.exe retrieve.py --passages generated/task05-passages.jsonl --questions benchmarks/text/v1/questions.jsonl --method bm25 --k 10 --output generated/task05-results.jsonl
.\.venv\Scripts\python.exe scripts/validate_retrieval.py --passages generated/task05-passages.jsonl --results generated/task05-results.jsonl
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --questions benchmarks/text/v1/questions.jsonl --qrels benchmarks/text/v1/qrels.jsonl --passages generated/task05-passages.jsonl --results generated/task05-results.jsonl --benchmark-version text-v1 --json-output generated/task05-report.json
```

### 3. Automated Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest tests_task04 tests_task05 -v
```

## Observed Benchmark Results & Runtimes (`text-v1`)

- **Passages indexed:** `480` (32 PDFs, 480 physical pages, 0 extraction failures)
- **Questions ranked:** `60` (`60` valid rankings, `50` answerable evaluated, `10` unsupported excluded, `0` missing)
- **Page Recall@1:** `0.6583`
- **Page Recall@3:** `0.8467`
- **Page Recall@5:** `0.9167`
- **Page Recall@10:** `0.9500`
- **Measured Stage Timings (`time.perf_counter()`):** `extract=40.666s`, `index=0.861s`, `retrieve=0.470s`, `validate=0.071s`, `eval=0.018s`, `total=42.084s`

## Two-Question Investigation

1. **Early Match — `bio-text-v1-003`** (*"Which loss must be subtracted from gross primary productivity to obtain net primary productivity?"*):
   - **Labeled Page ID:** `ncert-bio-v1-C12-BIO-CH12-lebo112-P0003`
   - **Result:** Retrieved at **Rank #1** (`passage-ncert-bio-v1-C12-BIO-CH12-lebo112-P0003-001`), **Recall@1 = 1.0000**, **Recall@10 = 1.0000**.
   - **Why it worked:** Exact domain phrases (`"gross primary productivity"`, `"net primary productivity"`) and rare terms (`"subtracted"`, `"loss"`) matched directly and received exact-bigram boosting.
2. **Missed Match — `bio-text-v1-024`** (*"In NCERT's account of the Indian bullfrog, which two external features distinguish males from females?"*):
   - **Labeled Page ID:** `ncert-bio-v1-C11-BIO-CH07-kebo107-P0003`
   - **Result:** Missed in top 10 (**Recall@1 = 0.0000**, **Recall@10 = 0.0000**). Rank #1 was `lebo104-P0021` (Sex Determination).
   - **Why it missed:** `kebo107-P0003` uses `"Frogs"`, `"Male frogs"`, `"female frogs"`, and `"distinguished"`, whereas the query uses `"bullfrog"`, `"males"`, `"females"`, and `"distinguish"`. Exact token matching without inflection/plural normalization fails to bridge `"males"`/`"male"` and `"frogs"`/`"bullfrog"`, allowing a genetics page that repeats `"males"` and `"females"` to outrank it.

## Limitations & Proposed Improvement

- **Limitation:** Exact lexical tokenization misses morphological variants (singular/plural, verb inflections) and synonym paraphrases.
- **Proposed Improvement:** Add lightweight, domain-safe inflection/plural normalization (e.g., Snowball/Porter stemming or controlled plural folding while preserving chemical/biological symbols like `CO2` and `ATP`) and test it independently by comparing `text-v1` Page Recall@1–@10 and `bio-text-v1-024` rank before and after enabling normalization.
