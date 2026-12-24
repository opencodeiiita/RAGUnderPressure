# Task 04 — Build the Librarian (TF-IDF Retrieval)

Search NCERT Biology passages using TF-IDF vectorization and cosine similarity while preserving canonical `passage_id`, `document_id`, and `source_page_ids`.

## Setup (Python 3.12.10)

```powershell
uv venv --python 3.12.10 .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-task04.txt
```

## Dataset and Passage Extraction

1. Download `NCERT_RAG_DATA` from the official Starter Pack link and place it at `NCERT_RAG_DATA/` next to `scripts/`.
2. Extract all 32 NCERT Biology PDFs (480 pages):

```powershell
python scripts/extract_pages.py --output generated/task04-passages.jsonl
```

## Practice-Set Verification (`dev-001`)

```powershell
python retrieve.py --passages examples/retrieval/passages-valid.jsonl --questions examples/retrieval/queries.jsonl --k 1 --output generated/practice-results.jsonl
python scripts/validate_retrieval.py --passages examples/retrieval/passages-valid.jsonl --results generated/practice-results.jsonl
```

## Run NCERT Biology Search

Search from a questions JSONL file:

```powershell
python retrieve.py --passages generated/task04-passages.jsonl --questions generated/task04-questions.jsonl --k 3 --output generated/task04-results.jsonl
```

Or run an ad-hoc query:

```powershell
python retrieve.py --passages generated/task04-passages.jsonl --query "What is the role of chlorophyll in photosynthesis?" --k 3
```

## Validate Official JSONL Output

```powershell
python scripts/validate_retrieval.py --passages generated/task04-passages.jsonl --results generated/task04-results.jsonl
```

## Run Automated Tests

```powershell
python -m pytest tests_task04/test_librarian.py -v
```
