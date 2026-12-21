# Task 02 — Explore the NCERT Biology Dataset

- **Name:** Roohit Kathiresan
- **College Name:** Amrita Vishwa Vidyapeetham
- **College Roll Number:** CB.SC.U4CSE25348
- **Task Number:** Task 02
- **GitHub Issue:** #40
- **Implementation Repository:** https://github.com/techsavyr00hit/ncert-biology-explorer

## Approach

The script `scripts/explore_dataset.py` reads a `data/manifest.json` file to obtain both the `corpus_version` and `documents`. For each document, it also resolves the `relative_path` using the `--pdf-dir` argument (removing one leading `NCERT_RAG_DATA` part to allow users to specify either the top-level directory or `NCERT_RAG_DATA` when invoking the script). For every PDF, PyMuPDF (`fitz`) is used to determine how many pages there are – and this is compared to the length of the PDF (`len(pdf)`) to identify any discrepancies. Any unopenable, missing and/or discrepant PDFs are noted.

Separately, `data/pages.jsonl` is read line-by-line and each line parsed using `json.loads`. Any lines containing invalid JSON, and those with blank or repeated `page_id`, as well as any referencing undefined `document_id`s are recognised. Further, any `physical_page_number` which is zero or non-integer are also recognised. Finally, for each document, it is confirmed that precisely the correct (1-based) range of pages (`1..physical_page_count`) is represented – with no absent, additional or duplicate page numbers.

## How to run

- Python version: Python 3.12.10 (`.venv` at `/Users/roohitkathiresan/Documents/opencode/ncert-biology-explorer/.venv`)
- Input locations: `data/manifest.json` and `data/pages.jsonl` in the repository root; downloaded PDFs in `NCERT_RAG_DATA/` (kept outside Git, e.g., `/Users/roohitkathiresan/Documents/opencode/NCERT_RAG_DATA`)
- Install command: `pip install pymupdf`
- Run command: `python3 scripts/explore_dataset.py --pdf-dir /Users/roohitkathiresan/Documents/opencode/NCERT_RAG_DATA`

## Results

Dataset version: ncert-bio-v1

| Collection | PDFs opened | Physical pages counted |
| --- | ---: | ---: |
| Class 11 | 19 | 252 |
| Class 12 | 13 | 228 |
| Total | 32 | 480 |

- Missing PDFs or incorrect page counts: None (0 missing PDFs, 0 mismatches, `RESULT: PASS`)
- Unique Page IDs: 480
- Missing or duplicate page positions and duplicate IDs: None
- Empty-folder test: Running `python3 scripts/explore_dataset.py --pdf-dir /tmp/empty_pdfs` reported `0` PDFs opened, `0` pages counted, `Missing PDFs: 32`, `RESULT: FAIL`, starting with `- Missing PDF: NCERT_RAG_DATA/Class_11/Biology/The Living World.pdf` (all 32 manifest entries listed).

## Two pages I checked

| Class | Document ID | Physical page | Official Page ID | What I saw in the PDF |
| --- | --- | ---: | --- | --- |
| 11 | kebo101 | 2 | ncert-bio-v1-C11-BIO-CH01-kebo101-P0002 | [confirm one detail you see on physical page 2 of The Living World.pdf] |
| 12 | [Class 12 doc_id from pages.jsonl] | [physical_page_number] | [full Class 12 Page ID from pages.jsonl] | [confirm one detail you see on that page] |

## What I learned

Referring to "page 2" is unclear because there are **32 PDFs** (each beginning on physical page 1) and printed pages do not necessarily correspond to PDF pages. To allow for unambiguous references, both a `document_id` and 1-based `physical_page_number` (along with a `page_id`) may be used.

While analysing the files, I also realised that resolving `--pdf-dir` relative to the current directory while resolving `--manifest` and `--pages` relative to `ROOT` can result in spurious "PDF not found" messages if you execute the command from another directory.

## AI assistance disclosure

I used Claude to help me write the script and to write the report.
The script has been tested locally with ncert biology books PDF.
