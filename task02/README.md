# NCERT Biology Dataset Explorer

A reproducible audit utility for **RAG Under Pressure — Task 02**. It checks the downloaded NCERT Biology PDFs against the upstream chapter manifest and validates the canonical Page ID registry.

This is a dataset exploration task, not a RAG-model evaluation. The script does not train a model, retrieve passages, calculate Recall@K, or extract/publish textbook text.

## Requirements

- Python **3.12.10**, as requested by the upstream project.
- The NCERT Biology PDFs from the [official dataset folder](https://drive.google.com/drive/folders/1sBtIGsp5S-QEmpFrGldIeYEYgLQHDP06?usp=sharing).
- The upstream \`data/manifest.json\` and \`data/pages.jsonl\`.

## Dataset setup

Download and extract the official \`NCERT_RAG_DATA/\` folder. Place it beside the existing \`data/\` folder in the repository root. Do not rename or edit the PDFs.

Expected layout (only two PDFs are shown):

\`\`\`text
RAGUnderPressure/
├── data/
│   ├── manifest.json
│   └── pages.jsonl
├── NCERT_RAG_DATA/
│   ├── manifest.json
│   ├── Class_11/Biology/The Living World.pdf
│   └── Class_12/Biology/Sexual Reproduction in Flowering Plants.pdf
└── task02/
    ├── explore_dataset.py
    ├── requirements.txt
    └── tests/
\`\`\`

The public \`data/manifest.json\` is the chapter-level reference for expected paths, class, physical page counts and SHA-256 checksums. The public \`data/pages.jsonl\` has one official Page ID for each physical PDF page. The downloaded manifest inside \`NCERT_RAG_DATA/\` is not used by this script.

## Install

Run these commands from the repository root.

**Windows PowerShell**

\`\`\`powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r task02/requirements.txt
\`\`\`

**Linux / macOS**

\`\`\`bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r task02/requirements.txt
\`\`\`

## Run the complete audit

From the repository root:

\`\`\`bash
python task02/explore_dataset.py --manifest data/manifest.json --pages data/pages.jsonl --dataset-root .
\`\`\`

The script reports, separately for Classes 11 and 12:

- PDFs expected by the manifest, discovered in the dataset folder, and successfully opened;
- actual physical PDF page counts compared with the manifest;
- Page ID registry size and unique IDs;
- duplicate Page IDs and duplicate \`(document_id, physical_page_number)\` positions;
- malformed/non-canonical IDs, missing positions and out-of-range positions;
- missing manifest PDFs and unlisted PDFs found in the dataset folder.

Exit codes: \`0\` means all checks passed, \`1\` means the audit found dataset/registry problems, and \`2\` means an input metadata file is missing or malformed.

### Optional SHA-256 verification

Add \`--check-sha256\` to verify the downloaded PDF bytes as well as their page counts:

\`\`\`bash
python task02/explore_dataset.py --manifest data/manifest.json --pages data/pages.jsonl --dataset-root . --check-sha256
\`\`\`

## Required empty-folder test

This checks missing-file handling without deleting or changing the original dataset. Create an empty folder and point \`--dataset-root\` to it while retaining the real metadata paths:

\`\`\`bash
mkdir empty_dataset
python task02/explore_dataset.py --manifest data/manifest.json --pages data/pages.jsonl --dataset-root empty_dataset
\`\`\`

Expected behavior: a non-zero exit status, zero PDFs found in each class, and a missing-file message for each manifest PDF. The non-zero exit is intentional: the audit correctly detects absent inputs.

## Automated tests

The tests generate tiny synthetic PDFs in temporary directories; they do not require the NCERT dataset.

\`\`\`bash
cd task02
python -m unittest discover -s tests -v
\`\`\`

The test suite covers a valid two-class inventory, an empty dataset folder, duplicate Page IDs/positions, non-canonical IDs, unlisted PDFs and incorrect page counts.

## Page observations for your Task 02 report

Pick one Page ID from Class 11 and one from Class 12. For each row in \`data/pages.jsonl\`, match \`document_id\` and the one-based \`physical_page_number\`, find the PDF path in \`data/manifest.json\`, and open that physical page in a PDF viewer.

Do not infer page content from the printed page number or another contributor's report. Write a short observation in your own words after opening each actual page. The final report should include the terminal output from the full dataset audit and the empty-folder test.

## Expected totals in the upstream manifest

The upstream manifest lists 19 Class 11 PDFs with 252 physical pages and 13 Class 12 PDFs with 228 physical pages (32 PDFs / 480 pages total). These are **expected** totals. Report actual PDF counts only after running the script against the downloaded files.
