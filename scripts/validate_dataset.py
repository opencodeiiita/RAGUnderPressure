
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import fitz


ROOT = Path(__file__).resolve().parents[1]

SOURCE_ROOT = ROOT.parent / "RAGUnderPressure"

MANIFEST = SOURCE_ROOT / "data" / "manifest.json"
PAGES = SOURCE_ROOT / "data" / "pages.jsonl"
DEFAULT_PDF_ROOT = SOURCE_ROOT / "NCERT_RAG_DATA"


def load_manifest():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))

    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value

    if isinstance(data, list):
        return data

    raise ValueError("Unsupported manifest structure")


def load_pages():
    records = []

    with PAGES.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(f"Invalid JSON at line {line_number}: {error}")

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pdf-root",
        type=Path,
        default=DEFAULT_PDF_ROOT
    )
    args = parser.parse_args()

    pdf_root = args.pdf_root.resolve()

    manifest = load_manifest()
    pages = load_pages()

    print("\n========== DATASET VALIDATION ==========")

    print("Chapters in manifest:", len(manifest))
    print("Page records:", len(pages))

    page_ids = Counter()
    page_positions = defaultdict(list)

    for page in pages:
        page_ids[page["page_id"]] += 1

        key = (
            page["document_id"],
            page["physical_page_number"]
        )
        page_positions[key].append(page["page_id"])

    duplicate_ids = [
        page_id for page_id, count in page_ids.items()
        if count > 1
    ]

    print("\n========== PAGE ID CHECK ==========")
    print("Unique Page IDs:", len(page_ids))
    print("Duplicate Page IDs:", len(duplicate_ids))

    for page_id in duplicate_ids:
        print("DUPLICATE:", page_id)

    total_pdfs = 0
    total_pages = 0

    class_results = {
        11: {"pdfs": 0, "pages": 0},
        12: {"pdfs": 0, "pages": 0}
    }

    missing_pdfs = []
    count_errors = []
    missing_pages = []
    duplicate_positions = []

    for chapter in manifest:

        document_id = chapter["document_id"]
        class_no = int(chapter["class"])
        expected = int(chapter["physical_page_count"])

        relative_path = Path(chapter["relative_path"])

        parts = relative_path.parts

        if parts and parts[0].lower() == "ncert_rag_data":
            relative_path = Path(*parts[1:])

        pdf_path = pdf_root / relative_path

        print(f"\nChecking: {chapter['chapter_title']}")

        if not pdf_path.exists():
            missing_pdfs.append(str(pdf_path))
            print("MISSING PDF:", pdf_path)
            continue

        try:
            with fitz.open(pdf_path) as pdf:
                actual = len(pdf)

            total_pdfs += 1
            total_pages += actual

            class_results[class_no]["pdfs"] += 1
            class_results[class_no]["pages"] += actual

            if actual != expected:
                count_errors.append(
                    (chapter["pdf_filename"], expected, actual)
                )
                print(
                    f"PAGE COUNT ERROR: Expected {expected}, "
                    f"found {actual}"
                )
            else:
                print(f"PASS: {actual} pages")

        except Exception as error:
            count_errors.append(
                (chapter["pdf_filename"], expected, str(error))
            )
            print("PDF ERROR:", error)

        for number in range(1, expected + 1):
            key = (document_id, number)
            matching = page_positions.get(key, [])

            if len(matching) == 0:
                missing_pages.append(key)
            elif len(matching) > 1:
                duplicate_positions.append(key)

    print("\n========== CLASS SUMMARY ==========")

    for class_no in (11, 12):
        result = class_results[class_no]

        print(
            f"Class {class_no}: "
            f"{result['pdfs']} PDFs, "
            f"{result['pages']} pages"
        )

    print("\n========== TOTALS ==========")
    print("PDFs opened:", total_pdfs)
    print("Pages counted:", total_pages)

    print("\n========== ERRORS ==========")
    print("Missing PDFs:", len(missing_pdfs))
    print("Page count errors:", len(count_errors))
    print("Missing page positions:", len(missing_pages))
    print("Duplicate page positions:", len(duplicate_positions))

    for item in missing_pages:
        print("MISSING PAGE:", item)

    for item in duplicate_positions:
        print("DUPLICATE POSITION:", item)

    print("\n========== VALIDATION COMPLETE ==========")


if __name__ == "__main__":
    main()
