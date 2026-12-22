
import json
from pathlib import Path

import pymupdf


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

REGISTRY = ROOT / "data" / "pages.jsonl"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

OUTPUT_DIR = ROOT / "data" / "inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SELECTED PAGES TO INSPECT
# --------------------------------------------------

targets = {
    "kebo101": 2,
    "lebo101": 1
}


# --------------------------------------------------
# LOAD OFFICIAL PAGE REGISTRY
# --------------------------------------------------

if not REGISTRY.exists():
    raise FileNotFoundError(f"Page registry not found: {REGISTRY}")

pages = [
    json.loads(line)
    for line in REGISTRY.read_text(encoding="utf-8").splitlines()
    if line.strip()
]


# --------------------------------------------------
# LOAD OFFICIAL MANIFEST
# --------------------------------------------------

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(
        f"Official manifest not found: {MANIFEST_PATH}"
    )

manifest = json.loads(
    MANIFEST_PATH.read_text(encoding="utf-8")
)

if not isinstance(manifest, dict) or "documents" not in manifest:
    raise ValueError("Invalid manifest structure.")

rows = manifest["documents"]

documents = {
    item["document_id"]: item
    for item in rows
}


# --------------------------------------------------
# INSPECT SELECTED PDF PAGES
# --------------------------------------------------

for document_id, page_number in targets.items():

    print("\n" + "=" * 60)
    print("INSPECTING DOCUMENT:", document_id)
    print("PHYSICAL PAGE:", page_number)
    print("=" * 60)

    # Find the canonical page record.

    record = next(
        (
            p for p in pages
            if p.get("document_id") == document_id
            and p.get("physical_page_number") == page_number
        ),
        None
    )

    if record is None:
        print(f"Page not found in registry: {document_id}")
        continue

    print("Page ID:", record["page_id"])

    # Find document metadata in official manifest.

    matching = documents.get(document_id)

    if matching is None:
        print("Document metadata not found in manifest.")
        continue

    # Resolve the original PDF using its official relative path.

    pdf_path = ROOT / matching["relative_path"]

    if not pdf_path.exists():
        print("PDF not found:", pdf_path)
        continue

    # Open original PDF and inspect physical page.

    try:
        with pymupdf.open(pdf_path) as pdf:

            if page_number < 1 or page_number > len(pdf):
                print(
                    f"Invalid page number. "
                    f"PDF contains {len(pdf)} pages."
                )
                continue

            page = pdf[page_number - 1]

            extracted_text = page.get_text("text")

            print("\nSource PDF:", matching["pdf_filename"])
            print("Class:", matching["class"])
            print("Chapter:", matching["chapter_title"])
            print("Physical pages:", len(pdf))

            print("\nExtracted text:")
            print("-" * 60)
            print(extracted_text)
            print("-" * 60)

            print("Extracted characters:", len(extracted_text.strip()))

            # Save original page as an image for visual inspection.

            image_path = (
                OUTPUT_DIR / f"inspection_{document_id}_P{page_number:04d}.png"
            )

            page.get_pixmap(
                matrix=pymupdf.Matrix(1.5, 1.5)
            ).save(image_path)

            print("\nSaved image:", image_path)

    except Exception as exc:
        print(f"Error inspecting {document_id}: {exc}")

print("\n" + "=" * 60)
print("PAGE INSPECTION COMPLETE")
print("=" * 60)
