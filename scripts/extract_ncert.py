
import json
from pathlib import Path
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT.parent / "NCERT_RAG_DATA"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

MANIFEST_PATH = DATA_ROOT / "manifest.json"
OUTPUT_PATH = OUTPUT_DIR / "ncert_pages.jsonl"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
    manifest = json.load(f)

rows = manifest if isinstance(manifest, list) else list(manifest.values())

total_pages = 0
total_chars = 0
failed = []

with open(OUTPUT_PATH, "w", encoding="utf-8") as out:

    for item in rows:
        pdf_path = DATA_ROOT / f"Class_{item['class']}" / item["file_name"]

        if not pdf_path.exists():
            matches = list(DATA_ROOT.rglob(item["file_name"]))
            if not matches:
                failed.append(item["file_name"])
                continue
            pdf_path = matches[0]

        try:
            with pymupdf.open(pdf_path) as doc:

                for page_index, page in enumerate(doc):

                    text = page.get_text("text").strip()

                    record = {
                        "class": item["class"],
                        "subject": item["subject"],
                        "chapter_number": item["chapter_number"],
                        "chapter_name": item["chapter_name"],
                        "source_pdf": item["file_name"],
                        "source_url": item["source_url"],
                        "page_number": page_index + 1,
                        "text": text,
                        "char_count": len(text)
                    }

                    out.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

                    total_pages += 1
                    total_chars += len(text)

        except Exception as e:
            failed.append(f"{item['file_name']}: {e}")

print("\n========== EXTRACTION COMPLETE ==========")
print("PDFs in manifest:", len(rows))
print("Pages extracted:", total_pages)
print("Characters extracted:", f"{total_chars:,}")
print("Failed files:", len(failed))
print("Failures:", failed)
print("Output:", OUTPUT_PATH)
