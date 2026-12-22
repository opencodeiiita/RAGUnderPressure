
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "ncert_pages.jsonl"

with DATA_FILE.open(encoding="utf-8") as file:
    pages = [json.loads(line) for line in file if line.strip()]

texts = [page.get("text", "") for page in pages]

# Basic quality checks
empty = sum(not text.strip() for text in texts)
short = [p for p in pages if len(p.get("text", "").strip()) < 250]

# Encoding issues
mojibake_markers = ["â€™", "â€“", "â€œ", "â€", "Ã"]
encoding_issues = [
    (p, marker)
    for p in pages
    for marker in mojibake_markers
    if marker in p.get("text", "")
]

# Duplicate extracted pages
counts = Counter(text.strip() for text in texts if text.strip())
duplicates = {text: count for text, count in counts.items() if count > 1}

print("\n===== EXTRACTION QUALITY AUDIT =====")
print(f"Total pages: {len(pages)}")
print(f"Empty pages: {empty}")
print(f"Short pages (<250 chars): {len(short)}")
print(f"Pages with encoding issues: {len(set(id(p) for p, _ in encoding_issues))}")
print(f"Duplicate text groups: {len(duplicates)}")


print("\n===== SHORT PAGE DETAILS =====")

for page in short:
    print(f"\nChapter: {page.get('chapter_name')}")
    print(f"Class: {page.get('class')}")
    print(f"Page: {page.get('page_number')}")
    print(f"Source PDF: {page.get('source_pdf')}")
    print(f"Extracted text: {page.get('text', '')!r}")
    print("-" * 60)

print("\n===== ENCODING ISSUES =====")
for page, marker in encoding_issues[:15]:
    print(f"{page.get('chapter_name')} | Page {page.get('page_number')} | {marker}")

print("\n===== DUPLICATE TEXT =====")
for text, count in list(duplicates.items())[:10]:
    print(f"{count} occurrences | {text[:100]!r}")

print("\n===== AUDIT COMPLETE =====")
