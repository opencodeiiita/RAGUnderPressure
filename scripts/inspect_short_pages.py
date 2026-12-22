
import json

file_path = "data/processed/ncert_pages.jsonl"

with open(file_path, "r", encoding="utf-8") as file:
    pages = [json.loads(line) for line in file if line.strip()]

short_pages = sorted(
    pages,
    key=lambda page: len(page.get("text", ""))
)

print("\n===== 15 SHORTEST EXTRACTED PAGES =====\n")

for page in short_pages[:15]:
    text = page.get("text", "")

    print(f"Length: {len(text)}")
    print(f"Class: {page.get('class')}")
    print(f"Chapter: {page.get('chapter_name')}")
    print(f"Page: {page.get('page_number')}")
    print(f"Text: {text[:150]!r}")
    print("-" * 60)

