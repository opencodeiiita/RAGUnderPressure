import json
from pathlib import Path

from rag_under_pressure.extraction.improvements import (
    correct_misdecoded_arrows,
    remove_repeated_page_furniture,
)


BASELINE = Path("generated/task-03-baseline.jsonl")
IMPROVED = Path("generated/task-03-improved.jsonl")


def main():
    with BASELINE.open("r", encoding="utf-8") as file:
        passages = [json.loads(line) for line in file]

    cleaned_texts = remove_repeated_page_furniture(
        [passage["text"] for passage in passages]
    )
    cleaned_texts = [
    correct_misdecoded_arrows(text) for text in cleaned_texts
]

    for passage, cleaned_text in zip(passages, cleaned_texts):
        passage["text"] = cleaned_text

    with IMPROVED.open("w", encoding="utf-8") as file:
        for passage in passages:
            file.write(json.dumps(passage, ensure_ascii=False) + "\n")

    print(f"Original passages: {len(passages)}")
    print(f"Improved output saved to: {IMPROVED}")


if __name__ == "__main__":
    main()