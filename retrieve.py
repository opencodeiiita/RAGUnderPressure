"""CLI entry point for Task 04 TF-IDF Librarian search."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.rag_under_pressure.retrieval.schema import load_jsonl  # noqa: E402
from src.rag_under_pressure.retrieval.tfidf import (  # noqa: E402
    TfidfLibrarian,
    write_results_jsonl,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search NCERT Biology passages using TF-IDF and cosine similarity."
    )
    parser.add_argument(
        "--passages",
        type=Path,
        required=True,
        help="Path to UTF-8 JSONL passages file.",
    )
    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument(
        "--questions",
        type=Path,
        help="Path to UTF-8 JSONL questions file (`question_id`, `question`).",
    )
    query_group.add_argument(
        "--query",
        type=str,
        help="Single ad-hoc question string to search.",
    )
    parser.add_argument(
        "--question-id",
        type=str,
        default="adhoc-001",
        help="Question ID used when --query is provided (default: adhoc-001).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Maximum number of passages to return per question (default: 3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write validator-compatible UTF-8 JSONL results.",
    )
    parser.add_argument(
        "--preview-chars",
        type=int,
        default=140,
        help="Maximum characters for terminal passage preview (default: 140).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.k < 1:
        print(f"ERROR: --k must be >= 1, got {args.k}", file=sys.stderr)
        return 1

    raw_passages = load_jsonl(args.passages)
    librarian = TfidfLibrarian.from_passages(raw_passages)
    print(f"Indexed passages: {librarian.passage_count} (K={args.k})")

    if args.questions is not None:
        raw_questions = load_jsonl(args.questions)
        queries = [(q["question_id"], q["question"]) for q in raw_questions]
    else:
        queries = [(args.question_id, args.query)]

    all_results = []
    for question_id, question_text in queries:
        hits = librarian.search(question_text, k=args.k, preview_chars=args.preview_chars)
        all_results.append((question_id, hits))

        print(f"\n[{question_id}] {question_text}")
        if not hits:
            print("  (no matches -> [])")
            continue
        for hit in hits:
            pages_str = ", ".join(hit.source_page_ids)
            print(
                f"  #{hit.rank} | score={hit.score:.4f} | passage_id={hit.passage_id} "
                f"| doc={hit.document_id} | pages=[{pages_str}]"
            )
            print(f"      preview: {hit.preview}")

    if args.output is not None:
        written = write_results_jsonl(all_results, args.output)
        print(f"\nWrote {written} ranked result(s) to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
