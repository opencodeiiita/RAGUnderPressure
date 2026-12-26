"""CLI entry point for Task 04/05 lexical Librarian search (BM25 or TF-IDF)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.rag_under_pressure.retrieval.bm25 import Bm25Librarian  # noqa: E402
from src.rag_under_pressure.retrieval.normalization import (  # noqa: E402
    atomic_write_text,
    load_jsonl_strict,
    load_questions_strict,
)
from src.rag_under_pressure.retrieval.tfidf import TfidfLibrarian  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Search NCERT Biology passages using lexical BM25 or TF-IDF."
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
        "--method",
        choices=("bm25", "tfidf"),
        default="bm25",
        help="Lexical retrieval method (default: bm25).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Maximum number of passages to return per question (default: 10).",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=0,
        help="Optional chunk size in characters for BM25 passage splitting (0 disables splitting).",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=0,
        help="Optional character overlap between chunks when --chunk-chars > 0.",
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

    t_index_start = time.perf_counter()
    raw_passages = load_jsonl_strict(args.passages, allow_empty=True)
    if args.method == "bm25":
        librarian = Bm25Librarian.from_passages(
            raw_passages,
            chunk_chars=args.chunk_chars,
            overlap_chars=args.overlap_chars,
        )
    else:
        librarian = TfidfLibrarian.from_passages(raw_passages)
    t_index_elapsed = time.perf_counter() - t_index_start

    print(
        f"Indexed passages: {librarian.passage_count} "
        f"(method={args.method}, K={args.k}, index_time={t_index_elapsed:.4f}s)"
    )

    if args.questions is not None:
        queries = load_questions_strict(args.questions)
    else:
        if not args.question_id.strip():
            print("ERROR: --question-id must be non-empty.", file=sys.stderr)
            return 1
        queries = [(args.question_id, args.query)]

    t_search_start = time.perf_counter()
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
    t_search_elapsed = time.perf_counter() - t_search_start
    print(f"\nSearch completed for {len(queries)} query/queries in {t_search_elapsed:.4f}s")

    if args.output is not None:
        lines = [
            json.dumps(
                {"question_id": qid, "passage_ids": [hit.passage_id for hit in hits]},
                ensure_ascii=False,
            )
            for qid, hits in all_results
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        atomic_write_text(args.output, payload)
        print(f"Wrote {len(lines)} ranked result(s) to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
