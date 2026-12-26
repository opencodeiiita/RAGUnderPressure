"""Run the reproducible Task 05 NCERT Biology retrieval and evaluation pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_under_pressure.retrieval.pipeline import run_task05_pipeline  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "NCERT_RAG_DATA")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.json")
    parser.add_argument("--pages", type=Path, default=ROOT / "data" / "pages.jsonl")
    parser.add_argument("--questions", type=Path, default=ROOT / "benchmarks" / "text" / "v1" / "questions.jsonl")
    parser.add_argument("--qrels", type=Path, default=ROOT / "benchmarks" / "text" / "v1" / "qrels.jsonl")
    parser.add_argument("--passages-output", type=Path, default=ROOT / "generated" / "task05-passages.jsonl")
    parser.add_argument("--results-output", type=Path, default=ROOT / "generated" / "task05-results.jsonl")
    parser.add_argument("--report-output", type=Path, default=ROOT / "generated" / "task05-report.json")
    parser.add_argument("--benchmark-version", type=str, default="text-v1")
    parser.add_argument("--method", choices=("bm25", "tfidf"), default="bm25")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--chunk-chars", type=int, default=0)
    parser.add_argument("--overlap-chars", type=int, default=0)
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--skip-extract", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_task05_pipeline(
        dataset_root=args.dataset_root,
        manifest_path=args.manifest,
        pages_path=args.pages,
        questions_path=args.questions,
        qrels_path=args.qrels,
        passages_output=args.passages_output,
        results_output=args.results_output,
        report_output=args.report_output,
        benchmark_version=args.benchmark_version,
        method=args.method,
        k=args.k,
        chunk_chars=args.chunk_chars,
        overlap_chars=args.overlap_chars,
        timeout_seconds=args.timeout_seconds,
        skip_extract=args.skip_extract,
    )

    print(f"Passages indexed: {summary.passages_count}")
    print(f"Questions ranked: {summary.questions_count} (valid={summary.valid_rankings_count})")
    print(f"Answerable evaluated: {summary.answerable_questions}")
    print(f"Unanswerable excluded: {summary.unanswerable_excluded}")
    print(f"Missing retrieval results: {summary.missing_results}")
    for cutoff, score in summary.overall_page_recall.items():
        print(f"Page Recall@{cutoff}: {score:.4f}")
    t = summary.timings
    print(
        f"Timings: extract={t.extraction_s:.3f}s, index={t.indexing_s:.3f}s, "
        f"retrieve={t.retrieval_s:.3f}s, validate={t.validation_s:.3f}s, "
        f"eval={t.evaluation_s:.3f}s, total={t.total_s:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
