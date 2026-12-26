"""Reproducible Task 05 end-to-end extraction, lexical ranking, validation, and evaluation pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..evaluation.recall import evaluate_recall, validate_benchmark
from ..extraction.pdf import ExtractionError, extract_documents
from .bm25 import Bm25Librarian
from .normalization import atomic_write_text, load_jsonl_strict, load_questions_strict
from .schema import load_official_metadata, validate_passages, validate_rankings
from .tfidf import TfidfLibrarian


@dataclass(frozen=True, slots=True)
class PipelineTimings:
    """Wall-clock stage timings measured with time.perf_counter()."""

    extraction_s: float
    indexing_s: float
    retrieval_s: float
    validation_s: float
    evaluation_s: float

    @property
    def total_s(self) -> float:
        return (
            self.extraction_s
            + self.indexing_s
            + self.retrieval_s
            + self.validation_s
            + self.evaluation_s
        )


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    """Structured summary returned by run_task05_pipeline."""

    passages_count: int
    questions_count: int
    valid_rankings_count: int
    answerable_questions: int
    unanswerable_excluded: int
    missing_results: int
    overall_page_recall: dict[str, float]
    timings: PipelineTimings
    passages_path: Path
    results_path: Path
    report_path: Path


def resolve_dataset_root(dataset_root: Path) -> Path:
    """Resolve NCERT_RAG_DATA, supporting both direct and single-nested folder layouts."""
    root = Path(dataset_root)
    if (root / "Class_11").is_dir() and (root / "Class_12").is_dir():
        return root
    nested = root / root.name
    if (nested / "Class_11").is_dir() and (nested / "Class_12").is_dir():
        return nested
    raise FileNotFoundError(
        f"NCERT dataset not found at {root} (expected Class_11 and Class_12 directories)."
    )


def extract_corpus_safe(
    dataset_root: Path,
    manifest_path: Path,
    pages_path: Path,
    passages_output: Path,
    *,
    timeout_seconds: float = 300.0,
) -> tuple[int, float]:
    """Extract all NCERT PDFs with bounded runtime and atomic output replacement."""
    if timeout_seconds <= 0:
        raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}.")

    t0 = time.perf_counter()
    resolved_root = resolve_dataset_root(dataset_root)
    result = extract_documents(resolved_root, manifest_path, pages_path)
    elapsed = time.perf_counter() - t0
    if elapsed > timeout_seconds:
        raise TimeoutError(
            f"Extraction exceeded timeout ({elapsed:.2f}s > {timeout_seconds:.2f}s); "
            "existing output was left untouched."
        )
    if not result.passages:
        raise ExtractionError("Extraction produced zero passages; aborting without overwriting output.")

    lines = [json.dumps(p, ensure_ascii=False) for p in result.passages]
    atomic_write_text(passages_output, "\n".join(lines) + "\n")
    return len(result.passages), elapsed


def run_retrieval_only(
    passages_path: Path,
    questions_path: Path,
    results_output: Path,
    *,
    method: str = "bm25",
    k: int = 10,
    chunk_chars: int = 0,
    overlap_chars: int = 0,
) -> tuple[int, int, float, float]:
    """Rank all questions using ONLY question text and passage text (zero qrels/metadata access)."""
    raw_passages = load_jsonl_strict(passages_path, allow_empty=False)
    queries = load_questions_strict(questions_path)

    t_idx0 = time.perf_counter()
    if method == "bm25":
        librarian = Bm25Librarian.from_passages(
            raw_passages, chunk_chars=chunk_chars, overlap_chars=overlap_chars
        )
    elif method == "tfidf":
        librarian = TfidfLibrarian.from_passages(raw_passages)
    else:
        raise ValueError(f"Unsupported retrieval method: {method!r}")
    indexing_s = time.perf_counter() - t_idx0

    t_ret0 = time.perf_counter()
    result_lines: list[str] = []
    for question_id, question_text in queries:
        hits = librarian.search(question_text, k=k)
        record = {
            "question_id": question_id,
            "passage_ids": [hit.passage_id for hit in hits],
        }
        result_lines.append(json.dumps(record, ensure_ascii=False))
    retrieval_s = time.perf_counter() - t_ret0

    atomic_write_text(results_output, "\n".join(result_lines) + "\n")
    return librarian.passage_count, len(queries), indexing_s, retrieval_s


def run_task05_pipeline(
    *,
    dataset_root: Path,
    manifest_path: Path,
    pages_path: Path,
    questions_path: Path,
    qrels_path: Path,
    passages_output: Path,
    results_output: Path,
    report_output: Path,
    benchmark_version: str = "text-v1",
    method: str = "bm25",
    k: int = 10,
    chunk_chars: int = 0,
    overlap_chars: int = 0,
    timeout_seconds: float = 300.0,
    skip_extract: bool = False,
) -> PipelineSummary:
    """Execute the complete Task 05 pipeline with official validation and evaluation."""
    if skip_extract:
        extraction_s = 0.0
    else:
        _, extraction_s = extract_corpus_safe(
            dataset_root,
            manifest_path,
            pages_path,
            passages_output,
            timeout_seconds=timeout_seconds,
        )

    passage_count, question_count, indexing_s, retrieval_s = run_retrieval_only(
        passages_output,
        questions_path,
        results_output,
        method=method,
        k=k,
        chunk_chars=chunk_chars,
        overlap_chars=overlap_chars,
    )

    t_val0 = time.perf_counter()
    documents, pages = load_official_metadata(manifest_path, pages_path)
    passages_by_id = validate_passages(load_jsonl_strict(passages_output), documents, pages)
    rankings = validate_rankings(load_jsonl_strict(results_output), passages_by_id)
    validation_s = time.perf_counter() - t_val0

    t_eval0 = time.perf_counter()
    questions = load_jsonl_strict(questions_path)
    qrels = validate_benchmark(questions, load_jsonl_strict(qrels_path), pages)
    report = evaluate_recall(
        questions,
        qrels,
        passages_by_id,
        rankings,
        ks=(1, 3, 5, 10),
        benchmark_version=benchmark_version,
    )
    atomic_write_text(report_output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    evaluation_s = time.perf_counter() - t_eval0

    return PipelineSummary(
        passages_count=passage_count,
        questions_count=question_count,
        valid_rankings_count=len(rankings),
        answerable_questions=report["answerable_questions"],
        unanswerable_excluded=report["unanswerable_questions_excluded"],
        missing_results=report["missing_retrieval_results"],
        overall_page_recall=report["overall_page_recall"],
        timings=PipelineTimings(
            extraction_s=extraction_s,
            indexing_s=indexing_s,
            retrieval_s=retrieval_s,
            validation_s=validation_s,
            evaluation_s=evaluation_s,
        ),
        passages_path=Path(passages_output),
        results_path=Path(results_output),
        report_path=Path(report_output),
    )
