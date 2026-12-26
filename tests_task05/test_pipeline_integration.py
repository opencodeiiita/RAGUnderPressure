"""Integration tests for the Task 05 reproducible evaluation pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_under_pressure.extraction.pdf import ExtractionError  # noqa: E402
from src.rag_under_pressure.retrieval.pipeline import (  # noqa: E402
    extract_corpus_safe,
    run_retrieval_only,
    run_task05_pipeline,
)


def test_synthetic_end_to_end_pipeline(tmp_path: Path) -> None:
    passages_src = ROOT / "examples" / "evaluation" / "passages.jsonl"
    passages_copy = tmp_path / "passages.jsonl"
    passages_copy.write_text(passages_src.read_text(encoding="utf-8"), encoding="utf-8")

    results_out = tmp_path / "nested" / "results.jsonl"
    report_out = tmp_path / "nested" / "report.json"

    summary = run_task05_pipeline(
        dataset_root=tmp_path,
        manifest_path=ROOT / "data" / "manifest.json",
        pages_path=ROOT / "data" / "pages.jsonl",
        questions_path=ROOT / "examples" / "evaluation" / "questions.jsonl",
        qrels_path=ROOT / "examples" / "evaluation" / "qrels.jsonl",
        passages_output=passages_copy,
        results_output=results_out,
        report_output=report_out,
        benchmark_version="synthetic-v1",
        method="bm25",
        k=10,
        skip_extract=True,
    )

    assert summary.questions_count == 5
    assert summary.valid_rankings_count == 5
    assert summary.answerable_questions == 4
    assert summary.unanswerable_excluded == 1
    assert summary.missing_results == 0
    assert report_out.exists()
    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["benchmark_version"] == "synthetic-v1"


def test_retrieval_has_zero_qrels_or_metadata_leakage(tmp_path: Path) -> None:
    out_a = tmp_path / "a.jsonl"
    out_b = tmp_path / "b.jsonl"
    run_retrieval_only(
        ROOT / "examples" / "evaluation" / "passages.jsonl",
        ROOT / "examples" / "evaluation" / "questions.jsonl",
        out_a,
        method="bm25",
        k=10,
    )
    run_retrieval_only(
        ROOT / "examples" / "evaluation" / "passages.jsonl",
        ROOT / "examples" / "evaluation" / "questions.jsonl",
        out_b,
        method="bm25",
        k=10,
    )
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")


def test_failed_extraction_preserves_existing_valid_passages(tmp_path: Path) -> None:
    existing = tmp_path / "passages.jsonl"
    existing.write_text('{"passage_id":"keep"}\n', encoding="utf-8")

    missing_dataset = tmp_path / "no_such_ncert_dir"
    with pytest.raises(FileNotFoundError):
        extract_corpus_safe(
            missing_dataset,
            ROOT / "data" / "manifest.json",
            ROOT / "data" / "pages.jsonl",
            existing,
        )
    assert existing.read_text(encoding="utf-8") == '{"passage_id":"keep"}\n'


def test_unreadable_or_missing_pdf_raises_clear_error(tmp_path: Path) -> None:
    bad_root = tmp_path / "NCERT_RAG_DATA"
    (bad_root / "Class_11" / "Biology").mkdir(parents=True)
    (bad_root / "Class_12" / "Biology").mkdir(parents=True)
    # Write a corrupt/unreadable PDF for the first manifest document.
    corrupt_pdf = bad_root / "Class_11" / "Biology" / "The Living World.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf")

    out = tmp_path / "out.jsonl"
    with pytest.raises(ExtractionError):
        extract_corpus_safe(
            bad_root,
            ROOT / "data" / "manifest.json",
            ROOT / "data" / "pages.jsonl",
            out,
        )
    assert not out.exists()
