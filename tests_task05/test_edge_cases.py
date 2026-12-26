"""Additional reviewer-level edge-case tests for Task 05 reliability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_under_pressure.evaluation.recall import evaluate_recall, validate_benchmark  # noqa: E402
from src.rag_under_pressure.retrieval.bm25 import Bm25Librarian  # noqa: E402
from src.rag_under_pressure.retrieval.pipeline import run_retrieval_only  # noqa: E402
from src.rag_under_pressure.retrieval.schema import (  # noqa: E402
    ContractError,
    load_official_metadata,
    validate_rankings,
)


def test_mixed_case_and_tf_saturation() -> None:
    passages = [
        {
            "passage_id": "p-spam",
            "document_id": "kebo101",
            "text": " ".join(["ATP"] * 25),
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
        },
        {
            "passage_id": "p-both",
            "document_id": "kebo101",
            "text": "ATP synthase produces ATP in mitochondria",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0002"],
        },
    ]
    lib = Bm25Librarian.from_passages(passages)
    hits = lib.search("atp MITOCHONDRIA", k=2)
    assert hits[0].passage_id == "p-both"


def test_validator_rejects_duplicate_passage_id_in_ranking() -> None:
    documents, pages = load_official_metadata(ROOT / "data" / "manifest.json", ROOT / "data" / "pages.jsonl")
    passages_by_id = {
        "p1": {
            "passage_id": "p1",
            "document_id": "kebo101",
            "text": "sample",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
        }
    }
    assert "kebo101" in documents and pages
    with pytest.raises(ContractError, match="repeats passage_id"):
        validate_rankings([{"question_id": "q1", "passage_ids": ["p1", "p1"]}], passages_by_id)


def test_evaluator_counts_missing_ranking_and_zero_scores() -> None:
    _, pages = load_official_metadata(ROOT / "data" / "manifest.json", ROOT / "data" / "pages.jsonl")
    questions = [
        {"question_id": "q1", "question": "First?"},
        {"question_id": "q2", "question": "Second?"},
    ]
    qrels_list = [
        {"question_id": "q1", "answerable": True, "relevant_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"]},
        {"question_id": "q2", "answerable": True, "relevant_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0002"]},
    ]
    qrels = validate_benchmark(questions, qrels_list, pages)
    passages = {
        "p1": {
            "passage_id": "p1",
            "document_id": "kebo101",
            "text": "sample",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
        }
    }
    # Omit q2 ranking completely -> missing_retrieval_results == 1.
    rankings = [{"question_id": "q1", "passage_ids": ["p1"]}]
    report = evaluate_recall(questions, qrels, passages, rankings, ks=(1, 10), benchmark_version="test-v1")
    assert report["missing_retrieval_results"] == 1
    assert report["overall_page_recall"]["1"] == pytest.approx(0.5)


def test_windows_relative_and_absolute_paths_and_existing_output_overwrite(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(ROOT)
    out = tmp_path / "existing.jsonl"
    out.write_text("stale-content\n", encoding="utf-8")

    # Mix relative input paths with absolute output path.
    p_count, q_count, _, _ = run_retrieval_only(
        Path("examples/evaluation/passages.jsonl"),
        Path("examples/evaluation/questions.jsonl"),
        out.resolve(),
        method="bm25",
        k=10,
    )
    assert p_count == 4
    assert q_count == 5
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    parsed = [json.loads(line) for line in lines]
    assert all(set(row.keys()) == {"question_id", "passage_ids"} for row in parsed)
