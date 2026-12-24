"""Automated tests for Task 04 TF-IDF Librarian retrieval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieve import main as cli_main  # noqa: E402
from src.rag_under_pressure.retrieval.schema import load_jsonl  # noqa: E402
from src.rag_under_pressure.retrieval.tfidf import (  # noqa: E402
    TfidfLibrarian,
    write_results_jsonl,
)


def _sample_passages() -> list[dict]:
    return [
        {
            "passage_id": "p-002",
            "document_id": "kebo108",
            "text": "Chlorophyll absorbs light energy during photosynthesis in chloroplasts.",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH08-kebo108-P0005"],
        },
        {
            "passage_id": "p-001",
            "document_id": "kebo108",
            "text": "Mitochondria are the sites of aerobic respiration and produce ATP.",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH08-kebo108-P0004"],
        },
        {
            "passage_id": "p-003",
            "document_id": "kebo111",
            "text": "Photosynthesis converts solar energy into chemical energy using chlorophyll.",
            "source_page_ids": [
                "ncert-bio-v1-C11-BIO-CH11-kebo111-P0001",
                "ncert-bio-v1-C11-BIO-CH11-kebo111-P0002",
            ],
        },
    ]


def test_index_construction_and_valid_question() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    assert librarian.passage_count == 3
    hits = librarian.search("function of mitochondria and ATP", k=2)
    assert len(hits) == 1
    assert hits[0].passage_id == "p-001"
    assert hits[0].score > 0.0


def test_top_k_and_descending_scores() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    hits = librarian.search("chlorophyll photosynthesis energy", k=2)
    assert len(hits) == 2
    assert hits[0].rank == 1
    assert hits[1].rank == 2
    assert hits[0].score >= hits[1].score > 0.0


def test_deterministic_tie_breaking_by_passage_id() -> None:
    tied = [
        {
            "passage_id": "p-zebra",
            "document_id": "kebo101",
            "text": "Unique identical biology token xylophyte.",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
        },
        {
            "passage_id": "p-alpha",
            "document_id": "kebo101",
            "text": "Unique identical biology token xylophyte.",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0002"],
        },
    ]
    librarian = TfidfLibrarian.from_passages(tied)
    hits = librarian.search("xylophyte", k=2)
    assert [h.passage_id for h in hits] == ["p-alpha", "p-zebra"]
    assert hits[0].score == pytest.approx(hits[1].score)


def test_preserves_metadata_and_distinct_passages() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    hits = librarian.search("chlorophyll photosynthesis", k=3)
    ids = [h.passage_id for h in hits]
    assert len(ids) == len(set(ids))
    by_id = {h.passage_id: h for h in hits}
    assert by_id["p-003"].document_id == "kebo111"
    assert by_id["p-003"].source_page_ids == (
        "ncert-bio-v1-C11-BIO-CH11-kebo111-P0001",
        "ncert-bio-v1-C11-BIO-CH11-kebo111-P0002",
    )


def test_k_larger_than_matching_passages() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    hits = librarian.search("mitochondria", k=10)
    assert len(hits) == 1
    assert hits[0].passage_id == "p-001"


def test_empty_question_returns_empty_list() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    assert librarian.search("", k=3) == []
    assert librarian.search("   \n\t ", k=3) == []


def test_empty_corpus_returns_empty_list() -> None:
    librarian = TfidfLibrarian.from_passages([])
    assert librarian.passage_count == 0
    assert librarian.search("mitochondria", k=3) == []


def test_out_of_vocabulary_and_zero_similarity_returns_empty_list() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    assert librarian.search("quasarflurbish nonexistenttoken", k=3) == []


def test_invalid_k_raises_value_error() -> None:
    librarian = TfidfLibrarian.from_passages(_sample_passages())
    for bad_k in (0, -1, True):
        with pytest.raises(ValueError):
            librarian.search("mitochondria", k=bad_k)


def test_invalid_or_duplicate_passage_rejected() -> None:
    with pytest.raises(ValueError):
        TfidfLibrarian.from_passages(
            [
                {
                    "passage_id": "dup",
                    "document_id": "kebo101",
                    "text": "First passage.",
                    "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
                },
                {
                    "passage_id": "dup",
                    "document_id": "kebo101",
                    "text": "Second passage.",
                    "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0002"],
                },
            ]
        )


def test_jsonl_serialization_and_cli_practice_set(tmp_path: Path) -> None:
    output_path = tmp_path / "practice-results.jsonl"
    rc = cli_main(
        [
            "--passages",
            str(ROOT / "examples" / "retrieval" / "passages-valid.jsonl"),
            "--questions",
            str(ROOT / "examples" / "retrieval" / "queries.jsonl"),
            "--k",
            "1",
            "--output",
            str(output_path),
        ]
    )
    assert rc == 0
    rows = load_jsonl(output_path)
    assert len(rows) == 2
    assert rows[0] == {"question_id": "dev-001", "passage_ids": ["sample-001"]}
    assert set(rows[1].keys()) == {"question_id", "passage_ids"}


def test_write_results_jsonl_empty_hits(tmp_path: Path) -> None:
    out = tmp_path / "empty.jsonl"
    written = write_results_jsonl([("q-nomatch", [])], out)
    assert written == 1
    parsed = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert parsed == [{"question_id": "q-nomatch", "passage_ids": []}]


def test_repeated_runs_are_deterministic() -> None:
    passages = _sample_passages()
    run_one = TfidfLibrarian.from_passages(passages).search("chlorophyll energy", k=3)
    run_two = TfidfLibrarian.from_passages(passages).search("chlorophyll energy", k=3)
    assert run_one == run_two
