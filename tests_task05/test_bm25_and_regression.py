"""Tests for Bm25Librarian and Task 04 TfidfLibrarian regression."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from retrieve import main as cli_main  # noqa: E402
from src.rag_under_pressure.retrieval.bm25 import Bm25Librarian  # noqa: E402
from src.rag_under_pressure.retrieval.schema import load_jsonl  # noqa: E402
from src.rag_under_pressure.retrieval.tfidf import TfidfLibrarian  # noqa: E402


def _corpus() -> list[dict]:
    return [
        {
            "passage_id": "p-long",
            "document_id": "kebo111",
            "text": "photosynthesis " + " ".join(["filler"] * 60),
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH11-kebo111-P0001"],
        },
        {
            "passage_id": "p-short",
            "document_id": "kebo111",
            "text": "photosynthesis in chloroplasts",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH11-kebo111-P0002"],
        },
        {
            "passage_id": "p-phrase",
            "document_id": "kebo111",
            "text": "actin myosin cross bridge formation during muscle contraction",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH11-kebo111-P0003"],
        },
        {
            "passage_id": "p-scattered",
            "document_id": "kebo111",
            "text": "actin filaments are separate from myosin heads in another bridge",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH11-kebo111-P0004"],
        },
    ]


def test_bm25_length_normalization_prefers_concise_match() -> None:
    librarian = Bm25Librarian.from_passages(_corpus())
    hits = librarian.search("photosynthesis", k=2)
    assert [h.passage_id for h in hits] == ["p-short", "p-long"]


def test_bm25_exact_phrase_boosts_adjacent_terms() -> None:
    librarian = Bm25Librarian.from_passages(_corpus())
    hits = librarian.search("actin myosin cross bridge", k=2)
    assert hits[0].passage_id == "p-phrase"


def test_bm25_repeated_query_terms_and_deterministic_ties() -> None:
    tied = [
        {
            "passage_id": "b-pass",
            "document_id": "kebo101",
            "text": "mitochondria aerobic respiration",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
        },
        {
            "passage_id": "a-pass",
            "document_id": "kebo101",
            "text": "mitochondria aerobic respiration",
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0002"],
        },
    ]
    librarian = Bm25Librarian.from_passages(tied)
    hits = librarian.search("mitochondria mitochondria", k=2)
    assert [h.passage_id for h in hits] == ["a-pass", "b-pass"]
    assert hits[0].score == pytest.approx(hits[1].score)


def test_bm25_caps_at_k_and_returns_empty_on_no_match() -> None:
    many = [
        {
            "passage_id": f"p-{i:02d}",
            "document_id": "kebo101",
            "text": f"biology enzyme catalysis sample {i}",
            "source_page_ids": [f"ncert-bio-v1-C11-BIO-CH01-kebo101-P{i + 1:04d}"],
        }
        for i in range(15)
    ]
    librarian = Bm25Librarian.from_passages(many)
    hits = librarian.search("enzyme catalysis", k=10)
    assert len(hits) == 10
    assert len({h.passage_id for h in hits}) == 10
    assert librarian.search("nonexistentxyz", k=10) == []
    assert librarian.search("!!! ???", k=10) == []
    assert librarian.search("the and of", k=10) == []


def test_bm25_handles_very_long_passage_and_query() -> None:
    long_passage = [
        {
            "passage_id": "p-huge",
            "document_id": "kebo101",
            "text": " ".join(["chloroplast"] * 5000 + ["thylakoid"]),
            "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
        }
    ]
    librarian = Bm25Librarian.from_passages(long_passage)
    long_query = " ".join(["thylakoid"] * 500)
    hits = librarian.search(long_query, k=5)
    assert len(hits) == 1
    assert hits[0].passage_id == "p-huge"


def test_cli_bm25_and_tfidf_practice_regression(tmp_path: Path) -> None:
    bm25_out = tmp_path / "bm25.jsonl"
    tfidf_out = tmp_path / "tfidf.jsonl"
    passages = str(ROOT / "examples" / "retrieval" / "passages-valid.jsonl")
    queries = str(ROOT / "examples" / "retrieval" / "queries.jsonl")

    assert cli_main(["--passages", passages, "--questions", queries, "--method", "bm25", "--k", "1", "--output", str(bm25_out)]) == 0
    assert cli_main(["--passages", passages, "--questions", queries, "--method", "tfidf", "--k", "1", "--output", str(tfidf_out)]) == 0

    assert load_jsonl(bm25_out)[0] == {"question_id": "dev-001", "passage_ids": ["sample-001"]}
    assert load_jsonl(tfidf_out)[0] == {"question_id": "dev-001", "passage_ids": ["sample-001"]}


def test_tfidf_and_bm25_empty_corpus() -> None:
    assert TfidfLibrarian.from_passages([]).search("chlorophyll", k=10) == []
    assert Bm25Librarian.from_passages([]).search("chlorophyll", k=10) == []
