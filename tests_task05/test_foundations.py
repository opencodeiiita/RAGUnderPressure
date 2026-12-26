"""Unit tests for Task 05 text normalization, passage preparation, and strict I/O."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_under_pressure.retrieval.normalization import (  # noqa: E402
    atomic_write_text,
    load_jsonl_strict,
    load_questions_strict,
    normalize_text,
    prepare_passages,
    tokenize_lexical,
)


def test_unicode_normalization_and_biological_terms() -> None:
    raw = "Photosynthesis   produces\nO₂  and  CO₂;  chlorophyll-\na absorbs 1.5×10⁻⁶ m."
    norm = normalize_text(raw)
    assert "chlorophylla" in norm
    assert "O2" in norm
    assert "CO2" in norm
    tokens = tokenize_lexical("ATP, NADPH, O2, CO2, and 1.5e-6 in mitochondria!")
    assert "atp" in tokens
    assert "nadph" in tokens
    assert "o2" in tokens
    assert "co2" in tokens
    assert "1.5e-6" in tokens
    assert "mitochondria" in tokens
    assert "and" not in tokens


def test_punctuation_and_stopword_only_queries_tokenize_empty() -> None:
    assert tokenize_lexical("!!! ??? --- ...") == []
    assert tokenize_lexical("the and of in to with for") == []


def test_prepare_passages_with_chunking_preserves_page_ids() -> None:
    raw = [
        {
            "passage_id": "p-1",
            "document_id": "kebo111",
            "text": " ".join([f"chloroplast{i}" for i in range(40)]),
            "source_page_ids": [
                "ncert-bio-v1-C11-BIO-CH11-kebo111-P0001",
                "ncert-bio-v1-C11-BIO-CH11-kebo111-P0002",
            ],
        }
    ]
    chunks = prepare_passages(raw, chunk_chars=120, overlap_chars=30)
    assert len(chunks) > 1
    assert len({c.passage_id for c in chunks}) == len(chunks)
    for chunk in chunks:
        assert chunk.document_id == "kebo111"
        assert chunk.source_page_ids == (
            "ncert-bio-v1-C11-BIO-CH11-kebo111-P0001",
            "ncert-bio-v1-C11-BIO-CH11-kebo111-P0002",
        )


def test_prepare_passages_rejects_duplicate_and_missing_fields() -> None:
    with pytest.raises(ValueError, match="Duplicate passage_id"):
        prepare_passages(
            [
                {
                    "passage_id": "dup-1",
                    "document_id": "kebo101",
                    "text": "First",
                    "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
                },
                {
                    "passage_id": "dup-1",
                    "document_id": "kebo101",
                    "text": "Second",
                    "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0002"],
                },
            ]
        )
    with pytest.raises(ValueError, match="empty or invalid text"):
        prepare_passages(
            [
                {
                    "passage_id": "p-empty",
                    "document_id": "kebo101",
                    "text": "   ",
                    "source_page_ids": ["ncert-bio-v1-C11-BIO-CH01-kebo101-P0001"],
                }
            ]
        )


def test_strict_loaders_handle_missing_empty_malformed_and_utf8(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_jsonl_strict(tmp_path / "missing.jsonl")

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_jsonl_strict(empty_file)

    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(ValueError, match="Invalid UTF-8"):
        load_jsonl_strict(bad_utf8)

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text('{"question_id":"q1"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_jsonl_strict(malformed)


def test_load_questions_strict_rejects_duplicates_and_missing_text(tmp_path: Path) -> None:
    dup_q = tmp_path / "dup_q.jsonl"
    dup_q.write_text(
        '{"question_id":"q1","question":"First?"}\n{"question_id":"q1","question":"Second?"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate question_id"):
        load_questions_strict(dup_q)

    no_text = tmp_path / "no_text.jsonl"
    no_text.write_text('{"question_id":"q1","question":"  "}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing or empty question text"):
        load_questions_strict(no_text)


def test_atomic_write_text_creates_parent_and_preserves_on_error(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "nested" / "out.jsonl"
    atomic_write_text(target, "valid-original\n")
    assert target.read_text(encoding="utf-8") == "valid-original\n"

    def fail_replace(src, dst):
        raise OSError("simulated disk error")

    monkeypatch.setattr("os.replace", fail_replace)
    with pytest.raises(OSError, match="simulated disk error"):
        atomic_write_text(target, "corrupted-new\n")

    assert target.read_text(encoding="utf-8") == "valid-original\n"
    leftover_tmps = list(target.parent.glob("*.tmp"))
    assert leftover_tmps == []
