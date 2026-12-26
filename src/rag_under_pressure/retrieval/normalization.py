"""Text normalization, passage preparation, and atomic UTF-8 JSONL I/O utilities."""

from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .tfidf import PassageRecord


_DEHYPHENATE_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_WHITESPACE_RE = re.compile(r"\s+")
# Preserve biological tokens, numbers, and scientific notation (e.g. CO2, ATP, 1.5e-6, pH).
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)


def normalize_text(text: str) -> str:
    """Apply NFKC Unicode normalization, line-break dehyphenation, and whitespace collapse."""
    if not isinstance(text, str):
        raise ValueError(f"Expected string text, got {type(text).__name__}.")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _DEHYPHENATE_RE.sub(r"\1\2", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def tokenize_lexical(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize normalized text while preserving scientific and biological terms."""
    cleaned = normalize_text(text).lower()
    if not cleaned:
        return []
    tokens = _TOKEN_RE.findall(cleaned)
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in ENGLISH_STOP_WORDS]
    return tokens


def _split_text_windows(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    """Split text on word boundaries into overlapping windows of at most chunk_chars."""
    if chunk_chars <= 0 or len(text) <= chunk_chars:
        return [text]
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be >= 0 and < chunk_chars.")

    words = text.split(" ")
    chunks: list[str] = []
    start_idx = 0
    while start_idx < len(words):
        current: list[str] = []
        current_len = 0
        idx = start_idx
        while idx < len(words):
            word = words[idx]
            added = len(word) + (1 if current else 0)
            if current and current_len + added > chunk_chars:
                break
            current.append(word)
            current_len += added
            idx += 1

        chunks.append(" ".join(current))
        if idx >= len(words):
            break

        # Step backward from idx to retain roughly overlap_chars of context.
        if overlap_chars == 0:
            start_idx = idx
        else:
            overlap_len = 0
            next_start = idx
            while next_start > start_idx + 1:
                candidate = next_start - 1
                w_len = len(words[candidate]) + (1 if overlap_len > 0 else 0)
                if overlap_len + w_len > overlap_chars:
                    break
                overlap_len += w_len
                next_start = candidate
            start_idx = next_start if next_start > start_idx else idx

    return chunks


def prepare_passages(
    raw_passages: Iterable[dict],
    *,
    chunk_chars: int = 0,
    overlap_chars: int = 0,
) -> list[PassageRecord]:
    """Validate and optionally chunk passage records while preserving official Page IDs."""
    passages: list[PassageRecord] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(raw_passages, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Passage record #{idx} must be a JSON object.")
        passage_id = item.get("passage_id")
        document_id = item.get("document_id")
        text = item.get("text")
        source_page_ids = item.get("source_page_ids")

        if not isinstance(passage_id, str) or not passage_id.strip():
            raise ValueError(f"Passage record #{idx} has an invalid passage_id.")
        if passage_id in seen_ids:
            raise ValueError(f"Duplicate passage_id {passage_id!r} in corpus.")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"Passage {passage_id!r} has an invalid document_id.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Passage {passage_id!r} has empty or invalid text.")
        if (
            not isinstance(source_page_ids, list)
            or not 1 <= len(source_page_ids) <= 2
            or not all(isinstance(pid, str) and pid.strip() for pid in source_page_ids)
            or len(set(source_page_ids)) != len(source_page_ids)
        ):
            raise ValueError(f"Passage {passage_id!r} has invalid source_page_ids.")

        seen_ids.add(passage_id)
        cleaned_text = normalize_text(text)
        windows = _split_text_windows(cleaned_text, chunk_chars, overlap_chars)
        if len(windows) == 1:
            passages.append(
                PassageRecord(
                    passage_id=passage_id,
                    document_id=document_id,
                    text=windows[0],
                    source_page_ids=tuple(source_page_ids),
                )
            )
        else:
            for c_idx, window in enumerate(windows, start=1):
                chunk_id = f"{passage_id}::c{c_idx:03d}"
                passages.append(
                    PassageRecord(
                        passage_id=chunk_id,
                        document_id=document_id,
                        text=window,
                        source_page_ids=tuple(source_page_ids),
                    )
                )

    return passages


def load_jsonl_strict(path: Path, *, allow_empty: bool = False) -> list[dict]:
    """Load UTF-8 JSONL strictly, failing clearly on missing, empty, or malformed inputs."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc

    lines = raw_text.splitlines()
    if not lines:
        if allow_empty:
            return []
        raise ValueError(f"JSONL file is empty: {path}")

    records: list[dict] = []
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"Blank line at {path}:{line_no} is not valid JSONL.")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc.msg}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"Record at {path}:{line_no} must be a JSON object.")
        records.append(obj)
    return records


def load_questions_strict(path: Path) -> list[tuple[str, str]]:
    """Load and validate unique benchmark/query records (`question_id`, `question`)."""
    records = load_jsonl_strict(path, allow_empty=False)
    queries: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for idx, record in enumerate(records, start=1):
        qid = record.get("question_id")
        qtext = record.get("question")
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"Question record #{idx} in {path} has invalid question_id.")
        if qid in seen_ids:
            raise ValueError(f"Duplicate question_id {qid!r} in {path}.")
        if not isinstance(qtext, str) or not qtext.strip():
            raise ValueError(f"Question {qid!r} in {path} has missing or empty question text.")
        seen_ids.add(qid)
        queries.append((qid, qtext))
    return queries


def atomic_write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text atomically so failures never corrupt an existing target file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path
