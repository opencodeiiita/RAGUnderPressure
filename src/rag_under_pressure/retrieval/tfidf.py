"""TF-IDF and cosine-similarity passage retriever for NCERT Biology."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class PassageRecord:
    """Normalized passage entry preserving original source metadata."""

    passage_id: str
    document_id: str
    text: str
    source_page_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Single ranked retrieval hit for terminal display and serialization."""

    rank: int
    passage_id: str
    score: float
    document_id: str
    source_page_ids: tuple[str, ...]
    preview: str


def _make_preview(text: str, max_chars: int = 160) -> str:
    collapsed = _WHITESPACE_RE.sub(" ", text).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


class TfidfLibrarian:
    """In-memory TF-IDF index over passage records with deterministic cosine ranking."""

    def __init__(
        self,
        passages: list[PassageRecord],
        vectorizer: TfidfVectorizer | None,
        matrix,
    ) -> None:
        self._passages = passages
        self._vectorizer = vectorizer
        self._matrix = matrix

    @property
    def passage_count(self) -> int:
        return len(self._passages)

    @classmethod
    def from_passages(cls, raw_passages: Iterable[dict]) -> "TfidfLibrarian":
        """Build a TF-IDF index once from passage dicts, preserving source metadata."""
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
                or not source_page_ids
                or not all(isinstance(pid, str) and pid.strip() for pid in source_page_ids)
            ):
                raise ValueError(f"Passage {passage_id!r} has invalid source_page_ids.")

            seen_ids.add(passage_id)
            passages.append(
                PassageRecord(
                    passage_id=passage_id,
                    document_id=document_id,
                    text=text,
                    source_page_ids=tuple(source_page_ids),
                )
            )

        if not passages:
            return cls(passages=[], vectorizer=None, matrix=None)

        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            matrix = vectorizer.fit_transform([p.text for p in passages])
        except ValueError:
            # Fallback if all corpus tokens were filtered as stop words.
            vectorizer = TfidfVectorizer(stop_words=None)
            matrix = vectorizer.fit_transform([p.text for p in passages])

        return cls(passages=passages, vectorizer=vectorizer, matrix=matrix)

    def search(self, query: str, k: int = 3, preview_chars: int = 160) -> list[SearchHit]:
        """Return up to k distinct passages ranked by cosine similarity descending, then passage_id ascending."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        if not isinstance(query, str) or not query.strip():
            return []
        if not self._passages or self._vectorizer is None or self._matrix is None:
            return []

        query_vec = self._vectorizer.transform([query])
        if query_vec.nnz == 0:
            return []

        scores = cosine_similarity(query_vec, self._matrix).ravel()
        scored_indices = [
            (float(scores[i]), i)
            for i in range(len(self._passages))
            if float(scores[i]) > 0.0
        ]
        if not scored_indices:
            return []

        # Deterministic ranking: highest cosine similarity first, then passage_id ascending.
        scored_indices.sort(key=lambda pair: (-pair[0], self._passages[pair[1]].passage_id))

        hits: list[SearchHit] = []
        for rank, (score, idx) in enumerate(scored_indices[:k], start=1):
            passage = self._passages[idx]
            hits.append(
                SearchHit(
                    rank=rank,
                    passage_id=passage.passage_id,
                    score=score,
                    document_id=passage.document_id,
                    source_page_ids=passage.source_page_ids,
                    preview=_make_preview(passage.text, max_chars=preview_chars),
                )
            )
        return hits


def write_results_jsonl(
    results: Iterable[tuple[str, list[SearchHit]]],
    output_path: Path,
) -> int:
    """Write validator-compatible UTF-8 JSONL rankings (`question_id`, `passage_ids`)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for question_id, hits in results:
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError(f"Invalid question_id: {question_id!r}")
            record = {
                "question_id": question_id,
                "passage_ids": [hit.passage_id for hit in hits],
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
