"""Okapi BM25 lexical retriever with inverted-index scoring and phrase boosting."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .normalization import normalize_text, prepare_passages, tokenize_lexical
from .tfidf import PassageRecord, SearchHit, _make_preview


class Bm25Librarian:
    """In-memory Okapi BM25 index over prepared passages with deterministic ranking."""

    def __init__(
        self,
        passages: list[PassageRecord],
        postings: dict[str, list[tuple[int, int]]],
        idf: dict[str, float],
        doc_lens: list[int],
        avgdl: float,
        norm_texts: list[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        phrase_weight: float = 0.25,
    ) -> None:
        self._passages = passages
        self._postings = postings
        self._idf = idf
        self._doc_lens = doc_lens
        self._avgdl = avgdl
        self._norm_texts = norm_texts
        self._k1 = k1
        self._b = b
        self._phrase_weight = phrase_weight

    @property
    def passage_count(self) -> int:
        return len(self._passages)

    @classmethod
    def from_passages(
        cls,
        raw_passages: Iterable[dict],
        *,
        chunk_chars: int = 0,
        overlap_chars: int = 0,
        k1: float = 1.5,
        b: float = 0.75,
        phrase_weight: float = 0.25,
    ) -> "Bm25Librarian":
        """Build a BM25 inverted index once from passage dicts."""
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1!r}.")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b!r}.")
        if phrase_weight < 0:
            raise ValueError(f"phrase_weight must be >= 0, got {phrase_weight!r}.")

        passages = prepare_passages(
            raw_passages, chunk_chars=chunk_chars, overlap_chars=overlap_chars
        )
        if not passages:
            return cls(
                passages=[],
                postings={},
                idf={},
                doc_lens=[],
                avgdl=0.0,
                norm_texts=[],
                k1=k1,
                b=b,
                phrase_weight=phrase_weight,
            )

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_lens: list[int] = []
        norm_texts: list[str] = []

        for doc_idx, passage in enumerate(passages):
            norm_texts.append(normalize_text(passage.text).lower())
            tokens = tokenize_lexical(passage.text, remove_stopwords=True)
            doc_lens.append(len(tokens))
            tf_counts = Counter(tokens)
            for term, tf in tf_counts.items():
                postings[term].append((doc_idx, tf))

        num_docs = len(passages)
        avgdl = sum(doc_lens) / num_docs if num_docs else 0.0
        idf = {
            term: math.log(1.0 + (num_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in postings.items()
        }

        return cls(
            passages=passages,
            postings=dict(postings),
            idf=idf,
            doc_lens=doc_lens,
            avgdl=avgdl,
            norm_texts=norm_texts,
            k1=k1,
            b=b,
            phrase_weight=phrase_weight,
        )

    def search(self, query: str, k: int = 10, preview_chars: int = 160) -> list[SearchHit]:
        """Return up to k distinct passages ranked by BM25 score descending, then passage_id ascending."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        if not isinstance(query, str) or not query.strip():
            return []
        if not self._passages or self._avgdl <= 0.0:
            return []

        q_tokens = tokenize_lexical(query, remove_stopwords=True)
        if not q_tokens:
            return []

        q_counts = Counter(q_tokens)
        scores: dict[int, float] = defaultdict(float)

        for term, qtf in q_counts.items():
            plist = self._postings.get(term)
            if not plist:
                continue
            term_idf = self._idf[term]
            for doc_idx, tf in plist:
                dl = self._doc_lens[doc_idx]
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / self._avgdl))
                bm25_tf = (tf * (self._k1 + 1.0)) / denom if denom > 0.0 else 0.0
                scores[doc_idx] += qtf * term_idf * bm25_tf

        if not scores:
            return []

        # Reward exact adjacent query bigrams only among already-matched documents.
        if self._phrase_weight > 0.0 and len(q_tokens) >= 2:
            bigrams = [
                (f"{q_tokens[i]} {q_tokens[i + 1]}", min(self._idf.get(q_tokens[i], 0.0), self._idf.get(q_tokens[i + 1], 0.0)))
                for i in range(len(q_tokens) - 1)
            ]
            for doc_idx in list(scores.keys()):
                doc_text = self._norm_texts[doc_idx]
                bonus = 0.0
                for phrase, weight in bigrams:
                    if weight > 0.0 and phrase in doc_text:
                        bonus += self._phrase_weight * weight
                if bonus > 0.0:
                    scores[doc_idx] += bonus

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._passages[item[0]].passage_id),
        )

        hits: list[SearchHit] = []
        for rank, (doc_idx, score) in enumerate(ranked[:k], start=1):
            passage = self._passages[doc_idx]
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
