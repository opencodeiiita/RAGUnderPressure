from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LOGGER = logging.getLogger("task06")
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl(path: Path, required_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Load JSONL. The first required key is the record ID: a non-blank string."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing JSONL file: {path}")

    records: list[dict[str, Any]] = []
    with path.open("rb") as f:
        for line_no, raw in enumerate(f, start=1):
            try:
                line = raw.decode("utf-8-sig").strip()
                if not line:
                    continue
                rec = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Invalid UTF-8 or JSON at {path}:{line_no}") from exc

            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            missing = [k for k in required_keys if k not in rec]
            if missing:
                raise KeyError(f"Missing keys {missing} at {path}:{line_no}")
            rec_id = rec[required_keys[0]]
            if not isinstance(rec_id, str) or not rec_id.strip():
                raise ValueError(f"{required_keys[0]} must be a non-blank string at {path}:{line_no}")

            records.append(rec)

    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".jsonl", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        tmp_path.chmod(0o644)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def sanitize_passages(passages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    ids: list[str] = []
    texts: list[str] = []
    seen: set[str] = set()
    skipped_blank: set[str] = set()

    for p in passages:
        pid = str(p["passage_id"]).strip()
        if pid in seen:
            LOGGER.warning("Duplicate passage_id skipped: %s", pid)
            continue
        text = p.get("text")
        if not isinstance(text, str) or not text.strip():
            LOGGER.warning("Passage with blank or non-string text skipped: %s", pid)
            skipped_blank.add(pid)
            continue
        if pid in skipped_blank:
            LOGGER.warning("Duplicate passage_id after skipped blank skipped: %s", pid)
            continue
        seen.add(pid)
        ids.append(pid)
        texts.append(text)

    if not ids:
        raise ValueError("No valid passages remained after sanitization.")
    return ids, texts


def top_k_from_scores(
    ids: list[str], scores: np.ndarray, top_k: int, min_score: float = -np.inf
) -> list[str]:
    """Best first, ties by passage_id. Non-finite scores are never returned."""
    finite = np.isfinite(scores)
    if not finite.all():
        LOGGER.warning("Ignoring %d non-finite scores", int((~finite).sum()))
    candidates = [i for i in range(len(ids)) if finite[i] and scores[i] > min_score]
    candidates.sort(key=lambda i: (-float(scores[i]), ids[i]))
    return [ids[i] for i in candidates[: max(top_k, 0)]]


def query_text(question: dict[str, Any]) -> str:
    raw = question.get("question")
    return raw.strip() if isinstance(raw, str) else ""


def rank_tfidf(
    passages: list[dict[str, Any]], questions: list[dict[str, Any]], top_k: int = 10
) -> list[dict[str, Any]]:
    ids, texts = sanitize_passages(passages)
    vectorizer = TfidfVectorizer()
    doc_matrix = vectorizer.fit_transform(texts)

    results: list[dict[str, Any]] = []
    for q in questions:
        query = query_text(q)
        picked: list[str] = []
        if query:
            scores = cosine_similarity(vectorizer.transform([query]), doc_matrix).ravel()
            picked = top_k_from_scores(ids, scores, top_k, min_score=0.0)
        results.append({"question_id": str(q["question_id"]), "passage_ids": picked})
    return results


def rank_dense(
    passages: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    model_name: str = DEFAULT_MODEL,
    top_k: int = 10,
    batch_size: int = 32,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    from sentence_transformers import SentenceTransformer

    ids, texts = sanitize_passages(passages)
    model = SentenceTransformer(model_name, device=device)

    def encode(batch: list[str]) -> np.ndarray:
        emb = model.encode(
            batch,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)

    results = [{"question_id": str(q["question_id"]), "passage_ids": []} for q in questions]
    queries = {i: query_text(q) for i, q in enumerate(questions)}
    queries = {i: text for i, text in queries.items() if text}
    if queries:
        score_matrix = encode(texts) @ encode(list(queries.values())).T
        for col, q_idx in enumerate(queries):
            results[q_idx]["passage_ids"] = top_k_from_scores(ids, score_matrix[:, col], top_k)
    return results


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return number


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--tfidf-out", type=Path)
    parser.add_argument("--dense-out", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--top-k", type=positive_int, default=10)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs only")
    args = parser.parse_args(argv)
    if not args.dry_run and not (args.tfidf_out or args.dense_out):
        parser.error("at least one of --tfidf-out or --dense-out is required unless --dry-run")

    passages = load_jsonl(args.passages, ("passage_id", "text"))
    questions = load_jsonl(args.questions, ("question_id", "question"))
    question_ids = [q["question_id"] for q in questions]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError(f"Duplicate question_id in {args.questions}")

    if args.dry_run:
        ids, _ = sanitize_passages(passages)
        LOGGER.info("Dry run OK: %d passages, %d questions.", len(ids), len(questions))
        return

    tfidf_results = rank_tfidf(passages, questions, top_k=args.top_k) if args.tfidf_out else None
    dense_results = (
        rank_dense(
            passages,
            questions,
            model_name=args.model,
            top_k=args.top_k,
            batch_size=args.batch_size,
            device=args.device,
        )
        if args.dense_out
        else None
    )
    if args.tfidf_out is not None and tfidf_results is not None:
        write_jsonl_atomic(args.tfidf_out, tfidf_results)
    if args.dense_out is not None and dense_results is not None:
        write_jsonl_atomic(args.dense_out, dense_results)
    LOGGER.info(
        "Wrote %s TF-IDF and %s dense results.",
        len(tfidf_results) if tfidf_results is not None else 0,
        len(dense_results) if dense_results is not None else 0,
    )


if __name__ == "__main__":
    main()
