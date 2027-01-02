from pathlib import Path
import json

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def dense_retrieve(passages, questions, top_k=10):
    model = SentenceTransformer(MODEL_NAME)

    passage_texts = [p["text"] for p in passages]
    question_texts = [q["question"] for q in questions]

    passage_embeddings = model.encode(
        passage_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    question_embeddings = model.encode(
        question_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    similarity = question_embeddings @ passage_embeddings.T

    results = []

    for index, question in enumerate(questions):
        ranked_indices = np.argsort(-similarity[index])[:top_k]

        results.append({
            "question_id": question["question_id"],
            "passage_ids": [
                passages[i]["passage_id"] for i in ranked_indices
            ],
        })

    return results


def main():
    root = Path(__file__).resolve().parents[3]

    passages = load_jsonl(root / "generated/task06-passages.jsonl")
    questions = load_jsonl(root / "benchmarks/text/v1/questions.jsonl")

    results = dense_retrieve(passages, questions)

    output = root / "generated/dense-results.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print(f"Questions processed: {len(results)}")
    print(f"Results saved: {output}")


if __name__ == "__main__":
    main()