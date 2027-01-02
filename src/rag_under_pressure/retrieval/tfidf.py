
from pathlib import Path
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def tfidf_retrieve(passages, questions, top_k=10):
    passage_texts = [p["text"] for p in passages]
    question_texts = [q["question"] for q in questions]

    # Convert passages into TF-IDF vectors.
    vectorizer = TfidfVectorizer()
    passage_vectors = vectorizer.fit_transform(passage_texts)

    # Convert questions using the same vocabulary.
    question_vectors = vectorizer.transform(question_texts)

    # Calculate cosine similarity.
    similarity = (question_vectors @ passage_vectors.T).toarray()

    results = []

    for index, question in enumerate(questions):
        ranked_indices = np.argsort(
            -similarity[index], kind="stable"
        )[:top_k]

        results.append({
            "question_id": question["question_id"],
            "passage_ids": [
                passages[i]["passage_id"] for i in ranked_indices
            ],
        })

    return results


def main():
    root = Path(__file__).resolve().parents[3]

    passages = load_jsonl(
        root / "generated/task06-passages.jsonl"
    )
    questions = load_jsonl(
        root / "benchmarks/text/v1/questions.jsonl"
    )

    results = tfidf_retrieve(passages, questions)

    output = root / "generated/tfidf-results.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print(f"Questions processed: {len(results)}")
    print(f"Results saved: {output}")


if __name__ == "__main__":
    main()
