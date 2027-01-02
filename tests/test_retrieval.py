import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_under_pressure.retrieval import dense, tfidf


PASSAGES = [
    {"passage_id": "p1", "text": "Leaf cells contain chloroplasts."},
    {"passage_id": "p2", "text": "The heart pumps blood."},
    {"passage_id": "p3", "text": "Leaf cells perform photosynthesis."},
]

QUESTIONS = [
    {"question_id": "q1", "question": "What do leaf cells contain?"}
]


class FakeModel:
    def encode(self, texts, **kwargs):
        vectors = []

        for text in texts:
            if "leaf" in text.lower():
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])

        return np.array(vectors)


class RetrievalTests(unittest.TestCase):

    def test_dense_retrieval_output(self):
        with patch.object(
            dense, "SentenceTransformer", return_value=FakeModel()
        ):
            results = dense.dense_retrieve(PASSAGES, QUESTIONS, top_k=2)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["question_id"], "q1")
        self.assertEqual(results[0]["passage_ids"][0], "p1")
        self.assertEqual(len(results[0]["passage_ids"]), 2)

    def test_tfidf_retrieval_output(self):
        results = tfidf.tfidf_retrieve(PASSAGES, QUESTIONS, top_k=2)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["question_id"], "q1")
        self.assertEqual(results[0]["passage_ids"][0], "p1")
        self.assertEqual(len(results[0]["passage_ids"]), 2)

    def test_ranked_passage_ids_are_unique(self):
        dense_results = None

        with patch.object(
            dense, "SentenceTransformer", return_value=FakeModel()
        ):
            dense_results = dense.dense_retrieve(PASSAGES, QUESTIONS, top_k=3)

        tfidf_results = tfidf.tfidf_retrieve(PASSAGES, QUESTIONS, top_k=3)

        for results in [dense_results, tfidf_results]:
            ids = results[0]["passage_ids"]
            self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
