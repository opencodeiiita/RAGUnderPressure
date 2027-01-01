import sys
import types

import numpy as np
import pytest

import run_task06 as r

PASSAGES = [
    {"passage_id": "b", "text": "mitochondria make ATP"},
    {"passage_id": "a", "text": "mitochondria make ATP"},
    {"passage_id": "a", "text": "duplicate"},
    {"passage_id": "c", "text": "   "},
    {"passage_id": "d", "text": None},
]
QUESTIONS = [{"question_id": "q1", "question": "ATP?"}, {"question_id": "q2", "question": " "}]
EXPECTED = [
    {"question_id": "q1", "passage_ids": ["a", "b"]},
    {"question_id": "q2", "passage_ids": []},
]


@pytest.mark.parametrize(
    "content, error",
    [
        (b"", ValueError),
        (b"{bad\n", ValueError),
        (b"\xff\n", ValueError),
        (b"[1]\n", ValueError),
        (b'{"passage_id": "a"}\n', KeyError),
        (b'{"passage_id": null, "text": "x"}\n', ValueError),
    ],
)
def test_load_rejects(tmp_path, content, error):
    path = tmp_path / "in.jsonl"
    path.write_bytes(content)
    with pytest.raises(error):
        r.load_jsonl(path, ("passage_id", "text"))


def test_ties_and_non_finite():
    scores = np.array([0.5, np.inf, 0.5, np.nan])
    assert r.top_k_from_scores(["c", "x", "a", "y"], scores, 10) == ["a", "c"]


def test_tfidf():
    assert r.rank_tfidf(PASSAGES, QUESTIONS) == EXPECTED


def test_dense_with_fake_model(monkeypatch):
    class Fake:
        def __init__(self, *a, **k):
            pass

        def encode(self, batch, **k):
            return np.ones((len(batch), 2)) / np.sqrt(2)

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=Fake)
    )
    assert r.rank_dense(PASSAGES, QUESTIONS) == EXPECTED


def test_atomic_write_keeps_old_file_on_failure(tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text("old\n")
    with pytest.raises(TypeError):
        r.write_jsonl_atomic(out, [{"bad": object()}])
    assert out.read_text() == "old\n"
    assert list(tmp_path.iterdir()) == [out]


def test_dry_run_writes_nothing(tmp_path):
    p, q = tmp_path / "p.jsonl", tmp_path / "q.jsonl"
    p.write_text('{"passage_id": "a", "text": "cell"}\n')
    q.write_text('{"question_id": "q1", "question": "cell?"}\n')
    r.main(["--passages", str(p), "--questions", str(q), "--dry-run"])
    assert sorted(tmp_path.iterdir()) == [p, q]
