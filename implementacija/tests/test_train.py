import numpy as np
import pytest

pytest.importorskip("sentence_transformers")

from src.chunking.naive import Chunk  # noqa: E402
from src.data.schema import Document, GoldSpan, Query  # noqa: E402
from src.training.train import DevRecall, check_batch_size, read_rows, to_columns  # noqa: E402


class _FakeModel:
    """Embeds a text as one-hot of the first known keyword in it."""

    words = ("alpha", "beta")

    def encode(self, texts, **kwargs):
        return np.array([[float(w in t) for w in self.words] for t in texts])


def test_dev_recall_ranks_only_the_query_document():
    docs = {d: Document(d, "alpha beta ", "s") for d in ("d1", "d2")}
    chunks = [Chunk(f"{d}::{i}", d, t, i * 5, i * 5 + 5) for d in docs for i, t in enumerate(("alpha", "beta "))]
    queries = [Query("q1", "d1", "alpha?", [GoldSpan(0, 5)]), Query("q2", "d2", "alpha?", [GoldSpan(5, 10)])]
    evaluator = DevRecall(docs, queries, chunks, k=1)
    # q1 finds its span; q2's best passage in d2 is not the gold one.
    assert evaluator(_FakeModel()) == {"dev_recall_unique@1": 0.5}


def test_rows_outside_the_split_are_refused(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"doc_id": "a"}\n{"doc_id": "b"}\n')
    assert len(read_rows(path, {"a", "b"})) == 2
    with pytest.raises(ValueError, match="outside its part"):
        read_rows(path, {"a"})


def test_batch_needs_enough_distinct_questions():
    rows = [{"anchor": "q1"}, {"anchor": "q2"}, {"anchor": "q1"}]
    check_batch_size(rows, 2)
    with pytest.raises(SystemExit, match="distinct questions"):
        check_batch_size(rows, 3)


def test_columns():
    row = {"anchor": "q", "positive": "p", "negatives": ["n1", "n2", "n3"]}
    assert to_columns([row], 2) == {"anchor": ["q"], "positive": ["p"], "negative_1": ["n1"], "negative_2": ["n2"]}
