import json

import pytest

from src.chunking.naive import Chunk
from src.data.contractnli_loader import load_contractnli
from src.data.schema import Document, GoldSpan, Query
from src.retrieval.base import ScoredChunk
from src.training import split as splitting
from src.training.pairs import is_positive, query_rows


def _text(tag: str, n: int = 400) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def _docs(**texts: str) -> dict[str, Document]:
    return {d: Document(doc_id=d, text=t, source=d.split("_")[0]) for d, t in texts.items()}


def test_same_contract_in_two_collections_is_one_group():
    docs = _docs(cuad_a=_text("x"), lbr_a=_text("x").replace(" ", "\n").upper(), cuad_b=_text("y"))
    groups = splitting.group_documents(docs)
    assert groups["cuad_a"] == groups["lbr_a"] != groups["cuad_b"]


def test_near_duplicate_is_grouped_and_small_overlap_is_not():
    docs = _docs(a_1=_text("x"), a_2=_text("x", 360) + " " + _text("z", 40), a_3=_text("x", 60) + " " + _text("q", 340))
    groups = splitting.group_documents(docs)
    assert groups["a_1"] == groups["a_2"] != groups["a_3"]


def test_identical_short_texts_are_grouped():
    groups = splitting.group_documents(_docs(a_1="Short note.", a_2="short  note", a_3="Other text"))
    assert groups["a_1"] == groups["a_2"] != groups["a_3"]


def test_copy_of_an_evaluation_document_is_held_out():
    docs = _docs(cuad_a=_text("x"), lbr_a=_text("x"), **{f"nli_{i}": _text(f"n{i}w") for i in range(20)})
    split = splitting.split_documents(docs, {"lbr_a"}, dev_fraction=0.1)
    assert split["held_out"] == ["cuad_a", "lbr_a"]
    assert len(split["dev"]) == 2 and len(split["train"]) == 18
    splitting.check_split(split, splitting.group_documents(docs), {"lbr_a"})


def test_split_is_deterministic_and_depends_on_the_seed():
    docs = _docs(**{f"nli_{i}": _text(f"n{i}w") for i in range(30)})
    shuffled = dict(reversed(docs.items()))
    assert splitting.split_documents(docs, [], seed=1) == splitting.split_documents(shuffled, [], seed=1)
    assert splitting.split_documents(docs, [], seed=1) != splitting.split_documents(docs, [], seed=2)


def test_check_split_catches_leaks():
    groups = {"a": "a", "b": "a", "c": "c"}
    with pytest.raises(ValueError, match="both"):
        splitting.check_split({"train": ["a"], "dev": [], "held_out": ["b", "c"]}, groups, [])
    with pytest.raises(ValueError, match="outside held_out"):
        splitting.check_split({"train": ["a", "b"], "dev": [], "held_out": ["c"]}, groups, ["a"])


def test_unknown_held_out_document_is_an_error():
    with pytest.raises(ValueError, match="missing from the pool"):
        splitting.split_documents(_docs(a_1="text"), ["nope"])


def _chunk(start: int, end: int) -> Chunk:
    return Chunk(chunk_id=f"d::{start}", doc_id="d", text="x" * (end - start), start_char=start, end_char=end)


def _query(*spans: tuple[int, int]) -> Query:
    return Query("q", "d", "question?", [GoldSpan(*s) for s in spans], "src")


@pytest.mark.parametrize(
    ("spans", "coverage", "relevance"),
    [
        ([(10, 20)], True, False),  # short span inside a long passage
        ([(0, 400)], False, True),  # long span that fills the passage
        ([(50, 150)], True, True),  # exactly half on both counts
        ([(60, 160)], False, False),
        ([(0, 30), (40, 70)], True, True),  # relevance adds the spans up
    ],
)
def test_positive_rules(spans, coverage, relevance):
    chunk = _chunk(0, 100)
    assert is_positive(chunk, _query(*spans), "span_coverage", 0.5) is coverage
    assert is_positive(chunk, _query(*spans), "passage_relevance", 0.5) is relevance


def test_unknown_rule():
    with pytest.raises(ValueError, match="Unknown positive_rule"):
        is_positive(_chunk(0, 10), _query((0, 5)), "other", 0.5)


class _FakeBM25:
    """Returns the passages in the given order, cut to k."""

    def __init__(self, ranked):
        self.ranked = ranked

    def query(self, question, k, doc_id=None):
        return [ScoredChunk(c, 1.0) for c in self.ranked[:k]]


PARAMS = {"positive_rule": "span_coverage", "positive_threshold": 0.5, "bm25_depth": 4, "negatives_per_pair": 2}


def test_hard_negatives_follow_bm25_order_and_avoid_gold():
    chunks = [_chunk(i * 100, i * 100 + 100) for i in range(6)]
    # Gold touches passage 1 by one character: neither a positive nor a negative.
    query = _query((199, 260))
    ranked = [chunks[2], chunks[1], chunks[5], chunks[0], chunks[3]]
    rows, outcome = query_rows(query, Document("d", "x" * 600, "src"), chunks, _FakeBM25(ranked), PARAMS)
    assert outcome == "ok"
    assert [r["positive_id"] for r in rows] == ["d::200"]
    assert rows[0]["negative_ids"] == ["d::500", "d::0"]
    assert rows[0]["positive"].startswith("Document: d\n\n")


def test_queries_without_positive_or_negatives_are_reported():
    chunks = [_chunk(0, 100), _chunk(100, 200)]
    doc = Document("d", "x" * 200, "src")
    assert query_rows(_query((0, 1000)), doc, chunks, _FakeBM25(chunks), PARAMS) == ([], "no_positive")
    assert query_rows(_query((0, 50)), doc, chunks, _FakeBM25(chunks), PARAMS) == ([], "few_negatives")


def test_contractnli_loader(tmp_path):
    annotations = {
        "nda-1": {"choice": "Entailment", "spans": [1]},
        "nda-2": {"choice": "NotMentioned", "spans": []},
    }
    doc = {"id": 7, "file_name": "a.pdf", "text": "One. Two.", "spans": [[0, 4], [5, 9]]}
    doc["annotation_sets"] = [{"annotations": annotations}]
    labels = {"nda-1": {"hypothesis": "H1"}, "nda-2": {"hypothesis": "H2"}}
    (tmp_path / "train.json").write_text(json.dumps({"documents": [doc], "labels": labels}))
    documents, queries = load_contractnli(tmp_path)
    assert list(documents) == ["contractnli_full/7/a.pdf"]
    assert [(q.question, q.gold_spans) for q in queries] == [("H1", [GoldSpan(5, 9)])]


def _collections():
    """Ten CUAD contracts, each with a LegalBench-RAG copy, and ten MAUD ones."""
    cuad = {f"c{i}": Document(f"c{i}", _text(f"c{i}w"), "cuad") for i in range(10)}
    lbr = {f"cuad/c{i}": Document(f"cuad/c{i}", _text(f"c{i}w"), "legalbenchrag_cuad") for i in range(10)}
    lbr |= {f"maud/m{i}": Document(f"maud/m{i}", _text(f"m{i}w"), "legalbenchrag_maud") for i in range(10)}
    nli = {f"n{i}": Document(f"n{i}", _text(f"n{i}w"), "contractnli_full") for i in range(5)}
    return {"legalbenchrag": lbr, "cuad": cuad}, {**cuad, **lbr, **nli}


def test_test_documents_keep_copies_together_and_each_source_its_share():
    full, documents = _collections()
    test = splitting.choose_test_ids(documents, {*full["cuad"], *full["legalbenchrag"]}, 0.3, seed=1, threshold=0.5)
    assert len(test) == 9  # 3 CUAD contracts with their copies, 3 MAUD
    assert {d for d in test if "/" not in d} == {d.removeprefix("cuad/") for d in test if d.startswith("cuad/")}
    assert sum(d.startswith("maud/") for d in test) == 3


def test_test_file_is_written_once_then_read(tmp_path):
    full, documents = _collections()
    held_out = {"scope": "split", "test_fraction": 0.3, "test_file": str(tmp_path / "test.json")}
    params = {"seed": 1, "threshold": 0.5}
    with pytest.raises(SystemExit, match="does not exist"):
        splitting.evaluation_doc_ids(held_out, full)
    first = splitting.evaluation_doc_ids(held_out, full, documents, params)
    # A different seed does not redraw a locked file.
    assert splitting.evaluation_doc_ids(held_out, full, documents, {"seed": 2, "threshold": 0.5}) == first
    locked = json.loads((tmp_path / "test.json").read_text())
    assert set(locked["documents"]) == {"legalbenchrag", "cuad"}
    split = splitting.split_documents(documents, first)
    splitting.check_split(split, splitting.group_documents(documents), first)
    assert set(split["held_out"]) == first


def test_test_file_with_unknown_documents_is_refused(tmp_path):
    full, _ = _collections()
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"documents": {"cuad": ["nope"]}}))
    with pytest.raises(ValueError, match="not in the collections"):
        splitting.evaluation_doc_ids({"scope": "split", "test_file": str(path)}, full)
