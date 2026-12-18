import json

import pytest

from src.chunking.naive import Chunk
from src.data.schema import Document, GoldSpan, Query
from src.eval import provenance, runlog
from src.eval.metrics import precision_recall_at_k
from src.retrieval.base import ScoredChunk
from src.retrieval.reranker import RerankingRetriever, rerank_order


def make_chunks(doc_id: str, n: int, size: int = 100, overlap: int = 20) -> list[Chunk]:
    stride = size - overlap
    return [
        Chunk(chunk_id=f"{doc_id}::naive::{i}", doc_id=doc_id, text=f"{doc_id} t{i}", start_char=i * stride,
              end_char=i * stride + size)
        for i in range(n)
    ]


class FakeRetriever:
    """Returns a fixed ranking with decreasing scores, cut at k."""

    def __init__(self, chunks: list[Chunk]):
        self._ranked = [ScoredChunk(chunk=c, score=1.0 / (i + 1)) for i, c in enumerate(chunks)]

    def index(self, chunks) -> None:
        pass

    def query(self, question: str, k: int, doc_id=None) -> list[ScoredChunk]:
        return self._ranked[:k]


class FakeCrossEncoder:
    """Deterministic scores with deliberate ties, to exercise tie order."""

    def predict(self, pairs):
        return [float(int(text.rsplit("t", 1)[1]) * 7 % 5) for _, text in pairs]


def fake_rerank_fn(question, texts):
    return FakeCrossEncoder().predict([(question, t) for t in texts])


QUERY = Query(
    query_id="q1",
    doc_id="docA",
    question="who may assign?",
    gold_spans=[GoldSpan(150, 230), GoldSpan(900, 960)],
    source="legalbenchrag_cuad",
)


def interleaved_chunks(n: int = 70) -> list[Chunk]:
    # Mix chunks of the gold document with a distractor document.
    a, b = make_chunks("docA", n), make_chunks("docB", n)
    return [c for pair in zip(a, b) for c in pair][:n]


def test_rerank_order_is_stable_on_ties():
    assert rerank_order([0.1, 0.9, 0.9, 0.5]) == [1, 2, 3, 0]


def test_collect_query_log_ranks_and_depths():
    chunks = make_chunks("docA", 5)
    log = runlog.collect_query_log(
        FakeRetriever(chunks), QUERY, "legalbenchrag", candidate_depth=4,
        rerank_fn=lambda q, texts: [0.1, 0.9, 0.9][: len(texts)], rerank_depth=3,
    )
    assert [c.rank for c in log.candidates] == [1, 2, 3, 4]
    assert [c.rerank_rank for c in log.candidates] == [3, 1, 2, None]
    assert [c.rerank_score for c in log.candidates] == [0.1, 0.9, 0.9, None]
    assert [c.start for c in log.candidates] == [ch.start_char for ch in chunks[:4]]
    assert log.rerank_ms is not None and log.first_stage_ms >= 0
    assert (log.dataset, log.query_id, log.source, log.doc_id) == (
        "legalbenchrag", "q1", "legalbenchrag_cuad", "docA")


def test_collect_query_log_without_reranker():
    log = runlog.collect_query_log(FakeRetriever(make_chunks("docA", 5)), QUERY, "cuad", candidate_depth=3)
    assert all(c.rerank_rank is None and c.rerank_score is None for c in log.candidates)
    assert log.rerank_ms is None
    with pytest.raises(ValueError):
        runlog.ranking(log, rerank=True)


@pytest.mark.parametrize("k", [1, 5, 10])
def test_logged_rankings_match_the_live_retrievers(k):
    """The logs must reproduce exactly what the old runner evaluated:
    base.query(q, k) without reranking, RerankingRetriever.query(q, k) with it."""
    base = FakeRetriever(interleaved_chunks())
    log = runlog.collect_query_log(base, QUERY, "legalbenchrag", candidate_depth=100,
                                   rerank_fn=fake_rerank_fn, rerank_depth=50)

    live_plain = [sc.chunk.chunk_id for sc in base.query(QUERY.question, k)]
    live_rerank = [
        sc.chunk.chunk_id
        for sc in RerankingRetriever(base, candidate_k=50, cross_encoder=FakeCrossEncoder()).query(QUERY.question, k)
    ]
    assert [c.chunk_id for c in runlog.ranking(log, rerank=False)[:k]] == live_plain
    assert [c.chunk_id for c in runlog.ranking(log, rerank=True)[:k]] == live_rerank
    assert live_plain != live_rerank  # the fake reranker really reorders


def test_summarize_matches_original_metric():
    base = FakeRetriever(interleaved_chunks())
    log = runlog.collect_query_log(base, QUERY, "legalbenchrag", rerank_fn=fake_rerank_fn)
    gold = {("legalbenchrag", "q1"): QUERY}
    rows = runlog.summarize([log], gold, "naive", "bm25", [1, 5, 10], [False, True])
    assert len(rows) == 6

    reranker = RerankingRetriever(base, candidate_k=50, cross_encoder=FakeCrossEncoder())
    for row in rows:
        live = reranker if row["rerank"] else base
        expected = precision_recall_at_k(live.query(QUERY.question, 10), QUERY, row["k"])
        assert (row["precision"], row["recall"]) == expected
        assert row["n_queries"] == 1


def test_query_log_roundtrip_is_exact(tmp_path):
    log = runlog.collect_query_log(FakeRetriever(interleaved_chunks()), QUERY, "cuad", rerank_fn=fake_rerank_fn)
    path = runlog.candidates_path(tmp_path, "cuad", "naive", "bm25")
    runlog.write_query_logs(path, [log])
    assert runlog.read_query_logs(path) == [log]
    assert not path.with_name(path.name + ".tmp").exists()
    assert runlog.parse_candidates_filename(path) == ("cuad", "naive", "bm25")


def test_duplicate_queries_are_rejected(tmp_path):
    log = runlog.collect_query_log(FakeRetriever(make_chunks("docA", 3)), QUERY, "cuad")
    with pytest.raises(ValueError, match="Duplicate"):
        runlog.write_query_logs(tmp_path / "x.jsonl", [log, log])
    with pytest.raises(ValueError, match="Duplicate"):
        runlog.write_gold(tmp_path / "gold.jsonl", {"cuad": [QUERY, QUERY]})


def test_gold_roundtrip(tmp_path):
    runlog.write_gold(tmp_path / "gold.jsonl", {"legalbenchrag": [QUERY]})
    assert runlog.read_gold(tmp_path / "gold.jsonl") == {("legalbenchrag", "q1"): QUERY}


def test_summarize_run_from_directory(tmp_path):
    q2 = Query(query_id="q2", doc_id="docB", question="term?", gold_spans=[GoldSpan(0, 50)], source="legalbenchrag_maud")
    config = {
        "datasets": ["legalbenchrag"],
        "chunking": ["naive"],
        "retrievers": ["bm25", "dense_generic"],
        "rerank": [False, True],
        "k_values": [1, 5, 10],
    }
    (tmp_path / runlog.RUN_CONFIG_FILE).write_text(json.dumps({"config": config}), encoding="utf-8")
    runlog.write_gold(tmp_path / runlog.GOLD_FILE, {"legalbenchrag": [QUERY, q2]})

    base = FakeRetriever(interleaved_chunks())
    logs = [runlog.collect_query_log(base, q, "legalbenchrag", rerank_fn=fake_rerank_fn) for q in (QUERY, q2)]
    runlog.write_query_logs(runlog.candidates_path(tmp_path, "legalbenchrag", "naive", "bm25"), logs)

    rows = runlog.summarize_run(tmp_path)
    gold = runlog.read_gold(tmp_path / runlog.GOLD_FILE)
    # dense_generic was never logged, so only bm25 rows appear.
    assert rows == runlog.summarize(logs, gold, "naive", "bm25", [1, 5, 10], [False, True])
    assert {r["retriever"] for r in rows} == {"bm25"}
    assert all(r["n_queries"] == 2 for r in rows)


def test_dataset_stats_and_corpus_fingerprint():
    docs = {"b": Document("b", "beta", "cuad"), "a": Document("a", "alpha", "cuad")}
    reordered = {"a": docs["a"], "b": docs["b"]}
    assert provenance.corpus_sha256(docs) == provenance.corpus_sha256(reordered)
    assert provenance.corpus_sha256(docs) != provenance.corpus_sha256({"a": docs["a"]})

    queries = [
        Query("1", "a", "?", [GoldSpan(0, 1)], "cuad"),
        Query("2", "a", "?", [GoldSpan(0, 1)], "cuad"),
    ]
    stats = provenance.dataset_stats(docs, queries)
    assert (stats["n_documents"], stats["n_queries"], stats["n_query_docs"]) == (2, 2, 1)
    assert stats["queries_per_source"] == {"cuad": 2}


class ScopeRecordingRetriever(FakeRetriever):
    def query(self, question, k, doc_id=None):
        self.doc_id = doc_id
        return super().query(question, k, doc_id)


@pytest.mark.parametrize("scope, expected", [("corpus", None), ("document", "docA")])
def test_collect_query_log_passes_the_scope(scope, expected):
    retriever = ScopeRecordingRetriever(make_chunks("docA", 3))
    runlog.collect_query_log(retriever, QUERY, "cuad", scope=scope)
    assert retriever.doc_id == expected


def test_collect_query_log_rejects_an_unknown_scope():
    with pytest.raises(ValueError, match="scope"):
        runlog.collect_query_log(FakeRetriever(make_chunks("docA", 3)), QUERY, "cuad", scope="sentence")
