"""BM25 with posting lists against rank_bm25's own loop, and both retrieval
scopes (corpus, document) of the BM25, dense and hybrid retrievers."""

import random

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("rank_bm25")
pytest.importorskip("faiss")
pytest.importorskip("sentence_transformers")

from src.chunking.naive import Chunk  # noqa: E402
from src.retrieval import dense  # noqa: E402
from src.retrieval.bm25 import BM25Retriever, reference_query, tokenize  # noqa: E402
from src.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion  # noqa: E402

VOCAB = [f"w{i}" for i in range(40)] + ["the", "party", "shall"]  # frequent words give negative idf


def synthetic_chunks(n_docs=6, per_doc=30, seed=0) -> list[Chunk]:
    rng = random.Random(seed)
    chunks = []
    for d in range(n_docs):
        for i in range(per_doc):
            words = rng.choices(VOCAB, k=rng.randint(0, 25)) + ["the"] * rng.randint(0, 3)
            # Exact duplicates within a document make tied scores.
            text = chunks[-1].text if i % 7 == 6 else " ".join(words)
            chunks.append(Chunk(f"d{d}::{i}", f"d{d}", text, i * 100, i * 100 + 100))
    return chunks


def queries(seed=1):
    rng = random.Random(seed)
    qs = ["", "unknownword", "the the party", "W3 w3 w3, w7!"]
    qs += [" ".join(rng.choices(VOCAB + ["zzz"], k=rng.randint(1, 8))) for _ in range(60)]
    return qs


def as_pairs(scored):
    return [(sc.chunk.chunk_id, sc.score) for sc in scored]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bm25_postings_equal_rank_bm25_bit_for_bit(seed):
    chunks = synthetic_chunks(seed=seed)
    bm25 = BM25Retriever()
    bm25.index(chunks)
    for question in queries(seed):
        assert bm25.scores(question).tolist() == bm25._bm25.get_scores(tokenize(question)).tolist()
        for doc_id in (None, "d0", "d3", "missing"):
            for k in (1, 10, 100, 10_000):
                assert as_pairs(bm25.query(question, k, doc_id)) == as_pairs(
                    reference_query(bm25._bm25, chunks, question, k, doc_id)
                )


class FakeEncoder:
    """Bag-of-words vectors over a tiny vocabulary, so ties occur."""

    words = ["w1", "w2", "w3", "party", "shall"]

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        vectors = np.array([[t.split().count(w) + 0.5 for w in self.words] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def retrievers(monkeypatch):
    monkeypatch.setattr(dense, "_load_model", lambda name: FakeEncoder())
    chunks = synthetic_chunks()
    bm25, dense_retriever = BM25Retriever(), dense.DenseRetriever("fake")
    hybrid = HybridRetriever(bm25, dense_retriever)
    hybrid.index(chunks)
    return chunks, bm25, dense_retriever, hybrid


def test_dense_document_scope_keeps_corpus_order(retrievers):
    chunks, _, dense_retriever, _ = retrievers
    for question in queries():
        full = dense_retriever.query(question, len(chunks))
        assert len(full) == len(chunks)
        for doc_id in ("d0", "d5"):
            for k in (1, 10, 100):
                expected = [sc for sc in full if sc.chunk.doc_id == doc_id][:k]
                assert as_pairs(dense_retriever.query(question, k, doc_id)) == as_pairs(expected)
        # FAISS may order tied scores differently at another k, so only scores are compared here.
        assert [sc.score for sc in dense_retriever.query(question, 10)] == [sc.score for sc in full[:10]]


def test_hybrid_corpus_scope_fuses_global_top_lists(retrievers):
    _, bm25, dense_retriever, hybrid = retrievers
    for question in queries():
        expected = reciprocal_rank_fusion([bm25.query(question, 100), dense_retriever.query(question, 100)])[:100]
        assert as_pairs(hybrid.query(question, 100)) == as_pairs(expected)


def test_hybrid_document_scope_fuses_ranks_within_the_document(retrievers):
    chunks, bm25, dense_retriever, hybrid = retrievers
    n_doc = sum(c.doc_id == "d2" for c in chunks)
    for question in queries():
        got = hybrid.query(question, 100, "d2")
        assert {sc.chunk.doc_id for sc in got} == {"d2"} and len(got) == n_doc
        bm25_doc = bm25.query(question, len(chunks), "d2")
        dense_doc = dense_retriever.query(question, len(chunks), "d2")
        assert len(bm25_doc) == len(dense_doc) == n_doc  # every passage of the document, ranked within it
        assert as_pairs(got) == as_pairs(reciprocal_rank_fusion([bm25_doc, dense_doc]))


def test_hybrid_built_from_indexed_parts_ranks_the_document(monkeypatch):
    """As build_base_retrievers does: the parts are indexed, the hybrid is not."""
    monkeypatch.setattr(dense, "_load_model", lambda name: FakeEncoder())
    chunks = synthetic_chunks()
    bm25, dense_retriever = BM25Retriever(), dense.DenseRetriever("fake")
    bm25.index(chunks)
    dense_retriever.index(chunks)
    hybrid = HybridRetriever(bm25, dense_retriever)
    n_doc = sum(c.doc_id == "d1" for c in chunks)
    for question in queries():
        assert len(hybrid.query(question, 100, "d1")) == n_doc
        assert len(hybrid.query(question, 100)) == 100
