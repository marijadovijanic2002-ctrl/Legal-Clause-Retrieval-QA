import sys

from src.chunking.naive import Chunk
from src.retrieval.base import ScoredChunk
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever

DEFAULT_FETCH_DEPTH = 100
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]], rrf_k: int = DEFAULT_RRF_K
) -> list[ScoredChunk]:
    """Standard RRF: score(chunk) = sum over lists of 1 / (rrf_k + rank).
    Parameter-light and doesn't require score normalization across BM25 and
    cosine-similarity scales, unlike a weighted-sum fusion."""
    fused_scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}
    for ranked in ranked_lists:
        for rank, scored_chunk in enumerate(ranked, start=1):
            chunk_id = scored_chunk.chunk.chunk_id
            chunks_by_id[chunk_id] = scored_chunk.chunk
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    fused = [
        ScoredChunk(chunk=chunks_by_id[chunk_id], score=score)
        for chunk_id, score in fused_scores.items()
    ]
    fused.sort(key=lambda sc: sc.score, reverse=True)
    return fused


class HybridRetriever:
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        fetch_depth: int = DEFAULT_FETCH_DEPTH,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self._bm25 = bm25_retriever
        self._dense = dense_retriever
        self._fetch_depth = fetch_depth
        self._rrf_k = rrf_k

    def index(self, chunks: list[Chunk]) -> None:
        self._bm25.index(chunks)
        self._dense.index(chunks)

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
        # Restricted to a document, both rankings cover all of its passages
        # and ranks are counted within the document before fusing. No count
        # is kept here: the runner indexes the parts, not the hybrid.
        fetch_k = self._fetch_depth if doc_id is None else sys.maxsize
        bm25_ranked = self._bm25.query(question, fetch_k, doc_id)
        dense_ranked = self._dense.query(question, fetch_k, doc_id)
        return reciprocal_rank_fusion([bm25_ranked, dense_ranked], rrf_k=self._rrf_k)[:k]
