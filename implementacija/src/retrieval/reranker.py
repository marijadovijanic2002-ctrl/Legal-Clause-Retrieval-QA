from sentence_transformers import CrossEncoder

from src.retrieval.base import Retriever, ScoredChunk

DEFAULT_CANDIDATE_K = 50


class RerankingRetriever:
    """Wraps any first-stage Retriever with a cross-encoder second stage:
    fetch more candidates cheaply, then re-score the smaller candidate set
    with a slower but more accurate cross-encoder. Matches the two-stage
    "retrieve then rerank" pattern from the cited literature (improves
    precision at some recall cost from the smaller candidate pool)."""

    def __init__(
        self,
        base_retriever: Retriever,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        candidate_k: int = DEFAULT_CANDIDATE_K,
        cross_encoder: CrossEncoder | None = None,
    ) -> None:
        self._base = base_retriever
        # Loading a CrossEncoder is expensive; callers building many
        # RerankingRetrievers with the same model_name should load it once
        # and pass it in via `cross_encoder` instead of reloading per instance.
        self._cross_encoder = cross_encoder or CrossEncoder(model_name)
        self._candidate_k = candidate_k

    def index(self, chunks) -> None:
        self._base.index(chunks)

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
        candidate_k = max(self._candidate_k, k)
        candidates = self._base.query(question, candidate_k, doc_id=doc_id)
        if not candidates:
            return []

        pairs = [(question, sc.chunk.text) for sc in candidates]
        rerank_scores = self._cross_encoder.predict(pairs)

        reranked = [
            ScoredChunk(chunk=sc.chunk, score=float(score))
            for sc, score in zip(candidates, rerank_scores)
        ]
        reranked.sort(key=lambda sc: sc.score, reverse=True)
        return reranked[:k]
