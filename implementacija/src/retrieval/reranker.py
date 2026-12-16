from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.retrieval.base import Retriever, ScoredChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

DEFAULT_CANDIDATE_K = 50


def rerank_order(scores: Sequence[float]) -> list[int]:
    """Indices of the candidates sorted by rerank score, best first.

    Python's sort is stable (also with ``reverse=True``), so candidates with
    equal scores keep their first-stage order. Both ``RerankingRetriever``
    and the per-query run logs (``src/eval/runlog.py``) order candidates
    with this function, so a ranking rebuilt from the logs is the ranking
    the retriever returned.
    """
    return sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)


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
        if cross_encoder is None:
            from sentence_transformers import CrossEncoder  # heavy import, deferred

            cross_encoder = CrossEncoder(model_name)
        self._cross_encoder = cross_encoder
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

        return [
            ScoredChunk(chunk=candidates[i].chunk, score=float(rerank_scores[i]))
            for i in rerank_order(rerank_scores)[:k]
        ]
