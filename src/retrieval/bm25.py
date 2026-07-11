import re

from rank_bm25 import BM25Okapi

from src.chunking.naive import Chunk
from src.retrieval.base import ScoredChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def index(self, chunks: list[Chunk]) -> None:
        if chunks is self._chunks:
            return  # already indexed on this exact chunk list (e.g. reused by HybridRetriever)
        self._chunks = chunks
        tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
        if self._bm25 is None:
            raise RuntimeError("BM25Retriever.index() must be called before query()")

        scores = self._bm25.get_scores(tokenize(question))
        scored = [
            ScoredChunk(chunk=chunk, score=float(score))
            for chunk, score in zip(self._chunks, scores)
            if doc_id is None or chunk.doc_id == doc_id
        ]
        scored.sort(key=lambda sc: sc.score, reverse=True)
        return scored[:k]
