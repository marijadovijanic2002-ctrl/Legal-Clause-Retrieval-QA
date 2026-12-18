import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunking.naive import Chunk
from src.retrieval.base import ScoredChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def build_postings(bm25: BM25Okapi) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per term: the passages that contain it and the term's contribution to
    each passage's score, from BM25Okapi's own statistics and with the same
    expression and order of operations as ``BM25Okapi.get_scores``, so every
    contribution is bit-identical. A passage without the term gets exactly
    0.0 there, which is why skipping it leaves the sum unchanged."""
    positions: dict[str, list[int]] = {}
    freqs: dict[str, list[int]] = {}
    for i, frequencies in enumerate(bm25.doc_freqs):
        for term, freq in frequencies.items():
            positions.setdefault(term, []).append(i)
            freqs.setdefault(term, []).append(freq)

    doc_len = np.array(bm25.doc_len)
    postings = {}
    for term, idx in positions.items():
        idx = np.array(idx, dtype=np.int64)
        q_freq = np.array(freqs[term])
        dl = doc_len[idx]
        contribution = (bm25.idf.get(term) or 0) * (
            q_freq * (bm25.k1 + 1) / (q_freq + bm25.k1 * (1 - bm25.b + bm25.b * dl / bm25.avgdl))
        )
        postings[term] = (idx, contribution)
    return postings


class BM25Retriever:
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._doc_rows: dict[str, np.ndarray] = {}

    def index(self, chunks: list[Chunk]) -> None:
        if chunks is self._chunks:
            return  # already indexed on this exact chunk list (e.g. reused by HybridRetriever)
        self._chunks = chunks
        tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._postings = build_postings(self._bm25)
        rows: dict[str, list[int]] = {}
        for i, chunk in enumerate(chunks):
            rows.setdefault(chunk.doc_id, []).append(i)
        self._doc_rows = {doc_id: np.array(r, dtype=np.int64) for doc_id, r in rows.items()}

    def scores(self, question: str) -> np.ndarray:
        """Same values as ``BM25Okapi.get_scores``: contributions added per
        query token, in query order and with repeats."""
        scores = np.zeros(len(self._chunks))
        for token in tokenize(question):
            if token in self._postings:
                idx, contribution = self._postings[token]
                scores[idx] += contribution
        return scores

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
        if self._bm25 is None:
            raise RuntimeError("BM25Retriever.index() must be called before query()")

        scores = self.scores(question)
        rows = np.arange(len(self._chunks)) if doc_id is None else self._doc_rows.get(doc_id, np.array([], dtype=np.int64))
        # A stable sort on -score keeps index order among ties, as Python's
        # stable sort with reverse=True did.
        top = rows[np.argsort(-scores[rows], kind="stable")[:k]]
        return [ScoredChunk(chunk=self._chunks[i], score=float(scores[i])) for i in top]


def reference_query(bm25: BM25Okapi, chunks: list[Chunk], question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
    """The original implementation (rank_bm25's per-passage loop), kept only
    to check that ``BM25Retriever.query`` returns identical results."""
    scores = bm25.get_scores(tokenize(question))
    scored = [
        ScoredChunk(chunk=chunk, score=float(score))
        for chunk, score in zip(chunks, scores)
        if doc_id is None or chunk.doc_id == doc_id
    ]
    scored.sort(key=lambda sc: sc.score, reverse=True)
    return scored[:k]
