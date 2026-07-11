import faiss
import numpy as np


class FaissIndex:
    """Thin wrapper around a flat inner-product FAISS index. Embeddings are
    expected to already be L2-normalized, so inner product == cosine
    similarity."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)

    def add(self, embeddings: np.ndarray) -> None:
        self._index.add(embeddings)

    def search(self, query_embedding: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores, indices = self._index.search(query_embedding.reshape(1, -1), k)
        return scores[0], indices[0]
