from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer, models

from src.chunking.naive import Chunk
from src.eval.provenance import PINNED_REVISIONS
from src.retrieval.base import ScoredChunk
from src.retrieval.index import FaissIndex

# Models that are already trained as sentence embedders (asymmetric/siamese
# objective) can be loaded directly. Plain encoder checkpoints like
# LEGAL-BERT need an explicit mean-pooling head on top.
NATIVE_SENTENCE_TRANSFORMER_PREFIXES = ("sentence-transformers/",)


@lru_cache(maxsize=None)
def _load_model(model_name: str) -> SentenceTransformer:
    if model_name.startswith(NATIVE_SENTENCE_TRANSFORMER_PREFIXES):
        return SentenceTransformer(model_name)

    # Generic HF encoder (e.g. nlpaueb/legal-bert-base-uncased): wrap with
    # mean pooling over token embeddings to get a fixed-size sentence vector.
    path = model_name
    if model_name in PINNED_REVISIONS:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            model_name, revision=PINNED_REVISIONS[model_name], allow_patterns=["*.json", "*.txt", "*.safetensors"]
        )
    transformer = models.Transformer(path)
    pooling = models.Pooling(transformer.get_word_embedding_dimension(), pooling_mode="mean")
    return SentenceTransformer(modules=[transformer, pooling])


class DenseRetriever:
    def __init__(self, model_name: str, embed_fn=None) -> None:
        self.model_name = model_name
        self._model = _load_model(model_name)
        self._embed_fn = embed_fn  # optional Chunk -> str override (e.g. metadata-enriched text)
        self._chunks: list[Chunk] = []
        self._index: FaissIndex | None = None

    def _texts(self, chunks: list[Chunk]) -> list[str]:
        if self._embed_fn is None:
            return [chunk.text for chunk in chunks]
        return [self._embed_fn(chunk) for chunk in chunks]

    def index(self, chunks: list[Chunk]) -> None:
        if chunks is self._chunks:
            return  # already indexed on this exact chunk list (e.g. reused by HybridRetriever)
        self._chunks = chunks
        embeddings = self._model.encode(
            self._texts(chunks), normalize_embeddings=True, show_progress_bar=False
        )
        self._index = FaissIndex(dim=embeddings.shape[1])
        self._index.add(np.asarray(embeddings, dtype=np.float32))

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
        if self._index is None:
            raise RuntimeError("DenseRetriever.index() must be called before query()")

        query_embedding = self._model.encode(
            [question], normalize_embeddings=True, show_progress_bar=False
        )[0]

        # When filtering to one document, over-fetch from FAISS then filter,
        # since the index has no notion of per-document scoping.
        fetch_k = len(self._chunks) if doc_id is not None else k
        scores, indices = self._index.search(np.asarray(query_embedding, dtype=np.float32), fetch_k)

        scored: list[ScoredChunk] = []
        for score, idx in zip(scores, indices):
            if idx < 0:
                continue
            chunk = self._chunks[idx]
            if doc_id is not None and chunk.doc_id != doc_id:
                continue
            scored.append(ScoredChunk(chunk=chunk, score=float(score)))
            if doc_id is not None and len(scored) >= k:
                break
        return scored[:k]
