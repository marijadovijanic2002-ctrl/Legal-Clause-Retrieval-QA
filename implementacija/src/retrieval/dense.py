from functools import lru_cache
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, models

from src.chunking.naive import Chunk
from src.eval.provenance import PINNED_REVISIONS
from src.retrieval.base import ScoredChunk
from src.retrieval.index import FaissIndex

# Models that are already trained as sentence embedders (asymmetric/siamese
# objective) can be loaded directly. Plain encoder checkpoints like
# LEGAL-BERT need an explicit mean-pooling head on top. The BGE, E5 and GTE
# embedders (plan step O7) ship their own pooling (CLS for BGE, mean for E5
# and GTE) and normalization in modules.json, so they load natively too.
NATIVE_SENTENCE_TRANSFORMER_PREFIXES = ("sentence-transformers/", "BAAI/bge-", "intfloat/e5-", "thenlper/gte-")


@lru_cache(maxsize=None)
def _load_model(model_name: str) -> SentenceTransformer:
    # A model saved by sentence-transformers, such as the Legal SBERT
    # models trained in O9, loads with its own pooling and max_seq_length.
    if model_name.startswith(NATIVE_SENTENCE_TRANSFORMER_PREFIXES) or (Path(model_name) / "modules.json").is_file():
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
    """``query_prefix`` and ``passage_prefix`` follow the model card, e.g.
    "query: " and "passage: " for E5 or BGE's query instruction; the passage
    prefix goes before the whole embedded text, metadata header included.
    Both are empty for the models of paper 1, whose input is unchanged."""

    def __init__(self, model_name: str, embed_fn=None, query_prefix: str = "", passage_prefix: str = "") -> None:
        self.model_name = model_name
        self._model = _load_model(model_name)
        self._embed_fn = embed_fn  # optional Chunk -> str override (e.g. metadata-enriched text)
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self._chunks: list[Chunk] = []
        self._index: FaissIndex | None = None

    def _texts(self, chunks: list[Chunk]) -> list[str]:
        if self._embed_fn is None:
            texts = [chunk.text for chunk in chunks]
        else:
            texts = [self._embed_fn(chunk) for chunk in chunks]
        return [self.passage_prefix + text for text in texts] if self.passage_prefix else texts

    def index(self, chunks: list[Chunk]) -> None:
        if chunks is self._chunks:
            return  # already indexed on this exact chunk list (e.g. reused by HybridRetriever)
        self._chunks = chunks
        self._doc_ids = np.array([chunk.doc_id for chunk in chunks], dtype=object)
        embeddings = self._model.encode(
            self._texts(chunks), normalize_embeddings=True, show_progress_bar=False
        )
        self._index = FaissIndex(dim=embeddings.shape[1])
        self._index.add(np.asarray(embeddings, dtype=np.float32))

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]:
        if self._index is None:
            raise RuntimeError("DenseRetriever.index() must be called before query()")

        query_embedding = self._model.encode(
            [self.query_prefix + question], normalize_embeddings=True, show_progress_bar=False
        )[0]

        # Over the whole index, then filtered to the document: the order is
        # FAISS's order over the corpus, as before, without a Python loop.
        fetch_k = len(self._chunks) if doc_id is not None else k
        scores, indices = self._index.search(np.asarray(query_embedding, dtype=np.float32), fetch_k)
        keep = indices >= 0
        if doc_id is not None:
            keep &= self._doc_ids[np.where(keep, indices, 0)] == doc_id
        scores, indices = scores[keep][:k], indices[keep][:k]
        return [ScoredChunk(chunk=self._chunks[i], score=float(s)) for s, i in zip(scores, indices)]
