from dataclasses import dataclass
from typing import Protocol

from src.chunking.naive import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    """A retriever is indexed once over a corpus of chunks (which may span
    many documents) and queried repeatedly. ``doc_id`` optionally restricts
    results to a single document — used by the demo app's "ask about this
    contract" mode. The evaluation harness leaves it unset to replicate
    LegalBenchRAG's corpus-wide retrieval setup."""

    def index(self, chunks: list[Chunk]) -> None: ...

    def query(self, question: str, k: int, doc_id: str | None = None) -> list[ScoredChunk]: ...
