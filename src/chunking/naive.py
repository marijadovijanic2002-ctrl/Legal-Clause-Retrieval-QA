from dataclasses import dataclass

from src.data.schema import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int


def chunk_naive(document: Document, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Chunk]:
    """Fixed-size character chunking, ignoring text structure. Ablation baseline
    against RCTS (see chunking/rcts.py)."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = document.text
    chunks: list[Chunk] = []
    start = 0
    stride = chunk_size - chunk_overlap
    index = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}::naive::{index}",
                doc_id=document.doc_id,
                text=text[start:end],
                start_char=start,
                end_char=end,
            )
        )
        if end == len(text):
            break
        start += stride
        index += 1
    return chunks
