"""Length-matched control for ``struct_a`` (journal revision, reviewer comment 1).

``chunk_matched`` cuts a document into as many consecutive, non-overlapping
passages as ``struct_a`` does, with the same lengths in a random order. The
number of passages, their lengths and the absence of overlap are those of A;
only where the cuts fall differs, and it ignores the text. A minus this
control is therefore the effect of the position of A's boundaries.

Each A passage owns the text up to the start of the next one, so the slots
tile the document; a passage is a slot trimmed of whitespace, as in A. The
order is drawn per document from ``seed`` and the document id.
"""

from __future__ import annotations

import random

from src.chunking.naive import Chunk
from src.chunking.structural import _trimmed, chunk_struct_a
from src.data.schema import Document


def chunk_matched(document: Document, max_len: int = 500, min_len: int = 100, seed: int = 42) -> list[Chunk]:
    starts = [c.start_char for c in chunk_struct_a(document, max_len, min_len)]
    if not starts:
        return []
    slots = [b - a for a, b in zip(starts, [*starts[1:], len(document.text)])]
    random.Random(f"{seed}:{document.doc_id}").shuffle(slots)

    chunks: list[Chunk] = []
    position = starts[0]
    for slot in slots:
        start, end = _trimmed(document.text, position, position + slot)
        position += slot
        if start < end:
            chunks.append(
                Chunk(f"{document.doc_id}::matched::{len(chunks)}", document.doc_id, document.text[start:end], start, end)
            )
    return chunks
