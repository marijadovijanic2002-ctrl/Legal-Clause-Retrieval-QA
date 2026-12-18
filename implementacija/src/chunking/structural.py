"""Structure-aware chunking (plan step O8), on the units of ``structure.parse``.

Variant A, same length as the baselines (``chunk_struct_a``): every
structural unit is a passage; a unit longer than ``max_len`` characters is
split recursively at paragraph breaks, then sentence ends, then ``;``/``:``,
then spaces, packing consecutive pieces up to ``max_len``. Passages shorter
than ``min_len`` are merged with the next passage of the same section, or
else the previous one, if the merged passage still fits in ``max_len``.

Variant B, natural length (``chunk_struct_b``): every provision is one
passage, with its enumerated items and definitions and no length limit;
short ones merge with a neighbor in the same section the same way, without
a length limit. Because its passages vary widely in length, compare it with
other splitters only at equal character budgets.

Passages are contiguous, do not overlap, and are trimmed of surrounding
whitespace; offsets refer to the original document text, as for the other
splitters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.chunking.naive import Chunk
from src.chunking.structure import Unit, parse
from src.data.schema import Document

# Split points in order of preference; each pattern's match end is where a new piece begins.
SPLIT_LEVELS = [
    re.compile(r"\n[ \t]*\n\s*"),  # paragraphs
    re.compile(r"(?<=[.!?])[\"”')\]]*\s+(?=[\"“(\[]?[A-Z0-9])"),  # sentences
    re.compile(r"(?<=[;:])\s+"),  # clauses within a sentence
    re.compile(r"\s+"),  # words
]


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    section: int

    @property
    def length(self) -> int:
        return self.end - self.start


def split_span(text: str, start: int, end: int, max_len: int, level: int = 0) -> list[tuple[int, int]]:
    """Cuts [start, end) into consecutive spans of at most ``max_len``
    characters, at the most preferred split points that suffice."""
    if end - start <= max_len:
        return [(start, end)]
    if level == len(SPLIT_LEVELS):
        return [(s, min(s + max_len, end)) for s in range(start, end, max_len)]
    points = [m.end() for m in SPLIT_LEVELS[level].finditer(text, start, end) if start < m.end() < end]
    if not points:
        return split_span(text, start, end, max_len, level + 1)

    bounds = [start, *points, end]
    spans: list[tuple[int, int]] = []
    current: list[int] | None = None
    for s, e in zip(bounds, bounds[1:]):
        if e - s > max_len:
            if current:
                spans.append((current[0], current[1]))
                current = None
            spans.extend(split_span(text, s, e, max_len, level + 1))
        elif current is None:
            current = [s, e]
        elif e - current[0] <= max_len:
            current[1] = e
        else:
            spans.append((current[0], current[1]))
            current = [s, e]
    if current:
        spans.append((current[0], current[1]))
    return spans


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _fits(start: int, end: int, max_len: int | None) -> bool:
    return max_len is None or end - start <= max_len


def merge_short(pieces: list[_Piece], min_len: int, max_len: int | None) -> list[_Piece]:
    """Merges pieces shorter than ``min_len`` into the next piece of the same
    section, else the previous one, while the result fits ``max_len``."""
    out: list[_Piece] = []
    pending: _Piece | None = None

    def attach_back(piece: _Piece) -> None:
        if out and out[-1].section == piece.section and _fits(out[-1].start, piece.end, max_len):
            out[-1] = _Piece(out[-1].start, piece.end, piece.section)
        else:
            out.append(piece)

    for piece in pieces:
        if pending is not None:
            if pending.section == piece.section and _fits(pending.start, piece.end, max_len):
                piece = _Piece(pending.start, piece.end, piece.section)
            else:
                attach_back(pending)
            pending = None
        if piece.length < min_len:
            pending = piece
            continue
        out.append(piece)
    if pending is not None:
        attach_back(pending)
    return out


def _to_chunks(document: Document, pieces: list[_Piece], name: str) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{document.doc_id}::{name}::{i}",
            doc_id=document.doc_id,
            text=document.text[p.start : p.end],
            start_char=p.start,
            end_char=p.end,
        )
        for i, p in enumerate(pieces)
    ]


def struct_a_pieces(document: Document, units: list[Unit], max_len: int, min_len: int) -> list[_Piece]:
    text = document.text
    pieces = []
    for unit in units:
        for s, e in split_span(text, unit.start, unit.end, max_len):
            s, e = _trimmed(text, s, e)
            if s < e:
                pieces.append(_Piece(s, e, unit.section))
    return merge_short(pieces, min_len, max_len)


def struct_b_pieces(units: list[Unit], min_len: int) -> list[_Piece]:
    provisions: dict[int, _Piece] = {}
    for unit in units:
        p = provisions.get(unit.provision)
        provisions[unit.provision] = (
            _Piece(unit.start, unit.end, unit.section) if p is None else _Piece(p.start, unit.end, p.section)
        )
    return merge_short(list(provisions.values()), min_len, None)


def chunk_struct_a(document: Document, max_len: int = 500, min_len: int = 100) -> list[Chunk]:
    return _to_chunks(document, struct_a_pieces(document, parse(document), max_len, min_len), "struct_a")


def chunk_struct_b(document: Document, min_len: int = 100) -> list[Chunk]:
    return _to_chunks(document, struct_b_pieces(parse(document), min_len), "struct_b")
