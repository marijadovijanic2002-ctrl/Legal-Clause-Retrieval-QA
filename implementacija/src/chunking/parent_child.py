"""Variant C of structure-aware chunking: parent-child retrieval (plan step O8.6).

The index holds child passages (variant A clauses, ``struct_a``); a
retrieved child returns its parent, the whole provision it belongs to
(variant B, ``struct_b``: a clause such as 2.1 or Section 4.1 with its
enumerations), cut to the budget like every other splitter.

C needs no index or embeddings of its own: ``expand_log`` turns a child
query log into a parent query log.

- First-stage ranking: parents in the order their first child appears;
  a parent's score is that child's score.
- Reranked ranking: the reranker scores the children, as it would in a
  parent-child system; parents follow in the order their first child
  appears among the reranked children, with that child's rerank score.
  The parents of the reranker's input form the pool.

Each child maps to the parent it overlaps most. Children rarely cross
provisions, since variant A merges short pieces only within a section.
Like variant B, C returns passages of natural length, so compare it only at
character budgets.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence

from src.chunking.naive import Chunk
from src.eval.runlog import Candidate, QueryLog


def parent_map(children: Sequence[Chunk], parents: Sequence[Chunk]) -> dict[str, Chunk]:
    """Child chunk_id -> the parent of the same document it overlaps most
    (the first such parent on ties; the nearest preceding one if none overlaps)."""
    by_doc: dict[str, list[Chunk]] = {}
    for p in parents:
        by_doc.setdefault(p.doc_id, []).append(p)
    starts = {}
    for doc_id, ps in by_doc.items():
        ps.sort(key=lambda p: p.start_char)
        starts[doc_id] = [p.start_char for p in ps]

    mapping = {}
    for child in children:
        ps = by_doc.get(child.doc_id)
        if not ps:
            raise ValueError(f"No parent passages for document {child.doc_id}")
        first = max(0, bisect.bisect_right(starts[child.doc_id], child.start_char) - 1)
        best, best_overlap = ps[first], -1
        for p in ps[first:]:
            if p.start_char >= child.end_char:
                break
            overlap = min(p.end_char, child.end_char) - max(p.start_char, child.start_char)
            if overlap > best_overlap:
                best, best_overlap = p, overlap
        mapping[child.chunk_id] = best
    return mapping


def _renamed(parent_id: str, name: str) -> str:
    doc_id, _, index = parent_id.rsplit("::", 2)
    return f"{doc_id}::{name}::{index}"


def expand_log(log: QueryLog, parent_of: dict[str, Chunk], name: str = "struct_c") -> QueryLog:
    first: dict[str, dict] = {}
    for child in sorted(log.candidates, key=lambda c: c.rank):
        parent = parent_of[child.chunk_id]
        if parent.chunk_id not in first:
            first[parent.chunk_id] = {"parent": parent, "rank": len(first) + 1, "score": child.score}

    reranked: dict[str, tuple[int, float | None]] = {}
    for child in sorted((c for c in log.candidates if c.rerank_rank is not None), key=lambda c: c.rerank_rank):
        parent_id = parent_of[child.chunk_id].chunk_id
        if parent_id not in reranked:
            reranked[parent_id] = (len(reranked) + 1, child.rerank_score)

    candidates = []
    for parent_id, entry in first.items():
        parent = entry["parent"]
        rerank_rank, rerank_score = reranked.get(parent_id, (None, None))
        candidates.append(
            Candidate(
                rank=entry["rank"],
                chunk_id=_renamed(parent_id, name),
                doc_id=parent.doc_id,
                start=parent.start_char,
                end=parent.end_char,
                score=entry["score"],
                rerank_rank=rerank_rank,
                rerank_score=rerank_score,
            )
        )
    return QueryLog(
        dataset=log.dataset,
        query_id=log.query_id,
        source=log.source,
        doc_id=log.doc_id,
        candidates=candidates,
        first_stage_ms=log.first_stage_ms,
        rerank_ms=log.rerank_ms,
    )
