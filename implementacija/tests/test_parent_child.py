import random

import pytest

from src.chunking.naive import Chunk
from src.chunking.parent_child import expand_log, parent_map
from src.chunking.structural import chunk_struct_a, chunk_struct_b
from src.data.schema import Document
from src.eval import run_experiments, runlog
from src.eval.runlog import Candidate, QueryLog
from test_structure import CONTRACT


def chunk(doc_id, name, i, start, end):
    return Chunk(f"{doc_id}::{name}::{i}", doc_id, "x" * (end - start), start, end)


PARENTS = [chunk("d", "struct_b", 0, 0, 100), chunk("d", "struct_b", 1, 101, 300), chunk("d", "struct_b", 2, 301, 400)]
CHILDREN = [
    chunk("d", "struct_a", 0, 0, 60),
    chunk("d", "struct_a", 1, 61, 100),
    chunk("d", "struct_a", 2, 101, 200),
    chunk("d", "struct_a", 3, 201, 300),
    chunk("d", "struct_a", 4, 301, 400),
    chunk("d", "struct_a", 5, 90, 160),  # crosses parents 0 and 1; mostly in 1
]


def test_parent_map_picks_the_parent_with_most_overlap():
    mapping = parent_map(CHILDREN, PARENTS)
    assert [mapping[c.chunk_id].chunk_id[-1] for c in CHILDREN] == ["0", "0", "1", "1", "2", "1"]
    with pytest.raises(ValueError):
        parent_map([chunk("other", "struct_a", 0, 0, 10)], PARENTS)


def cand(child, rank, rerank_rank=None):
    return Candidate(rank=rank, chunk_id=child.chunk_id, doc_id=child.doc_id, start=child.start_char,
                     end=child.end_char, score=10.0 - rank, rerank_rank=rerank_rank,
                     rerank_score=None if rerank_rank is None else -float(rerank_rank))


def test_expand_log_orders_parents_by_their_first_child():
    c0, c1, c2, c3, c4, _ = CHILDREN
    log = QueryLog("lb", "q", "legalbenchrag_cuad", "d", [
        cand(c2, 1, rerank_rank=2),  # parent 1
        cand(c0, 2, rerank_rank=3),  # parent 0
        cand(c3, 3, rerank_rank=1),  # parent 1 again
        cand(c1, 4),                 # parent 0 again, outside the reranker's input
        cand(c4, 5),                 # parent 2, outside the reranker's input
    ], first_stage_ms=2.0, rerank_ms=1.0)
    out = expand_log(log, parent_map(CHILDREN, PARENTS))
    assert [(c.chunk_id, c.rank, c.rerank_rank) for c in out.candidates] == [
        ("d::struct_c::1", 1, 1),     # first child at rank 1; reranked first via c3
        ("d::struct_c::0", 2, 2),
        ("d::struct_c::2", 3, None),  # no child of it was reranked: outside the pool
    ]
    first = out.candidates[0]
    assert (first.start, first.end, first.score, first.rerank_score) == (101, 300, 9.0, -1.0)
    assert (out.first_stage_ms, out.rerank_ms, out.query_id) == (2.0, 1.0, "q")
    assert [c.chunk_id for c in runlog.ranking(out, rerank=True)] == ["d::struct_c::1", "d::struct_c::0"]


def test_structural_children_sit_inside_their_provisions():
    d = Document("d", CONTRACT, "cuad")
    children, parents = chunk_struct_a(d, max_len=200, min_len=60), chunk_struct_b(d, min_len=60)
    mapping = parent_map(children, parents)
    for c in children:
        p = mapping[c.chunk_id]
        assert p.start_char <= c.start_char and c.end_char <= p.end_char


@pytest.mark.parametrize("seed", range(10))
def test_every_child_overlaps_its_parent(seed):
    rng = random.Random(seed)
    blocks = [rng.choice(["", f"{i}. ", f"{i}.1 ", "(a) "]) + " ".join(rng.choice(["Term", "shall", "pay."]) for _ in range(rng.randrange(1, 90)))
              for i in range(rng.randrange(3, 20))]
    d = Document("d", "\n\n".join(blocks), "cuad")
    children, parents = chunk_struct_a(d, max_len=150, min_len=40), chunk_struct_b(d, min_len=40)
    mapping = parent_map(children, parents)
    for c in children:
        p = mapping[c.chunk_id]
        assert min(p.end_char, c.end_char) > max(p.start_char, c.start_char)


def test_config_checks_for_derived_chunkings():
    params = {"struct_a": {}, "struct_b": {}, "struct_c": {"child": "struct_a", "parent": "struct_b"}}
    run_experiments.check_chunkings({"chunking": ["struct_a", "struct_c"], "chunk_params": params})
    with pytest.raises(ValueError, match="child"):
        run_experiments.check_chunkings({"chunking": ["naive", "struct_c"], "chunk_params": params})
    with pytest.raises(ValueError, match="Unknown"):
        run_experiments.check_chunkings({"chunking": ["semantic"], "chunk_params": params})
    with pytest.raises(ValueError, match="parent"):
        run_experiments.check_chunkings({"chunking": ["struct_a", "struct_c"],
                                         "chunk_params": {"struct_a": {}, "struct_c": {"child": "struct_a", "parent": "struct_b"}}})
