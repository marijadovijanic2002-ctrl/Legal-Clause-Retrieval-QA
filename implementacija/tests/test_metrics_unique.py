import random

import pytest

from src.chunking.naive import Chunk, chunk_naive
from src.data.schema import Document, GoldSpan
from src.eval.metrics import (
    cut_to_budget,
    intersect_intervals,
    intersection_length,
    merge_intervals,
    precision_recall,
    total_length,
    unique_length,
    unique_precision_recall,
)


def chunk(doc_id: str, start: int, end: int) -> Chunk:
    return Chunk(chunk_id=f"{doc_id}::{start}", doc_id=doc_id, text="x" * (end - start), start_char=start, end_char=end)


def test_paper_example_target_inside_window_overlap():
    """Plan O2.3: a 30-character target inside the overlap of two fixed
    windows gives R_k = 2 and R_unique = 1."""
    doc = Document("d", "a" * 1000, "cuad")
    windows = chunk_naive(doc, chunk_size=500, chunk_overlap=50)
    assert [(c.start_char, c.end_char) for c in windows[:2]] == [(0, 500), (450, 950)]
    gold = [GoldSpan(460, 490)]

    p_k, r_k = precision_recall(windows[:2], gold, "d")
    p_u, r_u = unique_precision_recall(windows[:2], gold, "d")
    assert r_k == 2.0 and r_u == 1.0
    assert p_k == pytest.approx(60 / 1000)  # 30 relevant characters counted twice over 1000 retrieved
    assert p_u == pytest.approx(30 / 950)  # 30 distinct relevant over 950 distinct retrieved


@pytest.mark.parametrize(
    "intervals, expected",
    [
        ([], []),
        ([(5, 9), (0, 3)], [(0, 3), (5, 9)]),
        ([(0, 5), (5, 9)], [(0, 9)]),  # touching
        ([(0, 10), (2, 4)], [(0, 10)]),  # nested
        ([(3, 3), (4, 2)], []),  # empty / inverted
        ([(0, 4), (2, 6), (8, 9), (9, 12)], [(0, 6), (8, 12)]),
    ],
)
def test_merge_intervals(intervals, expected):
    assert merge_intervals(intervals) == expected


def _chars(intervals) -> set[int]:
    return {i for s, e in intervals for i in range(s, e)}


def _random_intervals(rng: random.Random, n: int, size: int = 200):
    out = []
    for _ in range(n):
        s = rng.randrange(size)
        out.append((s, s + rng.randrange(0, 40)))
    return out


@pytest.mark.parametrize("seed", range(50))
def test_interval_arithmetic_matches_brute_force(seed):
    rng = random.Random(seed)
    a, b = _random_intervals(rng, rng.randrange(0, 8)), _random_intervals(rng, rng.randrange(0, 8))
    ma, mb = merge_intervals(a), merge_intervals(b)
    assert total_length(ma) == len(_chars(a))
    assert intersection_length(ma, mb) == len(_chars(a) & _chars(b))
    both = intersect_intervals(ma, mb)
    assert _chars(both) == _chars(a) & _chars(b)
    assert both == merge_intervals(both)  # sorted and disjoint


@pytest.mark.parametrize("seed", range(50))
def test_unique_metrics_match_brute_force(seed):
    rng = random.Random(seed)
    retrieved = [chunk(rng.choice("AB"), s, e) for s, e in _random_intervals(rng, rng.randrange(0, 10)) if e > s]
    gold = [GoldSpan(s, e) for s, e in _random_intervals(rng, rng.randrange(1, 4)) if e > s] or [GoldSpan(0, 1)]

    gold_chars = _chars((g.start_char, g.end_char) for g in gold)
    retrieved_chars = {(c.doc_id, i) for c in retrieved for i in range(c.start_char, c.end_char)}
    relevant = {i for d, i in retrieved_chars if d == "A"} & gold_chars

    p, r = unique_precision_recall(retrieved, gold, "A")
    assert p == pytest.approx(len(relevant) / len(retrieved_chars) if retrieved_chars else 0.0)
    assert r == pytest.approx(len(relevant) / len(gold_chars))
    assert unique_length(retrieved) == len(retrieved_chars)
    assert 0.0 <= p <= 1.0 and 0.0 <= r <= 1.0


def test_other_documents_count_only_in_the_precision_denominator():
    retrieved = [chunk("A", 0, 100), chunk("B", 0, 100)]  # same offsets, different documents
    p, r = unique_precision_recall(retrieved, [GoldSpan(0, 50)], "A")
    assert (p, r) == (50 / 200, 1.0)
    assert unique_length(retrieved) == 200


def test_overlapping_gold_spans_are_merged():
    # CUAD can list overlapping answers; R_unique stays within [0, 1].
    gold = [GoldSpan(0, 100), GoldSpan(50, 150)]
    p_u, r_u = unique_precision_recall([chunk("A", 0, 150)], gold, "A")
    _, r_k = precision_recall([chunk("A", 0, 150)], gold, "A")
    assert (p_u, r_u) == (1.0, 1.0)
    assert r_k == 1.0  # 200 overlap over 200 summed gold length


def test_empty_cases():
    assert unique_precision_recall([], [GoldSpan(0, 10)], "A") == (0.0, 0.0)
    assert unique_precision_recall([chunk("A", 0, 10)], [], "A") == (0.0, 0.0)


def test_budget_takes_passages_in_rank_order_and_cuts_the_last():
    ranked = [chunk("A", 0, 500), chunk("A", 450, 950), chunk("B", 0, 500)]
    cut = cut_to_budget(ranked, 700)
    assert [(c.doc_id, c.start_char, c.end_char) for c in cut] == [("A", 0, 500), ("A", 450, 650)]
    assert cut[1].text == "x" * 200
    assert sum(c.end_char - c.start_char for c in cut) == 700


def test_budget_counts_overlap_as_spent():
    # Two overlapping windows spend 1000 characters of budget on 950 distinct ones.
    ranked = [chunk("A", 0, 500), chunk("A", 450, 950), chunk("A", 900, 1400)]
    cut = cut_to_budget(ranked, 1000)
    assert len(cut) == 2 and unique_length(cut) == 950


def test_budget_boundaries():
    ranked = [chunk("A", 0, 500), chunk("A", 500, 1000)]
    assert len(cut_to_budget(ranked, 500)) == 1  # exactly filled: no empty extra passage
    assert cut_to_budget(ranked, 5000) == ranked  # ranking shorter than the budget
    assert cut_to_budget([], 500) == []
    with pytest.raises(ValueError):
        cut_to_budget(ranked, 0)
