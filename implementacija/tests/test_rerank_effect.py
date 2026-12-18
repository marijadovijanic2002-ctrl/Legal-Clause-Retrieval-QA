import random

import pytest

from src.data.schema import GoldSpan, Query
from src.eval import rerank_effect, runlog, tables
from src.eval.runlog import Candidate, QueryLog

# Gold: docA [100, 200), 100 characters. The reranker sees ranks 1-3 (rerank_depth 3).
QUERY = Query("q", "docA", "?", [GoldSpan(100, 200)], "legalbenchrag_cuad")


def cand(rank, doc, start, end, rerank_rank=None):
    return Candidate(rank=rank, chunk_id=f"{doc}::{rank}", doc_id=doc, start=start, end=end, score=1.0 / rank,
                     rerank_rank=rerank_rank, rerank_score=None if rerank_rank is None else 1.0 / rerank_rank)


LOG = QueryLog("lb", "q", "legalbenchrag_cuad", "docA", [
    cand(1, "docA", 0, 100, rerank_rank=2),    # no gold
    cand(2, "docA", 170, 250, rerank_rank=3),  # gold 170-200: 30
    cand(3, "docA", 90, 160, rerank_rank=1),   # gold 100-160: 60
    cand(4, "docB", 0, 100),                   # other document, outside the reranker's input
    cand(5, "docA", 160, 175),                 # gold 160-175, outside the reranker's input
], first_stage_ms=1.0)


def test_decomposition_at_k1():
    d = rerank_effect.query_decomposition(LOG, QUERY, "k", 1, deep_rank=2)
    assert d["gold_chars"] == 100
    assert (d["recall_first"], d["recall_rerank"]) == (0.0, 0.6)
    assert (d["gained"], d["lost"], d["change"]) == pytest.approx((0.6, 0.0, 0.6))
    assert d["recall_pool"] == pytest.approx(0.9)  # 100-160 and 170-200; 160-170 never reaches the reranker
    assert (d["missed_candidates"], d["missed_order"]) == pytest.approx((0.1, 0.3))
    assert (d["n_relevant_first"], d["n_relevant_rerank"], d["n_lifted"], d["n_lifted_deep"], d["n_demoted"]) == (0, 1, 1, 1, 0)


def test_decomposition_at_k2_has_gains_and_losses():
    d = rerank_effect.query_decomposition(LOG, QUERY, "k", 2, deep_rank=2)
    assert (d["recall_first"], d["recall_rerank"]) == pytest.approx((0.3, 0.6))
    assert (d["gained"], d["lost"]) == pytest.approx((0.6, 0.3))  # rank 3 lifted in, rank 2 pushed out
    assert (d["n_lifted"], d["n_lifted_deep"], d["n_demoted"]) == (1, 1, 1)


def test_decomposition_at_a_character_budget():
    d = rerank_effect.query_decomposition(LOG, QUERY, "chars", 100, deep_rank=2)
    # first stage: rank 1 fills the budget; reranked: rank 3 (70 chars) + the first 30 chars of rank 1
    assert (d["recall_first"], d["recall_rerank"]) == pytest.approx((0.0, 0.6))


def random_log(rng: random.Random, n: int = 30, rerank_depth: int = 12) -> tuple[QueryLog, Query]:
    gold = [GoldSpan(s, s + rng.randrange(10, 120)) for s in rng.sample(range(0, 2000, 50), 3)]
    starts = [rng.randrange(0, 2000) for _ in range(n)]
    order = list(range(1, rerank_depth + 1))
    rng.shuffle(order)
    candidates = [
        cand(i + 1, rng.choice(["docA", "docA", "docB"]), s, s + rng.randrange(50, 300),
             rerank_rank=order[i] if i < rerank_depth else None)
        for i, s in enumerate(starts)
    ]
    query = Query("q", "docA", "?", gold, "cuad")
    return QueryLog("cuad", "q", "cuad", "docA", candidates, first_stage_ms=1.0), query


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("cut, depth", [("k", 1), ("k", 5), ("k", 10), ("chars", 500), ("chars", 2500)])
def test_identities_hold(seed, cut, depth):
    log, query = random_log(random.Random(seed))
    d = rerank_effect.query_decomposition(log, query, cut, depth, deep_rank=10)
    assert d["change"] == pytest.approx(d["gained"] - d["lost"])
    assert 1 - d["recall_rerank"] == pytest.approx(d["missed_candidates"] + d["missed_order"])
    assert d["recall_rerank"] <= d["recall_pool"] + 1e-12
    assert min(d["gained"], d["lost"], d["missed_candidates"], d["missed_order"]) >= -1e-12


@pytest.mark.parametrize("seed", range(10))
def test_recalls_agree_with_o2_tables(seed):
    log, query = random_log(random.Random(seed))
    logged = runlog.LoggedFile("cuad", "rcts", "bm25", [log], [False, True])
    gold = {("cuad", "q"): query}
    o2 = {(r["rerank"], r["cut"], r["depth"]): r["recall_unique"]
          for r in tables.per_query_rows(logged, gold, [1, 5, 10], [500, 2500])}
    for row in rerank_effect.per_query_rows(logged, gold, [1, 5, 10], [500, 2500]):
        assert row["recall_first"] == pytest.approx(o2[(False, row["cut"], row["depth"])])
        assert row["recall_rerank"] == pytest.approx(o2[(True, row["cut"], row["depth"])])


def test_summary_counts_and_candidate_share():
    logged = runlog.LoggedFile("lb", "naive", "bm25", [LOG], [False, True])
    rows = rerank_effect.per_query_rows(logged, {("lb", "q"): QUERY}, [1, 2], [])
    (k1, k2) = rerank_effect.summarize(rows)
    assert (k1["n_queries"], k1["n_rose"], k1["n_dropped"], k1["n_unchanged"]) == (1, 1, 0, 0)
    assert k1["candidate_share_of_miss"] == pytest.approx(0.1 / 0.4)
    assert k2["depth"] == 2 and set(k2) == set(rerank_effect.SUMMARY_FIELDS)


def test_runs_without_reranking_give_no_rows():
    logged = runlog.LoggedFile("lb", "naive", "bm25", [LOG], [False])
    assert rerank_effect.per_query_rows(logged, {("lb", "q"): QUERY}, [1], []) == []
