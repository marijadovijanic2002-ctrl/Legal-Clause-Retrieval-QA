import math

from src.chunking.naive import Chunk
from src.data.schema import GoldSpan, Query
from src.eval import ir_metrics
from src.eval.runlog import Candidate


def cand(rank, doc_id, start, end):
    return Candidate(rank=rank, chunk_id=f"{doc_id}:{start}", doc_id=doc_id, start=start, end=end, score=1.0 / rank)


def chunk(doc_id, start, end):
    return Chunk(chunk_id=f"{doc_id}:{start}", doc_id=doc_id, text="x" * (end - start), start_char=start, end_char=end)


QUERY = Query(query_id="q", doc_id="d", question="?", gold_spans=[GoldSpan(100, 150)])
PASSAGES = [chunk("d", 0, 100), chunk("d", 100, 200), chunk("d", 200, 300)]


def test_graded_gain_is_share_of_passage_and_zero_elsewhere():
    gold = ir_metrics.gold_intervals(QUERY)
    assert ir_metrics.graded_gain("d", 100, 200, QUERY, gold) == 0.5
    assert ir_metrics.graded_gain("other", 100, 200, QUERY, gold) == 0.0


def test_perfect_ranking_scores_one():
    row = ir_metrics.query_row([cand(1, "d", 100, 200), cand(2, "d", 0, 100)], QUERY, PASSAGES)
    assert row["n_relevant"] == 1
    assert row["ndcg_binary"] == 1.0 and row["ndcg_graded"] == 1.0 and row["mrr"] == 1.0
    assert row["doc_recall_1"] == 1.0


def test_relevant_passage_at_rank_two_from_wrong_document_first():
    row = ir_metrics.query_row([cand(1, "e", 100, 200), cand(2, "d", 100, 200)], QUERY, PASSAGES)
    assert row["mrr"] == 0.5
    assert math.isclose(row["ndcg_binary"], 1 / math.log2(3))
    assert row["doc_recall_1"] == 0.0 and row["doc_recall_5"] == 1.0


def test_ideal_comes_from_all_document_passages_not_candidates():
    # Nothing relevant retrieved: nDCG is 0, not undefined, because the ideal uses the document's passages.
    row = ir_metrics.query_row([cand(1, "d", 0, 100)], QUERY, PASSAGES)
    assert row["ndcg_binary"] == 0.0 and row["mrr"] == 0.0


def test_summarize_means_per_configuration():
    rows = [
        {"dataset": "x", "chunking": "naive", "retriever": "bm25", "rerank": False, **dict.fromkeys(ir_metrics.METRICS, v)}
        for v in (0.0, 1.0)
    ]
    [summary] = ir_metrics.summarize(rows)
    assert summary["n_queries"] == 2 and summary["mrr"] == 0.5
