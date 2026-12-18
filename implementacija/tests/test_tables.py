import csv
import json

import pytest

from src.data.schema import GoldSpan, Query
from src.eval import runlog, tables
from src.eval.runlog import Candidate, QueryLog

# Two overlapping windows of 100 characters (stride 80) over a gold span
# that sits in their overlap: R_k double-counts it, R_unique does not.
GOLD = {
    ("lb", "q1"): Query("q1", "A", "?", [GoldSpan(85, 95)], "legalbenchrag_cuad"),
    ("lb", "q2"): Query("q2", "B", "?", [GoldSpan(0, 40)], "legalbenchrag_maud"),
}


def cand(rank, doc, start, end, rerank_rank=None):
    return Candidate(rank=rank, chunk_id=f"{doc}::{start}", doc_id=doc, start=start, end=end, score=1.0 / rank,
                     rerank_rank=rerank_rank, rerank_score=None if rerank_rank is None else -rerank_rank)


LOGS = [
    QueryLog("lb", "q1", "legalbenchrag_cuad", "A",
             [cand(1, "A", 0, 100, 2), cand(2, "A", 80, 180, 1), cand(3, "B", 0, 100, 3)], first_stage_ms=1.0),
    QueryLog("lb", "q2", "legalbenchrag_maud", "B",
             [cand(1, "A", 0, 100, 1), cand(2, "B", 0, 100, 2), cand(3, "B", 80, 180, None)], first_stage_ms=1.0),
]


def logged(chunking="naive", retriever="bm25", logs=LOGS):
    return runlog.LoggedFile("lb", chunking, retriever, logs, [False, True])


def test_per_query_rows_cover_every_cut():
    rows = tables.per_query_rows(logged(), GOLD, k_values=[1, 2], budgets=[150, 1000])
    assert len(rows) == 2 * 2 * (2 + 2)  # rerank x queries x cuts
    assert set(rows[0]) == set(tables.PER_QUERY_FIELDS)

    q1_k2 = next(r for r in rows if r["query_id"] == "q1" and not r["rerank"] and r["cut"] == "k" and r["depth"] == 2)
    assert (q1_k2["recall"], q1_k2["recall_unique"]) == (2.0, 1.0)
    assert (q1_k2["retrieved_chars"], q1_k2["unique_retrieved_chars"]) == (200, 180)

    q1_b150 = next(r for r in rows if r["query_id"] == "q1" and not r["rerank"] and r["cut"] == "chars" and r["depth"] == 150)
    assert (q1_b150["n_passages"], q1_b150["retrieved_chars"], q1_b150["unique_retrieved_chars"]) == (2, 150, 130)


def test_k_cut_means_equal_results_csv():
    """summary.csv at cut=k must agree with results.csv (paper 1 metric)."""
    summary = tables.summarize(tables.per_query_rows(logged(), GOLD, [1, 2], [500]))
    results = runlog.summarize(LOGS, GOLD, "naive", "bm25", [1, 2], [False, True])
    for r in results:
        s = next(s for s in summary if s["cut"] == "k" and s["depth"] == r["k"] and s["rerank"] == r["rerank"])
        assert (s["precision"], s["recall"], s["n_queries"]) == (r["precision"], r["recall"], r["n_queries"])


def test_candidate_depths_are_first_stage_prefixes():
    rows = tables.per_query_rows(logged(), GOLD, k_values=[1], budgets=[], candidate_depths=[2, 3])
    candidates = [r for r in rows if r["cut"] == "candidates"]
    assert {(r["rerank"], r["depth"]) for r in candidates} == {(False, 2), (False, 3)}
    q1_top2 = next(r for r in candidates if r["query_id"] == "q1" and r["depth"] == 2)
    assert q1_top2["recall_unique"] == 1.0 and q1_top2["n_passages"] == 2


def test_candidate_depths_are_limited_by_the_logged_depth():
    run_config = {"candidate_depth": 50, "config": {"candidate_depths": [20, 50, 100]}}
    assert tables.candidate_depths(run_config) == [20, 50]
    assert tables.candidate_depths({"config": {}}) == tables.DEFAULT_CANDIDATE_DEPTHS


def summary_row(chunking, retriever, rerank, recall, recall_unique, precision=0.1, precision_unique=0.1):
    return {"dataset": "lb", "chunking": chunking, "retriever": retriever, "rerank": rerank, "cut": "k", "depth": 5,
            "n_queries": 10, "recall": recall, "recall_unique": recall_unique, "precision": precision,
            "precision_unique": precision_unique, "n_passages": 5, "retrieved_chars": 2500,
            "unique_retrieved_chars": 2400}


def test_comparisons_flag_where_double_counting_flips_the_direction():
    summary = [
        summary_row("naive", "bm25", False, recall=0.30, recall_unique=0.20),
        summary_row("rcts", "bm25", False, recall=0.25, recall_unique=0.22),
    ]
    rows = tables.comparisons(summary)
    chunking_recall = next(r for r in rows if r["family"] == "chunking" and r["metric"] == "recall")
    assert (chunking_recall["baseline"], chunking_recall["variant"]) == ("naive", "rcts")
    assert chunking_recall["diff"] == pytest.approx(-0.05)
    assert chunking_recall["diff_unique"] == pytest.approx(0.02)
    assert chunking_recall["direction_changes"] is True
    assert chunking_recall["chunking"] == "" and chunking_recall["retriever"] == "bm25"

    chunking_precision = next(r for r in rows if r["family"] == "chunking" and r["metric"] == "precision")
    assert chunking_precision["direction_changes"] is False  # both a tie
    assert {r["family"] for r in rows} == {"chunking"}  # one value of rerank and retriever: nothing to compare


def test_comparison_pairs_follow_config_order():
    summary = [summary_row("naive", r, rr, 0.2, 0.2) for r in ("bm25", "dense", "hybrid") for rr in (False, True)]
    rows = tables.comparisons(summary)
    rerank_pairs = {(r["baseline"], r["variant"]) for r in rows if r["family"] == "rerank"}
    retriever_pairs = {(r["baseline"], r["variant"]) for r in rows if r["family"] == "retriever"}
    assert rerank_pairs == {(False, True)}
    assert retriever_pairs == {("bm25", "dense"), ("bm25", "hybrid"), ("dense", "hybrid")}


def test_contrasts_reproduce_paper_1_table_3_layout():
    """Per retriever: 2 collections x 2 splitters x 3 cutoffs = 12 rerank differences."""
    summary = []
    for dataset in ("lb", "cuad"):
        for chunking in ("naive", "rcts"):
            for rerank in (False, True):
                for k in (1, 5, 10):
                    shift = (0.05 if dataset == "lb" else -0.05) if rerank else 0.0
                    summary.append({
                        "dataset": dataset, "chunking": chunking, "retriever": "bm25", "rerank": rerank,
                        "cut": "k", "depth": k, "n_queries": 15,
                        "recall": 0.2 + shift, "recall_unique": 0.2 + (0.01 if rerank else 0.0),
                        "precision": 0.1, "precision_unique": 0.1,
                    })
    rows = tables.contrasts(tables.comparisons(summary))
    rerank_recall = next(r for r in rows if r["family"] == "rerank" and r["metric"] == "recall")
    assert (rerank_recall["baseline"], rerank_recall["variant"], rerank_recall["retriever"]) == (False, True, "bm25")
    assert rerank_recall["n"] == 12
    assert rerank_recall["mean_diff"] == pytest.approx(0.0)
    assert rerank_recall["n_positive"] == 6  # gains on lb, losses on cuad
    assert rerank_recall["mean_diff_unique"] == pytest.approx(0.01)
    assert rerank_recall["n_positive_unique"] == 12
    assert rerank_recall["n_direction_changes"] == 6

    chunking_recall = next(r for r in rows if r["family"] == "chunking" and r["metric"] == "recall")
    assert (chunking_recall["n"], chunking_recall["n_positive"], chunking_recall["n_direction_changes"]) == (12, 0, 0)
    assert {r["family"] for r in rows} == {"rerank", "chunking"}


def test_best_reports_whether_r_k_picks_the_same_configuration():
    summary = [
        summary_row("naive", "bm25", False, recall=0.40, recall_unique=0.20),
        summary_row("rcts", "bm25", False, recall=0.30, recall_unique=0.25),
    ]
    (row,) = tables.best(summary)
    assert row["best"] == "rcts/bm25/no-rerank" and row["best_by_recall"] == "naive/bm25/no-rerank"
    assert row["same_best"] is False and row["recall_unique"] == 0.25


def test_best_counts_a_tie_under_r_unique_as_the_same_choice():
    summary = [
        summary_row("naive", "bm25", False, recall=0.30, recall_unique=0.25),
        summary_row("rcts", "bm25", False, recall=0.40, recall_unique=0.25),
    ]
    (row,) = tables.best(summary)
    assert row["best"] == "naive/bm25/no-rerank" and row["best_by_recall"] == "rcts/bm25/no-rerank"
    assert row["same_best"] is True


def test_write_tables_from_run_directory(tmp_path):
    config = {"datasets": ["lb"], "chunking": ["naive"], "retrievers": ["bm25"], "rerank": [False, True],
              "k_values": [1, 2], "budgets": [150]}
    (tmp_path / runlog.RUN_CONFIG_FILE).write_text(json.dumps({"config": config}), encoding="utf-8")
    runlog.write_gold(tmp_path / runlog.GOLD_FILE, {"lb": [GOLD[("lb", "q1")], GOLD[("lb", "q2")]]})
    runlog.write_query_logs(runlog.candidates_path(tmp_path, "lb", "naive", "bm25"), LOGS)

    out_dir = tables.write_tables(tmp_path)
    with open(out_dir / "summary.csv", encoding="utf-8") as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 2 * 3 + 3  # rerank x (2 k + 1 budget) + 3 candidate depths without rerank
    assert all(row["recall_unique"] != "" for row in summary)
    assert {row["cut"] for row in summary} == {"k", "chars", "candidates"}
    assert {row["rerank"] for row in summary if row["cut"] == "candidates"} == {"False"}
    for name in ("per_query", "comparisons", "contrasts", "best"):
        assert (out_dir / f"{name}.csv").exists()

    # --budgets overrides the config
    rows = tables.build_tables(tmp_path, budgets=[100, 200])["summary"]
    assert sorted({r["depth"] for r in rows if r["cut"] == "chars"}) == [100, 200]
