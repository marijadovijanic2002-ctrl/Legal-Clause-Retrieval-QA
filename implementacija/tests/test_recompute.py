import json

from src.eval import recompute, runlog
from src.data.schema import GoldSpan, Query

ROWS = [
    {"dataset": "cuad", "chunking": "rcts", "retriever": "bm25", "rerank": False, "k": 5,
     "precision": 0.05, "recall": 0.2, "n_queries": 15},
    {"dataset": "cuad", "chunking": "rcts", "retriever": "bm25", "rerank": True, "k": 5,
     "precision": 0.04, "recall": 0.18, "n_queries": 15},
]


def as_csv_strings(rows):
    """What csv.DictReader gives back: every value a string."""
    return [{key: str(value) for key, value in row.items()} for row in rows]


def test_identical_tables_match():
    result = recompute.compare(ROWS, as_csv_strings(ROWS))
    assert result.ok and result.matched == 2


def test_difference_within_tolerance_matches():
    ref = as_csv_strings(ROWS)
    ref[0]["precision"] = "0.05004"
    assert recompute.compare(ROWS, ref, tolerance=1e-4).ok


def test_difference_beyond_tolerance_is_reported():
    ref = as_csv_strings(ROWS)
    ref[1]["recall"] = "0.1805"
    result = recompute.compare(ROWS, ref, tolerance=1e-4)
    assert not result.ok
    assert [(m[0][3], m[1]) for m in result.mismatches] == [(True, "recall")]
    assert "MISMATCH" in recompute.report(result, 1e-4)


def test_missing_configurations_are_reported():
    result = recompute.compare(ROWS, as_csv_strings(ROWS[:1]))
    assert not result.ok
    assert result.only_ours == [("cuad", "rcts", "bm25", True, 5)]
    assert result.only_reference == []


def test_partial_reference_with_blank_values():
    ref = as_csv_strings(ROWS[1:])
    ref[0]["precision"] = ""  # e.g. a recall quoted in the text of paper 1
    result = recompute.compare(ROWS, ref, partial=True)
    assert result.ok and result.n_values == 1 and len(result.only_ours) == 1
    assert not recompute.compare(ROWS, ref, partial=False).ok

    ref[0]["recall"] = "0.2"
    assert not recompute.compare(ROWS, ref, partial=True).ok


def test_paper1_reference_file_is_well_formed():
    from pathlib import Path

    rows = recompute.read_results(Path(__file__).parents[1] / "reference" / "paper1_reported.csv")
    keys = [recompute.row_key(r) for r in rows]
    assert len(keys) == len(set(keys)) == 21
    for row in rows:
        assert row["dataset"] in {"legalbenchrag", "cuad"} and row["chunking"] in {"naive", "rcts"}
        assert row["retriever"] in {"bm25", "dense_generic", "dense_legalbert", "hybrid_generic", "hybrid_legalbert"}
        assert int(row["k"]) in {1, 5, 10} and row["recall"] != ""


def test_main_recomputes_and_compares(tmp_path, capsys):
    config = {"datasets": ["cuad"], "chunking": ["rcts"], "retrievers": ["bm25"], "rerank": [False], "k_values": [1]}
    (tmp_path / runlog.RUN_CONFIG_FILE).write_text(json.dumps({"config": config}), encoding="utf-8")
    query = Query("q", "d", "?", [GoldSpan(0, 10)], "cuad")
    runlog.write_gold(tmp_path / runlog.GOLD_FILE, {"cuad": [query]})
    candidate = runlog.Candidate(rank=1, chunk_id="d::rcts::0", doc_id="d", start=0, end=20, score=3.0)
    log = runlog.QueryLog("cuad", "q", "cuad", "d", [candidate], first_stage_ms=1.0)
    runlog.write_query_logs(runlog.candidates_path(tmp_path, "cuad", "rcts", "bm25"), [log])

    # Chunk [0, 20) against gold [0, 10): P = 10/20, R = 10/10.
    reference = tmp_path / "reference.csv"
    runlog.write_results(reference, [{"dataset": "cuad", "chunking": "rcts", "retriever": "bm25", "rerank": False,
                                      "k": 1, "precision": 0.5, "recall": 1.0, "n_queries": 1}])
    assert recompute.main([str(tmp_path), "--compare", str(reference)]) == 0
    assert (tmp_path / "results_recomputed.csv").exists()

    runlog.write_results(reference, [{"dataset": "cuad", "chunking": "rcts", "retriever": "bm25", "rerank": False,
                                      "k": 1, "precision": 0.4, "recall": 1.0, "n_queries": 1}])
    assert recompute.main([str(tmp_path), "--compare", str(reference)]) == 1
    assert "MISMATCH" in capsys.readouterr().out
