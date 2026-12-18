import pandas as pd
import pytest

from src.eval import expansion_stats as es


def frame(gain: float) -> pd.DataFrame:
    rows = []
    for q in range(20):
        doc = f"d{q % 10}"
        for mode in ["none", "defs", "refs", "both"]:
            r = 0.2 + (gain if mode == "defs" else 0.0)
            rows.append({"dataset": "cuad", "chunking": "naive", "retriever": "bm25", "rerank": False, "budget": 2500,
                         "mode": mode, "query_id": f"q{q}__Parties", "doc_id": doc,
                         "recall_unique": r, "precision_unique": 0.1})
    return pd.DataFrame(rows)


def test_compare_detects_gain_only_for_defs():
    out = es.compare(frame(0.1), "", 200, 200, 0)
    es.apply_holm(out, ["mode", "metric"])
    by = {(r["mode"], r["metric"]): r for r in out}
    assert by[("defs", "recall_unique")]["mean_diff"] == pytest.approx(0.1)
    assert by[("defs", "recall_unique")]["n_better"] == 20
    assert by[("refs", "recall_unique")]["mean_diff"] == 0
    assert by[("refs", "recall_unique")]["p_value"] == 1.0
    assert len(out) == 6


def test_compare_rejects_missing_queries():
    df = frame(0.1)
    df = df[~((df["mode"] == "defs") & (df["query_id"] == "q0__Parties"))]
    with pytest.raises(ValueError):
        es.compare(df, "", 10, 10, 0)


def test_write_refuses_existing(tmp_path):
    path = tmp_path / "effects.csv"
    path.write_text("x")
    with pytest.raises(FileExistsError):
        es.write([], path)
