import pandas as pd

from src.eval import zero_coverage as zc


def test_zero_shares_per_source_and_all():
    rows = pd.DataFrame([
        {"dataset": "lbr", "source": s, "chunking": "naive", "retriever": "bm25", "rerank": False, "depth": 2500,
         "query_id": q, "recall_unique": r}
        for s, q, r in (("maud", "q1", 0.0), ("maud", "q2", 0.5), ("cuad", "q3", 0.0), ("cuad", "q4", 0.0))
    ])
    out = zc.zero_shares(rows).set_index("source")
    assert out.loc["maud", "n_zero"] == 1 and out.loc["maud", "share_zero"] == 0.5
    assert out.loc["cuad", "share_zero"] == 1.0
    assert out.loc["all", "n_queries"] == 4 and out.loc["all", "share_zero"] == 0.75
    assert abs(out.loc["all", "mean_recall_unique"] - 0.125) < 1e-12
