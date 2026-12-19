"""O11 query-template ablation: per-source comparisons of the rerank states."""

import json

import numpy as np
import pandas as pd
import pytest

from src.eval import template_ablation as ta


def _rows(values: dict) -> pd.DataFrame:
    """values: (source, query, doc, rerank) -> R_unique, for one splitter and retriever."""
    return pd.DataFrame(
        [{"dataset": "legalbenchrag", "chunking": "naive", "retriever": "bm25", "rerank": rerank, "cut": "chars",
          "depth": 2500, "query_id": q, "source": s, "doc_id": d, "recall_unique": v}
         for (s, q, d, rerank), v in values.items()]
    )


def test_comparisons_per_source_and_family():
    values = {}
    for s, q, d, none, orig, core in [("lbr_a", "q1", "d1", 0.1, 0.2, 0.5), ("lbr_a", "q2", "d2", 0.3, 0.1, 0.1),
                                      ("lbr_b", "q1", "d9", 0.0, 0.4, 0.2)]:
        values |= {(s, q, d, "none"): none, (s, q, d, "msmarco"): orig, (s, q, d, "msmarco_core"): core}
    items = ta.comparisons(_rows(values), "msmarco_core")
    got = {(desc["source"], desc["family"]): (diff.round(6).tolist(), list(docs)) for desc, diff, docs in items}
    assert got[("lbr_a", "rewrite-orig")] == ([0.3, 0.0], ["d1", "d2"])
    assert got[("lbr_a", "orig-none")] == ([0.1, -0.2], ["d1", "d2"])
    assert got[("lbr_a", "rewrite-none")] == ([0.4, -0.2], ["d1", "d2"])
    assert got[("lbr_b", "rewrite-orig")] == ([-0.2], ["d9"])
    assert len(items) == 6


def test_comparisons_refuse_a_missing_state():
    values = {("s", "q1", "d1", "none"): 0.1, ("s", "q1", "d1", "msmarco"): 0.2}
    with pytest.raises(ValueError):
        ta.comparisons(_rows(values), "msmarco_core")


def test_levels():
    values = {("s", "q1", "d1", "none"): 0.2, ("s", "q2", "d1", "none"): 0.4}
    out = ta.levels(_rows(values))
    assert out.to_dict("records") == [{"source": "s", "chunking": "naive", "retriever": "bm25", "rerank": "none",
                                       "n_queries": 2, "n_docs": 1, "recall_unique": pytest.approx(0.3)}]


def test_main_refuses_a_run_without_a_rewritten_question(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps({"query_rewrite": "none", "label": "legal"}))
    with pytest.raises(SystemExit):
        ta.main([str(tmp_path)])


def test_main_writes_both_files(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps({"query_rewrite": "lbr_core", "label": "msmarco_core"}))
    values = {}
    rng = np.random.default_rng(0)
    for i in range(6):
        q, d = f"q{i}", f"d{i % 3}"
        values |= {("s", q, d, "none"): 0.1, ("s", q, d, "msmarco"): 0.2, ("s", q, d, "msmarco_core"): rng.random()}
    (tmp_path / "tables").mkdir()
    rows = _rows(values)
    rows.to_csv(tmp_path / "tables" / "per_query.csv", index=False)
    assert ta.main([str(tmp_path), "--n-boot", "50", "--n-perm", "50"]) == 0
    comp = pd.read_csv(tmp_path / "tables" / ta.COMPARISONS_FILE)
    assert sorted(comp["family"]) == ["orig-none", "rewrite-none", "rewrite-orig"]
    assert (comp["holm_m"] == 1).all()
    with pytest.raises(SystemExit):  # nothing is overwritten
        ta.main([str(tmp_path)])
