import pandas as pd
import pytest

from src.eval import journal_tables as jt


def comparisons():
    rows = []
    for chunking in jt.TEMPLATE_CHUNKINGS:
        for retriever in jt.RETRIEVERS:
            for base, var, diff in (("none", "msmarco", -0.02), ("none", "msmarco_details", 0.1),
                                    ("msmarco", "msmarco_details", 0.12)):
                for cut, depth in (("chars", 2500), ("k", 5)):
                    rows.append({"family": "rerank", "dataset": "cuad", "chunking": chunking, "retriever": retriever,
                                 "cut": cut, "depth": depth, "baseline": base, "variant": var,
                                 "metric": "recall_unique", "mean_diff": diff if cut == "chars" else 9.0,
                                 "ci_low": diff - 0.01, "ci_high": diff + 0.01, "significant": diff > 0})
    return pd.DataFrame(rows)


def summary():
    rows = []
    for chunking in jt.TEMPLATE_CHUNKINGS:
        for retriever in jt.RETRIEVERS:
            for rerank, v in (("none", 0.3), ("msmarco", 0.28), ("msmarco_details", 0.4)):
                rows.append({"dataset": "cuad", "chunking": chunking, "retriever": retriever, "rerank": rerank,
                             "cut": "chars", "depth": 2500, "recall_unique": v})
    return pd.DataFrame(rows)


def test_template_table_and_numbers_use_budget_rows_only():
    table = jt.template_table(comparisons(), summary())
    assert len(table) == 10
    row = table.iloc[0]
    assert row["rerank orig - none"] == "-0.020" and row["rerank Details - none"] == "+0.100*"
    assert row["no rerank"] == 0.3
    n = jt.template_numbers(comparisons(), summary())
    assert n.values["tmpl-fixed-mpnet-orig-diff"] == "$-$0.020"
    assert n.values["tmpl-a-bm25-gain-ci"] == "[0.110, 0.130]"
    assert n.values["tmpl-details-nsig"] == "10" and n.values["tmpl-orig-nsig"] == "0"
    assert n.values["tmpl-a-legalbert-details-ru"] == "0.400"
    assert all(k in n.meanings for k in n.values)


def per_query():
    """Two categories, three contracts each; reranking helps Parties and hurts Non-Compete."""
    rows = []
    for cat, effect in (("Parties", 0.2), ("Non-Compete", -0.1)):
        for i in range(3):
            for chunking in jt.TEMPLATE_CHUNKINGS:
                for rerank, add in (("none", 0.0), ("msmarco", effect), ("msmarco_details", 0.1)):
                    rows.append({"chunking": chunking, "retriever": "bm25", "rerank": rerank,
                                 "query_id": f"c{i}__{cat}", "doc_id": f"c{i}", "category": cat,
                                 "recall_unique": 0.4 + add, "precision_unique": 0.1})
    return pd.DataFrame(rows)


def test_template_category_effects_keep_comparisons_apart():
    effects = jt.template_category_effects(per_query(), n_boot=100, n_perm=100, seed=0, log=lambda m: None)
    # 2 categories x 3 comparisons x 2 splitters x 1 retriever x 2 metrics
    assert len(effects) == 24
    assert set(effects["comparison"]) == {"orig", "details", "gain"}
    r = effects[(effects["category"] == "Non-Compete") & (effects["comparison"] == "gain")
                & (effects["metric"] == "recall_unique")]
    assert r["mean_diff"].round(12).eq(0.2).all()
    table = jt.template_category_table(effects)
    assert list(table["category"]) == ["Non-Compete", "Parties"]  # sorted by the original rerank effect
    n = jt.template_category_numbers(table)
    assert n.values["tmplcat-noncompete-orig"] == "$-$0.100"
    assert n.values["tmplcat-orig-negmean"] == "1"


def category_effects():
    rows = []
    for cat, n_q, d in (("Parties", 10, 0.5), ("Agreement Date", 10, 0.3), ("Anti-Assignment", 30, -0.1)):
        for rerank in (False, True):
            for mode in jt.EXPANSION_MODES:
                rows.append({"category": cat, "chunking": "naive", "retriever": "bm25", "rerank": rerank,
                             "budget": 2500, "mode": mode, "metric": "recall_unique", "n_queries": n_q,
                             "mean_diff": d, "ci_low": d, "ci_high": d, "significant": cat != "Agreement Date"})
    return pd.DataFrame(rows)


def test_preamble_effects_weight_by_queries():
    pre = jt.preamble_effects(category_effects())
    row = pre[(pre["mode"] == "defs") & (~pre["rerank"])].iloc[0]
    assert row["all"] == pytest.approx((10 * 0.5 + 10 * 0.3 + 30 * -0.1) / 50)
    assert row["no_preamble"] == pytest.approx(-0.1)
    assert row["n_queries"] == 50 and row["n_no_preamble"] == 30


def test_expansion_tables_and_numbers():
    cats = category_effects()
    pre = jt.preamble_effects(cats)
    overall = pre.rename(columns={"all": "mean_diff"}).assign(
        budget=2500, metric="recall_unique", ci_low=0.0, ci_high=0.2, significant=True, category="")
    rows = jt.expansion_rows({"cuad": overall})
    table = jt.expansion_table(rows, pre)
    assert list(table.columns) == ["dataset", "chunking", "retriever", "rerank", "defs", "refs", "both",
                                   "defs w/o preamble"]
    assert table["defs"].iloc[0] == "+0.100*" and table["defs w/o preamble"].iloc[0] == pytest.approx(-0.1)
    n = jt.expansion_numbers(rows, pre)
    assert n.values["a3-cuad-fixed-bm25-first-defs-diff"] == "+0.100"
    assert n.values["a3-cuad-defs-mean-nopre"] == "$-$0.100"
    assert n.values["a3-cuad-defs-nneg-nopre"] == "2"
    # Summed gain 2 x 5 = 10 of which non-preamble contributes 2 x -3: preamble share 160%.
    assert n.values["a3-cuad-defs-preshare"] == "160\\%"
    assert n.values["a3-precats-queries"] == "20"
    ct = jt.expansion_category_table(cats)
    assert ct.iloc[0]["category"] == "Parties" and bool(ct.iloc[0]["preamble"])
    cn = jt.expansion_category_numbers(ct)
    assert cn.values["a3cat-defs-posmean"] == "2" and cn.values["a3cat-antiassignment-defs"] == "$-$0.100"


def test_counts_and_numbers_file(tmp_path):
    counts = pd.DataFrame([
        {"dataset": "legalbenchrag", "source": s, "n_queries": q, "n_documents": d}
        for s, q, d in (("legalbenchrag_contractnli", 977, 95), ("legalbenchrag_cuad", 4042, 462),
                        ("legalbenchrag_maud", 1676, 150), ("legalbenchrag_privacy_qa", 194, 7), ("all", 6889, 714))
    ] + [{"dataset": "cuad", "source": "cuad", "n_queries": 6702, "n_documents": 510},
         {"dataset": "cuad", "source": "all", "n_queries": 6702, "n_documents": 510}])
    table = jt.counts_table(counts)
    assert list(table["source"])[-2:] == ["LegalBench-RAG (all)", "CUAD (standalone)"]
    n = jt.counts_numbers(counts)
    assert n.values["n-queries-lbr"] == "6,889" and n.values["n-docs-cuad"] == "510"
    jt.write_numbers(tmp_path / "numbers.tex", n)
    text = (tmp_path / "numbers.tex").read_text()
    assert r"\providecommand{\res}[1]" in text and r"\@namedef{res@n-queries-maud}{1,676}" in text
    jt.write_keys(tmp_path / "keys.md", n)
    assert "| `n-docs-privacyqa` | 7 | documents in PrivacyQA |" in (tmp_path / "keys.md").read_text()


def test_numbers_reject_conflicting_keys():
    n = jt.Numbers()
    n.add("k", "1", "a")
    n.add("k", "1", "a")
    with pytest.raises(ValueError):
        n.add("k", "2", "a")


def test_main_refuses_non_empty_output(tmp_path):
    (tmp_path / "old.csv").write_text("x\n")
    with pytest.raises(SystemExit):
        jt.main(["--corpus", str(tmp_path), "--doc", str(tmp_path), "--out", str(tmp_path)])
