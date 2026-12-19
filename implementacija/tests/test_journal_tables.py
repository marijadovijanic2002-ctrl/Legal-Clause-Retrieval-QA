import numpy as np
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


def v2_category_effects():
    """Second A3 run: the preamble categories gain with all definitions and lose nothing with both rules."""
    rows = []
    effects = {"defs": (0.5, 0.3, -0.1), "defs_stop_only": (0.4, 0.2, -0.1),
               "defs_preamble_only": (0.0, 0.0, -0.05), "defs_stoplist": (0.0, -0.01, -0.04)}
    for mode, values in effects.items():
        for (cat, n_q), d in zip((("Parties", 10), ("Agreement Date", 10), ("Anti-Assignment", 30)), values):
            for rerank in (False, True):
                rows.append({"category": cat, "chunking": "naive", "retriever": "bm25", "rerank": rerank,
                             "budget": 2500, "mode": mode, "metric": "recall_unique", "n_queries": n_q,
                             "mean_diff": d, "ci_low": d, "ci_high": d, "significant": d != 0})
    return pd.DataFrame(rows)


def test_a3v2_numbers_and_tables():
    cats = v2_category_effects()
    groups = jt.a3v2_group_effects(cats)
    g = groups[(groups["mode"] == "defs_stop_only") & (~groups["rerank"])].iloc[0]
    assert g["pre"] == pytest.approx(0.3) and g["rest"] == pytest.approx(-0.1)
    overall = jt.preamble_effects(cats).rename(columns={"all": "mean_diff"}).assign(
        budget=2500, metric="recall_unique", ci_low=-0.1, ci_high=0.1, category="")
    overall["significant"] = overall["mean_diff"].abs() > 0.02
    rows = jt.expansion_rows({"cuad": overall})
    excluded = {"cuad": {"n_definitions": 1000, "n_documents_with_definitions": 40, "n_excluded": 250, "n_stoplist": 80,
                         "n_preamble": 200, "n_stoplist_and_preamble": 30, "n_preamble_not_stoplist": 170,
                         "n_stoplist_not_preamble": 50}}
    v = jt.a3v2_numbers(rows, groups, excluded, ["Agreement", "Party"], 80, 1000).values
    # both rules: (10 * 0 + 10 * -0.01 + 30 * -0.04) / 50 = -0.026, significantly lower in both settings
    assert (v["a3v2-cuad-stoplist-mean"], v["a3v2-cuad-stoplist-nneg"], v["a3v2-cuad-stoplist-npos"]) == ("$-$0.026", "2", "0")
    assert v["a3v2-cuad-fixed-bm25-first-stoplist-diff"] == "$-$0.026" and v["a3v2-cuad-stoplist-n"] == "2"
    assert (v["a3v2-cuad-stoplist-pre-mean"], v["a3v2-cuad-stoplist-rest-mean"]) == ("$-$0.005", "$-$0.040")
    assert (v["a3v2-cuad-stoponly-pre-mean"], v["a3v2-cuad-stoponly-npos"]) == ("+0.300", "2")
    assert (v["a3v2-cuad-preonly-pre-min"], v["a3v2-cuad-preonly-rest-nneg"]) == ("+0.000", "2")
    assert (v["a3v2-cuad-excl-n"], v["a3v2-cuad-excl-share"], v["a3v2-cuad-excl-npreonly"]) == ("250", "25.0\\%", "170")
    assert v["a3v2-stoplist-terms"] == "``Agreement'', ``Party''" and v["a3v2-stoplist-n"] == "2"
    assert (v["a3v2-stoplist-candidates"], v["a3v2-maxchars"]) == ("80", "1,000")

    table = jt.a3v2_table(rows)
    assert list(table.columns) == ["dataset", "chunking", "retriever", "rerank", "all", "stop-list", "preamble", "both rules"]
    assert table.iloc[0]["both rules"] == "-0.026*" and table.iloc[0]["all"] == "+0.100*"
    summary = jt.a3v2_summary_table(rows, groups)
    assert list(summary["definitions added"]) == list(jt.A3V2_LONG.values())
    last = summary.iloc[-1].to_dict()
    assert (last["mean"], last["lower / higher"], last["preamble cat."], last["other cat."]) == ("$-$0.026", "2 / 0", "$-$0.005", "$-$0.040")

    ct = jt.expansion_category_table(cats, modes=list(jt.A3V2_MODES), sort="defs_stoplist")
    assert ct.iloc[0]["category"] == "Parties"
    cn = jt.expansion_category_numbers(ct, modes=jt.A3V2_MODES, prefix="a3v2cat", who="A3 second run").values
    assert (cn["a3v2cat-parties-stoplist"], cn["a3v2cat-antiassignment-stoplist-nsigdown"]) == ("+0.000", "2")
    assert (cn["a3v2cat-stoplist-negcats"], cn["a3v2cat-rest-stoplist-negcats"], cn["a3v2cat-preamble-stoponly-poscats"]) == ("2", "1", "2")
    assert not any(k.startswith("a3cat-") for k in cn)
    # the first run's keys are unchanged by the new arguments
    assert "a3cat-defs-posmean" in jt.expansion_category_numbers(jt.expansion_category_table(category_effects())).values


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


def test_counts_with_lengths():
    counts = pd.DataFrame([
        {"dataset": "legalbenchrag", "source": "all", "n_queries": 6889, "n_documents": 714, "corpus_distractors": 713,
         "document_distractors": 0, "mean_doc_chars": 111630.6, "mean_span_chars": 466.7},
        {"dataset": "cuad", "source": "all", "n_queries": 6702, "n_documents": 510, "corpus_distractors": 509,
         "document_distractors": 0, "mean_doc_chars": 52563.0, "mean_span_chars": 262.0},
    ] + [{"dataset": "legalbenchrag", "source": s, "n_queries": 1, "n_documents": 1, "corpus_distractors": 713,
          "document_distractors": 0, "mean_doc_chars": 10.0, "mean_span_chars": 5.0}
         for s in ("legalbenchrag_contractnli", "legalbenchrag_cuad", "legalbenchrag_maud", "legalbenchrag_privacy_qa")])
    table = jt.counts_table(counts)
    assert list(table.columns) == ["source", "queries", "documents", "distractors (corpus)", "distractors (document)",
                                   "doc. chars", "span chars"]
    n = jt.counts_numbers(counts)
    assert n.values["n-distractors-lbr-corpus"] == "713" and n.values["n-distractors-cuad-document"] == "0"
    assert n.values["doc-chars-lbr"] == "111,631" and n.values["span-chars-cuad"] == "262"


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


# --- main results (journal v3) ---------------------------------------------------

def best_rows():
    return pd.DataFrame([
        {"dataset": "legalbenchrag", "cut": "k", "depth": 5, "best": "struct_c/dense_generic/no-rerank",
         "recall_unique": 0.5, "precision_unique": 0.04, "best_by_recall": "struct_c/dense_generic/no-rerank", "same_best": True},
        {"dataset": "legalbenchrag", "cut": "candidates", "depth": 50, "best": "struct_c/dense_generic/no-rerank",
         "recall_unique": 0.8, "precision_unique": 0.01, "best_by_recall": "naive/bm25/no-rerank", "same_best": False},
        {"dataset": "cuad", "cut": "chars", "depth": 2500, "best": "struct_a/hybrid_generic/rerank",
         "recall_unique": 0.46, "precision_unique": 0.075, "best_by_recall": "rcts/hybrid_generic/rerank", "same_best": False},
    ])


def test_best_table_names_configurations_and_skips_candidates():
    table = jt.best_table(best_rows())
    assert list(table["depth"]) == ["k = 5", "B = 2500"]
    assert list(table["configuration"]) == ["C, MPNet", "A, BM25+MPNet + rerank"]
    assert list(table[r"$R_k$ same"]) == ["yes", "no"] and list(table["dataset"]) == ["LBR", "CUAD"]
    n = jt.best_numbers(best_rows())
    assert n.values["bestsame-lbr"] == "1" and n.values["bestsame-cuad"] == "0"
    assert n.values["bestpu-cuad-chars-2500"] == "0.075"
    assert n.values["bestfirstmpnet-lbr"] == "1"


def stats_rows():
    """stats_comparisons rows: reranking per splitter and splitter-vs-fixed, at B=2500 and at k=5 (ignored)."""
    rows = []
    base = {"metric": "recall_unique", "n_queries": 10, "n_docs": 3, "n_better": 4, "n_worse": 1}
    for ds in ("legalbenchrag", "cuad"):
        for r in jt.RETRIEVERS:
            for c in jt.CHUNKINGS:
                d = -0.1 if (ds == "legalbenchrag" and r == "dense_generic") else 0.05
                for cut, depth in (("chars", 2500), ("k", 5)):
                    rows.append({**base, "family": "rerank", "dataset": ds, "chunking": c, "retriever": r, "rerank": "",
                                 "cut": cut, "depth": depth, "baseline": "False", "variant": "True",
                                 "mean_diff": d if cut == "chars" else 9.0, "ci_low": d - 0.01, "ci_high": d + 0.01,
                                 "significant": r != "bm25"})
            for v in jt.SPLITTER_VARIANTS:
                for rerank in ("False", "True"):
                    rows.append({**base, "family": "chunking", "dataset": ds, "chunking": "", "retriever": r, "rerank": rerank,
                                 "cut": "chars", "depth": 2500, "baseline": "naive", "variant": v,
                                 "mean_diff": 0.02 if v == "struct_a" else -0.01, "ci_low": -0.02, "ci_high": 0.03,
                                 "significant": v == "struct_a" and rerank == "False"})
    return pd.DataFrame(rows)


def test_rerank_table_and_effect_numbers():
    table = jt.rerank_table(stats_rows())
    assert len(table) == 10 and list(table.columns[2:]) == ["Fixed", "RCTS", "A", "B", "C"]
    mpnet = table[(table["dataset"] == "LBR") & (table["retriever"] == "MPNet")].iloc[0]
    assert mpnet["A"] == "-0.100*"
    assert table[(table["dataset"] == "CUAD") & (table["retriever"] == "BM25")].iloc[0]["Fixed"] == "+0.050"
    n = jt.effect_numbers(stats_rows())
    assert n.values["rrb-lbr-mpnet-a-diff"] == "$-$0.100"
    assert n.values["rrb-lbr-nneg"] == "5" and n.values["rrb-lbr-npos"] == "15" and n.values["rrb-lbr-n"] == "25"
    assert n.values["rrb-cuad-bm25-npos"] == "0"
    # Splitters: only the first-stage rows count, one per retriever and variant.
    assert n.values["spb-cuad-n"] == "20" and n.values["spb-cuad-a-npos"] == "5" and n.values["spb-cuad-b-nneg"] == "0"
    assert n.values["spb-lbr-mpnet-a-ci"] == "[$-$0.020, 0.030]"


def test_rerank_k_and_sample_numbers():
    t2 = pd.DataFrame([
        {"dataset": "CUAD", "family": "rerank", "retriever": r, "cut": "k", "diff_R": d, "diff_R_unique": d - 0.001}
        for r, d in (("BM25", 0.03), ("MPNet", 0.14))
    ] + [{"dataset": "CUAD", "family": "chunking", "retriever": "BM25", "cut": "k", "diff_R": -1.0, "diff_R_unique": -1.0}])
    n = jt.rerank_k_numbers(t2)
    assert n.values["rrk-cuad-r-min"] == "+0.030" and n.values["rrk-cuad-ru-max"] == "+0.139"
    assert n.values["rrk-cuad-r-nneg"] == "0"
    sample = pd.DataFrame([
        {"dataset": "cuad", "chunking": c, "retriever": r, "rerank": rr, "cut": "k", "depth": k, "n_queries": 15,
         "recall": 0.5 + (0.1 if rr else 0.0) * (1 if r == "bm25" else -1)}
        for c in ("naive", "rcts") for r in ("bm25", "dense_generic", "dense_legalbert") for rr in (False, True) for k in (1, 5, 10)
    ])
    n = jt.sample_rerank_numbers(sample)
    assert n.values["p1sample-rerank-cuad-nneg"] == "2" and n.values["p1sample-queries-cuad"] == "15"


def test_candidate_budget_table(tmp_path):
    runs = {}
    for ds in ("legalbenchrag", "cuad"):
        folder = tmp_path / ds / "tables-perm100k"
        folder.mkdir(parents=True)
        pd.DataFrame([{"dataset": ds, "retriever": r, "budget": b, "baseline": "naive", "variant": v,
                       "mean_diff": 0.01, "significant": v == "struct_a"}
                      for r in jt.RETRIEVERS for b in (5000, 10000) for v in jt.SPLITTER_VARIANTS]
                     ).to_csv(folder / "candidate_budget_comparisons.csv", index=False)
        pd.DataFrame([{"dataset": ds, "chunking": "naive", "retriever": r, "budget": b, "recall_unique": 0.3}
                      for r in jt.RETRIEVERS for b in (5000, 10000)]).to_csv(folder / "candidate_budget_levels.csv", index=False)
        runs[ds] = tmp_path / ds
    table = jt.candidate_budget_table(runs, "tables-perm100k")
    assert len(table) == 10
    assert table.iloc[0]["A $-$ F"] == "+0.010*" and table.iloc[0]["B $-$ F"] == "+0.010"
    assert table.iloc[0]["Fixed"] == 0.3
    assert jt.candidate_budget_table({"cuad": tmp_path / "missing"}, "tables-perm100k") is None


def test_lift_and_lawyer_numbers(tmp_path):
    lift = tmp_path / "per_setting.csv"
    pd.DataFrame([
        {"dataset": "cuad", "chunking": c, "retriever": "dense_legalbert", "cut": cut, "depth": d, "lifted_share_of_recall": s}
        for c, cut, d, s in (("naive", "k", 5, 0.5), ("struct_a", "chars", 2500, 0.64), ("naive", "k", 1, 0.99),
                             ("rcts", "k", 5, 0.01))
    ]).to_csv(lift, index=False)
    n = jt.lift_range_numbers(lift)
    assert n.values["lift-legalbert-share-min"] == "50\\%" and n.values["lift-legalbert-share-max"] == "64\\%"
    assert jt.lift_range_numbers(tmp_path / "missing.csv").values == {}
    log = tmp_path / "lawyer.log"
    log.write_text("cuad naive bm25: share of top-5 passages with lawyer/arbitration words: first stage 0.062, reranked 0.141\n"
                   "cuad struct_a dense_legalbert: share of top-5 passages with lawyer/arbitration words: first stage 0.029, reranked 0.079\n"
                   "unrelated line\n", encoding="utf-8")
    n = jt.lawyer_word_numbers(log)
    assert n.values["a2-lawyerword-first-min"] == "3\\%" and n.values["a2-lawyerword-rerank-max"] == "14\\%"
    assert n.values["a2-lawyerword-n"] == "2"


def test_ir_compact_and_numbers(tmp_path):
    runs = {}
    for scope, ds in (("corpus", "legalbenchrag"), ("document", "cuad")):
        folder = tmp_path / scope / "ir_metrics"
        folder.mkdir(parents=True)
        rows = []
        for other in ("legalbenchrag", "cuad"):  # the run also holds the other dataset, which must be ignored
            for c in jt.CHUNKINGS:
                for r in jt.RETRIEVERS:
                    for rr in (False, True):
                        v = 0.9 if other != ds else (0.5 if c == "struct_b" else 0.3)
                        rows.append({"dataset": other, "chunking": c, "retriever": r, "rerank": rr, "ndcg_graded": v,
                                     "ndcg_binary": v, "mrr": v, "doc_recall_10": 0.4 if c == "naive" else 0.45})
        pd.DataFrame(rows).to_csv(folder / "summary.csv", index=False)
        runs[scope] = tmp_path / scope
    table = jt.ir_compact_table(runs)
    assert len(table) == 20 and table.iloc[0]["B"] == 0.5 and table.iloc[0]["Fixed"] == 0.3 and table.iloc[0]["docR F"] == 0.4
    n = jt.ir_numbers(runs)
    assert n.values["irtop-lbr-long"] == "10" and n.values["irtop-cuad-n"] == "10"
    assert n.values["irdoc-lbr-bm25-min"] == "40\\%" and n.values["irdoc-lbr-bm25-max"] == "45\\%"
    assert n.values["ir-cuad-b-mpnet-rr-ndcggraded"] == "0.500"


def test_figures_write_pdf(tmp_path):
    s = jt.effect_rows(stats_rows(), "chunking")
    jt.forest_figure(s, "variant", jt.SPLITTER_VARIANTS, tmp_path, "f", "x")
    assert (tmp_path / "f.pdf").stat().st_size > 0
    table = pd.DataFrame({"category": ["Parties", "Minimum Commitment", "Price Restrictions"],
                          "rerank orig - none": [0.1, -0.2, -0.1], "rerank Details - none": [0.2, 0.1, -0.05]})
    assert jt.template_figure(table, tmp_path, "t") == ["Minimum Commitment"]
    assert (tmp_path / "t.pdf").exists()
    n = jt.template_category_numbers(table.assign(**{
        "Details - orig": [0.1, 0.3, 0.05], **{f"{c} sig{s}": 0 for c in ("rerank orig - none", "rerank Details - none",
                                                                           "Details - orig") for s in "+-"}}))
    assert n.values["tmplcat-losstogain"] == "1" and n.values["tmplcat-gaintoloss"] == "0"


def test_compact_appendix_tables():
    wide = pd.DataFrame({"category": ["Parties", "Insurance"], "queries": [500, 40],
                         "rerank A": [0.1, -0.05], "rerank A sig+": [3, 0], "rerank A sig-": [0, 2]})
    out = jt.counts_compact(wide, {"rerank A": "rerank, A"})
    assert list(out["rerank, A"]) == ["+0.100 (3/0)", "$-$0.050 (0/2)"]
    long3 = pd.DataFrame({"dataset": ["CUAD"], "retriever": ["BM25"], "variant": ["A"], "mean_diff": [-0.014],
                          "ci_low": [-0.02], "ci_high": [-0.01], "p_holm": [0.0123], "significant": [True]})
    row = jt.intervals_compact(long3).iloc[0]
    assert row["dataset"] == "CUAD" and row["difference"] == "-0.014*" and row["Holm $p$"] == "0.012"
    assert row["95% interval"] == "[$-$0.020, $-$0.010]"


# --- O10 -------------------------------------------------------------------------

def o10_run(tmp_path, seed, legal_shift, significant=True, msmarco=0.30):
    """One synthetic O10 run (CUAD, A, two retrievers) with its model's training_run.json."""
    import json

    model = tmp_path / "models" / f"minilm-seed{seed}"
    model.mkdir(parents=True)
    training = {"seed": seed, "train_pairs": 100, "train_triplets": 40, "train_positives": 40, "dev_queries": 7,
                "steps": 50, "dev_best": 0.5 + seed / 1000, "best_checkpoint": f"{model}/checkpoints/checkpoint-25",
                "dev_bm25": {m: 0.3 for m in jt.O10_DEV}, "dev_before": {m: 0.4 for m in jt.O10_DEV}}
    (model / "training_run.json").write_text(json.dumps(training))
    run = tmp_path / f"o10-minilm-seed{seed}"
    (run / "tables").mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({"model": str(model), "training_run": {
        "seed": seed, "dev_best": training["dev_best"]}}))
    summ, comp = [], []
    levels = {"none": 0.2, "msmarco": msmarco, "legal": msmarco + legal_shift}
    for ret in ("bm25", "dense_generic"):
        for cut, depth in (("chars", 2500), ("k", 10), ("k", 5)):
            for rr, v in levels.items():
                summ.append({"dataset": "cuad", "chunking": "struct_a", "retriever": ret, "rerank": rr, "cut": cut,
                             "depth": depth, "recall_unique": v})
            for base, var in (("none", "msmarco"), ("none", "legal"), ("msmarco", "legal")):
                d = levels[var] - levels[base]
                comp.append({"family": "rerank", "dataset": "cuad", "chunking": "struct_a", "retriever": ret,
                             "cut": cut, "depth": depth, "baseline": base, "variant": var, "metric": "recall_unique",
                             "n_queries": 30, "n_docs": 6, "mean_diff": d, "ci_low": d - 0.01, "ci_high": d + 0.01,
                             "p_holm": 0.01, "significant": significant})
    pd.DataFrame(summ).to_csv(run / "tables" / "summary.csv", index=False)
    pd.DataFrame(comp).to_csv(run / "tables" / "stats_comparisons.csv", index=False)
    return run


def test_o10_mean_range_and_significant_seeds(tmp_path):
    runs = [o10_run(tmp_path, 42, 0.10), o10_run(tmp_path, 43, 0.20, significant=False), o10_run(tmp_path, 44, 0.30)]
    by_seed = jt.o10_runs(runs)
    rows = jt.o10_rows(by_seed)
    assert len(rows) == 4  # 2 retrievers x (B = 2500, k = 10); k = 5 is not reported
    row = rows[(rows["retriever"] == "bm25") & (rows["depth"] == "b2500")].iloc[0]
    assert row["legal"] == pytest.approx(0.5) and row["legal_min"] == pytest.approx(0.4)
    assert row["lm_diff"] == pytest.approx(0.2) and row["lm_max"] == pytest.approx(0.3)
    assert row["lm_nsig_pos"] == 2 and row["lm_nsig_neg"] == 0
    assert row["lm_ci_low_s43"] == pytest.approx(0.19)

    table = jt.o10_table(rows)
    cuad = table[(table["dataset"] == "CUAD") & (table["comparison"] == jt.O10_COMPARISONS["lm"][2])]
    assert cuad["A"].tolist()[:2] == ["+0.200$^{2}$"] * 2 and cuad["Fixed"].tolist() == ["--"] * 5
    assert jt.o10_appendix(rows).iloc[0]["legal (range)"] == "0.500 (0.400--0.600)"
    assert jt.o10_dev_table(by_seed)["best step"].tolist() == [25, 25, 25]

    n = jt.o10_numbers(rows, by_seed)
    assert n.values["o10-cuad-mpnet-a-lm-b2500-diff"] == "+0.200"
    assert n.values["o10-cuad-mpnet-a-lm-b2500-nsig"] == "2"
    assert n.values["o10-cuad-lm-b2500-npos"] == "2" and n.values["o10-cuad-lm-b2500-nsigpos-all"] == "0"
    assert n.values["o10-cuad-lm-b2500-nsigpos-any"] == "2"
    assert n.values["o10-train-pairs"] == "100" and n.values["o10-dev-legal-range"] == "0.542--0.544"
    assert all(k in n.meanings for k in n.values)


def test_o10_other_metric_and_prefix(tmp_path):
    runs = []
    for seed, shift in ((42, 0.1), (43, 0.3)):
        run = o10_run(tmp_path, seed, shift)
        for f, col in (("summary.csv", None), ("stats_comparisons.csv", "metric")):
            df = pd.read_csv(run / "tables" / f)
            other = df.copy()
            if col:
                other[col] = "precision_unique"
                other["mean_diff"] = -other["mean_diff"]
            else:
                df["precision_unique"] = 0.05
                other = df.iloc[0:0]
            pd.concat([df, other]).to_csv(run / "tables" / f, index=False)
        runs.append(run)
    by_seed = jt.o10_runs(runs)
    rec, prec = jt.o10_rows(by_seed), jt.o10_rows(by_seed, "precision_unique")
    assert rec["lm_diff"].iloc[0] == pytest.approx(0.2) and prec["lm_diff"].iloc[0] == pytest.approx(-0.2)
    assert prec["legal"].iloc[0] == pytest.approx(0.05)
    n = jt.o10_setting_numbers(prec, list(by_seed), "o10pu", "P_unique", intervals=False)
    assert n.values["o10pu-cuad-lm-b2500-nneg"] == "2" and n.values["o10pu-cuad-lm-b2500-nsigneg-all"] == "2"
    assert not any(k.startswith("o10-") or "-ci-s" in k for k in n.values)
    assert jt.o10_numbers(rec, by_seed).values["o10-cuad-lm-b2500-npos"] == "2"


def test_o10_refuses_unfinished_runs_and_differing_baselines(tmp_path):
    a, b = o10_run(tmp_path, 42, 0.1), o10_run(tmp_path, 43, 0.1, msmarco=0.31)
    with pytest.raises(ValueError, match="differs between seeds"):
        jt.o10_rows(jt.o10_runs([a, b]))
    (b / "tables" / "stats_comparisons.csv").unlink()
    with pytest.raises(FileNotFoundError):
        jt.o10_runs([a, b])



def o10o9_run(tmp_path, seed, shift):
    """One synthetic O10.3 run over O9 first stages: BM25, untrained (a) and trained (d) in two encoder seeds."""
    import json

    model = tmp_path / "models" / f"o9-minilm-seed{seed}"
    model.mkdir(parents=True)
    (model / "training_run.json").write_text(json.dumps({"seed": seed, "dev_best": 0.5}))
    run = tmp_path / f"o10-o9-minilm-seed{seed}"
    (run / "tables").mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({"model": str(model), "training_run": {"seed": seed, "dev_best": 0.5}}))
    none = {"bm25": 0.2, "dense_a": 0.1, "dense_d42": 0.8, "dense_d43": 0.7, "hybrid_d42": 0.5, "hybrid_d43": 0.5}
    summ, comp = [], []
    for ret, v in none.items():
        trained = ret[-1].isdigit()
        levels = {"none": v, "msmarco": 0.4, "legal": (0.3 if trained and ret.startswith("dense") else 0.6) + shift}
        for cut, depth in (("chars", 2500), ("k", 10)):
            for rr, x in levels.items():
                summ.append({"dataset": "cuad", "chunking": "struct_a", "retriever": ret, "rerank": rr, "cut": cut,
                             "depth": depth, "recall_unique": x})
            for base, var in (("none", "msmarco"), ("none", "legal"), ("msmarco", "legal")):
                d = levels[var] - levels[base]
                comp.append({"family": "rerank", "dataset": "cuad", "chunking": "struct_a", "retriever": ret,
                             "cut": cut, "depth": depth, "baseline": base, "variant": var, "metric": "recall_unique",
                             "n_queries": 30, "n_docs": 6, "mean_diff": d, "ci_low": d - 0.01, "ci_high": d + 0.01,
                             "p_holm": 0.01, "significant": abs(d) > 0.15})
    pd.DataFrame(summ).to_csv(run / "tables" / "summary.csv", index=False)
    pd.DataFrame(comp).to_csv(run / "tables" / "stats_comparisons.csv", index=False)
    return run


def test_o10o9_pools_encoder_and_reranker_seeds(tmp_path):
    assert jt.o10o9_stage("dense_d42") == ("dense", "d", "42") and jt.o10o9_stage("hybrid_mpnet") == ("hybrid", "mpnet", "")
    with pytest.raises(ValueError):
        jt.o10o9_stage("dense_d")  # a trained cell without its seed
    by_seed = jt.o10_runs([o10o9_run(tmp_path, 42, 0.0), o10o9_run(tmp_path, 43, 0.02)])
    rows = jt.o10o9_rows(by_seed)
    assert len(rows) == 2 * 4  # (bm25, dense a, dense d, hybrid d) x (B = 2500, k = 10)
    d = rows[(rows["family"] == "dense") & (rows["cell"] == "d") & (rows["depth"] == "b2500")].iloc[0]
    assert d["group"] == "trdense" and d["n_encoders"] == 2
    assert d["none"] == pytest.approx(0.75) and d["legal"] == pytest.approx(0.31)
    assert d["ln_n"] == 4 and d["mn_n"] == 2  # MS MARCO - none does not depend on the reranker seed
    assert d["ln_diff"] == pytest.approx(-0.44) and d["ln_min"] == pytest.approx(-0.5) and d["ln_nsig_neg"] == 4
    assert d["ln_ci_low"] == pytest.approx(-0.51) and d["ln_ci_high"] == pytest.approx(-0.37)

    t = jt.o10o9_table(rows)
    assert t["first stage"].tolist() == ["BM25", "(a) BERT", "(d) Legal SBERT", "(d) Legal SBERT + BM25"]
    assert t.iloc[2]["legal $-$ none"] == "$-$0.440$^{4/4}$" and t.iloc[2]["none"] == "0.750"

    n = jt.o10o9_numbers(rows)
    assert n.values["o10o9-cuad-dense-d-ln-b2500-diff"] == "$-$0.440"
    assert n.values["o10o9-cuad-bm25-ln-b2500-nsigpos"] == "2"
    assert n.values["o10o9-cuad-trdense-ln-b2500-nsigneg"] == "4"
    assert n.values["o10o9-cuad-trdense-none-b2500-min"] == "0.700"
    assert n.values["o10o9-cuad-best-legal-b2500"] == "0.620"  # hybrid (d) + legal, seed 43
    assert n.values["o10o9-cuad-n-legal-reach-b2500"] == "0" and n.values["o10o9-cuad-gap-legal-b2500"] == "$-$0.080"
    assert all(k in n.meanings for k in n.values)


def test_o10o9_refuses_differing_baselines(tmp_path):
    a, b = o10o9_run(tmp_path, 42, 0.0), o10o9_run(tmp_path, 43, 0.0)
    f = b / "tables" / "summary.csv"
    df = pd.read_csv(f)
    df.loc[(df["rerank"] == "msmarco") & (df["retriever"] == "bm25"), "recall_unique"] = 0.41
    df.to_csv(f, index=False)
    with pytest.raises(ValueError, match="differs between reranker seeds"):
        jt.o10o9_rows(jt.o10_runs([a, b]))


def o10o7_run(tmp_path, seed, shift):
    """One synthetic O10.3 run over the six O7 first stages (LegalBench-RAG, fixed windows and A): the
    MS MARCO reranker lowers every first stage, the legal one recovers the dense ones and lifts the fused ones."""
    import json

    model = tmp_path / "models" / f"o7-minilm-seed{seed}"
    model.mkdir(parents=True)
    (model / "training_run.json").write_text(json.dumps({"seed": seed, "dev_best": 0.5}))
    run = tmp_path / f"o10-o7-minilm-seed{seed}"
    (run / "tables").mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({"model": str(model), "training_run": {"seed": seed, "dev_best": 0.5}}))
    summ, comp = [], []
    for ret in jt.O7_RETRIEVER_NAMES:
        dense = ret.startswith("dense_")
        levels = {"none": 0.30 if dense else 0.10, "msmarco": 0.15 if dense else 0.08,
                  "legal": (0.28 if dense else 0.30) + shift}
        for chunking in ("naive", "struct_a"):
            for cut, depth in (("chars", 2500), ("k", 10)):
                for rr, v in levels.items():
                    summ.append({"dataset": "legalbenchrag", "chunking": chunking, "retriever": ret, "rerank": rr,
                                 "cut": cut, "depth": depth, "recall_unique": v, "precision_unique": v / 10})
                for base, var in (("none", "msmarco"), ("none", "legal"), ("msmarco", "legal")):
                    d = levels[var] - levels[base]
                    for metric, scale in (("recall_unique", 1.0), ("precision_unique", 0.1)):
                        comp.append({"family": "rerank", "dataset": "legalbenchrag", "chunking": chunking,
                                     "retriever": ret, "cut": cut, "depth": depth, "baseline": base, "variant": var,
                                     "metric": metric, "n_queries": 30, "n_docs": 6, "mean_diff": d * scale,
                                     "ci_low": d * scale - 0.01, "ci_high": d * scale + 0.01, "p_holm": 0.01,
                                     "significant": abs(d) > 0.05})
    pd.DataFrame(summ).to_csv(run / "tables" / "summary.csv", index=False)
    pd.DataFrame(comp).to_csv(run / "tables" / "stats_comparisons.csv", index=False)
    return run


def test_o10o7_keys_table_and_family_counts(tmp_path):
    by_seed = jt.o10_runs([o10o7_run(tmp_path, 42, 0.0), o10o7_run(tmp_path, 43, 0.02)])
    rows = jt.o10_rows(by_seed)
    jt.o10o7_check(rows)
    assert len(rows) == 6 * 2 * 2  # first stages x splitters x (B = 2500, k = 10)

    n = jt.o10o7_numbers(rows, list(by_seed))
    assert n.values["o10o7-lbr-e5-a-ln-b2500-diff"] == "$-$0.010" and n.values["o10o7-lbr-e5-a-ln-b2500-nsig"] == "0"
    assert n.values["o10o7-lbr-hybgte-fixed-lm-b2500-diff"] == "+0.230"
    assert n.values["o10o7-lbr-bge-a-legal-b2500"] == "0.290" and n.values["o10o7-lbr-bge-a-legal-b2500-range"] == "0.280--0.300"
    # Counts over all settings, per first stage (2 splitters) and per family (3 first stages x 2 splitters).
    assert n.values["o10o7-lbr-lm-b2500-n"] == "12" and n.values["o10o7-lbr-lm-b2500-npos"] == "12"
    assert n.values["o10o7-lbr-bge-lm-b2500-n"] == "2" and n.values["o10o7-lbr-a-lm-b2500-n"] == "6"
    assert n.values["o10o7-lbr-dense-mn-b2500-n"] == "6" and n.values["o10o7-lbr-dense-mn-b2500-nsigneg-all"] == "6"
    assert n.values["o10o7-lbr-hyb-mn-b2500-nsigneg-any"] == "0" and n.values["o10o7-lbr-hyb-mn-b2500-nneg"] == "6"
    assert n.values["o10o7-lbr-hyb-ln-b2500-nsigpos-all"] == "6" and n.values["o10o7-lbr-hyb-ln-b2500-min"] == "+0.210"
    assert n.values["o10o7-lbr-dense-ln-b2500-nsigneg-any"] == "0" and n.values["o10o7-lbr-dense-ln-b2500-max"] == "$-$0.010"
    assert n.values["o10o7-n-stages"] == "6" and n.values["o10o7-n-seeds"] == "2" and n.values["o10o7-lbr-docs"] == "6"
    assert not any(k.startswith("o10-") for k in n.values)
    assert all(n.meanings[k].startswith("O10.3 on the O7 first stages") for k in n.values)

    t = jt.o10o7_table(rows)
    assert t["comparison"].drop_duplicates().tolist() == [jt.O10_COMPARISONS[c][2] for c in ("mn", "lm", "ln")]
    lbr = t[(t["dataset"] == "LBR") & (t["comparison"] == jt.O10_COMPARISONS["ln"][2])]
    assert lbr["retriever"].tolist() == ["BGE", "E5", "GTE", "BM25+BGE", "BM25+E5", "BM25+GTE"]
    assert lbr["A"].tolist() == ["$-$0.010"] * 3 + ["+0.210$^{2}$"] * 3 and lbr["B"].tolist() == ["--"] * 6
    assert set(t[t["dataset"] == "CUAD"]["Fixed"]) == {"--"}  # no CUAD rows in the synthetic runs

    pu = jt.o10o7_numbers(jt.o10_rows(by_seed, "precision_unique"), list(by_seed), "P_unique", "o10o7pu", intervals=False)
    assert pu.values["o10o7pu-lbr-hyb-ln-b2500-npos"] == "6" and pu.values["o10o7pu-lbr-hybgte-a-ln-b2500-diff"] == "+0.021"
    assert not any("-ci-s" in k or k.startswith("o10o7-") for k in pu.values)


def test_o10o7_check_and_unchanged_defaults(tmp_path):
    import json

    by_seed = jt.o10_runs([o10o7_run(tmp_path, 42, 0.0)])
    rows = jt.o10_rows(by_seed)
    with pytest.raises(ValueError, match="first stages"):
        jt.o10o7_check(rows[rows["retriever"] != "dense_gte"])
    other = rows.assign(lm_n_docs=7)
    with pytest.raises(ValueError, match="held-out documents"):
        jt.o10o7_check(rows, other)
    jt.o10o7_check(rows, rows)
    jt.o10o7_check(rows, rows[rows["dataset"] == "cuad"])  # a collection the O10 runs do not hold is not compared
    # The split and gold fingerprints of the two sets of runs must agree.
    other_runs = jt.o10_runs([o10o7_run(tmp_path, 43, 0.0)])
    jt.o10o7_check(rows, rows, by_seed, other_runs)
    cfg_path = other_runs[43]["run"] / "run_config.json"
    cfg_path.write_text(json.dumps({**json.loads(cfg_path.read_text()), "test_file_sha256": "abc"}))
    assert jt.o10_split_fingerprints(other_runs) == {("abc", None)}
    with pytest.raises(ValueError, match="held-out split or gold file differs"):
        jt.o10o7_check(rows, rows, by_seed, other_runs)
    with pytest.raises(ValueError, match="without a family"):
        jt.o10_setting_numbers(rows, [42], "x", retr_slug=jt.O7_RETR_SLUG, families={"dense_bge": "dense"})
    with pytest.raises(KeyError):  # the default slugs are still the five established first stages
        jt.o10_setting_numbers(rows, [42])
    # Without families the keys of the established first stages have no family counts.
    main = jt.o10_setting_numbers(jt.o10_rows(jt.o10_runs([o10_run(tmp_path, 44, 0.1)])), [44])
    assert "o10-cuad-mpnet-lm-b2500-n" in main.values and not any("-dense-" in k or "-hyb-" in k for k in main.values)
    assert all(m.startswith("O10: ") for m in main.meanings.values())

def test_a3_and_o9_numbers(tmp_path):
    import json

    stats = tmp_path / "cuad_stats.csv"
    pd.DataFrame({"n_terms": [1, 3, 10], "n_references": [4, 4, 2], "n_resolved": [4, 2, 2]}).to_csv(stats, index=False)
    n = jt.a3_numbers(stats)
    assert n.values["a3-n-terms-cuad"] == "14" and n.values["a3-median-terms-per-contract"] == "3"
    assert n.values["a3-ref-resolved-share"] == "80\\%"

    split = tmp_path / "split.json"
    split.write_text(json.dumps({"documents": {"legalbenchrag": ["a", "b"], "cuad": ["c"]}}))
    src = {"queries": 10, "ok": 9, "pairs": 12, "no_positive": 1}
    log = tmp_path / "pairs.log"
    log.write_text(json.dumps({"held_out": 4, **{p: {"documents": 5, "pairs": 12, "distinct_questions": 3,
                                                       "by_source": {"x": src}} for p in ("train", "dev")}}, indent=1)
                   + "\nWrote x\nPAIRS_DONE\n")
    n = jt.o9_numbers(split, log)
    assert n.values["o9-heldout-docs"] == "3" and n.values["o9-heldout-docs-cuad"] == "1"
    assert n.values["o9-excluded-docs"] == "4" and n.values["o9-share-queries-with-positive"] == "90\\%"
    assert n.values["o9-train-pairs"] == "12"


def test_o9_dev_numbers_use_completed_runs_only(tmp_path):
    import json

    def run(name, model, seed, before, best, **extra):
        d = tmp_path / name
        d.mkdir()
        t = {"model": model, "seed": seed, "trial": False, "split_sha256": "abc", "dev_queries": 10,
             "dev_before": before, "dev_best": best, **extra}
        (d / "training_run.json").write_text(json.dumps(t))

    run("b-seed42", "b", 42, 0.2, 0.8)
    run("b-seed43", "b", 43, 0.2, 0.9)
    run("d-seed42", "d", 42, 0.3, 0.7)
    run("d-trial", "d", 99, 0.3, 0.1, trial=True)
    (tmp_path / "e-seed42" / "checkpoints").mkdir(parents=True)  # still training: no training_run.json
    (tmp_path / "e-seed43").mkdir()
    (tmp_path / "e-seed43" / "training_run.json").write_text('{"model": "e", "se')  # half-written
    logged = []
    n = jt.o9_dev_numbers(tmp_path, logged.append)
    assert n.values["o9-dev-b-before"] == "0.200" and n.values["o9-dev-b-after"] == "0.850"
    assert n.values["o9-dev-b-range"] == "0.800--0.900" and n.values["o9-dev-b-gain"] == "+0.650"
    assert n.values["o9-dev-b-s43"] == "0.900" and n.values["o9-dev-b-seeds"] == "42, 43"
    assert n.values["o9-dev-d-nseeds"] == "1" and "o9-dev-d-s99" not in n.values
    assert not any(k.startswith("o9-dev-e-") for k in n.values)
    assert n.values["o9-dev-nseeds-done"] == "3" and n.values["o9-dev-models-done"] == "(b), (d)"
    assert any("e-seed42" in m for m in logged) and any("e-seed43" in m for m in logged)

    run("b-seed44", "b", 44, 0.25, 0.8)  # untrained score must not differ between seeds
    with pytest.raises(ValueError):
        jt.o9_dev_numbers(tmp_path, logged.append)
    assert jt.o9_dev_numbers(tmp_path / "missing", logged.append).values["o9-dev-nseeds-done"] == "0"


def test_zero_numbers(tmp_path):
    for dataset, (chunking, retriever, rerank) in jt.RECOMMENDED.items():
        rows = [{"dataset": dataset, "source": src, "chunking": c, "retriever": retriever, "rerank": rr,
                 "depth": b, "n_queries": 100, "n_zero": nz, "share_zero": nz / 100, "mean_recall_unique": 0.3}
                for src in ("all", "legalbenchrag_maud") for b in (500, 2500)
                for c, rr, nz in ((chunking, rerank, 40 if b == 2500 else 60), ("naive", not rerank, 30))]
        pd.DataFrame(rows).to_csv(tmp_path / jt.ZERO_FILES[dataset], index=False)
    n = jt.zero_numbers(tmp_path)
    assert n.values["zero-lbr-rec"] == "40\\%" and n.values["zero-lbr-rec-b500"] == "60\\%"
    assert n.values["zero-cuad-rec-n"] == "40" and n.values["zero-lbr-rec-maud"] == "40\\%"
    assert n.values["zero-cuad-min"] == "30\\%"


def test_subset_budget_rows_table_numbers():
    recs = []
    for b in jt.SUBSET_BUDGETS:
        for source in jt.SUBSET_SLUG:
            for retriever in jt.RETRIEVERS:
                recs.append({"family": "chunking", "source": source, "retriever": retriever, "chunking": np.nan,
                             "baseline": "naive", "variant": "struct_a", "mean_diff": 0.05, "significant": "True",
                             "budget": b})
                for c in ("naive", "struct_a"):
                    d = 0.02 if source == "legalbenchrag_cuad" else -0.01
                    recs.append({"family": "rerank", "source": source, "retriever": retriever, "chunking": c,
                                 "baseline": False, "variant": True, "mean_diff": d,
                                 "significant": str(source == "legalbenchrag_cuad"), "budget": b})
    df = pd.DataFrame(recs)
    df["significant"] = jt.as_bool(df["significant"])
    df["chunking"] = df["chunking"].fillna("")
    rows = jt.subset_budget_rows(df)
    t = jt.subset_budget_table(rows)
    assert len(t) == 12 and list(t["source"])[:3] == ["ContractNLI"] * 3 and list(t["B"])[:3] == [500, 2500, 5000]
    assert t.iloc[0]["A$-$F MPNet"] == "+0.050*" and t.iloc[0]["RR MPNet"] == "$-$0.010"
    n = jt.subset_budget_numbers(rows)
    assert n.values["sbud-mpnet-a-nsigpos"] == "12" and n.values["sbud-weak-rr-lbrcuad-nsigpos"] == "18"
    assert n.values["sbud-weak-rr-other-nsigpos"] == "0" and n.values["sbud-maud-bm25-rr-a-b500-diff"] == "$-$0.010"


def test_question_cluster_table_and_numbers(tmp_path):
    recs = []
    for dataset in ("legalbenchrag", "cuad"):
        for retriever in jt.RETRIEVERS:
            for fam, chunking, rerank in (("chunking", "", False), ("chunking", "", True), ("rerank", "naive", ""),
                                          ("rerank", "struct_a", "")):
                r = {"dataset": dataset, "family": fam, "retriever": retriever, "chunking": chunking,
                     "rerank": rerank, "mean_diff": 0.05}
                lost = dataset == "cuad" and fam == "rerank"
                for s in ("main", "doc", "question", "twoway"):
                    q = s in ("question", "twoway") and lost
                    r.update({f"{s}_ci_low": -0.01 if q else 0.01, f"{s}_ci_high": 0.1, f"{s}_significant": not q,
                              f"{s}_excludes_zero": not q})
                    if s != "main":
                        r[f"{s}_p_holm"] = 0.5 if q else 0.001
                recs.append(r)
    pd.DataFrame(recs).to_csv(tmp_path / "comparisons.csv", index=False)
    clusters = pd.DataFrame({"dataset": ["cuad"] * 41 + ["legalbenchrag"] * 17,
                             "source": ["cuad"] * 41 + ["legalbenchrag_contractnli"] * 17})
    df = jt.qc_rows(tmp_path)
    t = jt.qc_table(df)
    assert len(t) == 40 and t.iloc[0]["comparison"] == "A $-$ Fixed" and t.iloc[0]["questions"].endswith("*")
    n = jt.qc_numbers(df, clusters)
    assert n.values["qc-nclusters-cuad"] == "41" and n.values["qc-nclusters-contractnli"] == "17"
    assert n.values["qc-n-main-sig"] == "40" and n.values["qc-n-question-lost"] == "10"
    assert n.values["qc-cuad-rr-n-question-sig"] == "0" and n.values["qc-lbr-a-n-twoway-sig"] == "10"
    assert n.values["qc-cuad-mpnet-rr-a-question-ci"] == "[$-$0.010, 0.100]"


def o9_frames():
    """o9_tables output for both collections, both families, rerank off/on, every depth (and a pooled row)."""
    cells, contrasts = [], []
    for ds in ("legalbenchrag", "cuad", "pooled"):
        for fam in ("dense", "hybrid"):
            for rr in (False, True):
                for (cut, depth) in jt.O9_DEPTH_SUFFIX:
                    base = {"dataset": ds, "family": fam, "chunking": "struct_a", "rerank": str(rr), "cut": cut,
                            "depth": depth, "metric": "recall_unique", "n_queries": 100, "n_docs": 10}
                    for i, cell in enumerate(jt.O9_CELLS):
                        trained = cell in jt.O9_TRAINED
                        v = 0.1 * (i + 1) - (0.2 if rr and trained else 0)
                        cells.append({**base, "cell": cell, "mean": v, "ci_low": v - 0.01, "ci_high": v + 0.01,
                                      "n_seeds": 3 if trained else 1, "seed_min": v - 0.005, "seed_max": v + 0.005})
                    for name in jt.O9_CONTRASTS:
                        m = -0.05 if (name == "interaction" and rr) else 0.3
                        contrasts.append({**base, "contrast": name, "formula": name, "mean": m, "ci_low": m - 0.02,
                                          "ci_high": m + 0.02, "n_seeds": 1 if name == "pretraining_untrained" else 3,
                                          "seed_min": m - 0.01, "seed_max": m + 0.01,
                                          "significant": str(not (name == "pretraining_untrained"))})
    return pd.DataFrame(cells), pd.DataFrame(contrasts)


def test_o9_numbers_and_tables(tmp_path):
    cells, contrasts = o9_frames()
    cells.to_csv(tmp_path / "o9_cells.csv", index=False)
    contrasts.to_csv(tmp_path / "o9_contrasts.csv", index=False)
    c, k = jt.read_o9(tmp_path)
    assert "pooled" not in set(c["dataset"]) and c["rerank"].dtype == bool
    n = jt.o9_2x2_numbers(c, k)
    assert n.values["o9-lbr-dense-norr-d"] == "0.400"
    assert n.values["o9-cuad-hyb-rr-d-range"] == "0.195--0.205"
    assert n.values["o9-lbr-dense-norr-tr-lb-ci"] == "[0.280, 0.320]"
    assert n.values["o9-lbr-dense-rr-inter-k10"] == "$-$0.050"
    assert "o9-lbr-dense-norr-pre-u-range" not in n.values  # single-seed contrast has no range
    assert n.values["o9-inter-n"] == "8" and n.values["o9-inter-nsigneg"] == "4" and n.values["o9-inter-norr-nsigpos"] == "4"
    assert n.values["o9-pre-u-nsigpos"] == "0" and n.values["o9-lbr-docs"] == "10"
    t = jt.o9_results_table(c, k)
    assert len(t) == 2 * (len(jt.O9_CELLS) + len(jt.O9_CONTRASTS)) and list(t.columns)[2:] == [
        "dense", "dense, rerank", "+ BM25", "+ BM25, rerank"]
    row = t[(t["collection"] == "LBR") & (t[""] == jt.O9_CONTRASTS["training_legalbert"][1])].iloc[0]
    assert row["dense"] == "+0.300*"
    assert t[(t["collection"] == "CUAD") & (t[""] == jt.O9_CONTRASTS["pretraining_untrained"][1])].iloc[0]["dense"] == "+0.300"
    ti = jt.o9_results_table(c, k, "k", 10, intervals=True)
    assert ti.iloc[0]["dense"] == "0.100 [0.090, 0.110]"
    seeds = jt.o9_seed_table(c, k)
    assert len(seeds) == 2 * (len(jt.O9_TRAINED) + len(jt.O9_CONTRASTS) - 1)  # (c) - (a) has no seeds
    assert len(jt.o9_depth_table(k)) == len(jt.O9_DEPTH_NAMES)


def test_o9_run_and_question_cluster_numbers(tmp_path):
    import json
    cells = {"a": ["a"], "b": ["b42", "b43"], "c": ["c"], "d": ["d42", "d43"], "mpnet": ["mpnet"], "e": ["e42", "e43"]}
    run = tmp_path / "run"
    (run / "tables-perm100k").mkdir(parents=True)
    (run / "tables").mkdir()
    (run / "run_config.json").write_text(json.dumps({"config": {"o9_cells": cells}}), encoding="utf-8")
    pd.DataFrame([{"dataset": "cuad", "retriever": "bm25", "rerank": rr, "cut": "chars", "depth": 2500,
                   "recall_unique": 0.4 + 0.05 * rr} for rr in (False, True)]).to_csv(run / "tables" / "summary.csv", index=False)
    models = [m for ms in cells.values() for m in ms]
    rows = []
    base = {"dataset": "cuad", "metric": "recall_unique", "cut": "chars", "depth": 2500, "ci_low": 0.0, "ci_high": 0.1}
    for fam in ("dense", "hybrid"):
        for m in models:
            d = -0.3 if m[0] in "bde" else 0.1
            rows.append({**base, "family": "rerank", "retriever": f"{fam}_{m}", "rerank": "", "baseline": "False",
                         "variant": "True", "mean_diff": d, "significant": True})
    for m in models:
        rows.append({**base, "family": "retriever", "retriever": "", "rerank": "False", "baseline": f"dense_{m}",
                     "variant": f"hybrid_{m}", "mean_diff": -0.2, "significant": True})
    for fam in ("dense", "hybrid"):
        for rr in ("False", "True"):
            for s in ("42", "43"):
                rows.append({**base, "family": "retriever", "retriever": "", "rerank": rr, "baseline": f"{fam}_d{s}",
                             "variant": f"{fam}_e{s}", "mean_diff": -0.01, "significant": s == "42"})
    pd.DataFrame(rows).to_csv(run / "tables-perm100k" / "stats_comparisons.csv", index=False)
    assert jt.o9_run_datasets([run]) == {"cuad": run}
    n = jt.o9_run_numbers({"cuad": run})
    assert n.values["o9-cuad-bm25-rr"] == "0.450"
    assert n.values["o9-cuad-dense-d-rreffect"] == "$-$0.300" and n.values["o9-cuad-dense-d-rreffect-nsigneg"] == "2"
    assert n.values["o9-cuad-dense-a-rreffect-ci"] == "[0.000, 0.100]"
    assert n.values["o9-rr-trained-n"] == "12" and n.values["o9-rr-trained-nsigneg"] == "12"
    assert n.values["o9-fusion-untrained-n"] == "3" and n.values["o9-e-d-nsigneg"] == "4"

    qc = tmp_path / "qc"
    qc.mkdir()
    recs = []
    for ds in ("legalbenchrag", "cuad"):
        for fam in ("dense", "hybrid"):
            for rr in (False, True):
                for name in jt.O9_CONTRASTS:
                    lost = name == "interaction"
                    r = {"dataset": ds, "family": fam, "rerank": rr, "contrast": name, "main_significant": True}
                    for s in ("doc", "question", "twoway"):
                        q = s != "doc" and lost
                        r.update({f"{s}_ci_low": -0.01 if q else 0.01, f"{s}_ci_high": 0.1, f"{s}_significant": not q})
                    recs.append(r)
    pd.DataFrame(recs).to_csv(qc / "comparisons.csv", index=False)
    pd.DataFrame({"dataset": ["cuad", "cuad", "legalbenchrag"], "cluster": ["x", "y", "z"], "n_queries": [3, 1, 4],
                  "in_train": [True, False, True]}).to_csv(qc / "clusters.csv", index=False)
    pd.DataFrame([{"dataset": "cuad", "seen_in_training": False, "family": "dense", "rerank": False,
                   "contrast": "training_legalbert", "n_queries": 1, "n_docs": 1, "n_questions": 1,
                   "mean_diff": 0.2}]).to_csv(qc / "seen_unseen.csv", index=False)
    m = jt.o9qc_numbers(qc)
    assert m.values["o9qc-n-main-sig"] == "64" and m.values["o9qc-n-question-lost"] == "8"
    assert m.values["o9qc-inter-n-question-sig"] == "0" and m.values["o9qc-tr-lb-n-twoway-sig"] == "8"
    assert m.values["o9qc-cuad-share-seen"] == "75\\%" and m.values["o9qc-cuad-nclusters-seen"] == "1"
    assert m.values["o9qc-cuad-unseen-dense-norr-tr-lb"] == "+0.200"
    assert m.values["o9qc-lbr-dense-norr-inter-question-ci"] == "[$-$0.010, 0.100]"


# --- A4.2: the legal expert's labels (a1-kappa-expert*, a1-expert-*, a1qx-*) -------------------


def a1_expert_files(tmp_path):
    """Six spans labelled by the expert and by the team, with the sample and the agreement files
    written as ``span_types kappa`` and ``qualification_test reliability`` write them."""
    from src.annotation import qualification_test as qt
    from src.annotation import span_types as st

    sources = {"s1": ("cuad", "cuad"), "s2": ("cuad", "cuad"), "s3": ("legalbenchrag", "legalbenchrag_maud"),
               "s4": ("legalbenchrag", "legalbenchrag_maud"), "s5": ("legalbenchrag", "legalbenchrag_privacy_qa"),
               "s6": ("legalbenchrag", "legalbenchrag_privacy_qa")}
    st.write_sample(tmp_path / "sample.csv", [
        st.SampledSpan(span_id=sid, dataset=d, query_id=f"q-{sid}", span_index=0, source=src, category="", doc_id=f"d-{sid}",
                       start=0, end=10, length=10, stratum=src, stratum_queries=4, stratum_sample=2, weight=2.0,
                       pilot=0, lawyer=1) for sid, (d, src) in sources.items()])
    expert = {"s1": ["prohibition_rule"], "s2": ["obligation", "exception"], "s3": ["definition"],
              "s4": ["definition", "deadline_duration"], "s5": ["prohibition_rule"], "s6": ["prohibition_rule"]}
    team = {"s1": ["prohibition_rule", "condition"], "s2": ["obligation", "exception"], "s3": ["definition"],
            "s4": ["condition", "deadline_duration"], "s5": ["prohibition_rule"], "s6": ["prohibition_rule", "condition"]}
    files = []
    for name, labelled in (("expert", expert), ("team", team)):
        rows = [{"span_id": sid, "dataset": sources[sid][0], "source": sources[sid][1], "category": "", "question": "Q?",
                 "context_before": "", "span_text": "text", "context_after": "",
                 **{col: int(key in on) or "" for key, col in st.TYPES}, st.COMMENT_COLUMN: ""}
                for sid, on in labelled.items()]
        st.write_annotator_file(tmp_path / f"{name}.csv", rows)
        files.append(tmp_path / f"{name}.csv")
    a, b = (st.read_annotations(f) for f in files)
    rows, _ = st.agreement(a, b)
    st.write_csv(tmp_path / "kappa.csv", rows, list(rows[0]))
    info, confusion, per_span = qt.group_agreement(a, b)
    rel = tmp_path / "rel"
    st.write_csv(rel / "reliability.csv", [info], list(info))
    st.write_csv(rel / "reliability_confusion.csv", confusion, ["annotator_a", *[f"b_{h}" for h in qt.GROUPS]])
    st.write_csv(rel / "reliability_spans.csv", per_span, list(per_span[0]))
    return files, tmp_path / "kappa.csv", rel, tmp_path / "sample.csv"


def test_expert_agreement_numbers_say_who_marked_what(tmp_path):
    files, kappa_csv, rel, sample = a1_expert_files(tmp_path)
    v = jt.a1_expert_numbers(kappa_csv, rel, files, sample).values
    assert v["a1-expert-n"] == "6"
    # condition: the expert never, the team three times -> kappa 0, the lowest; definition 8/14
    assert (v["a1-kappa-expert-min"], v["a1-kappa-expert-min-type"]) == ("0.00", "condition")
    assert v["a1-kappa-expert-definition"] == "0.57" and v["a1-kappa-expert-n-types"] == "6"
    assert v["a1-kappa-expert"] == f"{(1 + 1 + 1 + 0 + 8 / 14 + 1) / 6:.2f}"
    assert (v["a1-kappa-expert-rest-min"], v["a1-kappa-expert-rest-max"]) == ("0.57", "1.00")
    assert (v["a1-expert-pos-condition-expert"], v["a1-expert-pos-condition-team"]) == ("0", "3")
    assert (v["a1-expert-only-condition-expert"], v["a1-expert-only-condition-team"]) == ("0", "3")
    assert (v["a1-expert-only-definition-expert"], v["a1-expert-both-definition"]) == ("1", "1")
    assert "a1-kappa-expert-other" not in v and v["a1-expert-pos-other-team"] == "0"  # no kappa without positives
    assert (v["a1-expert-exact"], v["a1-expert-n-disagree"]) == ("50\\%", "3")
    # groups: three spans move, all into the team's qualifications
    assert (v["a1-agree-expert-groups"], v["a1-expert-groups-ndis"]) == ("50\\%", "3")
    assert v["a1-expert-groups-expert-gr-team-q"] == "2" and v["a1-expert-groups-expert-defref-team-q"] == "1"
    assert v["a1-expert-groups-expert-q-team-gr"] == "0"
    assert (v["a1-expert-n-q-expert"], v["a1-expert-n-q-team"], v["a1-expert-n-q-both"]) == ("1", "4", "1")
    assert (v["a1-expert-n-gr-expert"], v["a1-expert-n-gr-team"]) == ("3", "1")
    # per collection and source of the sample
    assert (v["a1-expert-cuad-n"], v["a1-expert-cuad-groups-ndis"]) == ("2", "1")
    assert (v["a1-expert-lbr-n"], v["a1-expert-lbr-groups-ndis"]) == ("4", "2")
    assert (v["a1-expert-privacyqa-n"], v["a1-expert-privacyqa-groups-ndis"]) == ("2", "1")

    table = jt.a1_kappa_table(kappa_csv, kappa_csv, kappa_csv)
    row = table[table["type"] == "Condition"].iloc[0]
    assert row["expert: positive (E/T)"] == "0/3" and row["expert $\\kappa$"] == "0.00"
    assert "expert $\\kappa$" not in jt.a1_kappa_table(kappa_csv, kappa_csv).columns  # unchanged without the expert

    assert not jt.a1_expert_numbers(tmp_path / "missing.csv", rel, files, sample).values  # nothing returned yet
    with pytest.raises(ValueError, match="was not computed from"):  # agreement files of other annotator files
        jt.a1_expert_numbers(kappa_csv, rel, [files[1], files[1]], sample)


def a1q_folder(folder, relabel=(), status="MAIN", override=None, seed=0):
    """A small A1.7 analysis written like ``qualification_test analyze``: two collections, twelve documents
    each with a qualification and a general rule; ``relabel``: spans that lose their condition."""
    import json

    from src.annotation import qualification_test as qt
    from src.annotation import span_types as st

    rng = np.random.default_rng(7)
    rows, recall = [], {}
    for dataset in ("cuad", "legalbenchrag"):
        for d in range(12):
            for kind in ("q", "g"):
                sid = f"{dataset}-{kind}{d}"
                on = {"prohibition_rule"} | ({"condition"} if kind == "q" and sid not in relabel else set())
                rows.append({"span_id": sid, "dataset": dataset, "source": dataset, "category": "", "doc_id": f"{dataset}-doc{d}",
                             "query_id": sid, "start": 0, "end": 100 + 31 * d + (7 if kind == "q" else 0), "weight": 1.0 + d % 3,
                             **{k: int(k in on) for k in st.TYPE_KEYS}})
                for r in qt.RETRIEVERS:
                    for c, rr in qt.CONFIGS:
                        recall[(sid, c, r, rr)] = float(rng.uniform(0.2, 0.9))
    spans, cuts = qt.grouped_spans(rows)
    results = {"levels": [], "deltas": [], "contrasts": []}
    for dataset in ("cuad", "legalbenchrag"):
        for name, part in qt.analyze_dataset(spans, recall, dataset, n_boot=200, seed=seed).items():
            results[name] += part
    folder.mkdir()
    qt._write(folder / "group_counts.csv", qt.group_counts(spans), qt.COUNT_FIELDS, status)
    qt._write(folder / "length_cuts.csv", qt.cut_rows(spans, cuts), qt.CUT_FIELDS, status)
    qt._write(folder / "levels.csv", results["levels"], qt.LEVEL_FIELDS, status)
    qt._write(folder / "deltas.csv", results["deltas"], qt.DELTA_FIELDS, status)
    qt._write(folder / "contrasts.csv", results["contrasts"], qt.CONTRAST_FIELDS, status)
    settings = {"status": status, "label_sha256": {"main.xlsx": "aa"}, "runs": {"cuad": "r1"}, "budget": 2500,
                "chunkings": qt.CHUNKINGS, "retrievers": qt.RETRIEVERS, "reference": "struct_a, rerank=False",
                "n_boot": 200, "seed": seed, "alpha": 0.05}
    if override:
        settings["override"] = override
    (folder / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    return folder


def test_a1qx_repeats_the_test_with_the_experts_labels(tmp_path):
    from src.annotation import span_types as st

    expert_file = tmp_path / "expert.xlsx"
    expert_file.write_bytes(b"the expert's returned file")
    moved = ("legalbenchrag-q0", "legalbenchrag-q5")
    override = {"files": [str(expert_file)], "spans": 10, "type_sets_changed": 3, "groups_changed": 2,
                "group_moves": {"qualification->general_rule": 2}, "sha256": {str(expert_file): st.sha256(expert_file)}}
    main_dir = a1q_folder(tmp_path / "main")
    sens_dir = a1q_folder(tmp_path / "sens", relabel=moved, override=override,
                          status="SENSITIVITY (labels of 10 spans replaced from expert.xlsx; not the pre-registered analysis)")
    with pytest.raises(ValueError, match="not the main A1.7 analysis"):
        jt.read_a1q(sens_dir)
    with pytest.raises(ValueError, match="not a sensitivity run"):
        jt.read_a1q(main_dir, sensitivity=True)
    q_main, q_sens = jt.read_a1q(main_dir), jt.read_a1q(sens_dir, sensitivity=True)
    v = jt.a1qx_numbers(q_main, q_sens, main_dir, sens_dir, expert_file).values
    main = jt.a1q_numbers(q_main).values
    assert all(k.startswith("a1qx-") for k in v) and {"a1qx-" + k[4:] for k in main} <= set(v)
    assert (v["a1qx-n-replaced"], v["a1qx-n-types-changed"], v["a1qx-n-groups-changed"]) == ("10", "3", "2")
    assert v["a1qx-n-q-to-gr"] == "2" and v["a1qx-n-gr-to-q"] == "0"
    assert (main["a1q-n-q-lbr"], v["a1qx-n-q-lbr"], v["a1qx-n-gr-lbr"]) == ("12", "10", "14")
    assert v["a1qx-n-q-cuad"] == main["a1q-n-q-cuad"] and v["a1qx-con-n"] == main["a1q-con-n"] == "30"
    # nothing was relabelled on CUAD, so its contrasts are those of the main analysis
    assert (v["a1qx-con-cuad-nflip"], v["a1qx-con-cuad-maxmove"]) == ("0", "0.000")
    pick = lambda q: q["contrasts"][(q["contrasts"]["comparison"] == "main") & (q["contrasts"]["length_group"] == "all")  # noqa: E731
                                    & (q["contrasts"]["weighting"] == "weighted") & (q["contrasts"]["dataset"] == "legalbenchrag")]
    a, b = pick(q_main)["contrast"].to_numpy(), pick(q_sens)["contrast"].to_numpy()
    assert v["a1qx-con-lbr-maxmove"] == f"{np.abs(b - a).max():.3f}" == v["a1qx-con-maxmove"] != "0.000"
    assert v["a1qx-con-nflip"] == v["a1qx-con-lbr-nflip"] == str(int(((a < 0) != (b < 0)).sum()))

    other = tmp_path / "other.xlsx"
    other.write_bytes(b"another file")
    with pytest.raises(ValueError, match="were not replaced from"):
        jt.a1qx_numbers(q_main, q_sens, main_dir, sens_dir, other)
    wrong_seed = a1q_folder(tmp_path / "seed1", relabel=moved, override=override, seed=1, status="SENSITIVITY (x)")
    with pytest.raises(ValueError, match="settings differ"):
        jt.a1qx_numbers(q_main, jt.read_a1q(wrong_seed, sensitivity=True), main_dir, wrong_seed, expert_file)


# --- O11 error analysis, O11.3 by span type, A3.5 expansion by span type ------------------------

def compare_row(case, control, half=0.02, n_cases=10, n_controls=90):
    return {"n_cases": n_cases, "n_controls": n_controls, "case": case, "case_lo": case - half, "case_hi": case + half,
            "control": control, "control_lo": control - half, "control_hi": control + half,
            "diff": case - control, "diff_lo": case - control - half, "diff_hi": case - control + half}


O11_TEST_SHARES = {"no_loss": 0.02, "same_span": 0.08, "other_span": 0.1, "other_doc": 0.3, "same_doc": 0.5}
O11_TEST_CATEGORIES = {"cuad": ("Parties", "Audit Rights"), "legalbenchrag": ("legalbenchrag_maud", "legalbenchrag_cuad")}


def o11_folder(root, demoted_fixed=3):
    """error_causes outputs: per splitter and first stage 4 relevant top-5 passages, of which the reranker
    drops ``demoted_fixed`` with fixed windows and 1 with A; 10 of 100 gold spans are missed."""
    for dataset in jt.pt.DATASETS:
        d = root / dataset
        d.mkdir(parents=True)
        corpus = jt.MAIN_SCOPE[dataset] == "corpus"
        cases = [{"chunking": c, "retriever": r, "demoted": int(i < k)}
                 for c, k in (("naive", demoted_fixed), ("struct_a", 1)) for r in jt.RETRIEVERS for i in range(4)]
        pd.DataFrame(cases).to_csv(d / "demoted_cases.csv", index=False)
        counts = {("all", "all"): 5 * (3 + 1), ("naive", "all"): 15, ("struct_a", "all"): 5,
                  **{(c, r): k for c, k in (("naive", 3), ("struct_a", 1)) for r in jt.RETRIEVERS}}
        mech = []
        for (c, r), k in counts.items():
            for m, share in O11_TEST_SHARES.items():
                share = 0.0 if m == "other_doc" and not corpus else share
                mech.append({"dataset": dataset, "chunking": c, "retriever": r, "measure": m, "base": "demoted", "n": k,
                             "share": share, "lo": max(share - 0.1, 0), "hi": share + 0.1})
            for m in jt.O11_ENTRANT:
                mech.append({"dataset": dataset, "chunking": c, "retriever": r, "measure": m, "base": "nongold", "n": k - 1,
                             "share": 0.4, "lo": 0.3, "hi": 0.5})
        pd.DataFrame(mech).to_csv(d / "mechanisms.csv", index=False)
        span_indicators = [i for i in jt.O11_SPAN if corpus or i not in ("doc_never", "doc_hit_share")]
        levels = {"query_coverage": (0.2, 0.3), "length": (450, 440), "span_len": (150, 200), "query_spans": (4.25, 2.0)}
        ind = [{"dataset": dataset, "analysis": "demoted", "chunking": c, "indicator": i,
                **compare_row(*levels.get(i, (0.5, 0.4)), n_cases=20, n_controls=20)}
               for c in ("all", "naive", "struct_a") for i in jt.O11_PASSAGE]
        ind += [{"dataset": dataset, "analysis": "missed", "chunking": "all", "indicator": i, **compare_row(*levels.get(i, (0.8, 0.3)))}
                for i in span_indicators]
        pd.DataFrame(ind).to_csv(d / "indicators.csv", index=False)
        sel = [{"dataset": dataset, "chunking": c, "pool": pool, "attribute": a,
                **compare_row(*levels.get(a, (0.33, 0.04)), n_cases=30, n_controls=300)}
               for pool in (("all", "same_doc") if corpus else ("all",)) for c in ("all", "naive", "struct_a")
               for a in jt.O11_POOL if a != "other_doc" or (corpus and pool == "all")]
        pd.DataFrame(sel).to_csv(d / "selection.csv", index=False)
        gen = [{"dataset": dataset, "chunking": c, "retriever": r, "n_queries": 50, "first_stage": 0.3, "reranked": 0.3 + delta,
                "diff": delta, "diff_lo": delta - 0.01, "diff_hi": delta + 0.01}
               for c in ("naive", "struct_a") for r, delta in zip(jt.RETRIEVERS, (-0.02, 0.17, 0.005, 0.18, 0.19))]
        pd.DataFrame(gen).to_csv(d / "generality.csv", index=False)
        cat = []
        for category, (n_spans, n_missed) in zip(O11_TEST_CATEGORIES[dataset], ((40, 6), (60, 4))):
            base = {"dataset": dataset, "category": category}
            for m, share in O11_TEST_SHARES.items():
                cat.append({**base, "analysis": "mechanism", "measure": m, "n_cases": 8, "n_controls": 0, "case": share,
                            "case_lo": max(share - 0.1, 0), "case_hi": share + 0.1})
            cat += [{**base, "analysis": "mechanism", "measure": m, "n_cases": 6, "n_controls": 0, "case": 0.4, "case_lo": 0.3,
                     "case_hi": 0.5} for m in jt.O11_ENTRANT]
            cat += [{**base, "analysis": "demoted", "measure": i, **compare_row(0.5, 0.4, n_cases=8, n_controls=12)}
                    for i in list(jt.O11_PASSAGE)[:5]]
            cat.append({**base, "analysis": "missed", "measure": "miss_rate", "n_cases": n_spans, "n_controls": 0,
                        "case": n_missed / n_spans, "case_lo": 0.05, "case_hi": 0.25})
            cat += [{**base, "analysis": "missed", "measure": i,
                     **compare_row(*levels.get(i, (0.8, 0.3)), n_cases=n_missed, n_controls=n_spans - n_missed)}
                    for i in span_indicators]
        pd.DataFrame(cat).to_csv(d / "by_category.csv", index=False)
    return root


def test_o11_formats_shares_in_percent_and_their_differences_in_points():
    assert jt.o11_value("rate", 0.5188) == "51.9\\%" and jt.o11_value("rate", 0.5188, unit=False) == "51.9"
    assert jt.o11_diff("rate", 0.1118) == "+11.2" and jt.o11_diff("rate", -0.0318) == "$-$3.2"
    assert jt.o11_interval("rate", -0.0074, 0.0286) == "[$-$0.7, 2.9]"
    assert jt.o11_value("mean", 0.221) == "0.221" and jt.o11_diff("mean", -0.1718) == "$-$0.172" == jt.signed(-0.1718)
    assert jt.o11_interval("mean", -0.1814, -0.1626) == jt.ci(-0.1814, -0.1626)
    assert jt.o11_value("chars", 1446.76) == "1,447" and jt.o11_diff("chars", -146.3) == "$-$146"
    assert jt.o11_value("count", 7.9169) == "7.9" and jt.o11_interval("count", 0.4341, 9.1368) == "[0.4, 9.1]"
    assert jt.pvalue(0.0004) == "$p < 0.001$" and jt.pvalue(0.1657) == "$p = 0.166$"


def test_o11_numbers_and_tables(tmp_path):
    assert jt.read_o11(tmp_path / "missing") is None
    o11 = jt.read_o11(o11_folder(tmp_path / "causes"))
    v = jt.o11_numbers(o11).values
    # counts come from demoted_cases.csv: 4 relevant passages per splitter x first stage
    assert (v["o11-lbr-n-relevant"], v["o11-lbr-n-demoted"], v["o11-lbr-n-kept"], v["o11-lbr-demoted-share"]) == ("40", "20", "20", "50.0\\%")
    assert (v["o11-cuad-fixed-n-demoted"], v["o11-cuad-a-n-demoted"], v["o11-cuad-fixed-mpnet-demoted-share"]) == ("15", "5", "75.0\\%")
    assert v["o11-cuad-mpnet-n-demoted"] == "4" and v["o11-cuad-mpnet-of-demoted"] == "20.0\\%"
    assert (v["o11-lbr-demoted-share-min"], v["o11-lbr-demoted-share-max"]) == ("25.0\\%", "75.0\\%")
    # mechanisms: shares of the demoted passages; another document is possible only in corpus scope
    assert v["o11-lbr-mech-samedoc"] == "50.0\\%" and v["o11-lbr-mech-samedoc-ci"] == "[40.0, 60.0]"
    assert v["o11-lbr-mech-nonrelevant"] == "80.0\\%" and v["o11-cuad-mech-nonrelevant"] == "50.0\\%"
    assert v["o11-lbr-a-bm25-mech-samespan"] == "8.0\\%" and v["o11-cuad-entrant-lawyer"] == "40.0\\%"
    assert v["o11-cuad-entrant-gen"] == "0.400" and v["o11-cuad-entrant-gen-ci"] == "[0.300, 0.500]"
    # dropped against kept passages, missed against found spans
    assert (v["o11-cuad-pas-cut-demoted"], v["o11-cuad-pas-cut-kept"], v["o11-cuad-pas-cut-diff"]) == ("50.0\\%", "40.0\\%", "+10.0")
    assert v["o11-cuad-pas-cut-ci"] == "[8.0, 12.0]" and v["o11-cuad-a-pas-qcov-diff"] == "$-$0.100"
    assert (v["o11-lbr-n-missed"], v["o11-lbr-n-found"], v["o11-lbr-n-spans"], v["o11-lbr-missed-share"]) == ("10", "90", "100", "10.0\\%")
    assert v["o11-lbr-span-len-missed"] == "150" and v["o11-lbr-span-len-diff"] == "$-$50"
    assert v["o11-lbr-span-nspans-missed"] == "4.2" and "o11-cuad-span-docnever-missed" not in v
    assert v["o11-lbr-span-docnever-missed"] == "80.0\\%" and v["o11-lbr-span-noword-diff"] == "+50.0"
    # what the reranker lifts; the gold-document pool exists in corpus scope only
    assert (v["o11-lbr-lift-gen-in"], v["o11-lbr-lift-gen-out"], v["o11-lbr-lift-gen-diff"]) == ("0.330", "0.040", "+0.290")
    assert v["o11-lbr-liftdoc-tcov-in"] == "0.330" and "o11-cuad-liftdoc-tcov-in" not in v
    assert (v["o11-cuad-lift-n-in"], v["o11-cuad-lift-n-out"]) == ("30", "300") and "o11-lbr-liftdoc-otherdoc-in" not in v
    # generality of the top 5: BM25 down, LEGAL-BERT unclear, the other three up, for both splitters
    assert (v["o11-cuad-top5gen-n"], v["o11-cuad-top5gen-nup"], v["o11-cuad-top5gen-ndown"]) == ("10", "6", "2")
    assert v["o11-cuad-top5gen-a-mpnet-diff"] == "+0.170" and v["o11-cuad-top5gen-bm25-diff-min"] == "$-$0.020"
    # per category: counts of missed spans and their share of all missed spans
    assert (v["o11-cuad-cat-parties-n-spans"], v["o11-cuad-cat-parties-n-missed"], v["o11-cuad-cat-parties-miss-rate"]) == ("40", "6", "15.0\\%")
    assert v["o11-cuad-cat-parties-of-missed"] == "60.0\\%" and v["o11-lbr-cat-maud-of-missed"] == "60.0\\%"
    assert (v["o11-cuad-ncats"], v["o11-cuad-ncats-nomiss"]) == ("2", "0") and v["o11-cuad-cat-auditrights-mech-samedoc"] == "50.0\\%"
    assert v["o11-lbr-cat-lbrcuad-span-noword-missed"] == "80.0\\%" and v["o11-lbr-cat-lbrcuad-pas-cut-diff"] == "+10.0"
    # the categories with the most missed spans are named by the script, not typed into the text
    assert (v["o11-cuad-missed-cat-1"], v["o11-cuad-missed-cat-1-n"], v["o11-cuad-missed-cat-1-rate"]) == ("Parties", "6", "15.0\\%")
    assert (v["o11-cuad-missed-cat-2"], v["o11-cuad-missed-cat-2-n-spans"], v["o11-cuad-missed-cat-2-of-missed"]) == ("Audit Rights", "60", "40.0\\%")
    assert v["o11-lbr-missed-cat-1"] == "MAUD" and v["o11-lbr-missed-cat-2"] == "CUAD (LBR part)" and "o11-lbr-missed-cat-3" not in v

    mech = jt.o11_mechanism_table(o11)
    assert list(mech["splitter"]) == ["Fixed", "A", "both"] * 2 and list(mech["demoted"]) == ["15", "5", "20"] * 2
    assert set(mech.loc[mech["collection"] == "CUAD", "other doc."]) == {"--"} and mech["same doc."].iloc[0] == "50.0"
    dem, missed = jt.o11_indicator_table(o11, "demoted"), jt.o11_indicator_table(o11, "missed")
    assert len(dem) == 2 * len(jt.O11_PASSAGE) and list(dem.columns[2:4]) == ["demoted", "kept"]
    assert dem.iloc[0].to_dict() == {"collection": "LegalBench-RAG", "indicator": "boundary cuts the evidence (%)", "demoted": "50.0",
                                     "kept": "40.0", "difference": "+10.0", "95% interval": "[8.0, 12.0]"}
    assert len(missed) == 2 * len(jt.O11_SPAN) - 2 and "document in no top 10 (%)" not in set(missed.loc[missed["collection"] == "CUAD", "indicator"])
    # long indicator labels stay in the key meanings; the table rows use the short forms of O11_ROW
    assert {"term defined outside (%)", "reference outside (%)", "no question word (%)"} <= set(dem["indicator"])
    assert "another span found (%)" in set(missed["indicator"]) and not set(jt.O11_ROW) & (set(dem["indicator"]) | set(missed["indicator"]))
    sel = jt.o11_selection_table(o11)
    assert "relative position" in set(sel["attribute"]) and not set(jt.O11_ROW) & set(sel["attribute"])
    assert set(sel.loc[sel["collection"] == "CUAD", "pool"]) == {"gold document"}
    assert set(sel.loc[sel["collection"] == "LegalBench-RAG", "pool"]) == {"all candidates", "gold document"}
    gen = jt.o11_generality_table(o11)
    assert len(gen) == 20 and list(gen["first stage"][:2]) == ["BM25", "MPNet"] and gen["difference"].iloc[0] == "$-$0.020"

    # mechanisms.csv and demoted_cases.csv must describe the same demoted passages
    other = jt.read_o11(o11_folder(tmp_path / "other", demoted_fixed=2))
    with pytest.raises(ValueError, match="count different demoted passages"):
        jt.o11_numbers(other)


def o11t_folder(root):
    root.mkdir(parents=True)
    spans, by_type, passages = [], [], []
    groups = ["qualification"] * 6 + ["general_rule"] * 4
    for dataset in jt.pt.DATASETS:
        for i, group in enumerate(groups):
            spans.append({"span_id": f"{dataset}-{i}", "dataset": dataset, "doc_id": f"{dataset}-doc{i // 2}", "join": "exact",
                          "group": group, "cross_reference": int(i < 4), "ext_reference": int(i < 2), "missed": int(i == 0),
                          "passages_naive": int(i < 7), "demoted_naive": 0, "passages_struct_a": 0, "demoted_struct_a": 0})
        rows = {"all": (10, 0.4), "condition": (5, 0.6), "group:qualification": (6, 0.5), "group:general_rule": (4, 0.25),
                "rest:condition": (5, 0.2)}
        for weighting, shift in (("weighted", 0.0), ("equal", 0.05)):
            for measure, (_, kind, _) in jt.O11T_SPAN.items():
                scale = {"rate": 1, "mean": 1, "chars": 1000}[kind]
                for ty, (k, value) in rows.items():
                    by_type.append({"dataset": dataset, "weighting": weighting, "type": ty, "measure": measure, "n_spans": k,
                                    "n_positive": round(k * value) if kind == "rate" else np.nan, "n_spans_ref": np.nan,
                                    "value": scale * (value + shift), "ci_low": scale * (value + shift - 0.1),
                                    "ci_high": scale * (value + shift + 0.1)})
                for ty, (a, b) in (("diff:qualification-general_rule", ("group:qualification", "group:general_rule")),
                                   ("diff:condition-rest", ("condition", "rest:condition"))):
                    d = rows[a][1] - rows[b][1]
                    by_type.append({"dataset": dataset, "weighting": weighting, "type": ty, "measure": measure,
                                    "n_spans": rows[a][0], "n_positive": np.nan, "n_spans_ref": rows[b][0], "value": scale * d,
                                    "ci_low": scale * (d - 0.3), "ci_high": scale * (d + 0.3)})
            for chunking in jt.O11_CHUNKINGS:
                for measure in ("demoted", *jt.O11_MECHANISMS):
                    for ty, (k, value) in rows.items():
                        passages.append({"dataset": dataset, "weighting": weighting, "chunking": chunking, "type": ty,
                                         "measure": measure, "n_passages": 3 * k, "n_positive": round(3 * k * value),
                                         "n_spans": k, "value": value + shift, "ci_low": value + shift - 0.1,
                                         "ci_high": value + shift + 0.1})
                    passages.append({"dataset": dataset, "weighting": weighting, "chunking": chunking,
                                     "type": "diff:qualification-general_rule", "measure": measure, "n_passages": 18,
                                     "n_positive": np.nan, "n_spans": 6, "value": 0.25, "ci_low": -0.05, "ci_high": 0.55})
                    passages.append({"dataset": dataset, "weighting": weighting, "chunking": chunking, "type": "other",
                                     "measure": measure, "n_passages": 0, "n_positive": 0, "n_spans": 0, "value": np.nan,
                                     "ci_low": np.nan, "ci_high": np.nan})
    pd.DataFrame(spans).to_csv(root / "span_links.csv", index=False)
    pd.DataFrame(by_type).to_csv(root / "by_type.csv", index=False)
    pd.DataFrame(passages).to_csv(root / "passages_by_type.csv", index=False)
    sample = [{"sample_id": f"{kind}-{i}", "kind": kind, "link": link}
              for kind, links in (("demoted", ["overlaps_span", "same_query", "none", "none"]), ("missed", ["same_span", "none", "none"]))
              for i, link in enumerate(links)]
    pd.DataFrame(sample).to_csv(root / "sample_overlap.csv", index=False)
    return root


def test_o11t_numbers_and_tables(tmp_path):
    assert jt.read_o11_types(tmp_path / "missing") is None
    t = jt.read_o11_types(o11t_folder(tmp_path / "types"))
    v = jt.o11t_numbers(t).values
    assert (v["o11t-n-spans"], v["o11t-n-joined"], v["o11t-cuad-n-spans"], v["o11t-cuad-n-docs"], v["o11t-cuad-n-missed"]) == ("20", "20", "10", "5", "1")
    assert v["o11t-lbr-n-with-passage"] == "7"
    # the rule for outside references against the annotators' cross-reference label
    assert (v["o11t-refrule-n"], v["o11t-refrule-typed"], v["o11t-xref-n"], v["o11t-xref-refrule"]) == ("4", "4", "8", "4")
    assert (v["o11t-lbr-refrule-n"], v["o11t-lbr-xref-n"]) == ("2", "4")
    # levels in percent, differences in percentage points; equal weights under o11t-eq-
    assert (v["o11t-cuad-grpqualification-cuta"], v["o11t-cuad-grpgeneralrule-cuta"], v["o11t-cuad-qdiff-cuta"]) == ("50.0\\%", "25.0\\%", "+25.0")
    assert v["o11t-cuad-qdiff-cuta-ci"] == "[$-$5.0, 55.0]" and v["o11t-eq-cuad-grpqualification-cuta"] == "55.0\\%"
    assert (v["o11t-lbr-grpqualification-n"], v["o11t-lbr-qdiff-n"], v["o11t-lbr-qdiff-nref"]) == ("6", "6", "4")
    assert v["o11t-lbr-grpqualification-missed-npos"] == "3" and v["o11t-lbr-conditiondiff-def"] == "+40.0"
    assert v["o11t-lbr-grpqualification-len"] == "500" and v["o11t-lbr-qdiff-len"] == "+250" and v["o11t-lbr-qdiff-qcov"] == "+0.250"
    assert not any("rest" in k for k in v)
    # passages: share dropped per row, mechanisms only for all spans and the two groups
    assert (v["o11t-cuad-a-grpqualification-demoted"], v["o11t-cuad-a-qdiff-demoted"], v["o11t-cuad-a-qdiff-demoted-ci"]) == ("50.0\\%", "+25.0", "[$-$5.0, 55.0]")
    assert (v["o11t-cuad-fixed-all-n-passages"], v["o11t-cuad-fixed-all-n-demoted"], v["o11t-cuad-fixed-all-n-pspans"]) == ("30", "12", "10")
    assert v["o11t-lbr-fixed-all-mech-otherdoc"] == "40.0\\%" and "o11t-lbr-fixed-condition-mech-otherdoc" not in v
    assert v["o11t-lbr-fixed-other-n-passages"] == "0" and "o11t-lbr-fixed-other-demoted" not in v
    assert (v["o11t-sample-n"], v["o11t-sample-n-linked"], v["o11t-sample-demoted-n-linked"], v["o11t-sample-missed-n"]) == ("7", "2", "1", "3")

    groups = jt.o11t_group_table(t)
    assert len(groups) == 2 * (len(jt.O11T_SPAN) + 2)
    assert groups.iloc[0].to_dict() == {"collection": "LegalBench-RAG", "measure": "missed (%)",
                                        "qualifications": "50.0", "general rules": "25.0", "difference": "+25.0",
                                        "95% interval": "[$-$5.0, 55.0]"}
    assert groups["measure"].iloc[-1] == "passages dropped, A (%)"
    types = jt.o11t_type_table(t)
    assert list(types["type"]) == ["Condition", "All spans"] * 2 and list(types["n"]) == ["5", "10"] * 2
    assert types.iloc[0]["cut, A"] == "60.0" and types.iloc[0]["length"] == "600" and types.iloc[0]["q. words"] == "0.600"


def a3t_folder(root, status="OK"):
    root.mkdir(parents=True)
    rep = [{"dataset": d, "field": f, "required": f != "n_added", "n_query_settings": 1000, "n_missing_in_stored": 0,
            "n_compared": 1000, "n_different": 0, "max_abs_diff": 0.0, "tolerance": 1e-9, "status": status}
           for d in jt.pt.DATASETS for f in ("recall_unique", "precision_unique", "n_added")]
    pd.DataFrame(rep).to_csv(root / "reproduction.csv", index=False)
    types = {"all": (20, None), "definition": (4, 0.4), "cross_reference": (8, 0.0004), "group:qualification": (12, None)}
    for name, metric in (("effects", "span_r_unique"), ("precision_effects", "query_p_unique")):
        rows = []
        for dataset in jt.pt.DATASETS:
            for weighting, shift in (("weighted", 0.0), ("equal", 0.01)):
                for ty, (k, p) in types.items():
                    for mode, diff in (("defs", -0.03), ("refs", 0.0101), ("both", -0.02)):
                        diff = diff + shift
                        base = {"dataset": dataset, "metric": metric, "weighting": weighting, "type": ty, "mode": mode,
                                "n_spans": k, "n_docs": k - 1, "level_none": 0.3}
                        holm = np.nan if p is None else min(1.0, 8 * p)
                        for budget in (500, 2500):
                            rows.append({**base, "scope": "pooled", "chunking": "pooled", "retriever": "pooled",
                                         "rerank": "pooled", "budget": budget, "mean_diff": diff, "ci_low": diff - 0.01,
                                         "ci_high": diff + 0.01, "p_value": 0.03 if p is None else p, "p_holm": holm,
                                         "significant": np.nan if p is None else holm < 0.05})
                            for s in range(6):  # six settings: the mean change is negative in four of them
                                d = diff if s < 4 else abs(diff)
                                rows.append({**base, "scope": "setting", "chunking": "naive", "retriever": f"r{s}",
                                             "rerank": False, "budget": budget, "mean_diff": d, "ci_low": d - 0.01,
                                             "ci_high": d + 0.01, "p_value": 0.5, "p_holm": np.nan if p is None else 0.01 * (s + 3),
                                             "significant": np.nan if p is None else s < 2})
        pd.DataFrame(rows).to_csv(root / f"{name}.csv", index=False)
    added = [{"dataset": d, "weighting": w, "type": ty, "mode": m, "budget": 2500, "n_spans": k, "n_settings": 6,
              "mean_added_chars": 923.6, "mean_n_added": 3.9, "share_added": 0.939, "share_added_any_setting": 0.99}
             for d in jt.pt.DATASETS for w in ("weighted", "equal") for ty, (k, _) in types.items() for m in jt.A3T_MODES]
    pd.DataFrame(added).to_csv(root / "added.csv", index=False)
    return root


def test_a3t_numbers_and_table(tmp_path):
    assert jt.read_a3t(tmp_path / "missing") is None
    t = jt.read_a3t(a3t_folder(tmp_path / "a3t"))
    v = jt.a3t_numbers(t).values
    assert (v["a3t-repro-n"], v["a3t-repro-ndiff"]) == ("2,000", "0")
    # pooled change per span type at B = 2500; other budgets carry the budget in the key
    assert (v["a3t-lbr-definition-defs"], v["a3t-lbr-definition-defs-ci"]) == ("$-$0.030", "[$-$0.040, $-$0.020]")
    assert v["a3t-lbr-definition-defs-b500"] == "$-$0.030" and v["a3t-eq-lbr-definition-defs"] == "$-$0.020"
    assert (v["a3t-lbr-definition-defs-p"], v["a3t-lbr-definition-defs-pholm"]) == ("$p = 0.400$", "$p = 1.000$")
    assert (v["a3t-cuad-crossreference-refs-p"], v["a3t-cuad-crossreference-refs-pholm"]) == ("$p < 0.001$", "$p = 0.003$")
    assert v["a3t-cuad-all-defs-p"] == "$p = 0.030$" and "a3t-cuad-all-defs-pholm" not in v
    assert (v["a3t-cuad-all-none"], v["a3t-cuad-definition-n"], v["a3t-cuad-definition-n-docs"]) == ("0.300", "4", "3")
    assert v["a3tp-cuad-grpqualification-both"] == "$-$0.020" and "a3tp-cuad-definition-n" not in v
    # per setting: signs for every row, counts of significant settings only where Holm applies
    assert (v["a3t-lbr-definition-defs-nset"], v["a3t-lbr-definition-defs-nup"], v["a3t-lbr-definition-defs-ndown"]) == ("6", "2", "4")
    assert (v["a3t-lbr-definition-defs-nsigup"], v["a3t-lbr-definition-defs-nsigdown"], v["a3t-lbr-definition-defs-nsig"]) == ("0", "2", "2")
    assert (v["a3t-lbr-definition-refs-nup"], v["a3t-lbr-definition-refs-nsigup"]) == ("6", "2")
    assert (v["a3t-lbr-definition-defs-min"], v["a3t-lbr-definition-defs-max"]) == ("$-$0.030", "+0.030")
    assert v["a3t-lbr-all-defs-ndown"] == "4" and "a3t-lbr-all-defs-nsigdown" not in v
    # pooled over the settings: types with a Holm-adjusted test (definition 0.4 x 8 > 1, cross-reference 0.0032)
    assert (v["a3t-lbr-types-defs-n"], v["a3t-lbr-types-defs-nsigdown"], v["a3t-lbr-types-defs-nsigup"]) == ("2", "1", "0")
    assert (v["a3t-eq-cuad-types-refs-nsigup"], v["a3tp-cuad-types-both-b500-nsigdown"]) == ("1", "1")
    assert (v["a3t-lbr-all-defs-added-chars"], v["a3t-lbr-all-defs-added-share"]) == ("924", "93.9\\%")

    table = jt.a3t_table(t)
    assert list(table["spans"]) == ["All spans", "Definition", "Cross-reference", "Qualifications (group)"] * 2
    assert table.iloc[2].to_dict() == {"collection": "LegalBench-RAG", "spans": "Cross-reference", "n": "8", "no expansion": "0.300",
                                       "definitions": "$-$0.030* [$-$0.040, $-$0.020]", "references": "+0.010* [0.000, 0.020]",
                                       "both": "$-$0.020* [$-$0.030, $-$0.010]"}
    assert table.iloc[0]["definitions"] == "$-$0.030 [$-$0.040, $-$0.020]"  # all spans: no Holm, so no star

    v2 = jt.a3t_numbers(t, prefixes=jt.A3V2T_PREFIX, mode_slugs={"defs": "defs", "refs": "refsx"}).values
    assert not any(k.startswith("a3t-") or k.startswith("a3tp-") for k in v2)
    assert v2["a3v2t-lbr-definition-defs"] == v["a3t-lbr-definition-defs"] and v2["a3v2t-repro-n"] == "2,000"
    assert v2["a3v2t-cuad-crossreference-refsx-pholm"] == "$p = 0.003$" and v2["a3v2tp-cuad-grpqualification-both"] == "$-$0.020"
    assert v2["a3v2t-lbr-all-refsx-added-share"] == "93.9\\%"
    t2 = jt.a3t_table(t, modes={"defs": "all definitions"})
    assert list(t2.columns) == ["collection", "spans", "n", "no expansion", "all definitions"]

    failed = jt.read_a3t(a3t_folder(tmp_path / "failed", status="FAILED"))
    with pytest.raises(ValueError, match="reproduction check"):
        jt.a3t_numbers(failed)


def a4_folder(folder):
    """Minimal outputs of usability analyze and usability_comments for one collection and two systems."""
    import json as _json

    (folder / "comments").mkdir(parents=True)
    pd.DataFrame([{"dataset": d, "system": s, "n_queries": 2, "n_docs": 2, "mean_rating": m, "rating_ci_low": m - 0.5,
                   "rating_ci_high": m + 0.5, "share_3": 0.5, "share_3_ci_low": 0.0, "share_3_ci_high": 1.0,
                   "share_1": 0.25, "share_1_ci_low": 0.0, "share_1_ci_high": 0.5, "mean_r_unique": 0.4, "r_unique_ci_low": 0.1,
                   "r_unique_ci_high": 0.7, "mean_p_unique": 0.1, "p_unique_ci_low": 0.0, "p_unique_ci_high": 0.2}
                  for d in ("cuad", "all") for s, m in (("fixed", 2.0), ("a_rerank", 1.5))]).to_csv(folder / "by_system.csv", index=False)
    pd.DataFrame([{"dataset": d, "baseline": "fixed", "variant": "a_rerank", "n_queries": 2, "n_docs": 2, "n_same_set": 0,
                   "n_higher": 0, "n_lower": 1, "diff_rating": -0.5, "ci_low": -1.0, "ci_high": 0.0, "p_value": 0.5,
                   "exact": True, "diff_r_unique": -0.1, "r_unique_ci_low": -0.2, "r_unique_ci_high": 0.0, "p_holm": 0.5,
                   "holm_m": 1, "significant": False} for d in ("cuad", "all")]).to_csv(folder / "comparisons.csv", index=False)
    pd.DataFrame([{"dataset": d, "scope": sc, "metric": m, "n": 4, "n_docs": 2, "rho": 0.8, "ci_low": 0.5, "ci_high": 0.9,
                   "n_boot_valid": 10} for d in ("cuad", "all")
                  for sc in ("all pairs", "system fixed", "system a_rerank", "differences within a query")
                  for m in ("r_unique", "p_unique")]).to_csv(folder / "correlation.csv", index=False)
    pd.DataFrame([{"dataset": d, "rating": k, "n": 2 if k < 3 else 0, "mean_r_unique": 0.1 * k, "mean_p_unique": 0.0,
                   "share_r_unique_zero": 0.5} for d in ("cuad", "all") for k in (1, 2, 3)]).to_csv(folder / "by_rating.csv", index=False)
    pd.DataFrame([{"rating_id": f"u{i}-s1", "dataset": "cuad", "query_id": f"q{i}", "doc_id": f"d{i}", "system": "fixed",
                   "rating": 1, "r_unique": 0.0} for i in (1, 2)]).to_csv(folder / "ratings.csv", index=False)
    (folder / "settings.json").write_text(_json.dumps({"n_sets": 4, "n_boot": 10, "n_perm": 10, "partial": False}))
    pd.DataFrame([{"dataset": "all", "rating": k, "n_sets": 2, "n_comments": 2 if k < 3 else 0, "theme": t,
                   "count": (2 if t == "absent" else 0) if k == 1 else (2 if t == "outside_text" else 0) if k == 2 else 0,
                   "share_of_comments": ""} for k in (1, 2, 3) for t in ("other_document", "cut_off", "outside_text", "absent",
                                                                       "not_answering", "incomplete")]
                 ).to_csv(folder / "comments" / "theme_counts.csv", index=False)
    pd.DataFrame([{"dataset": "all", "n_full": 1, "rating_1": 0, "rating_2": 1, "rating_3": 0}]).to_csv(
        folder / "comments" / "full_coverage.csv", index=False)
    pd.DataFrame([{"rule": "rating 1", "rating_id": "u1-s1", "dataset": "cuad", "rating": 1, "r_unique": 0.0,
                   "systems": "fixed", "theme": "absent", "theme_count": 2, "n_rows": 2, "n_sets_same_text": 2,
                   "comment": "Nema X.", "question": 'Highlight ... Details: Is there a "cap" & a 5% limit?'}]
                 ).to_csv(folder / "comments" / "selection.csv", index=False)
    return folder


def test_a4u_numbers_and_tables(tmp_path):
    assert jt.read_a4(tmp_path / "missing") is None
    a4 = jt.read_a4(a4_folder(tmp_path / "a4"))
    tr_path = tmp_path / "tr.csv"
    pd.DataFrame([{"rating_id": "u1-s1", "comment_sr": "Nema X.", "comment_en": "There is no “X” & 5% of it."}]).to_csv(tr_path, index=False)
    tr = jt.read_translations(tr_path, "rating_id")
    v = jt.a4u_numbers(a4, tr).values
    assert (v["a4u-n-sets"], v["a4u-n-queries"], v["a4u-cuad-n-docs"]) == ("4", "2", "2")
    assert v["a4u-cuad-fixed-mean"] == "2.00" and v["a4u-cuad-arr-mean-ci"] == "[1.00, 2.00]"
    assert v["a4u-cuad-fixed-share3"] == "50.0\\%" and v["a4u-cuad-fixed-share1-ci"] == "[0.0, 50.0]"
    assert v["a4u-cuad-arr-fixed-diff"] == "$-$0.50" and v["a4u-cuad-arr-fixed-nlower"] == "1" and v["a4u-n-sig"] == "0"
    assert v["a4u-cuad-rho-all"] == "0.80" and v["a4u-cuad-rhopu-diff-ci"] == "[0.50, 0.90]"
    assert v["a4u-all-r1-share"] == "50.0\\%" and v["a4u-r1-absent"] == "2" and v["a4u-r2-outsidetext-share"] == "100.0\\%"
    assert "a4u-r3-absent" not in v and v["a4u-all-full-r2"] == "1"
    assert v["a4u-quote-1"] == "There is no ``X'' \\& 5\\% of it." and v["a4u-quote-1-system"] == "Fixed"
    assert v["a4u-quote-1-question"] == "Is there a ``cap'' \\& a 5\\% limit?"
    assert len(jt.a4u_table(a4)) == 4 and list(jt.a4u_theme_table(a4).columns) == ["theme", "rating 1", "rating 2"]
    assert jt.a4u_comment_table(a4, tr).iloc[0]["comment (translated)"] == "There is no ``X'' & 5% of it."
    with pytest.raises(ValueError, match="no translation"):
        jt.a4u_numbers(a4, {})
    with pytest.raises(ValueError, match="another text"):
        jt.a4u_numbers(a4, {"u1-s1": {"comment_sr": "Nema Y.", "comment_en": "x"}})


def test_o11m_numbers_and_tables(tmp_path):
    folder = tmp_path / "o11m"
    folder.mkdir()
    assert jt.read_o11m(folder) is None
    causes = []
    for kind in ("demoted", "missed"):
        for group, value, n in (("all", "all", 4), ("dataset", "cuad", 2), ("dataset", "legalbenchrag", 2)):
            for cause in jt.O11M_CAUSES:
                c = 2 if cause == "boundary_cut" and group == "all" else 1 if cause == "boundary_cut" else 0
                causes.append({"kind": kind, "group": group, "value": value, "n": n, "cause": cause, "count": c,
                               "share": c / n})
    causes.append({"kind": "demoted", "group": "chunking", "value": "struct_a", "n": 2, "cause": "boundary_cut",
                   "count": 1, "share": 0.5})
    pd.DataFrame(causes).to_csv(folder / "causes.csv", index=False)
    pd.DataFrame([{"sample_id": "d1", "cause": "boundary_cut"}, {"sample_id": "d2", "cause": "other"}]).to_csv(folder / "labels.csv", index=False)
    pd.DataFrame([
        {"kind": "demoted", "dataset": "all", "cause": "boundary_cut", "measure": "binary indicator", "n": 4, "n_label": 2,
         "n_indicator": 2, "fires_label": 2, "fires_other": 0, "share_fires_label": 1.0, "share_fires_other": 0.0,
         "agreement": 1.0, "kappa": 1.0, "mean_label": "", "mean_other": ""},
        {"kind": "missed", "dataset": "all", "cause": "boundary_cut", "measure": "binary indicator", "n": 4, "n_label": 0,
         "n_indicator": 1, "fires_label": 0, "fires_other": 1, "share_fires_label": "", "share_fires_other": 0.25,
         "agreement": 0.75, "kappa": 0.0, "mean_label": "", "mean_other": ""},
        {"kind": "demoted", "dataset": "all", "cause": "lexical_mismatch", "measure": "query_coverage", "n": 4, "n_label": 1,
         "n_indicator": "", "fires_label": "", "fires_other": "", "share_fires_label": "", "share_fires_other": "",
         "agreement": "", "kappa": "", "mean_label": 0.2, "mean_other": 0.45},
    ]).to_csv(folder / "agreement.csv", index=False)
    pd.DataFrame([{"kind": "missed", "cause": c, "n": 4, "gold_questioned": 1, "no_visible_cause": 0, "either": 1}
                  for c in ("all", "other")]).to_csv(folder / "flags.csv", index=False)
    pd.DataFrame([{"rank": 1, "cause": "boundary_cut", "n_cause": 2, "indicator_agrees": 1, "sample_id": "d1",
                   "kind": "demoted", "dataset": "legalbenchrag", "source": "s", "category": "c", "chunking": "struct_a",
                   "retriever": "dense_generic", "first_rank": 3, "rerank_rank": 11, "length": 148, "position": 0.8085,
                   "comment": "Uvod.", "question": "Consider X; Is there a cap?", "text": 'The  "Cap" applies.'}]
                 ).to_csv(folder / "examples.csv", index=False)
    m = jt.read_o11m(folder)
    tr = {"d1": {"comment_sr": "Uvod.", "comment_en": "The introduction."}}
    v = jt.o11m_numbers(m, tr).values
    assert v["o11m-dem-all-cut"] == "2" and v["o11m-dem-all-cut-share"] == "50.0\\%" and v["o11m-miss-cuad-n"] == "2"
    assert v["o11m-dem-a-cut-share"] == "50.0\\%" and v["o11m-both-cut"] == "1"
    assert (v["o11m-dem-cut-ind-label"], v["o11m-dem-cut-ind-nlabel"], v["o11m-dem-cut-kappa"]) == ("2", "2", "1.00")
    assert "o11m-miss-cut-kappa" not in v and "o11m-miss-cut-ind-label-share" not in v
    assert v["o11m-dem-lex-qcov-label"] == "0.200" and v["o11m-miss-other-goldq"] == "1"
    assert v["o11m-ex-1-pos"] == "81\\%" and v["o11m-ex-1-ranks"] == "3 $\\rightarrow$ 11"
    t = jt.o11m_table(m)
    assert t.iloc[1]["dropped, all"] == "2 (50)" and t.iloc[-1]["missed, CUAD"] == "2"
    a = jt.o11m_agreement_table(m)
    assert a.iloc[1]["kappa"] == "--" and a.iloc[0]["labelled cases"] == "2/2"
    ex = jt.o11m_examples_table(m, tr)
    assert ex.iloc[0]["text (where)"].startswith("``The `Cap' applies.'' (LegalBench-RAG, 81% into the document; A, MPNet")
    assert ex.iloc[0]["question"] == "Is there a cap?"


def test_o83_keys_and_table(tmp_path):
    def summary(source, n_docs, det, kept, miss):
        return {"source": source, "n_docs": n_docs, "n_detected": det, "n_kept": kept, "n_missing": miss,
                "precision": kept / det, "recall": kept / (kept + miss), "n_deleted": det - kept,
                "precision_lo": 0.5, "precision_hi": 1.0, "recall_lo": 0.1, "recall_hi": 0.9,
                "n_missing_at_document_start": 0}
    sources = list(jt.O83_ORDER[:-1])
    rows = [summary(s, 2, 10, 9, 3) for s in sources] + [summary("all", 10, 50, 45, 15)]
    pd.DataFrame(rows).to_csv(tmp_path / "summary.csv", index=False)
    pd.DataFrame([{"source": s, "kind": "heading", "n_detected": 10, "n_kept": 9, "n_deleted": 1, "precision": 0.9}
                  for s in sources + ["all"]]).to_csv(tmp_path / "parser_kinds.csv", index=False)
    pd.DataFrame([{"source": s, "kind": "enumerated", "context": "inside_sentence", "n_missing": 2, "share_of_missing": 2 / 3}
                  for s in sources + ["all"]]).to_csv(tmp_path / "missed_kinds.csv", index=False)
    m = jt.read_o83(tmp_path)
    n = jt.o83_numbers(m)
    assert n.values["o83-n-docs"] == "10"
    assert n.values["o83-precision-all"] == "0.900" and n.values["o83-recall-all"] == "0.750"
    assert n.values["o83-maud-recall"] == "0.750" and n.values["o83-maud-precision-ci"] == "[0.500, 1.000]"
    assert n.values["o83-all-missed-enum-share"] == "66.7\\%"
    assert n.values["o83-maud-missed-enum-inline-share"] == "66.7\\%"
    table = jt.o83_table(m)
    assert list(table["source"])[-1] == "All" and list(table["missed enum."]) == ["67"] * 6
    assert jt.read_o83(tmp_path / "missing") is None


def test_a3dc_keys_and_table(tmp_path):
    def row(measure, subset, num, den, lo=0.5, hi=1.0):
        return {"measure": measure, "subset": subset, "value": num / den, "ci_low": lo, "ci_high": hi,
                "numerator": num, "denominator": den, "n_contracts": 3}
    pd.DataFrame([row("precision", "all", 9, 10), row("share_delimicno", "all", 1, 10),
                  row("recall", "all", 9, 12), row("precision", "paren", 4, 5), row("share_delimicno", "paren", 1, 5),
                  row("preamble_correct", "all", 2, 3)]).to_csv(tmp_path / "overall.csv", index=False)
    pd.DataFrame([{"ugovor": "01", "n_extracted": 6, "n_ne": 0, "preamble_correct": 1, "preamble_shift": "",
                   "preamble_status_changes": ""},
                  {"ugovor": "02", "n_extracted": 4, "n_ne": 0, "preamble_correct": 0, "preamble_shift": -300,
                   "preamble_status_changes": 2},
                  {"ugovor": "03", "n_extracted": 0, "n_ne": 0, "preamble_correct": 1, "preamble_shift": "",
                   "preamble_status_changes": ""}]).to_csv(tmp_path / "per_contract.csv", index=False)
    pd.DataFrame([{"number": "02", "term": "Party A", "start_text": "Party A: Acme Ltd.", "note": ""},
                  {"number": "02", "term": "control", "start_text": '"control" means ownership', "note": ""},
                  {"number": "01", "term": "Tax", "start_text": '"Tax" or "Taxes" means any', "note": ""}]
                 ).to_csv(tmp_path / "missed.csv", index=False)
    m = jt.read_a3dc(tmp_path)
    n = jt.a3dc_numbers(m)
    v = n.values
    assert v["a3dc-all-precision"] == "0.900" and v["a3dc-all-precision-ci"] == "[0.500, 1.000]"
    assert v["a3dc-all-n"] == "10" and v["a3dc-all-partly-n"] == "1" and v["a3dc-paren-correct-n"] == "4"
    assert "a3dc-means-precision" not in v and "a3dc-inpreamble-n" not in v
    assert v["a3dc-recall"] == "0.750" and v["a3dc-missed-n"] == "3" and v["a3dc-missed-contracts-n"] == "2"
    assert v["a3dc-missed-top-n"] == "2" and v["a3dc-missed-top-share"] == "66.7\\%"
    assert v["a3dc-missed-unquoted-n"] == "1" and v["a3dc-missed-lowercase-n"] == "1" and v["a3dc-missed-quoted-n"] == "1"
    assert v["a3dc-n-contracts"] == "3" and v["a3dc-n-contracts-nodefs"] == "1" and v["a3dc-perdoc-max"] == "6"
    assert v["a3dc-preamble-correct-n"] == "2" and v["a3dc-preamble-wrong-n"] == "1"
    assert v["a3dc-preamble-toolong-n"] == "1" and v["a3dc-preamble-shift-max"] == "300"
    assert v["a3dc-preamble-status-changes"] == "2" and v["a3dc-wrong-n"] == "0"
    t = jt.a3dc_table(m)
    assert list(t["judged"]) == ["10", "5"] and list(t["wrong"]) == ["0", "0"] and list(t["partly"]) == ["1", "1"]
    assert jt.read_a3dc(tmp_path / "missing") is None


# --- O7 -------------------------------------------------------------------------------------------

O7_DS_RUN = {"legalbenchrag": "corpus", "cuad": "doc"}


def o7_level_value(ds, retriever, chunking, rerank, cut="chars"):
    """Deterministic levels: E5 best with A on both collections, MPNet best otherwise."""
    base = {"bm25": 0.05, "dense_generic": 0.30, "dense_legalbert": 0.02, "hybrid_generic": 0.15,
            "hybrid_legalbert": 0.04, "dense_bge": 0.25, "dense_e5": 0.28, "dense_gte": 0.27,
            "hybrid_bge": 0.12, "hybrid_e5": 0.13, "hybrid_gte": 0.11}[retriever]
    if retriever == "dense_e5" and chunking == "struct_a":
        base = 0.35
    shift = 0.01 * jt.CHUNKINGS.index(chunking) + (0.1 if ds == "cuad" else 0.0) - (0.05 if rerank else 0.0)
    return base + shift + (0.2 if cut == "k" else 0.0)


def o7_stat(family, ds, chunking, retriever, rerank, baseline, variant, diff, significant=True):
    return {"family": family, "dataset": ds, "chunking": chunking, "retriever": retriever, "rerank": rerank,
            "cut": "chars", "depth": 2500, "baseline": baseline, "variant": variant, "metric": "recall_unique",
            "n_queries": 10, "n_docs": 5, "mean_diff": diff, "ci_low": diff - 0.01, "ci_high": diff + 0.01,
            "n_better": 1, "n_worse": 1, "n_ties": 8, "p_value": 0.001, "p_exact": False,
            "p_holm": 0.01 if significant else 0.5, "holm_m": 3300, "significant": significant}


def o7_run(root, ds, change=0.0):
    run = root / f"o7-{O7_DS_RUN[ds]}"
    (run / "tables").mkdir(parents=True)
    (run / "tables-perm100k").mkdir()
    rows = []
    for c in jt.CHUNKINGS:
        for r in jt.O7_ALL_NAMES:
            for rr in (False, True):
                for cut, depth in (("chars", 2500), ("k", 10)):
                    v = o7_level_value(ds, r, c, rr, cut) + (change if r == "bm25" else 0.0)
                    rows.append({"dataset": ds, "chunking": c, "retriever": r, "rerank": rr, "cut": cut, "depth": depth,
                                 "n_queries": 10, "precision": v / 2, "recall": v, "precision_unique": v / 2,
                                 "recall_unique": v})
    pd.DataFrame(rows).to_csv(run / "tables" / "summary.csv", index=False)
    stats = []
    for c in jt.CHUNKINGS:
        for rr in ("False", "True"):
            for r in jt.O7_RETRIEVER_NAMES:
                for ref in jt.O7_REFS:
                    d = o7_level_value(ds, r, c, rr == "True") - o7_level_value(ds, ref, c, rr == "True")
                    if r == "dense_gte" and ref == "dense_generic":  # stored the other way round
                        stats.append(o7_stat("retriever", ds, c, "", rr, r, ref, -d))
                    else:
                        stats.append(o7_stat("retriever", ds, c, "", rr, ref, r, d, significant=abs(d) > 0.02))
        for r in jt.O7_RETRIEVER_NAMES:
            stats.append(o7_stat("rerank", ds, c, r, "", "False", "True", -0.05 if ds == "legalbenchrag" else 0.04))
    for r in jt.O7_RETRIEVER_NAMES:
        for v in jt.O7_SPLITTER_VARIANTS:
            stats.append(o7_stat("chunking", ds, "", r, "False", "naive", v, 0.03 if v == "struct_a" else -0.01, v == "struct_a"))
    pd.DataFrame(stats).to_csv(run / "tables-perm100k" / "stats_comparisons.csv", index=False)
    (run / "candidates").mkdir()
    for r in jt.O7_ALL_NAMES:
        with open(run / "candidates" / f"{ds}__struct_a__{r}.jsonl", "w", encoding="utf-8") as f:
            for i, ms in enumerate((10.0, 20.0)):
                f.write(f'{{"dataset": "{ds}", "query_id": "q{i}", "candidates": [{{"rank": 1, "rerank_score": 1.0}}, '
                        f'{{"rank": 2, "rerank_score": 1.0}}, {{"rank": 3, "rerank_score": 0.5}}], '
                        f'"first_stage_ms": {ms}, "rerank_ms": {ms / 2 if r in jt.RETRIEVER_NAMES else ms}}}\n')
    return run


def o7_main_run(root, ds):
    """The main run of the dataset: the five established first stages only, same levels."""
    run = root / f"main-{ds}"
    (run / "tables").mkdir(parents=True)
    s = pd.read_csv(root / f"o7-{O7_DS_RUN[ds]}" / "tables" / "summary.csv")
    s[s["retriever"].isin(list(jt.RETRIEVER_NAMES))].to_csv(run / "tables" / "summary.csv", index=False)
    return run


@pytest.fixture
def o7_setup(tmp_path):
    runs = {ds: o7_run(tmp_path, ds) for ds in O7_DS_RUN}
    mains = {ds: o7_main_run(tmp_path, ds) for ds in O7_DS_RUN}
    return runs, mains


def test_o7_pair_orients_reversed_comparisons(o7_setup):
    runs, _ = o7_setup
    o7 = jt.read_o7(runs)
    p = jt.o7_pair(o7["stats"], "cuad", "naive", False, "dense_generic", "dense_gte")
    assert p["diff"] == pytest.approx(0.27 - 0.30)
    assert p["lo"] == pytest.approx(p["diff"] - 0.01) and p["hi"] == pytest.approx(p["diff"] + 0.01)


def test_o7_numbers_levels_best_and_counts(o7_setup):
    runs, mains = o7_setup
    o7 = jt.read_o7(runs)
    assert jt.o7_check(o7, mains) == 0.0
    n = jt.o7_numbers(o7).values
    assert n["o7-lbr-e5-a-norr"] == "0.370" and n["o7-cuad-mpnet-fixed-rr"] == "0.350"
    assert n["o7-lbr-a-norr-best"] == "E5" and n["o7-lbr-fixed-norr-best"] == "MPNet"
    assert n["o7-lbr-mpnet-nbest-norr"] == "4" and n["o7-lbr-new-nbest-norr"] == "1"
    assert n["o7-cuad-best-config"] == "A, E5"
    # E5 minus MPNet: +0.05 with A, -0.02 elsewhere (not significant at |d| <= 0.02)
    assert n["o7-lbr-e5-vsmpnet-a-norr-diff"] == "+0.050"
    assert (n["o7-lbr-e5-vsmpnet-norr-npos"], n["o7-lbr-e5-vsmpnet-norr-nsigpos"], n["o7-lbr-e5-vsmpnet-norr-nsigneg"]) == ("1", "1", "0")
    assert n["o7-lbr-new-vsmpnet-norr-n"] == "30" and n["o7-lbr-dense-vsmpnet-norr-n"] == "15"
    assert n["o7-lbr-new-rreffect-nsigneg"] == "30" and n["o7-cuad-new-rreffect-nsigpos"] == "30"
    assert n["o7-cuad-new-afixed-nsigpos"] == "6" and n["o7-cuad-new-bfixed-nneg"] == "6"
    assert n["o7-lbr-holm-m-retriever"] == "3,300"
    t = jt.o7_levels_table(o7)
    assert len(t) == 22 and t[(t["dataset"] == "LBR") & (t["first stage"] == "E5")]["A"].iloc[0] == r"\textbf{0.370}"
    assert len(jt.o7_vs_table(o7)) == 24 and len(jt.o7_rerank_table(o7)) == 12


def test_o7_check_refuses_changed_established_first_stages(tmp_path):
    runs = {ds: o7_run(tmp_path, ds, change=0.001 if ds == "cuad" else 0.0) for ds in O7_DS_RUN}
    mains = {"legalbenchrag": o7_main_run(tmp_path, "legalbenchrag")}
    run = tmp_path / "main-cuad"
    (run / "tables").mkdir(parents=True)
    s = pd.read_csv(runs["cuad"] / "tables" / "summary.csv")
    s = s[s["retriever"].isin(list(jt.RETRIEVER_NAMES))].copy()
    s.loc[s["retriever"] == "bm25", "recall_unique"] -= 0.001
    s.to_csv(run / "tables" / "summary.csv", index=False)
    mains["cuad"] = run
    with pytest.raises(ValueError, match="differ from the main runs"):
        jt.o7_check(jt.read_o7(runs), mains)


def test_o7_times_sizes_and_models_table(o7_setup, tmp_path):
    runs, _ = o7_setup
    t = jt.o7_times(runs, None, log=lambda m: None)
    assert t["first_stage_ms"].eq(15.0).all() and t["bge_ms"].isna().all()
    n = jt.o7_time_numbers(t).values
    assert n["o7-ms-per-query-lbr-bge"] == "15.0"
    assert (n["o7-ms-rerank-cuad-minilm-est"], n["o7-ms-rerank-cuad-minilm-new"]) == ("7.5", "15.0")
    assert "o7-ms-rerank-cuad-bge-new" not in n
    sizes = pd.DataFrame([{"slug": "bge", "role": "encoder", "name": "BAAI/bge-base-en-v1.5", "params": 109482240, "dim": 768, "max_tokens": 512},
                          {"slug": "bgererank", "role": "reranker", "name": "BAAI/bge-reranker-v2-m3", "params": 567755777, "dim": None, "max_tokens": 512}])
    s = jt.o7_size_numbers(sizes).values
    assert (s["o7-params-bge"], s["o7-dim-bge"], s["o7-params-bgererank"]) == ("109", "768", "568")
    assert "o7-dim-bgererank" not in s
    m = jt.o7_models_table(sizes, t)
    assert list(m["ms LBR"]) == ["15.0", "--"] and m["dim."].iloc[1] == "--" and m["model"].iloc[0] == "BGE"


def o7_rerank_run(root, ds, complete=True):
    run = root / f"o7-{O7_DS_RUN[ds]}-rerank"
    (run / "tables-rerankers").mkdir(parents=True)
    rows, summ = [], []
    for c in jt.CHUNKINGS:
        for r in jt.O7_ALL_NAMES:
            for pair, (base, var) in jt.O7_RERANKER_PAIRS.items():
                rows.append(o7_stat("rerank", ds, c, r, "", base, var, {"mn": -0.02, "bn": 0.03, "bm": 0.05}[pair]))
            summ.append({"dataset": ds, "chunking": c, "retriever": r, "rerank": "bge", "cut": "chars", "depth": 2500,
                         "n_queries": 10, "precision": 0.1, "recall": 0.4, "precision_unique": 0.1, "recall_unique": 0.4})
    pd.DataFrame(rows).to_csv(run / "tables-rerankers" / "stats_comparisons.csv", index=False)
    pd.DataFrame(summ).to_csv(run / "tables-rerankers" / "summary.csv", index=False)
    if complete:
        (run / "tables-rerankers" / "stats_settings.json").write_text("{}", encoding="utf-8")
    (run / "candidates").mkdir()
    for r in jt.O7_ALL_NAMES:
        with open(run / "candidates" / f"{ds}__struct_a__{r}.jsonl", "w", encoding="utf-8") as f:
            f.write(f'{{"dataset": "{ds}", "candidates": [{{"rank": 1, "rerank_score": -5.0}}, {{"rank": 2, "rerank_score": -5.0}}, '
                    f'{{"rank": 3, "rerank_score": -5.0}}, {{"rank": 4, "rerank_score": -6.0}}], "first_stage_ms": 1.0, "rerank_ms": 40.0}}\n')
    return run


def test_o7_rerankers_wait_for_complete_runs(tmp_path):
    rr = {ds: o7_rerank_run(tmp_path, ds, complete=(ds == "legalbenchrag")) for ds in O7_DS_RUN}
    assert jt.read_o7_rerankers(rr) is None
    (rr["cuad"] / "tables-rerankers" / "stats_settings.json").write_text("{}", encoding="utf-8")
    got = jt.read_o7_rerankers(rr)
    rows = jt.o7_reranker_rows(got)
    assert len(rows) == 2 * 5 * 11 * 3
    n = jt.o7_reranker_numbers(rows, got["summary"]).values
    assert n["o7bge-lbr-bge-a-bm-diff"] == "+0.050" and n["o7bge-cuad-mpnet-c-bge"] == "0.400"
    assert (n["o7bge-lbr-all-bn-n"], n["o7bge-lbr-est-mn-nsigneg"], n["o7bge-cuad-new-bm-nsigpos"]) == ("55", "25", "30")
    assert n["o7bge-lbr-bestbge-config"] == "Fixed, BM25 + bge-reranker-v2-m3" and n["o7bge-lbr-best-n"] == "55"
    assert len(jt.o7_reranker_table(rows)) == 2 * 11 * 2
    tied, total = jt.o7_tie_share(rr, log=lambda m: None)
    assert (tied, total) == (2 * 11 * 2, 2 * 11 * 4)


def test_o7_main_options_are_optional_and_paired(tmp_path):
    with pytest.raises(SystemExit):
        jt.main(["--corpus", "x", "--doc", "y", "--out", str(tmp_path / "out"), "--o7-corpus", "runs/o7-corpus"])


def o11tmpl_run(folder, gain=0.2):
    """A fake template-ablation run: whole collection (stats_comparisons, summary) and per source."""
    t = folder / "tables"
    t.mkdir(parents=True)
    level = {"none": 0.3, "msmarco": 0.2, "msmarco_core": 0.2 + gain}
    comp, summ, src, lev = [], [], [], []
    for c in jt.TEMPLATE_CHUNKINGS:
        for r in jt.RETRIEVERS:
            for state, v in level.items():
                summ.append({"dataset": "legalbenchrag", "chunking": c, "retriever": r, "rerank": state,
                             "cut": "chars", "depth": 2500, "recall_unique": v})
                summ.append({"dataset": "legalbenchrag", "chunking": c, "retriever": r, "rerank": state,
                             "cut": "k", "depth": 5, "recall_unique": 9.0})
                for s in jt.SUBSET_SLUG:
                    lev.append({"source": s, "chunking": c, "retriever": r, "rerank": state, "recall_unique": v})
            for base, var in (("none", "msmarco"), ("none", "msmarco_core"), ("msmarco", "msmarco_core")):
                d = level[var] - level[base]
                for metric in ("recall_unique", "precision_unique"):
                    comp.append({"family": "rerank", "dataset": "legalbenchrag", "chunking": c, "retriever": r,
                                 "cut": "chars", "depth": 2500, "baseline": base, "variant": var, "metric": metric,
                                 "n_queries": 100, "n_docs": 10, "mean_diff": d if metric == "recall_unique" else 5.0,
                                 "ci_low": d - 0.01, "ci_high": d + 0.01, "p_holm": 0.01, "holm_m": 90,
                                 "significant": True})
            for fam, (base, var) in {"orig-none": ("none", "msmarco"), "rewrite-none": ("none", "msmarco_core"),
                                     "rewrite-orig": ("msmarco", "msmarco_core")}.items():
                for s in jt.SUBSET_SLUG:
                    d = level[var] - level[base]
                    src.append({"family": fam, "source": s, "retriever": r, "chunking": c, "baseline": base,
                                "variant": var, "n_queries": 25, "n_docs": 3, "mean_diff": d, "ci_low": d - 0.02,
                                "ci_high": d + 0.02, "p_holm": 0.2, "holm_m": 40,
                                "significant": s != "legalbenchrag_privacy_qa"})
    pd.DataFrame(comp).to_csv(t / "stats_comparisons.csv", index=False)
    pd.DataFrame(summ).to_csv(t / "summary.csv", index=False)
    pd.DataFrame(src).to_csv(t / "template_comparisons.csv", index=False)
    pd.DataFrame(lev).to_csv(t / "template_levels.csv", index=False)
    return folder


def test_o11tmpl_numbers_and_table(tmp_path):
    runs = {"doc": jt.read_o11tmpl(o11tmpl_run(tmp_path / "doc")),
            "corpus": jt.read_o11tmpl(o11tmpl_run(tmp_path / "corpus", gain=-0.05))}
    n = jt.o11tmpl_numbers(runs).values
    assert n["o11tmpl-doc-nqueries"] == "100"
    assert n["o11tmpl-doc-all-fixed-mpnet-gain-diff"] == "+0.200"
    assert n["o11tmpl-doc-fixed-mpnet-core-ru"] == "0.400"
    assert n["o11tmpl-doc-all-orig-nsigneg"] == "10"
    assert n["o11tmpl-doc-src-gain-n"] == "40" and n["o11tmpl-doc-src-gain-nsigpos"] == "30"
    assert n["o11tmpl-corpus-src-gain-nneg"] == "40" and n["o11tmpl-corpus-src-gain-nsigneg"] == "30"
    assert n["o11tmpl-doc-src-mpnet-core-max"] == "+0.100"
    assert n["o11tmpl-doc-best-core-val"] == "0.400" and n["o11tmpl-corpus-best-none-val"] == "0.300"
    table = jt.o11tmpl_table(runs["doc"])
    assert len(table) == 5 * len(jt.RETRIEVERS)
    assert table.iloc[0]["Fixed, diff."] == "+0.200*"
    assert table.iloc[-1]["A, diff."] == "+0.200"  # PrivacyQA rows not significant


def test_o11tmpl_refuses_levels_that_do_not_match(tmp_path):
    folder = o11tmpl_run(tmp_path / "doc")
    lev = pd.read_csv(folder / "tables" / "template_levels.csv")
    lev.loc[0, "recall_unique"] += 0.5
    lev.to_csv(folder / "tables" / "template_levels.csv", index=False)
    with pytest.raises(ValueError):
        jt.read_o11tmpl(folder)
    assert jt.read_o11tmpl(tmp_path / "missing") is None
