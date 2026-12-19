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
