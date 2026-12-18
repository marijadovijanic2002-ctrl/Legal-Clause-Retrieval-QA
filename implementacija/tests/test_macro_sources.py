import numpy as np
import pandas as pd
import pytest

from src.eval import journal_tables as jt
from src.eval import macro_sources as ms


def _rows(budget=2500):
    """Two sources of different size; the big one favours A, the small one fixed windows."""
    rows = []
    for source, docs, a_gain in (("legalbenchrag_cuad", ["c1", "c2", "c3", "c4"], 0.2),
                                 ("legalbenchrag_maud", ["m1", "m2"], -0.1)):
        for d in docs:
            for q in range(3):
                for chunking, extra in (("naive", 0.0), ("struct_a", a_gain)):
                    for rerank in (False, True):
                        rows.append({"source": source, "doc_id": d, "query_id": f"{d}_{q}", "chunking": chunking,
                                     "retriever": "bm25", "rerank": rerank, "depth": budget,
                                     "recall_unique": 0.3 + extra + (0.05 if rerank else 0.0)})
    return pd.DataFrame(rows)


def test_levels_weighted_and_macro():
    lv = ms.levels(ms.wide_table(_rows()), 2500)
    a = lv[(lv["chunking"] == "struct_a") & (~lv["rerank"])].iloc[0]
    # weighted: 12 queries at 0.5 and 6 at 0.2; macro: (0.5 + 0.2) / 2
    assert a["weighted"] == pytest.approx((12 * 0.5 + 6 * 0.2) / 18)
    assert a["macro"] == pytest.approx(0.35)
    assert a["legalbenchrag_maud"] == pytest.approx(0.2)
    assert lv["rank_macro"].min() == 1


def test_comparisons_and_stratified_test():
    wide = ms.wide_table(_rows())
    rows = ms.test(wide, 2500, n_boot=300, n_perm=300, rng=np.random.default_rng(0), log=lambda m: None)
    split = next(r for r in rows if r["family"] == "chunking")
    assert split["weighted_diff"] == pytest.approx((12 * 0.2 - 6 * 0.1) / 18)
    assert split["macro_diff"] == pytest.approx(0.05)
    # constant differences within each source: the stratified bootstrap cannot move them
    assert split["macro_ci_low"] == pytest.approx(0.05) and split["macro_ci_high"] == pytest.approx(0.05)
    rr = [r for r in rows if r["family"] == "rerank"]
    assert {r["chunking"] for r in rr} == {"naive", "struct_a"}
    assert all(r["macro_diff"] == pytest.approx(0.05) for r in rr)
    assert all(r["n_docs"] == 6 and r["n_sources"] == 2 for r in rows)


def test_resampler_weights_sum_to_one_per_average():
    src = np.array(["s1"] * 5 + ["s2"] * 2)
    docs = np.array(["a", "a", "b", "c", "c", "d", "e"])
    r = ms.StratifiedResampler(src, docs, 10, 10, np.random.default_rng(1))
    assert (r.w_weighted * r.per_doc).sum() == pytest.approx(1.0)
    assert (r.w_macro * r.per_doc).sum() == pytest.approx(1.0)


def test_journal_macro_table_and_numbers(tmp_path):
    wide = ms.wide_table(_rows())
    lv = ms.levels(wide, 2500)
    comp = ms.test(wide, 2500, 200, 200, np.random.default_rng(0), log=lambda m: None)
    lv.to_csv(tmp_path / "levels.csv", index=False)
    pd.DataFrame(comp).to_csv(tmp_path / "comparisons.csv", index=False)
    lv2, comp2 = jt.read_macro(tmp_path)
    t = jt.macro_table(lv2, comp2)
    a = t[(t["retriever"] == "BM25") & (t["splitter"] == "A")].iloc[0]
    assert a["first stage (m)"] == pytest.approx(0.35)
    assert a["$-$Fixed (m)"].startswith("+0.050")
    n = jt.macro_numbers(lv2, comp2)
    assert n.values["macro-b2500-bm25-a-m-diff"] == "+0.050"
    assert n.values["macro-b2500-bm25-a-norr-m"] == "0.350"
    assert n.values["macro-b2500-best-m"] == "A + BM25 + rerank"
    assert n.values["macro-b2500-best-same"] == "yes"
    assert n.values["macro-b2500-rr-nflip"] == "0"
    assert all(k in n.meanings for k in n.values)
