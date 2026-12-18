from itertools import product

import numpy as np
import pytest

from src.eval import stats, tables


def test_holm_matches_textbook_example():
    adjusted = stats.holm([0.01, 0.04, 0.03, 0.005])
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .06
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])  # capped at 1
    assert stats.holm([]).size == 0


def resampler(doc_ids, n_boot=2000, n_perm=2000, seed=0):
    return stats.DocResampler(doc_ids, n_boot, n_perm, np.random.default_rng(seed))


def test_exact_sign_flip_p_value_matches_enumeration():
    rng = np.random.default_rng(3)
    doc_ids = ["a", "a", "b", "c", "c", "c", "d", "e"]
    diffs = rng.normal(0.05, 0.1, size=len(doc_ids))
    r = resampler(doc_ids)
    sums = r.doc_sums(diffs)
    p = stats.p_values(np.array([diffs.mean()]), r.flip_means(sums, exact=True)[:, None], exact=True)[0]

    per_doc = {d: diffs[[i for i, x in enumerate(doc_ids) if x == d]].sum() for d in "abcde"}
    observed = abs(diffs.mean())
    flips = [abs(sum(s * per_doc[d] for s, d in zip(signs, "abcde")) / len(diffs)) for signs in product([1, -1], repeat=5)]
    expected = sum(f >= observed - 1e-12 for f in flips) / len(flips)
    assert p == pytest.approx(expected)


def test_two_documents_cannot_reach_significance():
    """All 20 queries improve, but they come from two documents."""
    doc_ids = ["a"] * 10 + ["b"] * 10
    r = resampler(doc_ids)
    sums = r.doc_sums(np.full(20, 0.1))
    p = stats.p_values(np.array([0.1]), r.flip_means(sums, exact=True)[:, None], exact=True)[0]
    assert p == pytest.approx(0.5)


def test_bootstrap_resamples_whole_documents():
    """Queries within a document move together: the interval spans both documents' values."""
    doc_ids = ["a"] * 10 + ["b"] * 10
    diffs = np.array([1.0] * 10 + [-1.0] * 10)
    r = resampler(doc_ids)
    low, high = np.quantile(r.boot_means(r.doc_sums(diffs)), [0.025, 0.975])
    assert low == pytest.approx(-1.0) and high == pytest.approx(1.0)


def test_clear_effect_over_many_documents():
    rng = np.random.default_rng(1)
    doc_ids = [f"d{i // 2}" for i in range(60)]  # 30 documents, 2 queries each
    diffs = 0.1 + rng.normal(0, 0.05, size=60)
    r = resampler(doc_ids)
    sums = r.doc_sums(diffs)
    low, high = np.quantile(r.boot_means(sums), [0.025, 0.975])
    p = stats.p_values(np.array([diffs.mean()]), r.flip_means(sums, exact=False)[:, None], exact=False)[0]
    assert r.exact_signs is None  # 30 documents: random flips
    assert 0 < low < diffs.mean() < high
    assert p < 0.01


# --- end to end on synthetic per-query rows ----------------------------------

DATASETS = {"lb": [f"lb_doc{i // 2}" for i in range(8)], "cuad": [f"cuad_doc{i // 2}" for i in range(6)]}
CHUNKINGS = ["naive", "rcts"]
RETRIEVERS = ["bm25", "dense_generic"]


def multipliers(seed=0):
    """Per-query size of every effect, between 0.5 and 1.5, so differences vary by query."""
    rng = np.random.default_rng(seed)
    return {d: 1 + 0.5 * rng.uniform(-1, 1, size=len(docs)) for d, docs in DATASETS.items()}


def synthetic_per_query(seed=0):
    """Reranking lowers dense recall by 0.1 and raises bm25 recall by 0.05;
    rcts adds 0.02; each effect scaled per query by ``multipliers``."""
    scale = multipliers(seed)
    rows = []
    for dataset, docs in DATASETS.items():
        for chunking in CHUNKINGS:
            for retriever in RETRIEVERS:
                for rerank in (False, True):
                    for k in (1, 5, 10):
                        for q, doc in enumerate(docs):
                            effect = (-0.1 if retriever == "dense_generic" else 0.05) if rerank else 0.0
                            effect += 0.02 if chunking == "rcts" else 0.0
                            value = 0.3 + effect * scale[dataset][q]
                            rows.append({
                                "dataset": dataset, "chunking": chunking, "retriever": retriever, "rerank": rerank,
                                "cut": "k", "depth": k, "query_id": f"{dataset}_q{q}", "source": dataset,
                                "doc_id": doc, "precision": value / 3, "recall": value,
                                "precision_unique": value / 3, "recall_unique": value * 0.9,
                                "n_passages": k, "retrieved_chars": 500 * k, "unique_retrieved_chars": 480 * k,
                            })
    return rows


@pytest.fixture(scope="module")
def results():
    return stats.compute(synthetic_per_query(), n_boot=500, n_perm=500, seed=7)


def test_setting_level_means_equal_the_o2_comparisons(results):
    per_query = synthetic_per_query()
    o2 = tables.comparisons(tables.summarize(per_query))
    settings = results["stats_comparisons"]
    assert len(settings) == 2 * len(o2)  # O2 rows carry two metric versions each

    def key(row, metric):
        return (row["family"], row["dataset"], row["chunking"], row["retriever"], row["rerank"], row["depth"],
                row["baseline"], row["variant"], metric)

    by_key = {key(r, r["metric"]): r for r in settings}
    for row in o2:
        assert by_key[key(row, row["metric"])]["mean_diff"] == pytest.approx(row["diff"])
        assert by_key[key(row, row["metric"] + "_unique")]["mean_diff"] == pytest.approx(row["diff_unique"])


def test_setting_level_rows(results):
    row = next(r for r in results["stats_comparisons"]
               if r["family"] == "rerank" and r["dataset"] == "lb" and r["retriever"] == "dense_generic"
               and r["chunking"] == "rcts" and r["depth"] == 5 and r["metric"] == "recall")
    expected = -0.1 * multipliers()["lb"].mean()
    assert (row["baseline"], row["variant"], row["rerank"]) == (False, True, "")
    assert row["mean_diff"] == pytest.approx(expected)
    assert (row["n_queries"], row["n_docs"], row["n_worse"], row["n_better"]) == (8, 4, 8, 0)
    assert row["p_exact"] is True and row["p_value"] == pytest.approx(2 / 16)  # 4 documents: best possible
    assert row["ci_low"] < expected < row["ci_high"] < 0
    # Holm family: rerank x recall x k over 2 datasets x 2 chunkings x 2 retrievers x 3 k
    assert row["holm_m"] == 24 and row["p_holm"] >= row["p_value"]


def test_pooled_contrasts_follow_paper_1_table_3(results):
    pooled = results["stats_contrasts"]
    dense = next(r for r in pooled if r["family"] == "rerank" and r["retriever"] == "dense_generic" and r["metric"] == "recall")
    m = multipliers()
    assert dense["n_settings"] == 12  # 2 collections x 2 splitters x 3 cutoffs
    # equal weight per setting, so each collection counts half
    assert dense["mean_diff"] == pytest.approx(-0.1 * (m["lb"].mean() + m["cuad"].mean()) / 2)
    assert (dense["n_queries"], dense["n_docs"], dense["n_worse"]) == (14, 7, 14)
    assert dense["ci_high"] < 0
    # 7 documents in total: exact enumeration, and every document moved the same way
    assert dense["p_exact"] is True and dense["p_value"] == pytest.approx(2 / 2**7)

    chunking = next(r for r in pooled if r["family"] == "chunking" and r["retriever"] == "bm25" and r["metric"] == "recall")
    assert (chunking["baseline"], chunking["variant"]) == ("naive", "rcts")
    assert chunking["mean_diff"] == pytest.approx(0.02 * (m["lb"].mean() + m["cuad"].mean()) / 2)

    retriever_pairs = [r for r in pooled if r["family"] == "retriever" and r["metric"] == "recall"]
    assert len(retriever_pairs) == 1 and retriever_pairs[0]["retriever"] == ""
    assert retriever_pairs[0]["n_settings"] == 2 * 2 * 2 * 3  # collections x splitters x rerank x k
    assert {r["holm_m"] for r in pooled if r["family"] == "rerank" and r["metric"] == "recall"} == {2}


def test_pooled_test_switches_to_random_flips_above_the_exact_limit(monkeypatch):
    monkeypatch.setattr(stats, "EXACT_MAX_DOCS", 4)  # lb alone has 4 documents; lb + cuad has 7
    out = stats.compute(synthetic_per_query(), n_boot=200, n_perm=2000, seed=1)
    dense = next(r for r in out["stats_contrasts"]
                 if r["family"] == "rerank" and r["retriever"] == "dense_generic" and r["metric"] == "recall")
    assert dense["p_exact"] is False
    assert dense["p_value"] == pytest.approx(2 / 2**7, abs=0.01)  # Monte Carlo around the exact value
    lb_setting = next(r for r in out["stats_comparisons"] if r["dataset"] == "lb")
    assert lb_setting["p_exact"] is True


def test_results_are_reproducible_from_the_seed(results):
    again = stats.compute(synthetic_per_query(), n_boot=500, n_perm=500, seed=7)
    assert again == results
    other = stats.compute(synthetic_per_query(), n_boot=500, n_perm=500, seed=8)
    assert [r["ci_low"] for r in other["stats_contrasts"]] != [r["ci_low"] for r in results["stats_contrasts"]]


def test_missing_queries_are_an_error():
    rows = synthetic_per_query()
    del rows[0]
    with pytest.raises(ValueError, match="lacks some queries"):
        stats.compute(rows, n_boot=10, n_perm=10)
