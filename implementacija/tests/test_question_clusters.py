import numpy as np
import pandas as pd

from src.eval import question_clusters as qc


def test_question_key_strips_document_reference():
    a = qc.question_key("Consider the NDA between A and B; Does the document allow X?", "legalbenchrag_contractnli")
    b = qc.question_key("Consider the NDA between C; Ltd and D; Does the document allow X?", "legalbenchrag_contractnli")
    assert a == "legalbenchrag_contractnli|Does the document allow X?"
    assert b != a  # a ';' inside the reference stays in the key (one cluster more, never a wrong merge)
    assert qc.question_key("Highlight the parts ...", "cuad") == "cuad|Highlight the parts ..."
    assert qc.question_key("Consider x; Q", "legalbenchrag_maud") != qc.question_key("Consider x; Q", "legalbenchrag_cuad")


def test_bootstrap_p():
    draws = np.array([[1.0, -1.0, 1.0], [2.0, -2.0, -1.0], [3.0, -3.0, 1.0], [4.0, -4.0, -1.0]])
    p = qc.bootstrap_p(draws)
    assert np.allclose(p, [2 / 5, 2 / 5, 1.0])


def test_twoway_constant_difference():
    rng = np.random.default_rng(0)
    doc = np.array([0, 0, 1, 1, 2, 2])
    clu = np.array([0, 1, 0, 1, 0, 1])
    x = np.full((6, 2), 0.25)
    draws = qc.twoway_draws(doc, clu, x, 1200, rng)
    assert draws.shape[1] == 2 and np.allclose(draws, 0.25)


def synthetic_rows(seed=0, n_docs=12, n_clusters=6, effect=0.1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_docs):
        for c in range(n_clusters):
            q = f"q{d}-{c}"
            base = rng.uniform(0, 0.5)
            for chunking in qc.CHUNKINGS:
                for retriever in ("bm25", "dense_generic"):
                    for rerank in (False, True):
                        v = base + (effect if chunking == "struct_a" else 0) + (0.05 * c if rerank else 0)
                        rows.append({"query_id": q, "doc_id": f"d{d}", "cluster": f"c{c}", "chunking": chunking,
                                     "retriever": retriever, "rerank": rerank, qc.METRIC: v})
    return pd.DataFrame(rows)


def test_analyse_schemes_and_holm():
    rows = synthetic_rows()
    out = qc.analyse(rows, 500, 500, np.random.default_rng(1))
    for r in out:
        r["dataset"] = "x"
    qc.apply_holm(out)
    assert len(out) == 8 and out[0]["n_docs"] == 12 and out[0]["n_questions"] == 6
    split = [r for r in out if r["family"] == "chunking"]
    # A constant splitter effect: every scheme gives a degenerate interval at the effect, significant.
    for r in split:
        assert abs(r["mean_diff"] - 0.1) < 1e-12
        for s in qc.SCHEMES:
            assert abs(r[f"{s}_ci_low"] - 0.1) < 1e-9 and r[f"{s}_excludes_zero"]
    rer = [r for r in out if r["family"] == "rerank"]
    # The rerank effect varies only by question cluster (0, 0.05, ..., 0.25): no spread over documents,
    # spread over clusters, so the question and two-way intervals are wider than the document interval.
    for r in rer:
        assert abs(r["mean_diff"] - 0.125) < 1e-12
        assert r["doc_ci_high"] - r["doc_ci_low"] < 1e-9
        assert r["question_ci_high"] - r["question_ci_low"] > 0.05
        assert r["twoway_ci_high"] - r["twoway_ci_low"] > 0.05
        assert "question_p_holm" in r and "twoway_significant" in r


def test_join_main_checks_mean():
    rows = [{"family": "chunking", "dataset": "cuad", "retriever": "bm25", "rerank": False, "chunking": "",
             "mean_diff": 0.5}]
    main = pd.DataFrame([{"family": "chunking", "dataset": "cuad", "retriever": "bm25", "rerank": "False",
                          "chunking": np.nan, "cut": "chars", "depth": 2500, "baseline": "naive",
                          "variant": "struct_a", "metric": qc.METRIC, "mean_diff": 0.5, "ci_low": 0.4,
                          "ci_high": 0.6, "p_holm": 0.01, "significant": True}])
    qc.join_main(rows, main, 2500)
    assert rows[0]["main_significant"] and rows[0]["main_ci_low"] == 0.4
