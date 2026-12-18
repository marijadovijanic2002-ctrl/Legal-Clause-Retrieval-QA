"""O9 contrasts under question-cluster resampling (src.eval.o9_question_clusters). No models or data."""

import json

import numpy as np
import pandas as pd
import pytest

from src.eval import o9_question_clusters as oqc

CELLS = {"a": ["a"], "b": ["b42", "b43"], "c": ["c"], "d": ["d42", "d43"]}


def synthetic_rows(n_docs=10, n_clusters=5):
    """(b) - (a) = 0.3 for every query; (d) - (c) = 0.1 * cluster index (varies only by question)."""
    rng = np.random.default_rng(0)
    rows = []
    for d in range(n_docs):
        for c in range(n_clusters):
            base = rng.uniform(0, 0.3)
            values = {"a": base, "b42": base + 0.2, "b43": base + 0.4, "c": base, "d42": base + 0.1 * c,
                      "d43": base + 0.1 * c}
            for family in ("dense", "hybrid"):
                for rerank in (False, True):
                    for model, v in values.items():
                        rows.append({"dataset": "cuad", "query_id": f"q{d}-{c}", "doc_id": f"d{d}",
                                     "cluster": f"cuad|c{c}", "family": family, "rerank": rerank, "model": model,
                                     oqc.METRIC: v})
    return pd.DataFrame(rows)


def test_contrasts_seed_means_and_schemes():
    out = oqc.analyse(synthetic_rows(), CELLS, 400, 400, np.random.default_rng(1))
    for r in out:
        r["dataset"] = "cuad"
    oqc.apply_holm(out)
    names = {r["contrast"] for r in out}
    assert names == {"pretraining_untrained", "pretraining_trained", "training_bert", "training_legalbert",
                     "interaction"}  # contrasts with mpnet or (e) are skipped when those cells are absent
    assert len(out) == 5 * 4 and out[0]["n_docs"] == 10 and out[0]["n_questions"] == 5
    tb = [r for r in out if r["contrast"] == "training_bert"]
    for r in tb:  # seed mean of +0.2 and +0.4, constant: degenerate intervals in every scheme
        assert abs(r["mean_diff"] - 0.3) < 1e-12
        for s in oqc.SCHEMES:
            assert abs(r[f"{s}_ci_low"] - 0.3) < 1e-9 and r[f"{s}_excludes_zero"]
    tl = [r for r in out if r["contrast"] == "training_legalbert"]
    for r in tl:  # varies only by question: no spread over documents, spread over questions
        assert abs(r["mean_diff"] - 0.2) < 1e-12
        assert r["doc_ci_high"] - r["doc_ci_low"] < 1e-9
        assert r["question_ci_high"] - r["question_ci_low"] > 0.05
        assert "question_p_holm" in r and "twoway_significant" in r


def test_join_main_matches_and_checks_mean():
    rows = [{"dataset": "cuad", "family": "dense", "rerank": False, "contrast": "training_bert", "mean_diff": 0.3}]
    main = pd.DataFrame([{"dataset": "cuad", "family": "dense", "rerank": False, "contrast": "training_bert",
                          "cut": "chars", "depth": 2500, "metric": oqc.METRIC, "mean": 0.3, "ci_low": 0.2,
                          "ci_high": 0.4, "p_holm": 0.001, "significant": True}])
    oqc.join_main(rows, main, 2500)
    assert rows[0]["main_significant"] and rows[0]["main_ci_low"] == 0.2
    rows[0]["mean_diff"] = 0.31
    with pytest.raises(ValueError):
        oqc.join_main(rows, main, 2500)


def test_train_questions_strip_document_reference(tmp_path):
    p = tmp_path / "train.jsonl"
    p.write_text("\n".join(json.dumps({"anchor": a}) for a in
                           ["Consider the NDA between A and B; Does the document allow X?", "Highlight Y"]) + "\n",
                 encoding="utf-8")
    q = oqc.train_questions(p)
    assert q == {"Does the document allow X?", "Highlight Y"}
    assert oqc.question_text("legalbenchrag_contractnli|Does the document allow X?") in q


def test_seen_unseen_groups():
    rows = synthetic_rows()
    out = oqc.seen_unseen(rows, CELLS, {"c0", "c1"})
    seen = [r for r in out if r["seen_in_training"] and r["contrast"] == "training_legalbert"]
    unseen = [r for r in out if not r["seen_in_training"] and r["contrast"] == "training_legalbert"]
    assert len(seen) == 4 and len(unseen) == 4
    assert seen[0]["n_questions"] == 2 and unseen[0]["n_questions"] == 3 and seen[0]["n_docs"] == 10
    assert abs(seen[0]["mean_diff"] - 0.05) < 1e-12 and abs(unseen[0]["mean_diff"] - 0.3) < 1e-12
