"""Plan steps O9.7 and O9.8: the evaluation config, one collection per run,
and the 2x2 table. No models or data are needed."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("yaml")

import yaml  # noqa: E402

from src.eval import o9_tables, run_experiments, runlog  # noqa: E402
from test_run_experiments import toy_run  # noqa: E402, F401

ROOT = Path(__file__).resolve().parents[1]
CELLS = {"a": ["a"], "b": ["b42", "b43", "b44"], "c": ["c"], "d": ["d42", "d43", "d44"]}
# Per-query value of each model, the same for every query of a collection.
VALUES = {"a": 0.1, "b42": 0.2, "b43": 0.3, "b44": 0.4, "c": 0.2, "d42": 0.5, "d43": 0.5, "d44": 0.8}


def _rows(datasets=(("legalbenchrag", 4), ("cuad", 3)), shift=None):
    """Long per-query rows: two dense families, rerank off/on, one depth.
    ``shift[dataset]`` is added to every value of that collection."""
    rows = []
    for dataset, n_docs in datasets:
        for d in range(n_docs):
            for q in range(2):
                for family in ("dense", "hybrid"):
                    for rerank in (False, True):
                        for model, value in VALUES.items():
                            v = value + (shift or {}).get(dataset, 0.0) + (0.01 * q if model == "d42" else 0.0)
                            rows.append({
                                "dataset": dataset, "chunking": "struct_a", "retriever": f"{family}_{model}",
                                "rerank": rerank, "cut": "chars", "depth": 2500, "query_id": f"{dataset}{d}_{q}",
                                "doc_id": f"{dataset}{d}", "family": family, "model": model,
                                "precision": v, "recall": v, "precision_unique": v, "recall_unique": v,
                            })
    return pd.DataFrame(rows)


def _find(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def test_formula_reads_like_the_plan():
    assert o9_tables.formula(o9_tables.CONTRASTS["pretraining_untrained"]) == "(c) − (a)"
    assert o9_tables.formula(o9_tables.CONTRASTS["interaction"]) == "(d) − (b) − (c) + (a)"


def test_split_retriever_keeps_only_dense_and_hybrid():
    assert o9_tables.split_retriever("dense_b42") == ("dense", "b42")
    assert o9_tables.split_retriever("hybrid_mpnet") == ("hybrid", "mpnet")
    assert o9_tables.split_retriever("bm25") is None


def test_cells_are_seed_means_with_seed_ranges():
    cells, _ = o9_tables.compute(_rows(), CELLS, n_boot=200, n_perm=200, seed=0)
    b = _find(cells, dataset="cuad", family="dense", rerank=False, metric="recall_unique", cell="b")
    assert b["mean"] == pytest.approx(0.3) and b["n_seeds"] == 3
    assert (b["seed_min"], b["seed_max"]) == (pytest.approx(0.2), pytest.approx(0.4))
    a = _find(cells, dataset="cuad", family="dense", rerank=False, metric="recall_unique", cell="a")
    assert a["n_seeds"] == 1 and a["ci_low"] == pytest.approx(0.1) and a["ci_high"] == pytest.approx(0.1)
    assert not any(r["cell"] in ("mpnet", "e") for r in cells)  # absent cells are skipped


def test_contrasts_match_the_plan_and_pair_seeds():
    _, contrasts = o9_tables.compute(_rows(), CELLS, n_boot=200, n_perm=200, seed=0)
    d42 = 0.505  # 0.5 plus the mean query offset
    d = (d42 + 0.5 + 0.8) / 3
    expected = {
        "pretraining_untrained": 0.1,
        "pretraining_trained": d - 0.3,
        "training_bert": 0.2,
        "training_legalbert": d - 0.2,
        "interaction": (d - 0.3) - 0.1,
    }
    for name, value in expected.items():
        row = _find(contrasts, dataset="legalbenchrag", family="hybrid", rerank=True, metric="recall", contrast=name)
        assert row["mean"] == pytest.approx(value), name
    trained = _find(contrasts, dataset="legalbenchrag", family="dense", rerank=False, metric="recall",
                    contrast="pretraining_trained")
    # seed by seed: d42 − b42, d43 − b43, d44 − b44
    assert trained["seed_min"] == pytest.approx(0.2) and trained["seed_max"] == pytest.approx(0.4)
    assert not any(r["contrast"].endswith("mpnet") or r["contrast"] == "mpnet_minus_legalbert" for r in contrasts)


def test_pooled_weights_collections_equally_and_tests_by_document():
    _, contrasts = o9_tables.compute(
        _rows(datasets=(("legalbenchrag", 4), ("cuad", 2))), CELLS, n_boot=200, n_perm=200, seed=0
    )
    pooled = _find(contrasts, dataset="pooled", family="dense", rerank=False, metric="recall_unique",
                   contrast="training_bert")
    assert pooled["mean"] == pytest.approx(0.2) and pooled["n_docs"] == 6 and pooled["n_queries"] == 12
    lbr = _find(contrasts, dataset="legalbenchrag", family="dense", rerank=False, metric="recall_unique",
                contrast="training_bert")
    # 4 documents, all +0.2: the exact sign-flip test cannot go below 2/16.
    assert lbr["p_exact"] and lbr["p_value"] == pytest.approx(2 / 16)
    assert lbr["n_better"] == 8 and lbr["n_worse"] == 0


def test_holm_family_is_contrast_metric_and_cut():
    _, contrasts = o9_tables.compute(_rows(), CELLS, n_boot=100, n_perm=100, seed=0)
    # 3 collections (two + pooled) x 2 families x 2 rerank settings per contrast, metric and cut
    assert {r["holm_m"] for r in contrasts} == {12}
    assert all(r["p_holm"] >= r["p_value"] for r in contrasts)


def test_seed_counts_must_pair():
    values = {"b": np.zeros((2, 3)), "d": np.zeros((2, 2))}
    with pytest.raises(ValueError, match="pair"):
        o9_tables.combine(values, {"d": 1, "b": -1})


def test_markdown_has_the_main_depths_and_cells():
    cells, contrasts = o9_tables.compute(_rows(), CELLS, n_boot=100, n_perm=100, seed=0)
    text = o9_tables.markdown(cells, contrasts, list(CELLS))
    assert "## B = 2500" in text and "| (a) | (b) | (c) | (d) |" in text
    assert "interaction" in text and "| pooled | dense | no |" in text


def test_read_per_query_drops_bm25_and_parses_rerank(tmp_path):
    rows = _rows(datasets=(("cuad", 1),)).drop(columns=["family", "model"])
    extra = rows.iloc[:1].assign(retriever="bm25")
    (tmp_path / "tables").mkdir()
    pd.concat([rows, extra]).to_csv(tmp_path / "tables" / "per_query.csv", index=False)
    read = o9_tables.read_per_query(tmp_path)
    assert "bm25" not in set(read["retriever"]) and read["rerank"].dtype == bool
    assert set(read["family"]) == {"dense", "hybrid"} and "d44" in set(read["model"])


# --- the evaluation config ----------------------------------------------------


def test_o9_eval_config_matches_training():
    evaluation = yaml.safe_load((ROOT / "configs/o9_eval.yaml").read_text(encoding="utf-8"))
    training = yaml.safe_load((ROOT / "configs/legal_sbert.yaml").read_text(encoding="utf-8"))
    paper2 = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text(encoding="utf-8"))

    # Same splitter as the training pairs, with the same parameters.
    assert evaluation["chunking"] == [training["chunking"]]
    assert evaluation["chunk_params"][training["chunking"]] == training["chunk_params"][training["chunking"]]
    # Every retriever is built from a configured model, and every cell is evaluated both ways.
    for name in evaluation["retrievers"]:
        for part in run_experiments.retriever_parts(name) - {"bm25"}:
            assert part in evaluation["models"], name
    models_dir = Path(training["training"]["models_dir"]) / training["held_out"]["scope"]
    for cell, keys in evaluation["o9_cells"].items():
        for key in keys:
            assert f"dense_{key}" in evaluation["retrievers"] and f"hybrid_{key}" in evaluation["retrievers"]
        if cell in training["models"]:  # trained: one model per seed, in seed order
            assert [evaluation["models"][f"dense_{k}"] for k in keys] == [
                str(models_dir / f"{cell}-seed{s}") for s in training["training"]["seeds"]
            ]
    assert evaluation["models"]["dense_a"] == training["models"]["b"]
    assert evaluation["models"]["dense_c"] == training["models"]["d"] == paper2["models"]["dense_legalbert"]
    assert evaluation["models"]["dense_mpnet"] == training["models"]["e"] == paper2["models"]["dense_generic"]
    # Evaluation as in paper 2, plan O9.7: with and without the same reranker.
    for key in ("rerank", "k_values", "candidate_depth", "rerank_depth", "budgets", "candidate_depths"):
        assert evaluation[key] == paper2[key], key
    assert evaluation["models"]["reranker"] == paper2["models"]["reranker"]


def test_datasets_override_runs_one_collection(toy_run, tmp_path):
    run, config_path, config = toy_run
    two = {**config, "datasets": ["legalbenchrag", "cuad"]}
    config_path.write_text(yaml.safe_dump(two), encoding="utf-8")
    run_dir = run(run_id="one", datasets_override=["cuad"])
    run_config = runlog.read_run_config(run_dir)
    assert run_config["config"]["datasets"] == ["cuad"] and set(run_config["datasets"]) == {"cuad"}
    with pytest.raises(SystemExit, match="maud"):
        run(run_id="bad", datasets_override=["maud"])


def test_local_model_revision_is_the_weights_hash(tmp_path):
    from src.eval import provenance

    (tmp_path / "model.safetensors").write_bytes(b"weights")
    import hashlib

    assert provenance.model_revision(str(tmp_path)) == "sha256:" + hashlib.sha256(b"weights").hexdigest()
