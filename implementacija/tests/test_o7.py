"""Plan step O7: model entries with prefixes, generic dense and hybrid
retrievers, reusing another run's first stage, and comparing two
rerankers on it. No models are loaded."""

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("yaml")

import yaml  # noqa: E402

from src.eval import run_experiments, runlog  # noqa: E402
from src.retrieval.model_spec import ModelSpec, model_spec  # noqa: E402
from test_run_experiments import toy_run  # noqa: E402, F401 - the runner's toy data and fake retrievers

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


# --- model entries and retriever names ------------------------------------


def test_model_spec_reads_a_bare_name_and_a_mapping():
    assert model_spec("m") == ModelSpec("m") and model_spec("m").options() == {}
    spec = model_spec({"name": "e5", "query_prefix": "query: ", "passage_prefix": "passage: "})
    assert spec.options() == {"query_prefix": "query: ", "passage_prefix": "passage: "}
    with pytest.raises(ValueError, match="name"):
        model_spec({"query_prefix": "q"})
    with pytest.raises(ValueError):
        model_spec({"name": "m", "pooling": "cls"})


def test_retriever_parts_cover_old_and_new_names():
    for name, parts in run_experiments.RETRIEVER_PARTS.items():
        assert run_experiments.retriever_parts(name) == parts
    assert run_experiments.retriever_parts("dense_e5") == {"dense_e5"}
    assert run_experiments.retriever_parts("hybrid_e5") == {"bm25", "dense_e5"}
    with pytest.raises(ValueError):
        run_experiments.retriever_parts("splade")


def test_model_revisions_keep_the_old_format_for_bare_names(monkeypatch):
    from src.eval import provenance

    monkeypatch.setattr(provenance, "model_revision", lambda name: "rev")
    out = run_experiments.model_revisions({"a": "m", "b": {"name": "e5", "query_prefix": "query: "}})
    assert out == {"a": {"name": "m", "revision": "rev"}, "b": {"name": "e5", "revision": "rev", "query_prefix": "query: "}}


# --- configs ----------------------------------------------------------------


def test_o7_configs_extend_paper2_and_differ_only_in_the_reranker():
    paper2, o7, o7_rerank = load("experiments.yaml"), load("o7.yaml"), load("o7_rerank.yaml")
    for key in ("datasets", "chunking", "rerank", "k_values", "candidate_depth", "rerank_depth", "seed",
                "budgets", "candidate_depths", "chunk_params"):
        assert o7[key] == paper2[key], key
    assert o7["retrievers"][: len(paper2["retrievers"])] == paper2["retrievers"]
    for key, entry in paper2["models"].items():
        assert o7["models"][key] == entry, key  # so paper 2's logs can be linked
    for name in o7["retrievers"]:
        for part in run_experiments.retriever_parts(name) - {"bm25"}:
            model_spec(o7["models"][part])
    assert {k: v for k, v in o7_rerank.items() if k != "models"} == {k: v for k, v in o7.items() if k != "models"}
    assert {k: v for k, v in o7_rerank["models"].items() if k != "reranker"} == {
        k: v for k, v in o7["models"].items() if k != "reranker"
    }
    assert model_spec(o7_rerank["models"]["reranker"]) != model_spec(o7["models"]["reranker"])


# --- dense prefixes -------------------------------------------------------------


def test_dense_retriever_adds_prefixes_only_when_given(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    from src.chunking.naive import Chunk
    from src.retrieval import dense

    seen = []

    class RecordingEncoder:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            seen.append(list(texts))
            return np.array([[1.0, float(len(t))] for t in texts], dtype=np.float32)

    monkeypatch.setattr(dense, "_load_model", lambda name: RecordingEncoder())
    chunks = [Chunk("d::0", "d", "alpha", 0, 5), Chunk("d::1", "d", "beta", 5, 9)]

    plain = dense.DenseRetriever("m", embed_fn=lambda c: "H " + c.text)
    plain.index(chunks)
    plain.query("q?", 2)
    assert seen == [["H alpha", "H beta"], ["q?"]]

    seen.clear()
    e5 = dense.DenseRetriever("m", embed_fn=lambda c: "H " + c.text, query_prefix="query: ", passage_prefix="passage: ")
    e5.index(chunks)
    e5.query("q?", 2)
    assert seen == [["passage: H alpha", "passage: H beta"], ["query: q?"]]


# --- reusing a first stage ----------------------------------------------------


class KwargsCrossEncoder:
    """Accepts the options a mapping passes on; scores differ from the default fake."""

    loaded = []

    def __init__(self, name, **kwargs):
        self.name = name
        KwargsCrossEncoder.loaded.append((name, kwargs))

    def predict(self, pairs):
        if self.name == "r":
            return [float(len(text) % 7) for _, text in pairs]
        return [float(len(text) % 5) - len(question) for question, text in pairs]


@pytest.fixture
def toy(toy_run, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=KwargsCrossEncoder))
    KwargsCrossEncoder.loaded = []
    return toy_run


def first_stages(path):
    return [(log.query_id, [(c.rank, c.chunk_id, c.score) for c in log.candidates]) for log in runlog.read_query_logs(path)]


def test_same_models_link_the_source_logs(toy):
    run, config_path, config = toy
    source = run(run_id="source")
    target = run(run_id="target", first_stage_from=str(source))
    assert runlog.read_run_config(target)["first_stage_from"] == str(source)
    for chunking in ("naive", "struct_a", "struct_c"):
        for retriever in ("bm25", "dense_generic"):
            a = runlog.candidates_path(source, "legalbenchrag", chunking, retriever)
            b = runlog.candidates_path(target, "legalbenchrag", chunking, retriever)
            assert a.read_bytes() == b.read_bytes()


def test_another_reranker_keeps_the_first_stage(toy, tmp_path):
    from src.eval import reranker_compare

    run, config_path, config = toy
    source = run(run_id="source")
    other = {**config, "models": {**config["models"], "reranker": {"name": "r2", "max_length": 64}}}
    other_path = tmp_path / "other.yaml"
    other_path.write_text(yaml.safe_dump(other), encoding="utf-8")
    target = run_experiments.run(
        str(other_path), dev=True, runs_dir=str(Path(source).parent), run_id="target", first_stage_from=str(source)
    )
    assert ("r2", {"activation_fn": run_experiments._identity, "max_length": 64}) in KwargsCrossEncoder.loaded
    changed = False
    for chunking in ("naive", "struct_a", "struct_c"):
        for retriever in ("bm25", "dense_generic"):
            a = runlog.candidates_path(source, "legalbenchrag", chunking, retriever)
            b = runlog.candidates_path(target, "legalbenchrag", chunking, retriever)
            assert first_stages(a) == first_stages(b)
            ranks = lambda p: [[c.rerank_rank for c in log.candidates] for log in runlog.read_query_logs(p)]  # noqa: E731
            changed |= ranks(a) != ranks(b)
    assert changed

    results = reranker_compare.compare(Path(source), Path(target), ("r", "r2"), n_boot=50, n_perm=50)
    pairs = {(row["baseline"], row["variant"]) for row in results["stats_contrasts"]}
    assert pairs == {(False, "r"), (False, "r2"), ("r", "r2")}
    assert all(row["family"] == "rerank" and row["p_holm"] != "" for row in results["stats_comparisons"])
    out = reranker_compare.write(results, tmp_path / "cmp", source, target, ("r", "r2"), 50, 50)
    assert (out / "stats_contrasts.csv").exists()
    with pytest.raises(SystemExit, match="not empty"):
        reranker_compare.write(results, out, source, target, ("r", "r2"), 50, 50)


def test_a_source_with_another_scope_or_sample_is_refused(toy):
    run, _, _ = toy
    source = run(run_id="source", retrieval_scope="document")
    with pytest.raises(SystemExit, match="retrieval_scope"):
        run(run_id="target", first_stage_from=str(source))


def test_a_changed_embedder_is_retrieved_again(toy, tmp_path):
    run, _, config = toy
    source = run(run_id="source")
    changed = {**config, "models": {**config["models"], "dense_generic": {"name": "g", "query_prefix": "query: "}}}
    path = tmp_path / "changed.yaml"
    path.write_text(yaml.safe_dump(changed), encoding="utf-8")
    target = run_experiments.run(
        str(path), dev=True, runs_dir=str(Path(source).parent), run_id="target", first_stage_from=str(source)
    )
    linked = runlog.candidates_path(target, "legalbenchrag", "naive", "bm25")
    rebuilt = runlog.candidates_path(target, "legalbenchrag", "naive", "dense_generic")
    assert linked.stat().st_ino == runlog.candidates_path(source, "legalbenchrag", "naive", "bm25").stat().st_ino
    assert rebuilt.stat().st_ino != runlog.candidates_path(source, "legalbenchrag", "naive", "dense_generic").stat().st_ino
