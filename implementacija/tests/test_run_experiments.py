"""End-to-end test of the runner with toy data and fake retrievers: run
directory, run config, gold, per-query logs, results.csv, resume."""

import json
import sys
import types

import pytest

pytest.importorskip("yaml")

import yaml  # noqa: E402

from src.data.schema import Document, GoldSpan, Query  # noqa: E402
from src.eval import provenance, recompute, run_experiments, runlog, tables  # noqa: E402
from src.retrieval.base import ScoredChunk  # noqa: E402

TEXT_A = (
    "ARTICLE 1. Definitions. Affiliate means any entity controlling a party. "
    "ARTICLE 2. Assignment. Neither party may assign this agreement, except to an Affiliate. "
    "ARTICLE 3. Term. This agreement lasts five years unless terminated earlier."
)
TEXT_B = "Privacy policy. We collect your email address. We never sell personal data to third parties."
DOCS = {
    "docA": Document("docA", TEXT_A, "legalbenchrag_cuad"),
    "docB": Document("docB", TEXT_B, "legalbenchrag_privacy_qa"),
}


def span(doc: Document, phrase: str) -> GoldSpan:
    start = doc.text.index(phrase)
    return GoldSpan(start, start + len(phrase))


QUERIES = [
    Query("q_assign", "docA", "may a party assign the agreement", [span(DOCS["docA"], "Neither party may assign this agreement, except to an Affiliate.")], "legalbenchrag_cuad"),
    Query("q_term", "docA", "how long does the agreement last", [span(DOCS["docA"], "This agreement lasts five years")], "legalbenchrag_cuad"),
    Query("q_sell", "docB", "do you sell personal data", [span(DOCS["docB"], "We never sell personal data to third parties.")], "legalbenchrag_privacy_qa"),
]


class WordOverlapRetriever:
    """Ranks chunks by shared words with the question; ties by chunk order.
    ``bias`` makes the two fake retrievers rank differently."""

    def __init__(self, chunks, bias: int):
        self._chunks = chunks
        self._bias = bias

    def query(self, question, k, doc_id=None):
        words = set(question.lower().split())
        scored = [
            ScoredChunk(chunk=c, score=float(len(words & set(c.text.lower().split())) + (i % self._bias == 0)))
            for i, c in enumerate(self._chunks)
            if doc_id is None or c.doc_id == doc_id
        ]
        scored.sort(key=lambda sc: sc.score, reverse=True)
        return scored[:k]


class FakeCrossEncoder:
    def __init__(self, name):
        pass

    def predict(self, pairs):
        return [float(len(text) % 7) for _, text in pairs]


@pytest.fixture
def toy_run(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiments, "load_dataset", lambda name, subset: (DOCS, QUERIES))
    monkeypatch.setattr(
        run_experiments,
        "build_base_retrievers",
        lambda chunks, documents, models, names: {
            n: WordOverlapRetriever(chunks, bias={"bm25": 2, "dense_generic": 3}[n]) for n in names
        },
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    monkeypatch.setattr(provenance, "model_revision", lambda name: "rev-" + name)

    config = {
        "datasets": ["legalbenchrag"],
        "chunking": ["naive", "struct_c", "struct_a"],  # struct_c is derived from struct_a's logs
        "retrievers": ["bm25", "dense_generic"],
        "rerank": [False, True],
        "k_values": [1, 2],
        "candidate_depth": 8,
        "rerank_depth": 4,
        "candidate_depths": [4, 8, 20],  # 20 exceeds candidate_depth and is skipped
        "seed": 7,
        "models": {"dense_generic": "g", "dense_legalbert": "l", "reranker": "r"},
        "chunk_params": {
            "naive": {"chunk_size": 60, "chunk_overlap": 15},
            "struct_a": {"max_len": 60, "min_len": 20},
            "struct_b": {"min_len": 20},
            "struct_c": {"child": "struct_a", "parent": "struct_b"},
        },
        "dev_subset": {"max_docs": 10, "max_queries_per_source": 5},
    }
    config_path = tmp_path / "experiments.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    def run(**kwargs):
        kwargs.setdefault("run_id", "toy")
        return run_experiments.run(str(config_path), dev=True, runs_dir=str(tmp_path / "runs"), **kwargs)

    return run, config_path, config


def without_timing(path):
    logs = runlog.read_query_logs(path)
    return [(log.query_id, log.candidates) for log in logs]


def test_run_writes_logs_and_results_that_recompute_reproduces(toy_run):
    run, _, config = toy_run
    run_dir = run(command=["test"])
    n_chunks = len(run_experiments.build_chunks(DOCS, "naive", config["chunk_params"]["naive"]))
    expected_depth = min(config["candidate_depth"], n_chunks)

    run_config = runlog.read_run_config(run_dir)
    assert run_config["seed"] == 7 and run_config["subset"] == {"max_docs": 10, "max_queries_per_source": 5}
    assert run_config["models"]["reranker"] == {"name": "r", "revision": "rev-r"}
    assert run_config["datasets"]["legalbenchrag"]["n_queries"] == 3
    assert run_config["datasets"]["legalbenchrag"]["n_query_docs"] == 2
    assert set(run_config["environment"]["libraries"]) == set(provenance.LIBRARIES)

    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    assert set(gold) == {("legalbenchrag", q.query_id) for q in QUERIES}

    for retriever in ("bm25", "dense_generic"):
        logs = runlog.read_query_logs(runlog.candidates_path(run_dir, "legalbenchrag", "naive", retriever))
        assert [log.query_id for log in logs] == [q.query_id for q in QUERIES]
        for log in logs:
            assert len(log.candidates) == expected_depth
            assert [c.rank for c in log.candidates] == list(range(1, expected_depth + 1))
            assert sorted(c.rerank_rank for c in log.candidates if c.rerank_rank) == [1, 2, 3, 4]
            assert all(c.rerank_rank is None for c in log.candidates[config["rerank_depth"]:])

    results = recompute.read_results(run_dir / runlog.RESULTS_FILE)
    assert len(results) == 3 * 2 * 2 * 2  # chunkings x retrievers x rerank x k
    assert recompute.compare(runlog.summarize_run(run_dir), results, tolerance=1e-12).ok
    assert recompute.main([str(run_dir), "--compare", str(run_dir / runlog.RESULTS_FILE)]) == 0

    # O2 tables: every configuration at every k and default budget, with R_unique.
    summary = recompute.read_results(run_dir / tables.TABLES_DIR / "summary.csv")
    per_chunking = 2 * 2 * (len(config["k_values"]) + len(tables.DEFAULT_BUDGETS)) + 2 * 2
    assert len(summary) == 3 * per_chunking
    assert all(0.0 <= float(row["recall_unique"]) <= 1.0 for row in summary)
    for name in ("per_query", "comparisons", "best"):
        assert (run_dir / tables.TABLES_DIR / f"{name}.csv").exists()

    # O3 statistics, seeded from the run config
    contrasts = recompute.read_results(run_dir / tables.TABLES_DIR / "stats_contrasts.csv")
    assert contrasts and all(row["p_holm"] != "" for row in contrasts)
    settings = json.loads((run_dir / tables.TABLES_DIR / "stats_settings.json").read_text(encoding="utf-8"))
    assert settings["seed"] == 7 and settings["n_boot"] == 10_000

    # O4 rerank decomposition
    decomposition = recompute.read_results(run_dir / tables.TABLES_DIR / "rerank_decomposition.csv")
    assert len(decomposition) == 3 * 2 * (len(config["k_values"]) + len(tables.DEFAULT_BUDGETS))

    # O8: fragmentation of the gold spans for every splitter
    frag = {row["chunking"]: row for row in recompute.read_results(run_dir / tables.TABLES_DIR / "fragmentation.csv")
            if row["source"] == "all"}
    assert set(frag) == {"naive", "struct_a", "struct_c"}
    assert all(int(row["n_spans"]) == 3 for row in frag.values())
    for row in decomposition:
        assert float(row["change"]) == pytest.approx(float(row["gained"]) - float(row["lost"]))


def test_parent_child_logs_are_the_expanded_child_logs(toy_run):
    from src.chunking.parent_child import expand_log, parent_map

    run, _, config = toy_run
    run_dir = run()
    params = config["chunk_params"]
    children = run_experiments.build_chunks(DOCS, "struct_a", params["struct_a"])
    parents = run_experiments.build_chunks(DOCS, "struct_b", params["struct_b"])
    mapping = parent_map(children, parents)
    for retriever in ("bm25", "dense_generic"):
        child_logs = runlog.read_query_logs(runlog.candidates_path(run_dir, "legalbenchrag", "struct_a", retriever))
        parent_logs = runlog.read_query_logs(runlog.candidates_path(run_dir, "legalbenchrag", "struct_c", retriever))
        assert parent_logs == [expand_log(log, mapping) for log in child_logs]
        assert all(c.chunk_id.split("::")[1] == "struct_c" for log in parent_logs for c in log.candidates)


def test_existing_run_is_not_overwritten(toy_run):
    run, _, _ = toy_run
    run()
    with pytest.raises(SystemExit, match="already exists"):
        run()


def test_resume_recreates_only_missing_logs(toy_run):
    run, _, _ = toy_run
    run_dir = run()
    kept = runlog.candidates_path(run_dir, "legalbenchrag", "naive", "bm25")
    missing = runlog.candidates_path(run_dir, "legalbenchrag", "naive", "dense_generic")
    kept_bytes = kept.read_bytes()
    expected = without_timing(missing)
    missing.unlink()

    run(resume=True)
    assert kept.read_bytes() == kept_bytes  # untouched
    assert without_timing(missing) == expected  # same candidates as the first time
    assert len(runlog.read_run_config(run_dir)["resumed"]) == 1


def test_resume_refuses_a_changed_config(toy_run):
    run, config_path, config = toy_run
    run()
    config_path.write_text(yaml.safe_dump({**config, "k_values": [1, 3]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="config"):
        run(resume=True)


def test_run_records_the_retrieval_scope(toy_run):
    run, _, _ = toy_run
    assert runlog.read_run_config(run())["retrieval_scope"] == "corpus"


def test_document_scope_ranks_only_the_gold_document(toy_run):
    run, _, _ = toy_run
    corpus_dir, doc_dir = run(run_id="corpus"), run(run_id="doc", retrieval_scope="document")
    assert runlog.read_run_config(doc_dir)["retrieval_scope"] == "document"
    path = runlog.candidates_path(doc_dir, "legalbenchrag", "naive", "bm25")
    logs = runlog.read_query_logs(path)
    assert logs and all(c.doc_id == log.doc_id for log in logs for c in log.candidates)
    corpus_logs = runlog.read_query_logs(runlog.candidates_path(corpus_dir, "legalbenchrag", "naive", "bm25"))
    assert any(c.doc_id != log.doc_id for log in corpus_logs for c in log.candidates)


def test_resume_refuses_a_changed_scope_and_reads_old_runs_as_corpus(toy_run):
    run, _, _ = toy_run
    run_dir = run()
    with pytest.raises(SystemExit, match="retrieval_scope"):
        run(resume=True, retrieval_scope="document")
    stored = runlog.read_run_config(run_dir)
    del stored["retrieval_scope"]  # a run made before the option existed
    runlog.write_run_config(run_dir, stored)
    run(resume=True)


def test_restrict_keeps_listed_documents_and_their_queries():
    from src.data.schema import Document, Query
    from src.eval.run_experiments import restrict

    documents = {d: Document(d, "text", "s") for d in ("a", "b")}
    queries = [Query("q1", "a", "?"), Query("q2", "b", "?")]
    kept_docs, kept_queries = restrict(documents, queries, {"b"})
    assert list(kept_docs) == ["b"] and [q.query_id for q in kept_queries] == ["q2"]
