"""Plan step O10: legal reranker training data and rescoring of logged candidates."""

import json
from pathlib import Path

import pytest
import yaml

from src.chunking.naive import Chunk
from src.data.schema import GoldSpan, Query
from src.eval import rerank_compare as rc
from src.eval.runlog import Candidate, LoggedFile, QueryLog

ROOT = Path(__file__).resolve().parents[1]


# --- training data -----------------------------------------------------------


def _train_module():
    pytest.importorskip("sentence_transformers")
    from src.training import rerank_train

    return rerank_train


def test_strip_header_returns_the_raw_chunk_text():
    from src.chunking.metadata import build_embedding_text
    from src.data.schema import Document

    rt = _train_module()
    doc = Document("cuad/A.txt", "Intro.\n\nSection 1. Term.", "cuad", contract_type="License")
    chunk = Chunk("cuad/A.txt::x::0", "cuad/A.txt", "Intro.\n\nSection 1. Term.", 0, 24)
    assert rt.strip_header(build_embedding_text(chunk, doc)) == chunk.text
    with pytest.raises(ValueError):
        rt.strip_header("no header\n\ntext")


def test_cross_pairs_labels_and_keeps_each_passage_once_per_query():
    rt = _train_module()
    h = "Document: d\n\n"
    rows = [
        {"query_id": "q1", "anchor": "Q?", "positive_id": "p1", "positive": h + "P1",
         "negative_ids": ["n1", "n2"], "negatives": [h + "N1", h + "N2"]},
        {"query_id": "q1", "anchor": "Q?", "positive_id": "p2", "positive": h + "P2",
         "negative_ids": ["n1", "n2"], "negatives": [h + "N1", h + "N2"]},
        {"query_id": "q2", "anchor": "Q?", "positive_id": "p3", "positive": h + "P3",
         "negative_ids": ["n1", "n2"], "negatives": [h + "N1", h + "N2"]},
    ]
    cols = rt.cross_pairs(rows)
    assert cols["passage"] == ["P1", "N1", "N2", "P2", "P3", "N1", "N2"]
    assert cols["label"] == [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    assert cols["question"] == ["Q?"] * 7


def test_rerank_recall_orders_by_score_and_keeps_ties_in_first_stage_order():
    rt = _train_module()
    cands = [Chunk("a", "d", "", 0, 10), Chunk("b", "d", "", 10, 20)]
    q = Query("q", "d", "?", [GoldSpan(10, 20)], "cuad")
    assert rt.rerank_recall([cands], [[0.1, 0.9]], [q], k=1) == [1.0]
    assert rt.rerank_recall([cands], [[0.5, 0.5]], [q], k=1) == [0.0]


def test_dev_evaluator_reranks_bm25_candidates_in_the_dev_scope():
    rt = _train_module()
    chunks = [
        Chunk("d1::0", "d1", "alpha term", 0, 10), Chunk("d1::1", "d1", "beta notice", 10, 21),
        Chunk("d2::0", "d2", "alpha term", 0, 10), Chunk("d2::1", "d2", "beta notice", 10, 21),
    ]
    queries = [Query("q1", "d1", "beta notice alpha", [GoldSpan(0, 10)], "cuad")]
    ev = rt.DevRerankRecall(queries, chunks, k=1, depth=10)
    assert {c.doc_id for c in ev.candidates[0]} == {"d1"}  # CUAD ranks its own document only

    class Model:
        def predict(self, pairs, **kwargs):
            return [1.0 if "alpha" in text else 0.0 for _, text in pairs]

    assert ev(Model())[ev.primary_metric] == 1.0


# --- rescoring logs ------------------------------------------------------------


def _log(qid, doc, chunks, rerank_scores, dataset="cuad"):
    cands = []
    order = sorted(range(len(rerank_scores)), key=lambda i: -rerank_scores[i])
    rank_of = {i: r for r, i in enumerate(order, start=1)}
    for i, c in enumerate(chunks):
        cands.append(Candidate(i + 1, c.chunk_id, c.doc_id, c.start_char, c.end_char, 1.0 - i / 10,
                               rank_of.get(i), rerank_scores[i] if i < len(rerank_scores) else None))
    return QueryLog(dataset, qid, "cuad", doc, cands, 1.0, 1.0)


def _chunks(doc):
    return [Chunk(f"{doc}::naive::{i}", doc, f"text {i}", i * 10, i * 10 + 10) for i in range(3)]


def test_rescore_log_reranks_only_the_head_and_keeps_the_first_stage():
    chunks = _chunks("d")
    log = _log("q", "d", chunks, [0.9, 0.1])
    scores = {("Q", chunks[0].chunk_id): 0.0, ("Q", chunks[1].chunk_id): 5.0}
    new = rc.rescore_log(log, "Q", scores, depth=2)
    assert [(c.rank, c.score) for c in new.candidates] == [(c.rank, c.score) for c in log.candidates]
    assert [c.rerank_rank for c in new.candidates] == [2, 1, None]
    assert [c.rerank_score for c in new.candidates] == [0.0, 5.0, None]


def test_score_pairs_scores_each_question_passage_once():
    chunks = _chunks("d")
    logs = {"bm25": [_log("q", "d", chunks, [1, 2])], "dense": [_log("q", "d", chunks[::-1], [1, 2])]}
    calls = []

    def score_fn(pairs):
        calls.append(list(pairs))
        return [float(len(t)) for _, t in pairs]

    scores = rc.score_pairs(logs, lambda lg: "Q", {c.chunk_id: c.text for c in chunks}, score_fn, depth=2)
    assert len(calls) == 1 and len(calls[0]) == 3  # ::0, ::1 and ::2 once each
    assert set(scores) == {("Q", c.chunk_id) for c in chunks}


def test_select_logs_keeps_only_test_documents():
    logs = [_log("q1", "train", _chunks("train"), [1]), _log("q2", "test", _chunks("test"), [1])]
    assert [lg.query_id for lg in rc.select_logs(logs, {"test"})] == ["q2"]


def test_check_text_refuses_candidates_that_are_not_the_rebuilt_chunks():
    chunks = _chunks("d")
    log = _log("q", "d", chunks, [1])
    rc.check_text(log, {c.chunk_id: c for c in chunks})
    shifted = {c.chunk_id: Chunk(c.chunk_id, c.doc_id, c.text, c.start_char + 1, c.end_char) for c in chunks}
    with pytest.raises(SystemExit):
        rc.check_text(log, shifted)


def test_three_states_and_their_paired_comparisons():
    chunks = _chunks("d1") + _chunks("d2")
    gold = {
        ("cuad", "q1"): Query("q1", "d1", "Q", [GoldSpan(10, 20)], "cuad"),
        ("cuad", "q2"): Query("q2", "d2", "Q", [GoldSpan(0, 10)], "cuad"),
    }
    # MS MARCO puts the wrong passage first for q1; the legal reranker fixes it.
    original = [_log("q1", "d1", chunks[:3], [0.9, 0.1, 0.0]), _log("q2", "d2", chunks[3:], [0.9, 0.1, 0.0])]
    legal = [
        rc.rescore_log(original[0], "Q", {("Q", c.chunk_id): float(c.chunk_id.endswith("::1")) for c in chunks[:3]}, 3),
        rc.rescore_log(original[1], "Q", {("Q", c.chunk_id): float(c.chunk_id.endswith("::0")) for c in chunks[3:]}, 3),
    ]
    rows = rc.three_state_rows(
        LoggedFile("cuad", "naive", "bm25", original, [False, True]),
        LoggedFile("cuad", "naive", "bm25", legal, [True]),
        gold, [1], [10],
    )
    assert {r["rerank"] for r in rows} == set(rc.STATES)
    comps = rc.rerank_comparisons(rows, ["recall_unique"])
    by_pair = {(c.baseline, c.variant, c.context["cut"]): c.diffs.tolist() for c in comps}
    assert by_pair[("none", "msmarco", "k")] == [0.0, 0.0]
    assert by_pair[("none", "legal", "k")] == [1.0, 0.0]
    assert by_pair[("msmarco", "legal", "k")] == [1.0, 0.0]
    results = rc.run_stats(comps, {"cuad": (["q1", "q2"], ["d1", "d2"])}, n_boot=50, n_perm=50, seed=0)
    assert len(results["stats_comparisons"]) == len(comps)
    assert all("p_holm" in r for r in results["stats_comparisons"] + results["stats_contrasts"])


def test_config_points_at_the_o9_data_and_the_paper_2_runs():
    config = yaml.safe_load((ROOT / "configs/legal_reranker.yaml").read_text(encoding="utf-8"))
    pairs = yaml.safe_load((ROOT / config["pairs_config"]).read_text(encoding="utf-8"))
    assert config["base_model"] == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert pairs["held_out"]["test_file"] == "splits/o9_test.json"
    assert config["compare"]["sources"] == {"legalbenchrag": "runs/paper2-corpus", "cuad": "runs/paper2-doc-fixed"}
    assert config["compare"]["k_values"] == [1, 5, 10] and config["compare"]["budgets"] == [500, 2500, 5000]


def test_load_test_documents(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"documents": {"cuad": ["a", "b"], "legalbenchrag": ["c"]}}), encoding="utf-8")
    assert rc.load_test_documents(path) == {"cuad": {"a", "b"}, "legalbenchrag": {"c"}}


# --- A2 query-template ablation --------------------------------------------------

CUAD_Q = (
    'Highlight the parts (if any) of this contract related to "Anti-Assignment" that should be reviewed by a '
    "lawyer. Details: Is consent or notice required of a party if the contract is assigned to a third party?"
)


def test_cuad_details_keeps_only_the_details_text():
    assert rc.cuad_details(CUAD_Q) == "Is consent or notice required of a party if the contract is assigned to a third party?"
    # Trailing characters of the details (one CUAD question ends in U+00A0) are kept as they are.
    assert rc.cuad_details(CUAD_Q + "\xa0").endswith("party?\xa0")
    assert rc.QUERY_REWRITES["none"](CUAD_Q) == CUAD_Q


@pytest.mark.parametrize(
    "question",
    [
        "Consider the Non-Disclosure Agreement between X and Y; does it allow ...?",  # LegalBench-RAG
        CUAD_Q.replace("reviewed by a lawyer", "reviewed by counsel"),
        CUAD_Q.replace("Details: ", ""),
        "Prefix. " + CUAD_Q,
    ],
)
def test_cuad_details_refuses_other_questions(question):
    with pytest.raises(ValueError):
        rc.cuad_details(question)


def test_lbr_core_drops_only_the_document_reference():
    maud = 'Consider the Acquisition Agreement between Parent "A Inc." and Target "B Co."; What is the Type of Consideration'
    assert rc.lbr_core(maud) == "What is the Type of Consideration"
    assert rc.lbr_core("Consider the NDA between X and Y; Does the document allow it?") == "Does the document allow it?"
    assert rc.lbr_core('Consider "Fiverr"\'s privacy policy; who can see it?') == "who can see it?"
    assert rc.QUERY_REWRITES["lbr_core"] is rc.lbr_core


@pytest.mark.parametrize("question", [CUAD_Q, "Does the document allow it?", "Consider the NDA between X and Y;  "])
def test_lbr_core_refuses_other_questions(question):
    with pytest.raises(ValueError):
        rc.lbr_core(question)


def test_parse_sources():
    assert rc.parse_sources(None) == {}
    assert rc.parse_sources(["legalbenchrag=runs/paper2-doc-fixed"]) == {"legalbenchrag": Path("runs/paper2-doc-fixed")}
    for bad in (["legalbenchrag"], ["=runs/x"], ["a=runs/x", "a=runs/y"]):
        with pytest.raises(SystemExit):
            rc.parse_sources(bad)


def test_select_logs_keeps_every_query_without_a_test_split():
    logs = [_log("q1", "train", _chunks("train"), [1]), _log("q2", "test", _chunks("test"), [1])]
    assert [lg.query_id for lg in rc.select_logs(logs, None)] == ["q1", "q2"]
    assert [lg.query_id for lg in rc.select_logs(logs, None, max_queries=1)] == ["q1"]


def test_rescoring_with_a_rewritten_question_gets_its_own_label():
    chunks = _chunks("d1")
    gold = {("cuad", "q1"): Query("q1", "d1", CUAD_Q, [GoldSpan(10, 20)], "cuad")}
    original = [_log("q1", "d1", chunks, [0.9, 0.1, 0.0])]
    details = rc.cuad_details(CUAD_Q)
    seen = []

    def score_fn(pairs):
        seen.extend(q for q, _ in pairs)
        return [float(t.endswith("1")) for _, t in pairs]

    scores = rc.score_pairs({"bm25": original}, lambda lg: rc.cuad_details(gold[("cuad", lg.query_id)].question),
                            {c.chunk_id: c.text for c in chunks}, score_fn, depth=3)
    assert set(seen) == {details}
    rescored = [rc.rescore_log(original[0], details, scores, 3)]
    rows = rc.three_state_rows(
        LoggedFile("cuad", "naive", "bm25", original, [False, True]),
        LoggedFile("cuad", "naive", "bm25", rescored, [True]),
        gold, [1], [10], label="msmarco_details",
    )
    assert {r["rerank"] for r in rows} == {"none", "msmarco", "msmarco_details"}
    comps = rc.rerank_comparisons(rows, ["recall_unique"])
    by_pair = {(c.baseline, c.variant, c.context["cut"]): c.diffs.tolist() for c in comps}
    assert by_pair[("msmarco", "msmarco_details", "k")] == [1.0]


# --- statistics from an earlier rescoring (--rescored-from, O13.5) ---------------


def _rescoring_setup(tmp_path, monkeypatch):
    """A source run (naive, struct_c over naive, two retrievers, both
    collections) and fake passages and model, so compare() can score."""
    from src.chunking.parent_child import expand_log, parent_map
    from src.eval import run_experiments, runlog

    docs = ["d1", "d2"]
    naive = [c for d in docs for c in _chunks(d)]
    big = [Chunk(f"{d}::big::0", d, "whole", 0, 30) for d in docs]
    parent_of = parent_map(naive, big)
    run_cfg = {
        "chunking": ["naive", "struct_c"],
        "retrievers": ["bm25", "dense"],
        "chunk_params": {"naive": {}, "big": {}, "struct_c": {"child": "naive", "parent": "big"}},
    }
    src = tmp_path / "source"
    gold = {}
    for ds in ("cuad", "legalbenchrag"):
        gold[ds] = [Query(f"q-{d}", d, "Q", [GoldSpan(10, 20) if d == "d1" else GoldSpan(0, 10)], ds) for d in docs]
        for name, flip in (("bm25", False), ("dense", True)):
            logs = [_log(f"q-{d}", d, _chunks(d)[::-1] if flip else _chunks(d), [0.9, 0.1, 0.0], dataset=ds) for d in docs]
            runlog.write_query_logs(runlog.candidates_path(src, ds, "naive", name), logs)
            runlog.write_query_logs(runlog.candidates_path(src, ds, "struct_c", name),
                                    [expand_log(lg, parent_of, "struct_c") for lg in logs])
    runlog.write_gold(src / runlog.GOLD_FILE, gold)
    runlog.write_run_config(src, {
        "config": run_cfg, "seed": 7, "rerank_depth": 3, "retrieval_scope": "document", "gold_sha256": "g",
        "models": {"reranker": {"name": "ms-marco", "revision": "r"}},
    })
    test_file = tmp_path / "test.json"
    test_file.write_text(json.dumps({"documents": {"cuad": docs, "legalbenchrag": docs}}), encoding="utf-8")
    config = {"compare": {
        "sources": {"cuad": str(src), "legalbenchrag": str(src)}, "batch_size": 4,
        "metrics": ["recall_unique", "precision_unique"], "k_values": [1, 2], "budgets": [10, 20],
    }}

    def fake_chunks(documents, chunking, params):
        return {"naive": naive, "big": big}[chunking]

    monkeypatch.setattr(run_experiments, "load_dataset", lambda dataset, subset: (docs, None))
    monkeypatch.setattr(run_experiments, "build_chunks", fake_chunks)
    monkeypatch.setattr(rc, "make_score_fn", lambda *a, **k: lambda pairs: [float(t.endswith("1")) for _, t in pairs])
    return config, test_file


def test_rescored_from_reproduces_the_scoring_run_without_a_model(tmp_path, monkeypatch):
    from src.eval import run_experiments

    config, test_file = _rescoring_setup(tmp_path, monkeypatch)
    scored = rc.compare(config, test_file, "fake-model", tmp_path / "scored", None, None, None, None, 0, 20, 20, None)

    def refuse(*args, **kwargs):
        raise AssertionError("--rescored-from must not load a model or rebuild passages")

    for module, name in ((rc, "make_score_fn"), (run_experiments, "load_dataset"), (run_experiments, "build_chunks")):
        monkeypatch.setattr(module, name, refuse)
    again = rc.compare(config, test_file, "fake-model", tmp_path / "again", None, None, None, None, 0, 20, 20, None,
                       rescored_from=scored)
    for name in ("per_query.csv", "summary.csv", "stats_comparisons.csv", "stats_contrasts.csv", "stats_settings.json"):
        assert (again / "tables" / name).read_bytes() == (scored / "tables" / name).read_bytes(), name
    assert (again / "gold.jsonl").read_bytes() == (scored / "gold.jsonl").read_bytes()
    assert (again / "candidates").is_symlink()
    assert (again / "candidates").resolve() == (scored / "candidates").resolve()
    record = json.loads((again / "run_config.json").read_text(encoding="utf-8"))
    assert record["rescored_from"] == str(scored) and record["verify_queries_per_file"] == 0
    assert "rescored_from" not in json.loads((scored / "run_config.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("change", [{"label": "other"}, {"datasets": ["cuad"]}, {"query_rewrite": "cuad_details"}])
def test_rescored_from_refuses_a_run_of_another_command(tmp_path, monkeypatch, change):
    config, test_file = _rescoring_setup(tmp_path, monkeypatch)
    scored = rc.compare(config, test_file, "fake-model", tmp_path / "scored", None, None, None, None, 0, 20, 20, None)
    args = {"datasets": None, "label": rc.STATES[2], "query_rewrite": "none", **change}
    with pytest.raises(SystemExit, match="another command"):
        rc.compare(config, test_file, "fake-model", tmp_path / "other", None, None, args["datasets"], None, 0, 20, 20,
                   None, query_rewrite=args["query_rewrite"], label=args["label"], rescored_from=scored)
    assert not (tmp_path / "other").exists()  # refused before anything is written


def test_rescored_from_refuses_other_source_logs(tmp_path, monkeypatch):
    from src.eval import runlog

    config, test_file = _rescoring_setup(tmp_path, monkeypatch)
    scored = rc.compare(config, test_file, "fake-model", tmp_path / "scored", None, None, None, None, 0, 20, 20, None)
    other = tmp_path / "source2"
    other.mkdir()
    for name in ("candidates", "gold.jsonl"):
        (other / name).symlink_to(tmp_path / "source" / name)
    run_config = runlog.read_run_config(tmp_path / "source")
    runlog.write_run_config(other, {**run_config, "gold_sha256": "another"})
    with pytest.raises(SystemExit, match="other cuad logs"):
        rc.compare(config, test_file, "fake-model", tmp_path / "other", None, None, None, None, 0, 20, 20, None,
                   source_runs={"cuad": other}, rescored_from=scored)


def test_rescored_from_is_on_the_command_line(capsys):
    with pytest.raises(SystemExit):
        rc.main(["--help"])
    assert "--rescored-from" in capsys.readouterr().out
