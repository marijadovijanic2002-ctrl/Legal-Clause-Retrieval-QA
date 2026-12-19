import csv
import json
import math

import numpy as np
import pytest

from src.annotation import span_types as st
from src.data.schema import Document, GoldSpan, Query
from src.eval import expansion, runlog
from src.eval import expansion_types as et

CONTRACT = """SUPPLY AGREEMENT

This Supply Agreement (the "Agreement") is made between Alpha Inc., a Delaware corporation ("Supplier"), and Beta LLC (each a "Party" and together the "Parties").

ARTICLE I

DEFINITIONS

1.1 "Products" means the goods listed in Exhibit A.

1.2 "Territory" shall mean the United States and Canada.

ARTICLE II

SUPPLY

Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III.

Section 2.2 Prices. Prices are set out in Exhibit A. See also Sections 2.1 and 9.9.

ARTICLE III

TERM

Section 3.1 Term. This Agreement runs for five years unless terminated under Section 2.2(a).

EXHIBIT A

Price list for the Products.
"""
TERRITORY = '"Territory" shall mean the United States and Canada.'  # reached only through a definition
PRICES = "Section 2.2 Prices. Prices are set out in Exhibit A. See also Sections 2.1 and 9.9."  # only through a reference
ORDERS = "Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III."
SETTINGS = {"chunking": ["struct_a"], "retriever": ["bm25"], "rerank": [False, True], "budgets": [120, 500],
            "modes": list(expansion.MODES), "max_def_chars": 1000, "max_ref_chars": 1000}


def at(text):
    i = CONTRACT.index(text)
    return i, i + len(text)


def labels(*on):
    return {k: int(k in on) for k in st.TYPE_KEYS}


def typed_span(sid, dataset, query_id, doc_id, text, weight, *types):
    start, end = at(text)
    return {"span_id": sid, "dataset": dataset, "query_id": query_id, "span_index": 0, "source": dataset,
            "category": "", "doc_id": doc_id, "start": start, "end": end, "weight": weight, **labels(*types),
            "n_types": len(types), "files": "", "comment": ""}


def write_run(run_dir, dataset, scope, doc_id, gold_texts):
    """A run with one splitter and one retriever; every query retrieves the Orders provision only."""
    queries = [Query(f"q{i}", doc_id, "?", [GoldSpan(*at(text))], dataset) for i, text in enumerate(gold_texts, 1)]
    config = {"datasets": [dataset], "chunking": ["struct_a"], "retrievers": ["bm25"], "rerank": [False, True],
              "k_values": [1], "budgets": [500]}
    runlog.write_run_config(run_dir, {"config": config, "subset": None, "retrieval_scope": scope})
    runlog.write_gold(run_dir / runlog.GOLD_FILE, {dataset: queries})
    start, end = at(ORDERS)
    candidate = runlog.Candidate(1, f"{doc_id}::p::1", doc_id, start, end, 1.0, 1, 1.0)
    logs = [runlog.QueryLog(dataset, q.query_id, dataset, doc_id, [candidate], 1.0, 1.0) for q in queries]
    runlog.write_query_logs(runlog.candidates_path(run_dir, dataset, "struct_a", "bm25"), logs)
    return queries


def stored_rows(run_dir, dataset, documents, budgets):
    run_config = runlog.read_run_config(run_dir)
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    rows = []
    for logged in runlog.logged_files(run_dir, {**run_config["config"], "datasets": [dataset]}):
        rows += expansion.per_query_rows(logged, gold, documents, expansion.Extractions(documents), list(budgets),
                                         list(expansion.MODES), logged.rerank_settings, None, 1000, 1000,
                                         log=lambda m: None)
    return rows


def write_stored(run_dir, dataset, documents, budgets, change=None):
    rows = stored_rows(run_dir, dataset, documents, budgets)
    if change:
        change(rows)
    folder = run_dir / expansion.OUT_DIR
    folder.mkdir()
    expansion.write_csv(folder / "per_query.csv", rows, expansion.PER_QUERY_FIELDS)
    (folder / "settings.json").write_text(json.dumps({
        "dataset": dataset, "chunking": ["struct_a"], "retriever": None, "rerank": "both", "budgets": list(budgets),
        "modes": list(expansion.MODES), "max_queries": None, "max_def_chars": 1000, "max_ref_chars": 1000}))


def test_span_rows_measure_the_span_on_the_expansion_code_path(tmp_path):
    documents = {"d": Document("d", CONTRACT, "cuad")}
    write_run(tmp_path, "cuad", "document", "d", [TERRITORY, PRICES])
    spans = [typed_span("s1", "cuad", "q1", "d", TERRITORY, 2.0, "definition"),
             typed_span("s2", "cuad", "q2", "d", PRICES, 1.0, "obligation", "cross_reference")]
    rows = et.span_rows(tmp_path, "cuad", spans, documents, SETTINGS)
    assert len(rows) == 2 * 2 * 4 * 2  # spans x rerank x modes x budgets
    get = lambda sid, mode, budget: next(r for r in rows if r["span_id"] == sid and r["mode"] == mode  # noqa: E731
                                         and r["budget"] == budget and r["rerank"] is False)
    assert [get("s1", m, 500)[et.SPAN_FIELD] for m in expansion.MODES] == [0.0, 1.0, 0.0, 1.0]
    assert [get("s2", m, 500)[et.SPAN_FIELD] for m in expansion.MODES] == [0.0, 0.0, 1.0, 1.0]
    # at 120 characters the first addition is cut: 19 of the 83 characters of Section 2.2 fit
    assert get("s2", "refs", 120)[et.SPAN_FIELD] == pytest.approx(19 / 83)
    assert get("s1", "defs", 120)[et.SPAN_FIELD] == 0.0 and get("s1", "defs", 120)["added_chars"] == 19

    # the query-level values are those of expansion.per_query_rows, row by row
    stored = stored_rows(tmp_path, "cuad", documents, SETTINGS["budgets"])
    table, problems = et.reproduction(rows, stored, "cuad")
    assert problems == []
    assert {c["status"] for c in table} == {"OK"} and {c["max_abs_diff"] for c in table} == {0.0}
    assert {c["n_compared"] for c in table} == {len(stored)} == {2 * 2 * 4 * 2}
    assert [c["field"] for c in table if c["required"]] == ["recall_unique", "precision_unique"]


def test_reproduction_flags_differences_and_missing_rows(tmp_path):
    documents = {"d": Document("d", CONTRACT, "cuad")}
    write_run(tmp_path, "cuad", "document", "d", [TERRITORY])
    spans = [typed_span("s1", "cuad", "q1", "d", TERRITORY, 1.0, "definition")]
    rows = et.span_rows(tmp_path, "cuad", spans, documents, SETTINGS)
    stored = stored_rows(tmp_path, "cuad", documents, SETTINGS["budgets"])

    changed = [dict(r) for r in stored]
    changed[3]["recall_unique"] += 1e-3
    table, problems = et.reproduction(rows, changed, "cuad")
    by = {c["field"]: c for c in table}
    assert by["recall_unique"]["status"] == "FAILED" and by["recall_unique"]["n_different"] == 1
    assert by["recall_unique"]["max_abs_diff"] == pytest.approx(1e-3)
    assert by["precision_unique"]["status"] == "OK"
    assert len(problems) == 1 and "recall_unique" in problems[0]

    table, problems = et.reproduction(rows, stored[1:], "cuad")
    assert {c["status"] for c in table} == {"FAILED"} and {c["n_missing_in_stored"] for c in table} == {1}
    assert "not in the stored run" in problems[0]

    table, _ = et.reproduction(rows, [], "cuad")  # nothing to compare with is not a pass
    assert {c["status"] for c in table} == {"FAILED"} and all(math.isnan(c["max_abs_diff"]) for c in table)


def test_span_rows_refuse_spans_that_are_not_the_runs_gold(tmp_path):
    documents = {"d": Document("d", CONTRACT, "cuad")}
    write_run(tmp_path, "cuad", "document", "d", [TERRITORY])
    moved = typed_span("s1", "cuad", "q1", "d", PRICES, 1.0, "definition")
    with pytest.raises(ValueError, match="does not match the gold"):
        et.span_rows(tmp_path, "cuad", [moved], documents, SETTINGS)
    unknown = typed_span("s1", "cuad", "q9", "d", TERRITORY, 1.0, "definition")
    with pytest.raises(ValueError, match="is not in"):
        et.span_rows(tmp_path, "cuad", [unknown], documents, SETTINGS)


def synthetic(field=et.SPAN_FIELD):
    """Six spans in five documents; definitions gain under defs (more with naive), one qualification loses."""
    def span(sid, doc, weight, *types):
        return {"span_id": sid, "dataset": "cuad", "doc_id": doc, "weight": weight, **labels(*types)}

    spans = [span("a", "d1", 1.0, "definition"), span("b", "d2", 3.0, "definition"),
             span("c", "d3", 2.0, "definition", "cross_reference"), span("d", "d4", 1.0, "obligation"),
             span("e", "d4", 1.0, "obligation", "exception"), span("f", "d5", 1.0, "other")]
    gain = {"a": 0.1, "b": 0.5, "c": 0.3, "d": 0.0, "e": -0.1, "f": 0.0}
    rows = []
    for s in spans:
        for chunking, factor in (("naive", 1.0), ("struct_a", 0.5)):
            for mode in ("none", "defs"):
                value = 0.2 + (gain[s["span_id"]] * factor if mode == "defs" else 0.0)
                rows.append({"span_id": s["span_id"], "dataset": "cuad", "chunking": chunking, "retriever": "bm25",
                             "rerank": False, "mode": mode, "budget": 2500, field: value,
                             "added_chars": 100.0 * (mode == "defs") * (chunking == "naive") * (s["span_id"] != "f"),
                             "n_added": 1 * (mode == "defs") * (chunking == "naive") * (s["span_id"] != "f")})
    return spans, rows


def pick(rows, type_row, weighting="weighted", chunking="naive"):
    return next(r for r in rows if r["type"] == type_row and r["weighting"] == weighting and r["chunking"] == chunking)


def test_effects_weighted_means_pooling_test_and_holm():
    spans, rows = synthetic()
    out = et.effect_rows(spans, rows, "cuad", n_boot=300, n_perm=50, seed=0)
    assert {r["mode"] for r in out} == {"defs"} and {r["metric"] for r in out} == {"span_r_unique"}

    naive = pick(out, "definition")
    assert naive["mean_diff"] == pytest.approx((1 * 0.1 + 3 * 0.5 + 2 * 0.3) / 6)
    assert naive["level_none"] == pytest.approx(0.2)
    assert naive["level_mode"] == pytest.approx(0.2 + naive["mean_diff"])
    assert (naive["n_spans"], naive["n_docs"], naive["sum_weight"]) == (3, 3, 6.0)
    assert (naive["n_up"], naive["n_down"]) == (3, 0)
    assert 0.1 - 1e-9 <= naive["ci_low"] <= naive["mean_diff"] <= naive["ci_high"] <= 0.5 + 1e-9
    assert pick(out, "definition", "equal")["mean_diff"] == pytest.approx(0.3)
    assert pick(out, "definition", chunking="struct_a")["mean_diff"] == pytest.approx(naive["mean_diff"] / 2)
    # pooled: every setting has the same weight
    pooled = pick(out, "definition", chunking=et.POOLED)
    assert pooled["scope"] == et.POOLED and pooled["retriever"] == et.POOLED
    assert pooled["mean_diff"] == pytest.approx(0.75 * naive["mean_diff"])

    # five documents: exact enumeration of 32 sign patterns; the three documents with a definition all gain,
    # so 2 of their 8 patterns are as extreme as the observed one
    assert naive["p_value"] == pytest.approx(8 / 32)
    assert pick(out, "obligation")["mean_diff"] == pytest.approx(-0.05)
    assert pick(out, "obligation")["p_value"] == pytest.approx(1.0)  # one document: + and - are equally extreme
    assert pick(out, "other")["mean_diff"] == 0.0 and pick(out, "other")["p_value"] == 1.0

    everything = pick(out, "all")
    assert everything["mean_diff"] == pytest.approx((0.1 + 1.5 + 0.6 - 0.1) / 9)
    assert (everything["n_spans"], everything["n_up"], everything["n_down"]) == (6, 3, 1)
    assert pick(out, "group:qualification")["mean_diff"] == pytest.approx(-0.1)
    assert pick(out, "group:general_rule")["mean_diff"] == pytest.approx(0.0)
    assert pick(out, "group:definition_reference")["n_spans"] == 3
    assert pick(out, "group:excluded")["n_spans"] == 1  # the four groups partition the sample
    assert not any(r["type"] == "condition" for r in out)  # a type without spans has no row

    assert {r["status"] for r in out if r["type"] in ("definition", "cross_reference")} == {"planned"}
    assert {r["status"] for r in out if r["type"] == "all"} == {"overall"}
    assert {r["status"] for r in out if r["type"] in ("obligation", "group:qualification")} == {"exploratory"}
    # Holm as in A1.6: the span types of one effect x retrievers; all and the groups are not corrected
    typed = [r for r in out if r["type"] in st.TYPE_KEYS]
    assert {r["holm_m"] for r in typed} == {5}  # definition, cross_reference, obligation, exception, other
    assert naive["p_holm"] == pytest.approx(min(1.0, 5 * 8 / 32)) and naive["significant"] is False
    assert all(np.isnan(r["p_holm"]) and r["significant"] == "" for r in out if r["type"] not in st.TYPE_KEYS)
    assert {r["effect"] for r in out} == {"defs-none|B=2500|naive|rerank=False",
                                           "defs-none|B=2500|struct_a|rerank=False", "defs-none|B=2500|pooled"}


def test_effects_on_query_precision_and_missing_values():
    spans, rows = synthetic(et.PRECISION_FIELD)
    out = et.effect_rows(spans, rows, "cuad", et.PRECISION_FIELD, n_boot=50, n_perm=50)
    assert {r["metric"] for r in out} == {"query_p_unique"}
    assert pick(out, "definition", "equal")["mean_diff"] == pytest.approx(0.3)
    with pytest.raises(ValueError, match="missing"):
        et.effect_rows(spans, rows[:-1], "cuad", et.PRECISION_FIELD, n_boot=10, n_perm=10)
    with pytest.raises(ValueError, match="none"):
        et.effect_rows(spans, [r for r in rows if r["mode"] != "none"], "cuad", et.PRECISION_FIELD, n_boot=10,
                       n_perm=10)
    assert et.effect_rows(spans, rows, "legalbenchrag") == []  # no spans of that dataset


def test_sign_flip_with_random_flips_agrees_with_enumeration():
    """More than 12 documents: random flips; a constant gain in every document can only be matched by all signs equal."""
    spans = [{"span_id": f"s{i}", "dataset": "cuad", "doc_id": f"d{i}", "weight": 1.0 + i, **labels("definition")}
             for i in range(14)]
    rows = [{"span_id": s["span_id"], "dataset": "cuad", "chunking": "naive", "retriever": "bm25", "rerank": False,
             "mode": mode, "budget": 2500, et.SPAN_FIELD: 0.1 + 0.2 * (mode == "defs")}
            for s in spans for mode in ("none", "defs")]
    out = et.effect_rows(spans, rows, "cuad", n_boot=50, n_perm=2000, seed=1)
    row = pick(out, "definition")
    assert row["mean_diff"] == pytest.approx(0.2)
    assert row["ci_low"] == pytest.approx(0.2) and row["ci_high"] == pytest.approx(0.2)
    assert row["p_value"] <= 3 / 2001  # 2 of 2^14 patterns; the +1 correction gives at least 1 / 2001
    assert row["significant"] is True and row["holm_m"] == 1


def test_added_rows_average_over_settings():
    spans, rows = synthetic()
    out = et.added_rows(spans, rows, "cuad", budget=2500)
    row = next(r for r in out if r["type"] == "definition" and r["weighting"] == "weighted")
    assert (row["mode"], row["n_spans"], row["n_settings"]) == ("defs", 3, 2)
    assert row["mean_added_chars"] == pytest.approx(50.0) and row["mean_n_added"] == pytest.approx(0.5)
    assert row["share_added"] == pytest.approx(0.5) and row["share_added_any_setting"] == pytest.approx(1.0)
    other = next(r for r in out if r["type"] == "other" and r["weighting"] == "equal")
    assert other["mean_added_chars"] == 0.0 and other["share_added_any_setting"] == 0.0
    assert et.added_rows(spans, rows, "cuad", budget=500) == []  # no rows at that budget


def test_settings_come_from_the_stored_run_unless_given():
    stored = {"chunking": ["naive", "struct_a"], "retriever": None, "rerank": "both", "budgets": [500, 2500],
              "modes": ["defs"], "max_def_chars": 1000, "max_ref_chars": 800}
    config = {"chunking": ["naive", "rcts", "struct_a"], "retrievers": ["bm25", "dense_generic"],
              "rerank": [False, True]}
    blank = dict.fromkeys(["chunking", "retriever", "rerank", "budgets", "modes", "max_def_chars", "max_ref_chars"])
    args = type("Args", (), blank)
    assert et.resolve_settings(stored, config, args) == {
        "chunking": ["naive", "struct_a"], "retriever": ["bm25", "dense_generic"], "rerank": [False, True],
        "budgets": [500, 2500], "modes": ["none", "defs"], "max_def_chars": 1000, "max_ref_chars": 800,
        "stoplist": None}
    with_list = {**stored, "modes": ["defs_stoplist"], "stoplist_terms": ["agreement"]}
    assert et.resolve_settings(with_list, config, args)["stoplist"] == ["agreement"]
    given = type("Args", (), {**blank, "chunking": ["rcts"], "rerank": "no", "max_def_chars": 0, "budgets": [100]})
    resolved = et.resolve_settings(stored, config, given)
    assert (resolved["chunking"], resolved["rerank"], resolved["max_def_chars"], resolved["budgets"]) == (
        ["rcts"], [False], 0, [100])


def test_read_spans_checks_columns_datasets_and_types(tmp_path):
    good = typed_span("s1", "cuad", "q1", "d", TERRITORY, 1.0, "definition")
    path = tmp_path / "types.csv"
    st.write_csv(path, [good], st.SPAN_TYPES_FIELDS)
    assert et.read_spans(path)[0]["span_id"] == "s1"
    assert et.type_rows_of(et.read_spans(path)[0]) == ["definition", "all", "group:definition_reference"]
    st.write_csv(path, [{**good, "dataset": "maud"}], st.SPAN_TYPES_FIELDS)
    with pytest.raises(ValueError, match="no run is defined"):
        et.read_spans(path)
    st.write_csv(path, [{**good, "definition": 0}], st.SPAN_TYPES_FIELDS)
    with pytest.raises(ValueError, match="no type"):
        et.read_spans(path)
    st.write_csv(path, [good, good], st.SPAN_TYPES_FIELDS)
    with pytest.raises(ValueError, match="repeat"):
        et.read_spans(path)


def end_to_end(tmp_path, monkeypatch, change=None):
    """Two small runs with stored expansions, the typed spans and the arguments of main()."""
    documents = {"cuad": {"d": Document("d", CONTRACT, "cuad")},
                 "legalbenchrag": {"l": Document("l", CONTRACT, "legalbenchrag_cuad")}}
    doc_run, corpus_run = tmp_path / "doc-run", tmp_path / "corpus-run"
    write_run(doc_run, "cuad", "document", "d", [TERRITORY, PRICES])
    write_run(corpus_run, "legalbenchrag", "corpus", "l", [TERRITORY])
    write_stored(doc_run, "cuad", documents["cuad"], [500, 2500], change)
    write_stored(corpus_run, "legalbenchrag", documents["legalbenchrag"], [500, 2500])
    spans = [typed_span("s1", "cuad", "q1", "d", TERRITORY, 2.0, "definition"),
             typed_span("s2", "cuad", "q2", "d", PRICES, 1.0, "obligation", "cross_reference"),
             typed_span("s3", "legalbenchrag", "q1", "l", TERRITORY, 1.0, "definition")]
    types = tmp_path / "span_types.csv"
    st.write_csv(types, spans, st.SPAN_TYPES_FIELDS)
    monkeypatch.setattr(et, "load_documents", lambda dataset, subset: documents[dataset])
    out = tmp_path / "out"
    argv = ["--types", str(types), "--corpus", str(corpus_run), "--doc", str(doc_run), "--out", str(out),
            "--log", str(tmp_path / "run.log"), "--n-boot", "40", "--n-perm", "40"]
    return out, argv, (doc_run, corpus_run)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_main_writes_all_outputs_and_leaves_the_runs_alone(tmp_path, monkeypatch):
    out, argv, runs = end_to_end(tmp_path, monkeypatch)
    before = {p: p.read_bytes() for run in runs for p in run.rglob("*") if p.is_file()}
    assert et.main(argv) == 0
    assert {p.name for p in out.iterdir()} == {"span_recall.csv", "reproduction.csv", "effects.csv",
                                               "precision_effects.csv", "added.csv", "settings.json"}
    assert {p: p.read_bytes() for run in runs for p in run.rglob("*") if p.is_file()} == before

    checks = read_csv(out / "reproduction.csv")
    assert {c["status"] for c in checks} == {"OK"} and {c["dataset"] for c in checks} == {"cuad", "legalbenchrag"}
    assert {float(c["max_abs_diff"]) for c in checks} == {0.0}
    rows = read_csv(out / "span_recall.csv")
    assert len(rows) == 3 * 2 * 4 * 2  # spans x rerank x modes x budgets, one splitter and one retriever
    effects = read_csv(out / "effects.csv")
    row = next(r for r in effects if r["dataset"] == "cuad" and r["type"] == "definition" and r["mode"] == "defs"
               and r["scope"] == "pooled" and r["weighting"] == "weighted" and r["budget"] == "2500")
    assert float(row["mean_diff"]) == 1.0 and row["status"] == "planned" and row["n_spans"] == "1"
    refs = next(r for r in effects if r["dataset"] == "cuad" and r["type"] == "cross_reference"
                and r["mode"] == "refs" and r["scope"] == "pooled" and r["weighting"] == "equal"
                and r["budget"] == "500")
    assert float(refs["mean_diff"]) == 1.0
    assert {r["metric"] for r in read_csv(out / "precision_effects.csv")} == {"query_p_unique"}
    assert {r["budget"] for r in read_csv(out / "added.csv")} == {"2500"}
    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    assert settings["n_boot"] == 40 and settings["n_perm"] == 40 and settings["seed"] == 0
    assert settings["runs"]["cuad"]["settings"]["max_def_chars"] == 1000
    assert len(settings["types_sha256"]) == 64 and len(settings["runs"]["cuad"]["stored_per_query_sha256"]) == 64
    assert "wrote" in (tmp_path / "run.log").read_text(encoding="utf-8")

    # a folder that is not empty is refused, and nothing in it changes
    kept = {p.name: p.read_bytes() for p in out.iterdir()}
    assert et.main(argv) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == kept
    assert et.main([*argv, "--overwrite"]) == 0


def test_main_stops_when_the_stored_run_is_not_reproduced(tmp_path, monkeypatch):
    def change(rows):
        rows[5]["precision_unique"] += 0.01

    out, argv, _ = end_to_end(tmp_path, monkeypatch, change)
    assert et.main(argv) == 2
    assert [p.name for p in out.iterdir()] == ["reproduction.csv"]  # no statistics from a run that does not match
    failed = [c for c in read_csv(out / "reproduction.csv") if c["status"] != "OK"]
    assert [(c["dataset"], c["field"], c["n_different"]) for c in failed] == [("cuad", "precision_unique", "1")]
    assert "NOT reproduced" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_main_refuses_a_run_of_the_wrong_scope_or_dataset(tmp_path, monkeypatch):
    out, argv, (doc_run, corpus_run) = end_to_end(tmp_path, monkeypatch)
    swap = {str(doc_run): str(corpus_run), str(corpus_run): str(doc_run)}
    swapped = [swap.get(a, a) for a in argv]
    with pytest.raises(ValueError, match="retrieval scope"):
        et.main(swapped)
    assert not out.exists()
