import csv

import pytest

from src.eval import error_labels as el


def auto_row(sid, dataset="cuad", kind="demoted", **kw):
    row = {"sample_id": sid, "kind": kind, "dataset": dataset, "source": dataset, "category": "c", "doc_id": "d",
           "chunking": "naive" if kind == "demoted" else "", "retriever": "bm25" if kind == "demoted" else "",
           "first_rank": "1", "rerank_rank": "9", "start": "0", "end": "100", "span_start": "0", "span_end": "100",
           "fragment": "", "fragment_naive": "", "fragment_struct_a": "", "ext_definition": "0", "ext_reference": "0",
           "lexical_zero": "0", "query_coverage": "0.5", "entrant_generality": "", "generality_top5": ""}
    row.update(kw)
    return row


def test_indicators_per_cause_and_kind():
    assert el.indicator("boundary_cut", "demoted", {"fragment": "1"}) == 1
    assert el.indicator("boundary_cut", "missed", {"fragment_naive": "0", "fragment_struct_a": "1"}) == 1
    assert el.indicator("boundary_cut", "missed", {"fragment_naive": "", "fragment_struct_a": ""}) is None
    assert el.indicator("needs_definition", "demoted", {"ext_definition": "0", "ext_reference": "1"}) == 1
    assert el.indicator("lexical_mismatch", "missed", {"lexical_zero": "0"}) == 0
    assert el.indicator("other", "missed", {}) is None


def test_kappa_and_flags():
    assert el.kappa([1, 1, 0, 0], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert el.kappa([1, 0, 1, 0], [0, 1, 0, 1]) == pytest.approx(-1.0)
    assert el.kappa([1, 1], [1, 1]) is None
    assert el.flags("Oznaka je sporna.") == {"gold_questioned": 1, "no_visible_cause": 0}
    assert el.flags("Uzrok nije vidljiv.")["no_visible_cause"] == 1
    # "nije vidljiva veza" (the link is not visible) is not a remark about the cause
    assert el.flags("Bez 9.4(b) nije vidljiva veza.") == {"gold_questioned": 0, "no_visible_cause": 0}


def test_validate_refuses_changed_columns_and_unknown_causes():
    given = [{"sample_id": f"s{i}", "question": "q", "cause": "", "comment": ""} for i in range(el.N_PER_SAMPLE)]
    ok = [dict(r, cause="other") for r in given]
    assert el.validate(ok, given, "demoted") == []
    bad = [dict(r) for r in ok]
    bad[0]["question"], bad[1]["cause"] = "changed", "typo"
    problems = el.validate(bad, given, "demoted")
    assert len(problems) == 2 and "question" in problems[0] and "typo" in problems[1]
    assert el.validate(ok[:-1], given, "demoted")[0].startswith("demoted: 39 returned")


def test_counts_agreement_and_examples():
    auto = {
        "d1": auto_row("d1", fragment="1", end="300"),
        "d2": auto_row("d2", fragment="1", end="120", dataset="legalbenchrag"),
        "d3": auto_row("d3", fragment="0", lexical_zero="1", chunking="struct_a"),
        "m1": auto_row("m1", kind="missed", span_end="90", ext_definition="1"),
        "m2": auto_row("m2", kind="missed", span_end="10", ext_definition="1", generality_top5="0.4"),
    }
    returned = {
        "demoted": [{"sample_id": "d1", "cause": "boundary_cut", "comment": "a", "question": "Q; core?", "passage": "p1"},
                    {"sample_id": "d2", "cause": "boundary_cut", "comment": "b", "question": "q", "passage": "p2"},
                    {"sample_id": "d3", "cause": "lexical_mismatch", "comment": "c", "question": "q", "passage": "p3"}],
        "missed": [{"sample_id": "m1", "cause": "needs_definition", "comment": "d", "question": "q", "span": "s1"},
                   {"sample_id": "m2", "cause": "needs_definition", "comment": "Oznaka je sporna", "question": "q", "span": "s"}],
    }
    texts = {("cuad", "d"): "x" * 1000, ("legalbenchrag", "d"): "x" * 1000}
    rows = el.merge(returned, auto, texts)
    assert rows[0]["position"] == 0.0 and rows[0]["length"] == 300 and rows[0]["text"] == "p1"
    counts = {(r["kind"], r["group"], r["value"], r["cause"]): r for r in el.cause_counts(rows)}
    assert counts[("demoted", "all", "all", "boundary_cut")]["count"] == 2
    assert counts[("demoted", "all", "all", "boundary_cut")]["share"] == pytest.approx(2 / 3, abs=1e-4)
    assert counts[("demoted", "chunking", "struct_a", "lexical_mismatch")]["count"] == 1
    assert counts[("missed", "dataset", "cuad", "needs_definition")]["n"] == 2
    agree = {(r["kind"], r["dataset"], r["cause"], r["measure"]): r for r in el.agreement(rows)}
    cut = agree[("demoted", "all", "boundary_cut", "binary indicator")]
    assert (cut["fires_label"], cut["n_label"], cut["fires_other"], cut["kappa"]) == (2, 2, 0, 1.0)
    lex = agree[("demoted", "all", "lexical_mismatch", "query_coverage")]
    assert lex["mean_label"] == 0.5 and lex["n_label"] == 1
    fl = {(r["kind"], r["cause"]): r for r in el.flag_counts(rows)}
    assert fl[("missed", "needs_definition")]["gold_questioned"] == 1
    ex = el.select_examples(rows)
    # boundary cut is the most frequent named cause; the shortest text of at least 80 characters wins
    assert [(e["cause"], e["sample_id"]) for e in ex] == [("boundary_cut", "d2"), ("needs_definition", "m1"),
                                                         ("lexical_mismatch", "d3")]
    assert ex[2]["indicator_agrees"] == 1


def test_main_writes_outputs(tmp_path, monkeypatch):
    given_dir = tmp_path / "given"
    given_dir.mkdir()
    auto_dir = tmp_path / "auto"
    for kind in ("demoted", "missed"):
        rows = [{"sample_id": f"{kind}-{i:03d}", "question": "q", "passage" if kind == "demoted" else "span": "t",
                 "cause": "", "comment": ""} for i in range(1, el.N_PER_SAMPLE + 1)]
        with open(given_dir / f"{kind}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(tmp_path / f"{kind}_returned.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows([dict(r, cause="other", comment="x") for r in rows])
    for ds in el.DATASETS:
        (auto_dir / ds).mkdir(parents=True)
        rows = [auto_row(f"{kind}-{i:03d}", dataset=ds, kind=kind) for kind in ("demoted", "missed")
                for i in range(1, el.N_PER_SAMPLE + 1) if (i <= 20) == (ds == "legalbenchrag")]
        with open(auto_dir / ds / "sample_auto.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    out = tmp_path / "out"
    code = el.main(["--demoted", str(tmp_path / "demoted_returned.csv"), "--missed", str(tmp_path / "missed_returned.csv"),
                    "--given", str(given_dir), "--auto", str(auto_dir), "--out", str(out), "--no-texts",
                    "--log", str(tmp_path / "log.log")])
    assert code == 0
    assert {p.name for p in out.iterdir()} >= {"labels.csv", "causes.csv", "agreement.csv", "flags.csv", "examples.csv"}
