import math

import numpy as np
import pytest

from src.annotation import qualification_test as qt
from src.annotation import span_types as st


def labels(*on):
    return {k: int(k in on) for k in st.TYPE_KEYS}


def test_groups_follow_team_decisions():
    assert qt.a17_group(labels("exception")) == qt.QUALIFICATION
    assert qt.a17_group(labels("condition", "definition")) == qt.QUALIFICATION
    # qualification takes precedence over the rule labels; that is a mixed span
    assert qt.a17_group(labels("obligation", "exception")) == qt.QUALIFICATION
    assert qt.is_mixed(labels("obligation", "exception"))
    assert qt.is_mixed(labels("prohibition_rule", "condition"))
    assert not qt.is_mixed(labels("condition", "cross_reference"))
    # extra definition, reference or deadline does not change a general rule
    assert qt.a17_group(labels("obligation")) == qt.GENERAL_RULE
    assert qt.a17_group(labels("prohibition_rule", "definition", "cross_reference", "deadline_duration")) == qt.GENERAL_RULE
    assert not qt.is_mixed(labels("obligation"))
    assert qt.a17_group(labels("definition")) == qt.DEFINITION_REFERENCE
    assert qt.a17_group(labels("cross_reference", "deadline_duration")) == qt.DEFINITION_REFERENCE
    assert qt.a17_group(labels("deadline_duration")) == qt.EXCLUDED
    assert qt.a17_group(labels("other")) == qt.EXCLUDED
    assert qt.a17_group(labels("deadline_duration", "other")) == qt.EXCLUDED
    with pytest.raises(ValueError):
        qt.a17_group(labels())


def test_level_groups_put_mixed_in_qualification_and_subgroup():
    assert qt.level_groups(qt.QUALIFICATION, True) == [qt.QUALIFICATION, "qualification_mixed"]
    assert qt.level_groups(qt.QUALIFICATION, False) == [qt.QUALIFICATION, "qualification_pure"]
    assert qt.level_groups(qt.EXCLUDED, False) == []


def test_tercile_cut_points_ties_go_lower():
    cuts = qt.tercile_cuts([10, 20, 30, 40, 50, 60, 70])
    assert cuts == pytest.approx((30.0, 50.0))
    assert qt.length_group(30, cuts) == "short"
    assert qt.length_group(31, cuts) == "medium"
    assert qt.length_group(50, cuts) == "medium"
    assert qt.length_group(51, cuts) == "long"


def span_row(sid, dataset, doc, group_labels, length, weight=1.0):
    return {"span_id": sid, "dataset": dataset, "source": dataset, "category": "", "doc_id": doc,
            "query_id": sid, "start": 0, "end": length, "weight": weight, **group_labels}


def test_grouped_spans_cut_points_only_over_included():
    rows = [span_row("q1", "cuad", "d1", labels("exception"), 100),
            span_row("g1", "cuad", "d1", labels("obligation"), 200),
            span_row("g2", "cuad", "d2", labels("obligation"), 300),
            span_row("x1", "cuad", "d3", labels("other"), 10_000),
            span_row("r1", "cuad", "d3", labels("definition"), 5)]
    spans, cuts = qt.grouped_spans(rows)
    assert cuts["cuad"] == pytest.approx(tuple(np.quantile([100, 200, 300], [1 / 3, 2 / 3])))
    by_id = {s["span_id"]: s for s in spans}
    assert by_id["x1"]["length_group"] == "" and by_id["r1"]["length_group"] == ""
    assert by_id["q1"]["length_group"] == "short" and by_id["g2"]["length_group"] == "long"


def synthetic(n_docs=12, seed=1):
    """Two spans per document: a qualification and a general rule. Qualifications
    lose 0.2 under naive chunking (all retrievers), nothing else changes."""
    rng = np.random.default_rng(seed)
    rows, recall = [], {}
    for d in range(n_docs):
        for kind, lab in (("q", labels("exception", "obligation" if d % 2 else "condition")),
                          ("g", labels("obligation"))):
            sid = f"{kind}{d}"
            rows.append(span_row(sid, "cuad", f"doc{d}", lab, 100 + 37 * d + (5 if kind == "q" else 0),
                                 weight=1.0 + d % 3))
            base = float(rng.uniform(0.4, 0.8))
            for r in qt.RETRIEVERS:
                for c, rr in qt.CONFIGS:
                    recall[(sid, c, r, rr)] = base - (0.2 if (kind == "q" and c == "naive") else 0.0)
    spans, _ = qt.grouped_spans(rows)
    return spans, recall


def test_delta_is_weighted_group_difference():
    spans, recall = synthetic()
    out = qt.analyze_dataset(spans, recall, "cuad", n_boot=200, seed=0)
    row = next(r for r in out["deltas"] if r["weighting"] == "weighted" and r["length_group"] == "all"
               and r["comparison"] == "main" and r["retriever"] == "bm25" and r["chunking"] == "struct_a"
               and not r["rerank"])
    q = [s for s in spans if s["group"] == qt.QUALIFICATION]
    g = [s for s in spans if s["group"] == qt.GENERAL_RULE]
    wmean = lambda ss: (sum(s["weight"] * recall[(s["span_id"], "struct_a", "bm25", False)] for s in ss)  # noqa: E731
                        / sum(s["weight"] for s in ss))
    assert row["delta"] == pytest.approx(wmean(q) - wmean(g))
    assert row["ci_low"] <= row["delta"] <= row["ci_high"]
    eq = next(r for r in out["deltas"] if r["weighting"] == "equal" and r["length_group"] == "all"
              and r["comparison"] == "main" and r["retriever"] == "bm25" and r["chunking"] == "struct_a"
              and not r["rerank"])
    mean = lambda ss: np.mean([recall[(s["span_id"], "struct_a", "bm25", False)] for s in ss])  # noqa: E731
    assert eq["delta"] == pytest.approx(mean(q) - mean(g))


def test_contrasts_detect_relative_loss_and_holm_over_retrievers():
    spans, recall = synthetic()
    out = qt.analyze_dataset(spans, recall, "cuad", n_boot=500, seed=0)
    main = [r for r in out["contrasts"] if r["weighting"] == "weighted" and r["length_group"] == "all"
            and r["comparison"] == "main"]
    assert len(main) == 5 * 3
    for r in main:
        if r["chunking"] == "naive":
            assert r["contrast"] == pytest.approx(-0.2)
            assert r["ci_high"] < 0 and r["p_value"] < 0.01 and r["significant"] is True
        else:  # A with rerank: identical to the reference
            assert r["contrast"] == pytest.approx(0.0)
        assert r["holm_m"] == 5
    # the same bootstrap for every configuration: the naive contrast has no spread
    naive = next(r for r in main if r["chunking"] == "naive" and not r["rerank"])
    assert naive["ci_low"] == pytest.approx(naive["ci_high"])


def test_mixed_and_pure_subgroups_and_levels():
    spans, recall = synthetic()
    out = qt.analyze_dataset(spans, recall, "cuad", n_boot=100, seed=0)
    comparisons = {(r["comparison"], r["n_qualification"]) for r in out["deltas"] if r["length_group"] == "all"}
    assert comparisons == {("main", 12), ("mixed", 6), ("pure", 6)}
    groups = {r["group"] for r in out["levels"]}
    assert groups == set(qt.LEVEL_GROUPS)
    defref = [r for r in out["levels"] if r["group"] == qt.DEFINITION_REFERENCE]
    assert all(r["n_spans"] == 0 and math.isnan(r["mean_r_unique"]) for r in defref)


def test_length_group_without_one_type_is_na():
    rows = [span_row("q1", "cuad", "d1", labels("exception"), 10), span_row("q2", "cuad", "d2", labels("condition"), 11),
            span_row("g1", "cuad", "d3", labels("obligation"), 1000), span_row("g2", "cuad", "d4", labels("obligation"), 1001),
            span_row("g3", "cuad", "d5", labels("obligation"), 1002), span_row("q3", "cuad", "d6", labels("exception"), 1003)]
    spans, _ = qt.grouped_spans(rows)
    recall = {(s["span_id"], c, r, rr): 0.5 for s in spans for r in qt.RETRIEVERS for c, rr in qt.CONFIGS}
    out = qt.analyze_dataset(spans, recall, "cuad", n_boot=50, seed=0)
    short = [r for r in out["deltas"] if r["length_group"] == "short" and r["comparison"] == "main"]
    assert short and all(r["n_general_rule"] == 0 and math.isnan(r["delta"]) for r in short)
    short_c = [r for r in out["contrasts"] if r["length_group"] == "short"]
    assert all(math.isnan(r["contrast"]) and math.isnan(r["p_holm"]) for r in short_c)


def test_nominal_kappa_and_group_agreement():
    assert qt.cohen_kappa_nominal(list("aabb"), list("aabb")) == pytest.approx(1.0)
    # po = 0.5, pe = 0.5 -> 0
    assert qt.cohen_kappa_nominal(list("abab"), list("aabb")) == pytest.approx(0.0)
    assert math.isnan(qt.cohen_kappa_nominal(list("aa"), list("aa")))
    done = lambda *on: {**labels(*on), "done": True, "comment": ""}  # noqa: E731
    a = {"s1": done("exception", "obligation"), "s2": done("obligation"), "s3": done("other"), "s4": done("definition")}
    b = {"s1": done("exception"), "s2": done("obligation", "definition"), "s3": done("deadline_duration"),
         "s4": done("obligation")}
    info, confusion, per_span = qt.group_agreement(a, b)
    # different type labels, but only s4 differs in A1.7 group
    assert info["n"] == 4 and info["percent_agreement"] == pytest.approx(75.0)
    expected_pe = (1 * 1 + 1 * 2 + 1 * 1 + 1 * 0) / 16
    assert info["kappa"] == pytest.approx((0.75 - expected_pe) / (1 - expected_pe))
    row = next(r for r in confusion if r["annotator_a"] == qt.DEFINITION_REFERENCE)
    assert row["b_general_rule"] == 1
    assert [p["agree"] for p in per_span] == [1, 1, 1, 0]


def sampled(n, pilot_every=10):
    return [st.SampledSpan(span_id=f"a1-{i:03d}", dataset="cuad", query_id=f"q{i}", span_index=0, source="cuad",
                           category="C", doc_id=f"d{i}", start=0, end=20, length=20, stratum="cuad/C",
                           stratum_queries=10, stratum_sample=5, weight=2.0, pilot=int(i % pilot_every == 0), lawyer=0)
            for i in range(1, n + 1)]


def test_second_sample_reproducible_non_pilot_and_xlsx(tmp_path):
    sample = sampled(200)
    first = qt.draw_second(sample, 50, seed=2027)
    assert len(first) == 50 and len({s.span_id for s in first}) == 50
    assert all(s.pilot == 0 for s in first)
    assert [s.span_id for s in qt.draw_second(sample, 50, seed=2027)] == [s.span_id for s in first]
    texts = {("cuad", s.doc_id): "x" * 100 + "SPAN TEXT " * 2 + "y" * 100 for s in first}
    questions = {("cuad", s.query_id): "Q?" for s in first}
    out = tmp_path / "second.xlsx"
    assert qt.write_second_file(out, first, texts, questions) == 50
    header, rows = st.read_table(out)
    assert header == st.EXPORT_FIELDS
    assert {r["span_id"] for r in rows} == {s.span_id for s in first}
    assert all(r[c] == "" for r in rows for c in st.TYPE_COLUMNS)  # no labels shown
    from openpyxl import load_workbook
    ws = load_workbook(out).worksheets[0]
    assert len(ws.data_validations.dataValidation) == len(st.TYPE_COLUMNS)
    with pytest.raises(FileExistsError):
        qt.write_second_file(out, first, texts, questions)


def test_holm_skips_na_rows():
    rows = [{"dataset": "d", "weighting": "w", "length_group": "all", "comparison": "main", "chunking": "naive",
             "rerank": False, "p_value": p} for p in (0.01, 0.04, math.nan)]
    qt.apply_holm(rows)
    assert rows[0]["p_holm"] == pytest.approx(0.02) and rows[1]["p_holm"] == pytest.approx(0.04)
    assert rows[0]["holm_m"] == 2 and math.isnan(rows[2]["p_holm"])
