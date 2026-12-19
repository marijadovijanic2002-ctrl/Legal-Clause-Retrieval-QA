import numpy as np
import pytest

from src.annotation import span_types as st
from src.annotation import type_coverage as tc


def labels(*on):
    return {k: int(k in on) for k in st.TYPE_KEYS}


def span(sid, doc, lab, weight):
    return {"span_id": sid, "dataset": "cuad", "doc_id": doc, "weight": weight, **lab}


def test_type_members_multi_label_all_and_group():
    assert tc.type_members(labels("obligation", "exception")) == ["obligation", "exception", "all", "group:qualification"]
    assert tc.type_members(labels("obligation")) == ["obligation", "all", "group:general_rule"]
    assert tc.type_members(labels("other")) == ["other", "all"]  # excluded from the A1.7 groups


def synthetic():
    spans = [span("s1", "d1", labels("obligation", "exception"), 1.0), span("s2", "d1", labels("obligation"), 3.0),
             span("s3", "d2", labels("condition"), 2.0), span("s4", "d3", labels("other"), 1.0)]
    recall = {"s1": 0.2, "s2": 0.6, "s3": 1.0, "s4": 0.0}
    rows = []
    for s in spans:
        for c in ("naive", "struct_a"):
            for rr in (False, True):
                r = recall[s["span_id"]] + (0.1 if rr else 0.0) * (s["span_id"] == "s1")
                rows.append({"span_id": s["span_id"], "dataset": "cuad", "chunking": c, "retriever": "bm25",
                             "rerank": rr, "cut": "chars", "depth": tc.BUDGET, "span_recall": r,
                             "query_precision_unique": 0.5})
    return spans, rows


def test_weighted_means_per_type_and_effects():
    spans, rows = synthetic()
    summary, effects = tc.summarize_dataset(spans, rows, "cuad", n_boot=200, seed=0)
    get = lambda t, w, rr=False: next(r for r in summary if r["type"] == t and r["weighting"] == w  # noqa: E731
                                      and r["chunking"] == "struct_a" and r["rerank"] == rr)
    assert get("obligation", "weighted")["r_unique"] == pytest.approx((1.0 * 0.2 + 3.0 * 0.6) / 4.0)
    assert get("obligation", "equal")["r_unique"] == pytest.approx(0.4)
    assert get("obligation", "weighted")["n_spans"] == 2 and get("obligation", "weighted")["n_docs"] == 1
    assert get("all", "weighted")["r_unique"] == pytest.approx((0.2 + 1.8 + 2.0 + 0.0) / 7.0)
    assert get("group:qualification", "equal")["r_unique"] == pytest.approx(0.6)
    assert get("exception", "weighted")["p_unique"] == pytest.approx(0.5)
    assert not any(r["type"] == "definition" for r in summary)  # no span of that type
    row = get("all", "weighted")
    assert row["r_unique_low"] <= row["r_unique"] <= row["r_unique_high"]
    rr = next(e for e in effects if e["type"] == "exception" and e["effect"] == "rerank_a" and e["weighting"] == "equal")
    assert rr["mean_diff"] == pytest.approx(0.1)
    assert rr["ci_low"] == pytest.approx(0.1) and rr["ci_high"] == pytest.approx(0.1)
    split = next(e for e in effects if e["type"] == "obligation" and e["effect"] == "a_minus_fixed")
    assert split["mean_diff"] == pytest.approx(0.0)
    assert all(np.isnan(e["p_holm"]) for e in effects if e["type"] in ("all", "group:qualification"))
    assert {e["holm_m"] for e in effects if e["type"] in st.TYPE_KEYS} == {4}  # 4 types present x 1 retriever


def test_missing_values_are_an_error():
    spans, rows = synthetic()
    with pytest.raises(ValueError):
        tc.summarize_dataset(spans, rows[:-1], "cuad", n_boot=10)


def test_decisions_need_another_out_dir(tmp_path):
    from src.annotation import type_coverage as tc

    assert tc.main(["--decisions", "d.xlsx", "--log", str(tmp_path / "log")]) == 1
    assert "pre-registered labels" in (tmp_path / "log").read_text(encoding="utf-8")
