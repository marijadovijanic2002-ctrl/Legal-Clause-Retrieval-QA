import csv
import json

import pytest

from src.annotation import span_types as st
from src.eval import error_types as et


def labels(*on):
    return {k: int(k in on) for k in st.TYPE_KEYS}


def span(sid, query, doc, start, end, weight, *types, dataset="cuad"):
    return {"span_id": sid, "dataset": dataset, "query_id": query, "span_index": 0, "source": dataset,
            "category": "", "doc_id": doc, "start": start, "end": end, "weight": weight, **labels(*types)}


def cause(query, doc, start, end, dataset="cuad", **values):
    row = {"dataset": dataset, "query_id": query, "doc_id": doc, "span_start": start, "span_end": end, "missed": 0,
           "span_len": end - start, "fragment_naive": 0, "fragment_struct_a": 0, "ext_definition": 0,
           "ext_reference": 0, "lexical_zero": 0, "query_coverage": 0.5}
    row.update(values)
    return row


def passage(query, doc, start, end, chunking, retriever, demoted, mechanism="", first_rank=1, dataset="cuad"):
    return {"dataset": dataset, "query_id": query, "doc_id": doc, "chunking": chunking, "retriever": retriever,
            "start": start, "end": end, "first_rank": first_rank, "demoted": demoted, "mechanism": mechanism}


def pick(rows, **kw):
    found = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(found) == 1, (kw, len(found))
    return found[0]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def test_members_are_types_all_and_one_of_four_groups():
    assert et.members(labels("obligation", "condition")) == ["obligation", "condition", "all", "group:qualification"]
    assert et.members(labels("prohibition_rule", "cross_reference")) == [
        "prohibition_rule", "cross_reference", "all", "group:general_rule"]
    assert et.members(labels("definition")) == ["definition", "all", "group:definition_reference"]
    assert et.members(labels("other")) == ["other", "all", "group:excluded"]
    assert et.TYPE_ROWS[-4:] == ["group:qualification", "group:general_rule", "group:definition_reference",
                                 "group:excluded"]
    assert et.DIFF == "diff:qualification-general_rule"
    assert et.DIFFS[et.DIFF] == ("group:qualification", "group:general_rule")
    assert et.DIFFS["diff:condition-rest"] == ("condition", "rest:condition")
    assert len(et.LEVEL_ROWS) == 8 + 1 + 4 + 8 and len(et.DIFFS) == 1 + 8


def test_spans_join_exactly_and_the_rest_is_listed_with_the_reason():
    spans = [span("s1", "q1", "d1", 10, 50, 1.0, "obligation"),
             span("s2", "q2", "d2", 100, 200, 1.0, "condition"),      # merged with a touching gold span
             span("s3", "q3", "d3", 0, 5, 1.0, "other"),              # query absent from the causes
             span("s4", "q4", "d4", 0, 5, 1.0, "other"),              # other offsets in the query
             span("s5", "q5", "d5", 90, 130, 1.0, "definition"),      # overlaps without lying inside
             span("s6", "q1", "d1", 10, 50, 1.0, "obligation", dataset="legalbenchrag")]  # same key, other dataset
    causes = [cause("q1", "d1", 10, 50, missed=1, lexical_zero=1), cause("q2", "d2", 100, 300),
              cause("q4", "d4", 40, 60), cause("q5", "d5", 100, 300)]
    linked = {r["span_id"]: r for r in et.link_spans(spans, causes)}
    assert [linked[s]["join"] for s in ("s1", "s2", "s3", "s4", "s5", "s6")] == [
        "exact", "none", "none", "none", "none", "none"]
    assert linked["s1"]["missed"] == 1 and linked["s1"]["lexical_zero"] == 1 and linked["s1"]["join_note"] == ""
    assert linked["s1"]["group"] == "general_rule" and linked["s1"]["status"] == "EXPLORATORY"
    assert linked["s2"]["join_note"] == "lies inside the merged gold span [100, 300) of the query"
    assert linked["s3"]["join_note"] == "the query has no row in missed_spans.csv"
    assert linked["s4"]["join_note"].startswith("no span with these offsets")
    assert linked["s5"]["join_note"] == "overlaps the merged gold spans [100, 300)"
    assert "missed" not in linked["s2"]  # no indicator is borrowed from the merged span


def test_a_span_listed_twice_in_the_causes_is_an_error():
    with pytest.raises(ValueError, match="twice"):
        et.link_spans([], [cause("q1", "d1", 10, 50), cause("q1", "d1", 10, 50)])


def five_spans():
    spans = [span("s1", "q1", "d1", 0, 100, 1.0, "obligation", "exception"),   # qualification
             span("s2", "q2", "d1", 0, 300, 3.0, "obligation"),                # general rule
             span("s3", "q3", "d2", 0, 200, 2.0, "condition"),                 # qualification
             span("s4", "q4", "d3", 0, 40, 1.0, "other"),                      # excluded
             span("s5", "q5", "d2", 0, 60, 2.0, "definition")]                 # definition or reference
    causes = [cause("q1", "d1", 0, 100, missed=1, query_coverage=0.2),
              cause("q2", "d1", 0, 300, query_coverage=0.6, lexical_zero="", ext_definition=1),
              cause("q3", "d2", 0, 200, query_coverage=1.0),
              cause("q4", "d3", 0, 40, missed=1, query_coverage=0.0, lexical_zero=1),
              cause("q5", "d2", 0, 60, query_coverage=0.4)]
    return spans, causes


def test_shares_by_type_group_and_weighting():
    spans, causes = five_spans()
    by_type, by_passage = et.dataset_tables("cuad", et.link_spans(spans, causes), [], n_boot=300, seed=0)
    get = lambda t, w, m="missed": pick(by_type, type=t, weighting=w, measure=m)  # noqa: E731

    assert get("obligation", "weighted")["value"] == pytest.approx(1.0 / 4.0)
    assert get("obligation", "equal")["value"] == pytest.approx(0.5)
    row = get("obligation", "weighted")
    assert (row["n_spans"], row["n_positive"], row["n_docs"], row["sum_weight"]) == (2, 1, 1, 4.0)
    assert get("all", "weighted")["value"] == pytest.approx(2.0 / 9.0)
    assert get("all", "equal")["value"] == pytest.approx(2.0 / 5.0)
    assert get("group:qualification", "weighted")["value"] == pytest.approx(1.0 / 3.0)
    assert get("group:general_rule", "weighted")["value"] == 0.0
    assert get("group:excluded", "weighted")["value"] == 1.0 and get("group:excluded", "weighted")["n_spans"] == 1
    assert get("group:definition_reference", "equal")["n_spans"] == 1

    diff = get(et.DIFF, "weighted")
    assert diff["value"] == pytest.approx(1.0 / 3.0)
    assert (diff["n_spans"], diff["n_spans_ref"], diff["n_docs"], diff["n_docs_ref"]) == (2, 1, 2, 1)
    assert diff["n_positive"] == "" and diff["sum_weight"] == ""

    # each type against the spans without it
    rest = get("rest:obligation", "weighted")
    assert rest["value"] == pytest.approx(1.0 / 5.0) and (rest["n_spans"], rest["n_positive"]) == (3, 1)
    against_rest = get("diff:obligation-rest", "weighted")
    assert against_rest["value"] == pytest.approx(1.0 / 4.0 - 1.0 / 5.0)
    assert (against_rest["n_spans"], against_rest["n_spans_ref"]) == (2, 3)
    assert get("diff:obligation-rest", "equal")["value"] == pytest.approx(1.0 / 2.0 - 1.0 / 3.0)
    assert get("diff:deadline_duration-rest", "equal")["value"] != get("diff:deadline_duration-rest", "equal")["value"]

    # means of continuous measures, without a count of positives
    cov = get("group:qualification", "weighted", "query_coverage")
    assert cov["value"] == pytest.approx((1.0 * 0.2 + 2.0 * 1.0) / 3.0) and cov["n_positive"] == ""
    assert get("all", "equal", "span_len")["value"] == pytest.approx((100 + 300 + 200 + 40 + 60) / 5)

    row = get("all", "weighted")
    assert row["ci_low"] <= row["value"] <= row["ci_high"] and row["n_boot_valid"] == 300
    assert get("group:excluded", "weighted")["n_boot_valid"] < 300  # draws without the one excluded span are dropped
    assert {r["status"] for r in by_type} == {"EXPLORATORY"} and {r["dataset"] for r in by_type} == {"cuad"}
    assert not any("p_value" in r for r in by_type)
    # no passages: the passage table still shows every cell, as empty
    assert all(r["n_passages"] == 0 for r in by_passage)
    assert len(by_passage) == 2 * 6 * 2 * (len(et.LEVEL_ROWS) + len(et.DIFFS))
    assert len(by_type) == 2 * 8 * (len(et.LEVEL_ROWS) + len(et.DIFFS))


def test_a_missing_indicator_leaves_the_span_out_of_that_measure_only():
    spans, causes = five_spans()
    by_type, _ = et.dataset_tables("cuad", et.link_spans(spans, causes), [], n_boot=50, seed=0)
    assert pick(by_type, type="all", weighting="equal", measure="missed")["n_spans"] == 5
    lexical = pick(by_type, type="all", weighting="equal", measure="lexical_zero")
    assert lexical["n_spans"] == 4 and lexical["value"] == pytest.approx(0.25)
    assert pick(by_type, type="group:general_rule", weighting="equal", measure="lexical_zero")["n_spans"] == 0
    assert pick(by_type, type=et.DIFF, weighting="equal", measure="lexical_zero")["n_boot_valid"] == 0


def test_spans_that_do_not_join_are_left_out_of_the_span_table():
    spans, causes = five_spans()
    linked = et.link_spans(spans, causes[:-1])  # s5 has no row
    assert [s["join"] for s in linked] == ["exact"] * 4 + ["none"]
    by_type, _ = et.dataset_tables("cuad", linked, [], n_boot=50, seed=0)
    assert pick(by_type, type="all", weighting="equal", measure="missed")["n_spans"] == 4
    assert pick(by_type, type="definition", weighting="equal", measure="missed")["n_spans"] == 0
    assert pick(by_type, type="definition", weighting="equal", measure="missed")["value"] != \
        pick(by_type, type="definition", weighting="equal", measure="missed")["value"]  # nan


def test_the_difference_is_paired_within_the_draws():
    spans, causes = [], []
    for i, x in enumerate([0.0, 0.2, 0.5, 0.7, 0.9, 1.0]):
        spans += [span(f"q{i}", f"qa{i}", f"d{i}", 0, 10, 1.0, "condition"),
                  span(f"g{i}", f"qb{i}", f"d{i}", 0, 10, 1.0, "obligation")]
        causes += [cause(f"qa{i}", f"d{i}", 0, 10, query_coverage=x), cause(f"qb{i}", f"d{i}", 0, 10, query_coverage=x)]
    by_type, _ = et.dataset_tables("cuad", et.link_spans(spans, causes), [], n_boot=400, seed=1)
    group = pick(by_type, type="group:qualification", weighting="equal", measure="query_coverage")
    assert group["ci_high"] - group["ci_low"] > 0.2  # the levels vary between draws
    diff = pick(by_type, type=et.DIFF, weighting="equal", measure="query_coverage")
    assert diff["value"] == pytest.approx(0.0, abs=1e-12)
    assert diff["ci_low"] == pytest.approx(0.0, abs=1e-12) and diff["ci_high"] == pytest.approx(0.0, abs=1e-12)


def two_spans_with_passages():
    spans = [span("s1", "q1", "d1", 100, 200, 1.0, "exception"), span("s2", "q2", "d2", 0, 50, 3.0, "obligation")]
    causes = [cause("q1", "d1", 100, 200), cause("q2", "d2", 0, 50)]
    cases = [passage("q1", "d1", 150, 250, "naive", "bm25", 1, "same_doc"),
             passage("q1", "d1", 0, 101, "naive", "dense_generic", 0),          # one common character
             passage("q1", "d1", 200, 300, "naive", "bm25", 1, "same_doc"),     # touches the span only
             passage("q3", "d1", 150, 250, "naive", "bm25", 1, "same_doc"),     # query without an A1 span
             passage("q2", "dX", 10, 20, "naive", "bm25", 1, "same_doc"),       # another document
             passage("q2", "d2", 10, 20, "naive", "bm25", 1, "other_span"),
             passage("q2", "d2", 10, 20, "naive", "dense_generic", 1, "same_doc"),
             passage("q2", "d2", 30, 60, "naive", "bm25", 1, "same_doc", first_rank=2),
             passage("q2", "d2", 40, 90, "naive", "dense_generic", 0)]
    return spans, causes, cases


def test_passages_link_to_the_span_of_their_query_by_one_common_character():
    spans, _, cases = two_spans_with_passages()
    linked = et.link_passages(spans, cases)
    assert [(p["span_id"], p["start"], p["retriever"]) for p in linked] == [
        ("s1", 150, "bm25"), ("s1", 0, "dense_generic"), ("s2", 10, "bm25"), ("s2", 10, "dense_generic"),
        ("s2", 30, "bm25"), ("s2", 40, "dense_generic")]
    counts = et.passage_counts(linked)
    assert counts["s1"] == {"passages_naive": 2, "demoted_naive": 1, "passages_struct_a": 0, "demoted_struct_a": 0}
    assert counts["s2"]["passages_naive"] == 4 and counts["s2"]["demoted_naive"] == 3


def test_passage_shares_carry_the_span_weight_and_mechanisms_are_shares_of_the_demoted():
    spans, causes, cases = two_spans_with_passages()
    _, by_passage = et.dataset_tables("cuad", et.link_spans(spans, causes), et.link_passages(spans, cases),
                                      n_boot=200, seed=0)
    get = lambda t, w, m="demoted", c="naive": pick(by_passage, type=t, weighting=w, measure=m, chunking=c)  # noqa: E731

    row = get("all", "weighted")
    assert row["value"] == pytest.approx((1 * 1 + 3 * 3) / (1 * 2 + 3 * 4)) and row["base"] == "passages"
    assert (row["n_passages"], row["n_positive"], row["n_spans"], row["n_docs"]) == (6, 4, 2, 2)
    assert get("all", "equal")["value"] == pytest.approx(4 / 6)
    assert get("group:qualification", "equal")["value"] == pytest.approx(0.5)
    assert get("group:general_rule", "equal")["value"] == pytest.approx(0.75)
    diff = get(et.DIFF, "equal")
    assert diff["value"] == pytest.approx(-0.25)
    assert (diff["n_passages"], diff["n_passages_ref"], diff["n_spans"], diff["n_spans_ref"]) == (2, 4, 1, 1)

    same_doc = get("all", "weighted", "same_doc")
    assert same_doc["base"] == "demoted" and same_doc["n_passages"] == 4 and same_doc["n_positive"] == 3
    assert same_doc["value"] == pytest.approx((1 * 1 + 3 * 2) / (1 * 1 + 3 * 3))
    assert get("all", "equal", "same_doc")["value"] == pytest.approx(3 / 4)
    assert get("all", "equal", "other_span")["value"] == pytest.approx(1 / 4)
    assert get("all", "equal", "no_loss")["value"] == 0.0
    shares = [get("all", "weighted", m)["value"] for m in et.MECHANISMS]
    assert sum(shares) == pytest.approx(1.0)

    empty = get("all", "weighted", c="struct_a")
    assert empty["n_passages"] == 0 and empty["value"] != empty["value"] and empty["n_boot_valid"] == 0
    assert {r["status"] for r in by_passage} == {"EXPLORATORY"}


def test_manual_sample_is_linked_to_the_a1_sample(tmp_path):
    spans, _, cases = two_spans_with_passages()
    write(tmp_path / "missed.csv", [
        {"sample_id": "missed-001", "dataset": "cuad", "query_id": "q1", "span_start": 100, "span_end": 200},
        {"sample_id": "missed-002", "dataset": "cuad", "query_id": "q1", "span_start": 400, "span_end": 450},
        {"sample_id": "missed-003", "dataset": "cuad", "query_id": "q9", "span_start": 100, "span_end": 200},
        {"sample_id": "missed-004", "dataset": "legalbenchrag", "query_id": "q1", "span_start": 100, "span_end": 200}])
    write(tmp_path / "demoted.csv", [
        {"sample_id": "demoted-001", "dataset": "cuad", "query_id": "q2", "chunking": "naive", "retriever": "bm25",
         "first_rank": 2},
        {"sample_id": "demoted-002", "dataset": "cuad", "query_id": "q1", "chunking": "naive", "retriever": "bm25",
         "first_rank": 1},
        {"sample_id": "demoted-003", "dataset": "cuad", "query_id": "q3", "chunking": "naive", "retriever": "bm25",
         "first_rank": 1},
        {"sample_id": "demoted-004", "dataset": "cuad", "query_id": "q2", "chunking": "naive",
         "retriever": "dense_generic", "first_rank": 5}])
    # q1 has two demoted bm25 rows at rank 1 in the fixture; keep the one that touches the span only
    cases = [c for c in cases if not (c["query_id"] == "q1" and c["start"] == 150)]
    rows = {r["sample_id"]: r for r in et.sample_overlap(spans, cases, tmp_path)}
    assert [rows[k]["link"] for k in sorted(rows)] == [
        "overlaps_span", "same_query", "none", "unmatched", "same_span", "same_query", "none", "none"]
    assert rows["missed-001"]["span_id"] == "s1" and rows["missed-002"]["span_id"] == "s1"
    assert rows["demoted-001"]["span_id"] == "s2" and (rows["demoted-001"]["start"], rows["demoted-001"]["end"]) == (30, 60)
    assert rows["demoted-002"]["span_id"] == "s1"          # its passage [200, 300) only touches the span
    assert "span_id" not in rows["demoted-003"] and "start" not in rows["demoted-004"]
    assert et.sample_overlap(spans, cases, tmp_path / "absent") == []


def inputs(tmp_path):
    spans, causes, cases = two_spans_with_passages()
    write(tmp_path / "span_types.csv", spans)
    write(tmp_path / "causes" / "cuad" / "missed_spans.csv", causes)
    write(tmp_path / "causes" / "cuad" / "demoted_cases.csv", cases)
    write(tmp_path / "o11" / "missed.csv", [
        {"sample_id": "missed-001", "dataset": "cuad", "query_id": "q1", "span_start": 100, "span_end": 200}])
    return ["--types", str(tmp_path / "span_types.csv"), "--causes", str(tmp_path / "causes"),
            "--samples", str(tmp_path / "o11"), "--out", str(tmp_path / "out"), "--n-boot", "40",
            "--log", str(tmp_path / "run.log")]


def test_main_writes_every_output_as_exploratory_and_refuses_a_non_empty_folder(tmp_path):
    args = inputs(tmp_path)
    assert et.main(args) == 0
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["by_type.csv", "passages_by_type.csv", "sample_overlap.csv",
                                                     "settings.json", "span_links.csv"]
    for name in ("by_type.csv", "passages_by_type.csv", "sample_overlap.csv", "span_links.csv"):
        rows = et.read_csv(out / name)
        assert rows and {r["status"] for r in rows} == {"EXPLORATORY"}, name
        assert "p_value" not in rows[0] and "p_holm" not in rows[0]
    links = {r["span_id"]: r for r in et.read_csv(out / "span_links.csv")}
    assert links["s1"]["join"] == "exact" and links["s1"]["group"] == "qualification"
    assert (links["s2"]["passages_naive"], links["s2"]["demoted_naive"], links["s2"]["passages_struct_a"]) == ("4", "3", "0")
    empty = pick(et.read_csv(out / "passages_by_type.csv"), type="all", weighting="equal", measure="demoted",
                 chunking="struct_a")
    assert empty["n_passages"] == "0" and empty["value"] == ""  # nan is written as an empty cell

    settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    assert settings["status"] == "EXPLORATORY" and settings["n_boot"] == 40 and settings["seed"] == 0
    assert set(settings["sha256"]) == {str(tmp_path / "span_types.csv"),
                                       str(tmp_path / "causes" / "cuad" / "missed_spans.csv"),
                                       str(tmp_path / "causes" / "cuad" / "demoted_cases.csv"),
                                       str(tmp_path / "o11" / "missed.csv")}
    assert all(len(v) == 64 for v in settings["sha256"].values()) and "commit" in settings["git"]
    assert settings["join"] == {"cuad": {"exact": 2}} and settings["not_joined"] == []
    assert settings["passages"]["cuad"]["naive"]["passages"] == 6
    assert settings["passages"]["cuad"]["naive"]["by_retriever"] == {"bm25": 3, "dense_generic": 3}
    assert settings["passages"]["cuad"]["spans_with_a_passage"] == 2
    assert settings["sample_overlap"] == {"demoted": {}, "missed": {"same_span": 1}}

    log_lines = (tmp_path / "run.log").read_text(encoding="utf-8").splitlines()
    assert log_lines and "EXPLORATORY" in log_lines[0] and "wrote" in log_lines[-1]
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert et.main(args) == 1  # the folder is not empty
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    refused = (tmp_path / "run.log").read_text(encoding="utf-8").splitlines()
    assert len(refused) == len(log_lines) + 2 and "refusing to overwrite" in refused[-1]  # the log is appended
    assert et.main(args + ["--overwrite"]) == 0
    assert (out / "by_type.csv").read_bytes() == before["by_type.csv"]  # same seed, same numbers


def test_main_stops_on_a_missing_input(tmp_path):
    args = inputs(tmp_path)
    (tmp_path / "causes" / "cuad" / "demoted_cases.csv").unlink()
    assert et.main(args) == 1
    assert not (tmp_path / "out").exists()
    assert "missing input" in (tmp_path / "run.log").read_text(encoding="utf-8")
