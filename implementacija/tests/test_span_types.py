import csv
import json
import math
from collections import Counter

import numpy as np
import pytest

from src.annotation import span_types as st
from src.chunking.naive import Chunk
from src.eval import runlog
from src.eval.runlog import Candidate, QueryLog


def gold_records():
    """Standalone CUAD with 41 categories and the four LegalBench-RAG sub-collections."""
    records = []
    for c in range(41):
        for d in range(8):
            records.append({"dataset": "cuad", "query_id": f"doc{d}__Cat{c}", "source": "cuad", "doc_id": f"doc{d}",
                            "question": f"q{c}", "spans": [[c * 10, c * 10 + 5], [500 + c * 10, 505 + c * 10]]})
    for src, n in [("legalbenchrag_cuad", 400), ("legalbenchrag_contractnli", 100), ("legalbenchrag_maud", 170),
                   ("legalbenchrag_privacy_qa", 20)]:
        for i in range(n):
            records.append({"dataset": "legalbenchrag", "query_id": f"{src}_{i}", "source": src,
                            "doc_id": f"{src}/d{i % 15}", "question": "q", "spans": [[i, i + 3]]})
    return records


def texts_for(records):
    """Every span gets a distinct text, so the dedup never blocks."""
    rng = np.random.default_rng(0)
    texts = {}
    for r in records:
        key = (r["dataset"], r["doc_id"])
        if key not in texts:
            texts[key] = "".join(chr(0x4E00 + int(x)) for x in rng.integers(0, 20000, 2000))
    return texts


def test_largest_remainder_sums_and_respects_capacity():
    alloc = st.largest_remainder({"a": 1.0, "b": 1.0, "c": 1.0}, 10)
    assert sum(alloc.values()) == 10 and sorted(alloc.values()) == [3, 3, 4]
    capped = st.largest_remainder({"a": 10.0, "b": 1.0}, 10, {"a": 4})
    assert capped == {"a": 4, "b": 6}


def test_allocation_rule():
    refs = st.span_refs(gold_records())
    alloc = st.allocation(refs, sample_size=500)
    assert sum(alloc.values()) == 500
    assert all(v == 5 for s, v in alloc.items() if s.startswith("cuad/"))
    # PrivacyQA has 20 queries: capped there, the rest goes to the other three
    assert alloc["legalbenchrag_privacy_qa"] == 20
    lbr = {s: v for s, v in alloc.items() if s in st.LBR_SOURCES}
    assert sum(lbr.values()) == 295
    assert lbr["legalbenchrag_cuad"] > lbr["legalbenchrag_maud"] > lbr["legalbenchrag_contractnli"] >= 40


def test_sample_reproducible_one_span_per_query_and_subsets():
    records = gold_records()
    refs = st.span_refs(records)
    texts = texts_for(records)
    a = st.draw_sample(refs, texts, seed=1)
    b = st.draw_sample(refs, texts, seed=1)
    assert [x.span_id for x in a] == [x.span_id for x in b] and [x.query_id for x in a] == [x.query_id for x in b]
    assert len(a) == 500
    assert len({(x.dataset, x.query_id) for x in a}) == 500
    assert sum(x.pilot for x in a) == 50 and sum(x.lawyer for x in a) == 100
    assert not any(x.pilot and x.lawyer for x in a)
    # a document is used at most once per stratum when there are enough documents
    per_stratum_docs = Counter((x.stratum, x.doc_id) for x in a if x.source == "cuad")
    assert max(per_stratum_docs.values()) == 1
    c = st.draw_sample(refs, texts, seed=2)
    assert [x.query_id for x in a] != [x.query_id for x in c]


def test_sample_skips_repeated_span_text():
    records = [{"dataset": "legalbenchrag", "query_id": f"q{i}", "source": "legalbenchrag_cuad", "doc_id": "d",
                "question": "q", "spans": [[0, 5]]} for i in range(3)]
    texts = {("legalbenchrag", "d"): "Hello world"}
    refs = st.span_refs(records)
    with pytest.raises(ValueError, match="distinct spans"):
        st.draw_sample(refs, texts, sample_size=2, lbr_minimum=2, pilot_size=0, lawyer_size=0)


def test_sample_csv_roundtrip(tmp_path):
    records = gold_records()
    sample = st.draw_sample(st.span_refs(records), texts_for(records), seed=0)
    st.write_sample(tmp_path / "s.csv", sample)
    assert st.read_sample(tmp_path / "s.csv") == sample


def test_export_has_context_and_refuses_overwrite(tmp_path):
    text = "A" * 400 + "SPAN" + "B" * 400
    s = st.SampledSpan("a1-001", "cuad", "d__Cat", 0, "cuad", "Cat", "d", 400, 404, 4, "cuad/Cat", 1, 1, 1.0, 1, 0)
    rows = st.export_rows([s], {("cuad", "d"): text}, {("cuad", "d__Cat"): "question"}, np.random.default_rng(0))
    assert rows[0]["span_text"] == "SPAN"
    assert rows[0]["context_before"] == "…" + "A" * 300 and rows[0]["context_after"] == "B" * 300 + "…"
    path = tmp_path / "f.csv"
    st.write_annotator_file(path, rows)
    with pytest.raises(FileExistsError):
        st.write_annotator_file(path, rows)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")


def write_labels(path, labels, delimiter=",", encoding="utf-8-sig"):
    """labels: {span_id: set of column names}"""
    with open(path, "w", newline="", encoding=encoding) as f:
        w = csv.DictWriter(f, fieldnames=st.EXPORT_FIELDS, delimiter=delimiter)
        w.writeheader()
        for sid, cols in labels.items():
            row = {k: "" for k in st.EXPORT_FIELDS}
            row.update({"span_id": sid, "span_text": "čćžšđ, text; with separators", **{c: "1" for c in cols}})
            w.writerow(row)


def test_read_annotations_semicolon_and_cell_values(tmp_path):
    p = tmp_path / "a.csv"
    write_labels(p, {"a1-001": {"obaveza", "uslov"}, "a1-002": set()}, delimiter=";")
    out = st.read_annotations(p)
    assert out["a1-001"]["obligation"] == 1 and out["a1-001"]["condition"] == 1 and out["a1-001"]["done"]
    assert not out["a1-002"]["done"]
    assert st.parse_cell(" X ") == 1 and st.parse_cell("1.0") == 1 and st.parse_cell(None) == 0
    with pytest.raises(ValueError):
        st.parse_cell("maybe")


def test_cohen_kappa_known_values():
    assert st.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # po = 0.5, pe = 0.5 -> 0
    assert st.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    # textbook 2x2: a=20 both yes, b=5, c=10, d=15 -> po=0.7, pe=0.5, kappa=0.4
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert math.isclose(st.cohen_kappa(a, b), 0.4)
    assert math.isnan(st.cohen_kappa([0, 0], [0, 0]))


def test_agreement_and_merge(tmp_path):
    sample = [st.SampledSpan(f"a1-00{i}", "cuad", f"d__C{i}", 0, "cuad", f"C{i}", "d", 0, 5, 5, "s", 1, 1, 1.0, 0, 0)
              for i in range(1, 4)]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_labels(a, {"a1-001": {"obaveza"}, "a1-002": {"izuzetak", "uslov"}, "a1-003": {"ostalo"}})
    write_labels(b, {"a1-001": {"obaveza"}, "a1-002": {"uslov"}, "a1-003": {"ostalo"}})
    rows, info = st.agreement(st.read_annotations(a), st.read_annotations(b))
    assert info["compared"] == 3 and info["disagreements"] == ["a1-002"]
    exc = next(r for r in rows if r["type"] == "exception")
    assert exc["positive_a"] == 1 and exc["positive_b"] == 0 and math.isclose(exc["kappa"], 0.0, abs_tol=1e-12)
    with pytest.raises(ValueError, match="disagree"):
        st.merge([a, b], sample)
    merged = st.merge([b], sample)
    assert [r["n_types"] for r in merged] == [1, 1, 1]
    bad = tmp_path / "bad.csv"
    write_labels(bad, {"a1-001": {"ostalo", "obaveza"}, "a1-002": {"uslov"}, "a1-003": {"ostalo"}})
    with pytest.raises(ValueError, match="ostalo"):
        st.merge([bad], sample)
    part = tmp_path / "part.csv"
    write_labels(part, {"a1-001": {"obaveza"}})
    with pytest.raises(ValueError, match="no labels"):
        st.merge([part], sample)
    assert len(st.merge([part], sample, partial=True)) == 1


def test_span_recall_counts_overlap_once_and_only_gold_doc():
    chunks = [Chunk("c1", "d", "", 0, 60), Chunk("c2", "d", "", 40, 80), Chunk("c3", "other", "", 0, 100)]
    assert st.span_recall(chunks, "d", 50, 150) == 0.3
    assert st.span_recall([], "d", 0, 10) == 0.0
    with pytest.raises(ValueError):
        st.span_recall(chunks, "d", 5, 5)


def make_run(tmp_path):
    run = tmp_path / "run"
    config = {"datasets": ["cuad"], "chunking": ["naive"], "retrievers": ["bm25"], "rerank": [False, True],
              "k_values": [1, 2], "budgets": [50]}
    (run / "candidates").mkdir(parents=True)
    (run / "run_config.json").write_text(json.dumps({"config": config}))
    gold = [
        {"dataset": "cuad", "query_id": "d1__A", "source": "cuad", "doc_id": "d1", "question": "q",
         "spans": [[0, 40], [100, 120]]},
        {"dataset": "cuad", "query_id": "d2__A", "source": "cuad", "doc_id": "d2", "question": "q", "spans": [[0, 10]]},
    ]
    (run / "gold.jsonl").write_text("\n".join(json.dumps(g) for g in gold) + "\n")
    logs = [
        QueryLog("cuad", "d1__A", "cuad", "d1", [
            Candidate(1, "x", "d1", 90, 130, 2.0, rerank_rank=2, rerank_score=0.1),
            Candidate(2, "y", "d1", 0, 30, 1.0, rerank_rank=1, rerank_score=0.9),
        ], 1.0, 1.0),
        QueryLog("cuad", "d2__A", "cuad", "d2", [Candidate(1, "z", "d2", 0, 5, 1.0, 1, 0.5)], 1.0, 1.0),
    ]
    runlog.write_query_logs(runlog.candidates_path(run, "cuad", "naive", "bm25"), logs)
    return run


def test_span_recall_rows_from_logs(tmp_path):
    run = make_run(tmp_path)
    spans = [{"span_id": "a1-001", "dataset": "cuad", "query_id": "d1__A", "span_index": "1", "source": "cuad",
              "category": "A", "doc_id": "d1", "start": "100", "end": "120"}]
    rows = st.span_recall_rows(run, spans)
    got = {(r["rerank"], r["cut"], r["depth"]): r["span_recall"] for r in rows}
    assert got[(False, "k", 1)] == 1.0  # first-stage top 1 is [90, 130)
    assert got[(True, "k", 1)] == 0.0  # reranked top 1 is [0, 30)
    assert got[(True, "k", 2)] == 1.0
    # budget 50 after rerank: [0, 30), then the first 20 chars of [90, 130) = [90, 110): covers 100..110
    assert got[(True, "chars", 50)] == 0.5
    assert len(rows) == 2 * (2 + 1)  # rerank settings x (k values + budgets)


def test_span_recall_rows_reject_mismatched_gold(tmp_path):
    run = make_run(tmp_path)
    spans = [{"span_id": "a1-001", "dataset": "cuad", "query_id": "d1__A", "span_index": "0", "source": "cuad",
              "category": "A", "doc_id": "d1", "start": "0", "end": "41"}]
    with pytest.raises(ValueError, match="does not match"):
        st.span_recall_rows(run, spans)


def test_type_summary_means_and_intervals():
    rows = [{"span_id": f"s{i}", "dataset": "cuad", "chunking": "naive", "retriever": "bm25", "rerank": False,
             "cut": "k", "depth": 1, "doc_id": f"d{i % 3}", "span_recall": float(i % 2),
             "query_precision_unique": 0.5} for i in range(6)]
    types = [{"span_id": f"s{i}", **{k: 0 for k in st.TYPE_KEYS}, "exception": 1, "obligation": i % 2}
             for i in range(6)]
    out = st.type_summary(rows, types, n_boot=500, seed=0)
    exc = next(r for r in out if r["type"] == "exception")
    assert exc["n_spans"] == 6 and exc["n_docs"] == 3 and exc["span_recall"] == 0.5
    assert exc["span_recall_low"] <= 0.5 <= exc["span_recall_high"]
    obl = next(r for r in out if r["type"] == "obligation")
    assert obl["n_spans"] == 3 and obl["span_recall"] == 1.0


def write_decisions(path, rows):
    """rows: {span_id: (odluka, pravnik, tim)}"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["span_id", "pravnik", "tim", "odluka", "napomena"])
        w.writeheader()
        for sid, (decision, expert, team) in rows.items():
            w.writerow({"span_id": sid, "pravnik": expert, "tim": team, "odluka": decision, "napomena": f"rule {sid}"})
    return path


def typed_rows():
    base = {k: 0 for k in st.TYPE_KEYS}
    return [{"span_id": "a1-001", **base, "prohibition_rule": 1, "condition": 1, "files": "main.xlsx"},
            {"span_id": "a1-002", **base, "definition": "1", "files": "main.xlsx"},  # as read from CSV
            {"span_id": "a1-003", **base, "other": 1, "files": "main.xlsx"}]


def test_read_and_apply_decisions(tmp_path):
    d = st.read_decisions(write_decisions(tmp_path / "d.csv", {
        "a1-001": ("zabrana_pravilo", "zabrana_pravilo", "zabrana_pravilo, uslov"),   # expert's
        "a1-002": ("Definicija ,uslov", "ostalo", "definicija")}))                   # neither
    assert d["a1-001"]["prohibition_rule"] == 1 and d["a1-001"]["condition"] == 0 and d["a1-001"]["rule"] == "rule a1-001"
    assert st.decision_sources(d) == {"pravnik": 1, "other": 1}
    rows = typed_rows()
    changes = st.apply_decisions(rows, d, "d.csv")
    assert [(c["span_id"], sorted(c["after"])) for c in changes] == [
        ("a1-001", ["prohibition_rule"]), ("a1-002", ["condition", "definition"])]
    assert rows[0]["condition"] == 0 and rows[0]["n_types"] == 1 and rows[0]["files"] == "main.xlsx|decision:d.csv"
    assert rows[1]["definition"] == 1 and isinstance(rows[1]["definition"], int)
    assert rows[2]["other"] == 1 and rows[2]["files"] == "main.xlsx"


def test_decisions_reject_unknown_labels_ids_and_rule_breaks(tmp_path):
    with pytest.raises(ValueError, match="unknown labels"):
        st.read_decisions(write_decisions(tmp_path / "a.csv", {"a1-001": ("zabrana, uslov", "", "")}))
    with pytest.raises(ValueError, match="no label"):
        st.read_decisions(write_decisions(tmp_path / "b.csv", {"a1-001": ("", "", "")}))
    with pytest.raises(ValueError, match="ostalo"):
        st.read_decisions(write_decisions(tmp_path / "c.csv", {"a1-001": ("ostalo, uslov", "", "")}))
    d = st.read_decisions(write_decisions(tmp_path / "e.csv", {"a1-001": ("uslov", "", ""), "a1-999": ("uslov", "", "")}))
    rows = typed_rows()
    with pytest.raises(ValueError, match="a1-999"):
        st.apply_decisions(rows, d)
    assert rows[0]["prohibition_rule"] == 1  # nothing changed on error


def test_resolve_writes_new_file_and_never_the_preregistered_one(tmp_path):
    types = tmp_path / "span_types.csv"
    st.write_csv(types, [{**r, "dataset": "cuad", "weight": 1.0} for r in typed_rows()], st.SPAN_TYPES_FIELDS)
    dec = write_decisions(tmp_path / "d.csv", {"a1-003": ("upucivanje", "upucivanje", "ostalo")})
    log = str(tmp_path / "log")
    assert st.main(["resolve", "--types", str(types), "--decisions", str(dec), "--out", str(types), "--log", log]) == 1
    out = tmp_path / "resolved.csv"
    assert st.main(["resolve", "--types", str(types), "--decisions", str(dec), "--out", str(out), "--log", log]) == 0
    rows = {r["span_id"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert rows["a1-003"]["cross_reference"] == "1" and rows["a1-003"]["other"] == "0"
    assert rows["a1-001"]["condition"] == "1"
    assert st.main(["resolve", "--types", str(types), "--decisions", str(dec), "--out", str(out), "--log", log]) == 1
