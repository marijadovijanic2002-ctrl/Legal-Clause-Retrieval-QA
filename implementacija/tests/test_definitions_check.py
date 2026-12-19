import json

import numpy as np
import pytest

from src.annotation import definitions_check as dc
from src.chunking import definitions as defs
from src.data.schema import Document

CONTRACT = """SUPPLY AGREEMENT

This Supply Agreement (the "Agreement") is made between Alpha Inc. ("Supplier") and Beta LLC (each a "Party").

WHEREAS, Beta wants "Gizmos".

ARTICLE I

DEFINITIONS

1.1 "Products" means the goods listed in Exhibit A.

1.2 "Territory" shall mean the United States and Canada.

ARTICLE II

Section 2.1 Orders. Beta may order Products in the Territory "AS IS".
"""
DOC = Document("d", CONTRACT, "cuad")
STOP = frozenset({"agreement", "party"})


def records():
    return dc.definition_records(CONTRACT, defs.extract(DOC), STOP)


def test_records_flags_and_ids():
    rows = records()
    by_term = {r["term"]: r for r in rows}
    assert [r["id"] for r in rows] == [f"D{i:03d}" for i in range(1, len(rows) + 1)]
    assert by_term["Agreement"]["in_preamble"] and by_term["Agreement"]["stoplist"]
    assert by_term["Supplier"]["in_preamble"] and not by_term["Supplier"]["stoplist"]
    assert not by_term["Products"]["in_preamble"] and not by_term["Products"]["stoplist"]
    assert CONTRACT[by_term["Territory"]["term_start"]:by_term["Territory"]["term_end"]] == "Territory"
    assert dc.definition_records(CONTRACT, defs.extract(DOC), STOP, first_id=40)[0]["id"] == "D040"


def test_candidates_skip_extracted_terms():
    spans = dc.candidate_quotes(CONTRACT, records())
    texts = [CONTRACT[s:e] for s, e in spans]
    assert '"Gizmos"' in texts and '"AS IS"' in texts
    assert not any("Products" in t or "Agreement" in t for t in texts)


def test_snippet_cuts_by_style():
    text = "x" * 50 + "(the \"T\")"
    assert dc.snippet(text, 0, len(text), "paren", 10).endswith('"T")')
    assert dc.snippet(text, 0, len(text), "means", 10) == "x" * 10 + "…"
    assert dc.snippet("a  b\nc", 0, 6, "means") == "a b c"


def test_html_marks_everything():
    rows = records()
    end = defs.extract(DOC).preamble_end
    page = dc.render_html("01", "d", CONTRACT, rows, end, dc.candidate_quotes(CONTRACT, rows))
    body = page.split("<pre>", 1)[1]
    assert body.count('class="lab') == len(rows)
    assert body.count('id="preambula"') == 1
    assert 'class="def' in body and "cand" in body
    # the marker sits before ARTICLE I and after the recitals
    assert body.index("WHEREAS") < body.index('id="preambula"') < body.index("ARTICLE I")


def key():
    rows = records()
    return [{"number": "01", "doc_id": "d", "name": "01_d", "text_sha256": dc.sha256(CONTRACT),
             "n_chars": len(CONTRACT), "preamble_end": defs.extract(DOC).preamble_end, "definitions": rows}]


def test_read_labels_and_scores():
    k = key()
    ids = [r["id"] for r in k[0]["definitions"]]
    labels_in = ["da"] * (len(ids) - 2) + ["delimicno", "ne"]
    def_rows = [{"definicija_id": i, "tacno": lab} for i, lab in zip(ids, labels_in)]
    missed_rows = [{"dokument": "1", "pojam": '"Gizmos"'}, {"dokument": "01", "pojam": "products"}, {"dokument": "", "pojam": ""}]
    pre_rows = [{"ugovor": "01", "granica_tacna": "ne", "prava_granica_pocetak_teksta": "WHEREAS,  Beta wants"}]
    labels, missed, preamble, problems = dc.read_labels(k, def_rows, missed_rows, pre_rows)
    assert len(labels) == len(ids) and [m["term"] for m in missed] == ["Gizmos"]
    assert problems == ["propustene: 01 'products' is an extracted term (not counted)"]
    rows = dc.contract_rows(k, labels, missed, preamble, {"01": CONTRACT})
    r = rows[0]
    n = len(ids)
    assert r["precision"] == pytest.approx((n - 2) / n)
    assert r["precision_lenient"] == pytest.approx((n - 1) / n)
    assert r["recall"] == pytest.approx((n - 2) / (n - 1))
    assert r["preamble_correct"] == 0
    assert r["preamble_true_end"] == CONTRACT.index("WHEREAS") and r["preamble_shift"] < 0
    assert r["preamble_true_matches"] == 1
    overall = {(o["measure"], o["subset"]): o for o in dc.overall_rows(k, labels, missed, rows, 200, 0)}
    assert overall[("precision", "all")]["value"] == pytest.approx((n - 2) / n)
    assert overall[("preamble_correct", "all")]["value"] == 0
    assert ("precision", "added_by_expansion") in overall


def test_read_labels_problems():
    k = key()
    labels, _, _, problems = dc.read_labels(k, [{"definicija_id": "D999", "tacno": "da"},
                                                 {"definicija_id": "D001", "tacno": "maybe"}],
                                            [{"dokument": "77", "pojam": "X"}], [])
    assert not labels
    assert any("D999" in p for p in problems) and any("'maybe'" in p for p in problems)
    assert any("unknown dokument" in p for p in problems) and any("preambula: 01 missing" in p for p in problems)
    assert any("D002 missing" in p for p in problems)


def test_ratio_interval():
    num, den = np.array([1, 2, 3]), np.array([2, 2, 4])
    value, lo, hi = dc.ratio_interval(num, den, 500, 0)
    assert value == pytest.approx(6 / 8) and lo <= value <= hi
    assert dc.ratio_interval(num, den, 500, 0) == (value, lo, hi)


def test_locate_and_workload():
    assert dc.locate("a  b\nc a b c", "a b c") == (0, 2)
    assert dc.locate("abc", "zzz") == (None, 0)
    assert dc.hours_text(100) == "oko 1 h 45 min"
    assert dc.workload_minutes(60, 20, 2) == pytest.approx(8 + 1 + 4)


def test_o83_and_sample(tmp_path):
    path = tmp_path / "index.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        {"source": "cuad", "doc_id": "A B", "file": "cuad/A_B.txt", "text_sha256": "x"},
        {"source": "legalbenchrag_cuad", "doc_id": "C", "file": "x/C.txt", "text_sha256": "y"}]))
    assert dc.o83_contracts(path) == [{"doc_id": "A B", "stem": "A_B", "text_sha256": "x"}]
    assert dc.sample_contracts(["c", "a", "b"], 2, 0) == dc.sample_contracts(["b", "c", "a"], 2, 0)


def test_xlsx_roundtrip(tmp_path):
    pytest.importorskip("openpyxl")
    from src.annotation.span_types import read_table

    dst = tmp_path / "definicije.xlsx"
    rows = [{"definicija_id": "D001", "pojam": "X", "tekst_definicije": "long"}]
    assert dc.write_xlsx(rows, dc.DEF_FIELDS, dst, {"tacno": list(dc.LABELS)}) == 1
    header, back = read_table(dst)
    assert header == dc.DEF_FIELDS and back[0]["definicija_id"] == "D001" and back[0]["tacno"] == ""
