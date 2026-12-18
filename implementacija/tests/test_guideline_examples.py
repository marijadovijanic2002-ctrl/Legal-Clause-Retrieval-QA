import csv

import pytest

from src.annotation import guideline_examples as ge
from src.annotation import span_types


def span(sid, text, *labels):
    return {"span_id": sid, "text": text, "labels": set(labels)}


def test_choose_prefers_short_then_fewest_types_then_id():
    spans = [
        span("a1-003", "x" * 400, "obligation"),               # too long
        span("a1-002", "short", "obligation", "condition"),
        span("a1-005", "short too", "obligation"),
        span("a1-004", "also short", "obligation"),
    ]
    chosen = ge.choose(spans, max_chars=300)
    assert chosen["obligation"]["span_id"] == "a1-004"
    assert chosen["condition"]["span_id"] == "a1-002"
    assert chosen["definition"] is None


def test_choose_prefers_unused_span_and_falls_back_to_shortest():
    spans = [
        span("a1-001", "one", "obligation", "cross_reference"),
        span("a1-002", "two", "obligation", "cross_reference", "other"),
        span("a1-003", "y" * 500, "definition"),
        span("a1-004", "z" * 400, "definition"),
    ]
    chosen = ge.choose(spans, max_chars=300)
    assert chosen["obligation"]["span_id"] == "a1-001"
    # a1-001 has fewer types but was used for obligation
    assert chosen["cross_reference"]["span_id"] == "a1-002"
    # no short definition: shortest one
    assert chosen["definition"]["span_id"] == "a1-004"


def test_choose_reuses_span_when_it_is_the_only_one():
    spans = [span("a1-001", "one", "obligation", "condition")]
    chosen = ge.choose(spans)
    assert chosen["obligation"]["span_id"] == chosen["condition"]["span_id"] == "a1-001"


def test_latex_escape():
    assert ge.latex_escape('A & B 5% $1 #2 a_b "X" means') == r"A \& B 5\% \$1 \#2 a\_b `X' means"
    assert ge.latex_escape("\u201cTerm\u201d \u2013 \u00a7 2") == "`Term' -- \\S{} 2"
    with pytest.raises(ValueError):
        ge.latex_escape("\u4e2d")


def test_collapse():
    assert ge.collapse("  a\n\n b\t c ") == "a b c"


def test_build_and_render(tmp_path):
    final = tmp_path / "final.csv"
    texts = tmp_path / "texts.csv"
    sample = tmp_path / "sample.csv"
    cols = span_types.TYPE_COLUMNS
    with open(final, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["span_id", *cols, "komentar"])
        w.writerow(["a1-001", *["1" if c == "obaveza" else "" for c in cols], ""])
        w.writerow(["a1-002", *["1" if c == "ostalo" else "" for c in cols], ""])
    with open(texts, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["span_id", "source", "category", "span_text"])
        w.writerow(["a1-001", "cuad", "Insurance", "Supplier shall\n maintain insurance."])
        w.writerow(["a1-002", "legalbenchrag_maud", "", '"Parent"'])
    with open(sample, "w", newline="", encoding="utf-8") as f:
        f.write("span_id,dataset,query_id,span_index,source,category,doc_id,start,end,length,stratum,"
                "stratum_queries,stratum_sample,weight,pilot,lawyer\n")
        f.write("a1-001,cuad,q1,0,cuad,Insurance,DOC1,0,10,10,cuad/Insurance,1,1,1.0,1,0\n")
    examples, notes = ge.build_examples(final, texts, sample)
    assert [e.type_key for e in examples] == ["obligation", "other"]
    assert examples[0].text == "Supplier shall maintain insurance." and examples[0].doc_id == "DOC1"
    assert len(notes) == len(span_types.TYPE_KEYS) - 2
    tex = ge.render_latex(examples)
    assert "\\item[Obligation] ``Supplier shall maintain insurance.''" in tex
    assert "(CUAD, category Insurance; span a1-001.)" in tex
    assert "``\\,`Parent'\\,''" in tex
    assert tex.count("\\item[") == 2
