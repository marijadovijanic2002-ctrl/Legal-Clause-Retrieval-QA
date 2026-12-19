import math

from src.eval import category_examples as ce


def span(doc, start, text):
    return {"doc_id": doc, "start": start, "end": start + len(text), "text": text}


def test_choose_example_shortest_in_range_ties_by_doc_and_offset():
    spans = [span("b", 0, "x" * 90), span("a", 50, "x" * 90), span("a", 10, "x" * 90),
             span("a", 0, "x" * 79), span("a", 0, "x" * 301), span("c", 0, "x" * 85)]
    assert ce.choose_example(spans) == spans[5]
    del spans[5]
    assert ce.choose_example(spans) == spans[2]  # 90 chars: doc "a" before "b", offset 10 before 50


def test_choose_example_prefers_whole_sentences():
    frag = span("a", 0, "and the Licensee shall pay a minimum royalty of ten thousand dollars per calendar quarter")
    whole = span("b", 0, "The Licensee shall pay a minimum royalty of ten thousand dollars per calendar quarter during the Term.")
    assert ce.choose_example([frag, whole]) == whole
    assert ce.choose_example([frag]) == frag


def test_choose_example_falls_back_to_longest_short_span():
    spans = [span("a", 0, "May 1, 2001"), span("a", 5, "the 1st day of May, 2001"), span("b", 0, "x" * 400)]
    assert ce.choose_example(spans) == spans[1]
    assert ce.choose_example([span("a", 0, "x" * 400)]) is None


def test_word_share_uses_details_and_prefix_stems():
    q = 'Highlight the parts (if any) of this contract related to "Governing Law" ... Details: Which law governs the contract?'
    # content words of Details: "law", "governs" -> stems {"law", "gover"}
    assert ce.word_share(q, "This Agreement shall be governed by Delaware law.") == 1.0
    assert ce.word_share(q, "Notices shall be in writing.") == 0.0
    assert ce.word_share("Details: the of", "anything") is None


def test_describe_merges_spans_and_collapses_white_space():
    text = "A" * 100 + "The Licensee shall   pay\n a minimum royalty of $10,000 per calendar quarter during the Term." + "B" * 100
    start = 100
    end = start + len(text) - 200
    queries = [{"doc_id": "d1", "question": "Details: minimum royalty", "spans": [[start, end], [start + 5, start + 20]]}]
    d = ce.describe(queries, {"d1": text})
    assert d["queries"] == 1
    assert d["span_len"] == end - start
    assert math.isclose(d["position"], start / len(text))
    assert d["word_share"] == 1.0
    assert d["example"]["text"] == "The Licensee shall pay a minimum royalty of $10,000 per calendar quarter during the Term."
    assert d["example"]["start"] == start


def test_tex_escape_quotes_specials_and_dashes():
    assert ce.tex_escape('"Agreement" & 5% of $X_1 [***] -- ok') == \
        "``Agreement'' \\& 5\\% of \\$X\\_1 {[}***{]} -{}- ok"


def test_effect_numbers_and_numbers_tex():
    rows = []
    for comp, diff in (("orig", -0.2), ("details", 0.1)):
        for chunking in ("naive", "struct_a"):
            for r in ce.RETRIEVERS:
                rows.append({"category": "Minimum Commitment", "metric": "recall_unique", "comparison": comp,
                             "chunking": chunking, "retriever": r, "baseline_mean": "0.4",
                             "variant_mean": str(0.4 + diff), "mean_diff": str(diff),
                             "significant": "True" if r == "bm25" else "False"})
    eff = ce.effect_numbers(rows, "Minimum Commitment")
    assert eff["orig-n"] == 10 and eff["orig-nsigneg"] == 2 and eff["details-nsigpos"] == 2
    assert math.isclose(eff["orig-mean"], -0.2)
    assert eff["retrievers"]["mpnet"]["first"] == 0.4
    desc = {"queries": 3, "span_len": 120.0, "position": 0.25, "word_share": 0.5,
            "example": {"doc_id": "X_1", "start": 0, "end": 90, "text": "y" * 90, "position": 0.25}}
    nums = dict((k, v) for k, v, _ in ce.numbers_for("Minimum Commitment", desc, eff))
    assert nums["cex-minimumcommitment-a-bm25-orig-diff"] == "$-$0.200"
    assert nums["cex-minimumcommitment-pos"] == "25\\%"
    assert nums["cex-minimumcommitment-a-details-max"] == "0.500"
    tex = ce.numbers_tex([("cex-a", "1", "")])
    assert "\\@namedef{res@cex-a}{1}" in tex
    table = ce.latex_table([{"category": "Minimum Commitment", "group": "Loss turns into gain", "orig": -0.2,
                             "details": 0.1, **desc}])
    assert "Minimum Commitment & $-$0.200 & +0.100" in table and "(X)" in table


def test_expert_flags_mark_the_rule_chosen_example_only(tmp_path):
    import pytest

    rec = {"category": "Covenant Not To Sue", "group": "Loss turns into gain", "orig": -0.1, "details": 0.1,
           "example": {"doc_id": "D1_x", "text": "The parties desire peace."}}
    path = tmp_path / "flags.csv"
    path.write_text("category,doc_id,mark,note_en\nCovenant Not To Sue,D1_x,disputed,Disputed: 10% of it.\n",
                    encoding="utf-8")
    table = ce.latex_table([rec], ce.read_flags(path, [rec]))
    assert "(D1)\\textsuperscript{a}" in table and "\\textsuperscript{a}Disputed: 10\\% of it." in table
    path.write_text("category,doc_id,mark,note_en\nCovenant Not To Sue,OTHER,disputed,x\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="rule chose"):
        ce.read_flags(path, [rec])
