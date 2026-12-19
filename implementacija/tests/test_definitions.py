from src.chunking import definitions as defs
from src.chunking.naive import Chunk
from src.data.schema import Document, GoldSpan, Query
from src.eval import expansion, runlog
from src.eval.metrics import cut_to_budget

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

DOC = Document("d", CONTRACT, "cuad")


def at(text):
    i = CONTRACT.index(text)
    return i, i + len(text)


def test_definitions_both_styles():
    e = defs.extract(DOC)
    assert set(e.definitions) == {"Agreement", "Supplier", "Party", "Parties", "Products", "Territory"}
    products = e.definitions["Products"]
    assert products.style == "means"
    # a definition that starts its unit after the marker runs to the end of the unit
    assert CONTRACT[products.start : products.end] == '"Products" means the goods listed in Exhibit A.'
    supplier = e.definitions["Supplier"]
    assert supplier.style == "paren"
    span = CONTRACT[supplier.start : supplier.end]
    assert span.startswith("This Supply Agreement") and span.endswith('("Supplier")')
    assert CONTRACT[supplier.term_start : supplier.term_end] == "Supplier"


def test_lowercase_quotes_and_non_defining_parentheses_are_not_terms():
    text = 'Goods are sold "as is" (see the "Manual"). The Buyer (the "Buyer") pays.'
    e = defs.extract(Document("x", text, "cuad"))
    assert set(e.definitions) == {"Buyer"}


def test_terms_in_passage_skip_own_definition_and_match_plurals():
    e = defs.extract(DOC)
    start, end = at("Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III.")
    assert e.terms_in(start, end, CONTRACT) == ["Products", "Territory"]
    # the use inside its own definition does not count
    d = e.definitions["Territory"]
    assert "Territory" not in e.terms_in(d.start, d.end, CONTRACT)
    # whitespace inside a term may be padded, as in CUAD
    text = 'The "Effective Date" means today. After the Effective\n  Date it applies.'
    e2 = defs.extract(Document("y", text, "cuad"))
    assert e2.terms_in(text.index("After"), len(text), text) == ["Effective Date"]


def test_references_resolve_to_parser_units():
    e = defs.extract(DOC)
    refs = [(r.kind, r.label, r.target is not None) for r in e.references]
    assert refs == [
        ("exhibit", "EXHIBIT A", True),
        ("section", "2.2", True),
        ("article", "3", True),
        ("exhibit", "EXHIBIT A", True),
        ("section", "2.1", True),
        ("section", "9.9", False),  # no such provision
        ("section", "2.2", True),  # 2.2(a) resolves to 2.2
    ]
    # headings ("Section 2.1 Orders.", "ARTICLE III", "EXHIBIT A") are not references
    by_label = {r.label: r for r in e.references if r.target is not None}
    article = by_label["3"]
    assert CONTRACT[article.target_start : article.target_end].startswith("ARTICLE III")
    assert "Section 3.1" in CONTRACT[article.target_start : article.target_end]
    assert "EXHIBIT A" not in CONTRACT[article.target_start : article.target_end]
    section = by_label["2.2"]
    assert CONTRACT[section.target_start : section.target_end].strip().endswith("Sections 2.1 and 9.9.")


def test_roman_and_number_keys():
    assert defs.roman_to_int("IV") == 4 and defs.roman_to_int("XII") == 12 and defs.roman_to_int("Q") is None
    assert defs.number_key("5.02") == defs.number_key("5.2") == (5, 2)
    assert defs.number_key("5.10") != defs.number_key("5.1")


def test_privacy_policies_have_no_extraction():
    e = defs.extract(Document("p", 'We collect "Data" (the "Data").\n', "legalbenchrag_privacy_qa"))
    assert e.definitions == {} and e.references == []


def passage(text):
    start, end = at(text)
    return Chunk(f"d::p::{start}", "d", "", start, end)


def test_expand_order_coverage_and_budget():
    e = {"d": defs.extract(DOC)}
    texts = {"d": CONTRACT}
    p1 = passage("Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III.")
    p2 = passage("Section 2.2 Prices.")
    out = defs.expand([p1, p2], e, texts, max_ref_chars=10_000)
    ids = [c.chunk_id.split("::", 1)[1] for c in out]
    # passage, its definitions in order of use, its references in order; then the next passage
    assert ids[0].startswith("p::")
    assert ids[1:3] == ["def::Products", "def::Territory"]
    assert ids[3:] == ["ref::section::2.2", "ref::article::3", ids[-1]] and ids[-1].startswith("p::")
    # p2 lies inside the referenced Section 2.2, but retrieved passages are never dropped
    assert out[-1] == p2

    # an addition already covered is skipped: Section 2.2 is retrieved first, then cited
    section_22 = passage("Section 2.2 Prices. Prices are set out in Exhibit A. See also Sections 2.1 and 9.9.")
    out = defs.expand([section_22, p1], e, texts, definitions=False, max_ref_chars=10_000)
    assert "d::ref::section::2.2" not in [c.chunk_id for c in out]

    # caps keep the first characters of a reference
    out = defs.expand([p1], e, texts, definitions=False, max_ref_chars=20)
    assert all(c.end_char - c.start_char <= 20 for c in out[1:])

    # budget: the expanded list is cut like any ranking
    budget = 300
    expanded = defs.expand_to_budget([p1, p2], e, texts, budget)
    assert expanded == cut_to_budget(defs.expand([p1, p2], e, texts), budget)
    assert sum(c.end_char - c.start_char for c in expanded) == budget


def test_expand_without_extraction_is_identity():
    other = Chunk("o::p::0", "o", "", 0, 10)
    assert defs.expand([other], {}, {}) == [other]


def test_paren_definition_cap_keeps_parenthetical():
    e = {"d": defs.extract(DOC)}
    p = passage("Section 3.1 Term. This Agreement runs for five years unless terminated under Section 2.2(a).")
    out = defs.expand([p], e, {"d": CONTRACT}, max_def_chars=15, references=False)
    added = out[1]
    assert CONTRACT[added.start_char : added.end_char].endswith('"Agreement")')


def test_evaluation_rows_and_summary():
    e = expansion.Extractions({"d": DOC})
    start, end = at('"Territory" shall mean the United States and Canada.')
    query = Query("q", "d", "?", [GoldSpan(start, end)], "cuad")
    p1 = passage("Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III.")
    candidates = [runlog.Candidate(1, p1.chunk_id, "d", p1.start_char, p1.end_char, 1.0, 1, 1.0)]
    qlog = runlog.QueryLog("cuad", "q", "cuad", "d", candidates, 1.0, 1.0)
    logged = runlog.LoggedFile("cuad", "struct_a", "bm25", [qlog], [False, True])
    rows = expansion.per_query_rows(logged, {("cuad", "q"): query}, {"d": DOC}, e, [500], list(expansion.MODES),
                                    [False], None, 1000, 1000, log=lambda m: None)
    by_mode = {r["mode"]: r for r in rows}
    assert by_mode["none"]["recall_unique"] == 0.0 and by_mode["none"]["n_added"] == 0
    assert by_mode["defs"]["recall_unique"] == 1.0 and by_mode["defs"]["n_added"] == 2
    assert by_mode["refs"]["recall_unique"] == 0.0
    summary = {s["mode"]: s for s in expansion.summarize(rows)}
    assert summary["defs"]["diff_recall_unique"] == 1.0 and summary["defs"]["n_recall_unique_up"] == 1
    assert summary["none"]["diff_recall_unique"] == 0.0


# --- preamble and stop-list (A3, second run) -----------------------------------


def test_preamble_ends_at_the_first_operative_unit():
    e = defs.extract(DOC)
    assert e.preamble_end == CONTRACT.index("ARTICLE I\n")
    assert {t for t in e.definitions if e.in_preamble(t)} == {"Agreement", "Supplier", "Party", "Parties"}


TOC_CONTRACT = """LICENSE AGREEMENT

TABLE OF CONTENTS

1. Definitions 1

2. License 3

3. Term 5

4. Miscellaneous 7

This License Agreement (the "Agreement") is made between Alpha Inc. ("Licensor") and Beta LLC ("Licensee").

WHEREAS, Licensor owns certain software (the "Software").

1. Definitions

1.1 "Territory" means Canada.

2. License

Licensor grants Licensee a license to the Software in the Territory.
"""


def test_preamble_skips_a_table_of_contents():
    doc = Document("t", TOC_CONTRACT, "cuad")
    e = defs.extract(doc)
    body = TOC_CONTRACT.index("1. Definitions\n\n1.1")
    assert e.preamble_end == body
    assert {t for t in e.definitions if e.in_preamble(t)} == {"Agreement", "Licensor", "Licensee", "Software"}
    assert not e.in_preamble("Territory")


def test_page_footers_are_not_a_table_of_contents():
    text = ('This Agreement (the "Agreement") is made by Alpha ("Alpha").\n\n'
            "1. Scope. Alpha shall deliver the goods.   17\n\n"
            "2. Price. Alpha shall invoice monthly. 18\n\n"
            '3. Term. The term (the "Term") is one year.\n')
    e = defs.extract(Document("f", text, "cuad"))
    assert e.preamble_end == text.index("1. Scope")
    assert not e.in_preamble("Term")


def test_toc_entries_need_a_title_before_the_page_number():
    text = "ARTICLE 5\n\nDEFINITIONS\n\nSection 5.1 Terms."
    unit = defs.parse(Document("x", text, "cuad"))[0]
    assert defs.toc_entries(text, unit) == 0  # "ARTICLE 5" is a marker, not a page number
    text = "7. CONFIDENTIALITY 46 7.1 Confidentiality 46 7.2 Use 47\n\nmore"
    unit = defs.parse(Document("y", text, "cuad"))[0]
    assert defs.toc_entries(text, unit) >= 2


def test_preamble_ends_at_the_first_means_definition():
    text = ('This Agreement (the "Agreement") is made by Alpha ("Alpha").\n\n'
            '"Products" means the goods.\n\nAlpha sells Products (the "Sales").\n')
    e = defs.extract(Document("m", text, "cuad"))
    assert e.preamble_end == text.index('"Products" means')
    assert e.in_preamble("Alpha") and not e.in_preamble("Products") and not e.in_preamble("Sales")


def test_expand_with_stoplist_and_preamble_rule():
    e = {"d": defs.extract(DOC)}
    texts = {"d": CONTRACT}
    p = passage("Section 3.1 Term. This Agreement runs for five years unless terminated under Section 2.2(a).")
    q = passage("Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III.")
    ids = lambda out: [c.chunk_id for c in out]  # noqa: E731
    assert "d::def::Agreement" in ids(defs.expand([p], e, texts, references=False))
    stop = frozenset({defs.stop_key("AGREEMENT")})
    out = defs.expand([p], e, texts, references=False, stoplist=stop)
    assert out == [p]  # the passage itself stays whole
    out = defs.expand([p], e, texts, references=False, exclude_preamble=True)
    assert out == [p]
    # definitions outside the preamble and not on the list are still added
    out = defs.expand([q], e, texts, references=False, stoplist=stop, exclude_preamble=True)
    assert ids(out)[1:] == ["d::def::Products", "d::def::Territory"]


def test_excluding_modes_in_the_evaluation():
    e = expansion.Extractions({"d": DOC})
    texts = {"d": CONTRACT}
    p = passage("Section 3.1 Term. This Agreement runs for five years unless terminated under Section 2.2(a).")
    q = passage("Section 2.1 Orders. Beta may order Products in the Territory, subject to Section 2.2 and Article III.")
    stop = frozenset({"agreement"})
    for mode in expansion.EXCLUDING_MODES:
        assert expansion.cut([p], mode, 500, e, texts, 1000, 1000, stop) == [p]
        assert expansion.cut([q], mode, 500, e, texts, 1000, 1000, stop) == \
            expansion.cut([q], "defs", 500, e, texts, 1000, 1000)
    # the old modes ignore a stop-list
    assert expansion.cut([p], "defs", 500, e, texts, 1000, 1000, stop) == \
        expansion.cut([p], "defs", 500, e, texts, 1000, 1000)
    rows = expansion.excluded_definitions(e, stop)
    by_term = {r["term"]: r for r in rows}
    assert set(by_term) == {"Agreement", "Supplier", "Party", "Parties"}
    assert by_term["Agreement"]["stoplist"] and by_term["Agreement"]["preamble"]
    assert not by_term["Supplier"]["stoplist"] and by_term["Supplier"]["preamble"]


def test_stoplist_file_and_xlsx(tmp_path):
    import openpyxl

    from src.chunking import stoplist

    terms = stoplist.load()
    assert "agreement" in terms and "party" in terms and "territory" not in terms
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "pojmovi"
    ws.append(["rb", "pojam", "stop_lista"])
    ws.append([1, "Agreement", "da"])
    ws.append([2, "Territory", "ne"])
    qs = wb.create_sheet("pitanja")
    qs.append(["pitanje", "opcije", "odgovor", "napomena"])
    qs.append(["1. ?", "da / ne", "da", None])
    path = tmp_path / "s.xlsx"
    wb.save(path)
    found, questions = stoplist.read_xlsx(path)
    assert found == ["Agreement"] and questions[0]["answer"] == "da"
    out = tmp_path / "s.yaml"
    assert stoplist.main(["--xlsx", str(path), "--out", str(out)]) == 0
    assert stoplist.load(out) == frozenset({"agreement"})
