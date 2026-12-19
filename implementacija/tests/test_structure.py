import random

import pytest

from src.chunking import boundary_review
from src.chunking.naive import chunk_naive
from src.chunking.structural import SPLIT_LEVELS, chunk_struct_a, chunk_struct_b, merge_short, split_span, _Piece
from src.chunking.structure import parse
from src.data.schema import Document, GoldSpan, Query
from src.eval.fragmentation import fragmentation_rows

CONTRACT = """DISTRIBUTION AGREEMENT

This Agreement is made between Alpha Inc. and Beta LLC.

WHEREAS, Alpha makes products; and

WHEREAS, Beta wishes to distribute them.

ARTICLE I

DEFINITIONS

"Affiliate" means any entity controlling a party.

"Territory" means the United States.

ARTICLE II

LICENSE

Section 2.1 Grant. Alpha grants Beta a license, subject to the following:

(a) Beta shall not sublicense;

(b) Beta shall pay within thirty

Page -3-

(30) days of invoice; and

(c) Beta shall report:

(i) monthly sales;

(ii) returns.

Section 2.2 Term. The term is five years.

ACME CONFIDENTIAL

Section 2.3 Exclusivity. Beta is the exclusive distributor.

EXHIBIT A

Price list. 1.1 "Unit Price" means ten dollars. 1.2 "Bulk Price" means eight dollars.
"""


def doc(text: str, source: str = "cuad", doc_id: str = "d") -> Document:
    return Document(doc_id, text, source)


def units_by_marker(text: str) -> dict:
    return {u.marker or text[u.start:u.start + 12]: u for u in parse(doc(text))}


def test_contract_units_kinds_and_levels():
    units = parse(doc(CONTRACT))
    assert [(u.kind, u.level, u.marker) for u in units] == [
        ("heading", 1, "DISTRIBUTION AGREEMENT"),  # title; the preamble sentence stays in it
        ("recital", 2, "WHEREAS"),
        ("recital", 2, "WHEREAS"),
        ("article", 1, "ARTICLE I"),  # "DEFINITIONS" is its title, not a new unit
        ("definition", 2, '"Affiliate" means'),
        ("definition", 2, '"Territory" means'),  # siblings, not nested
        ("article", 1, "ARTICLE II"),
        ("section", 2, "Section 2.1"),
        ("enumerated", 3, "(a)"),
        ("enumerated", 3, "(b)"),  # "(30) days" after the page break continues (b)
        ("enumerated", 3, "(c)"),
        ("enumerated", 4, "(i)"),  # roman, nested under (c)
        ("enumerated", 4, "(ii)"),
        ("section", 2, "Section 2.2"),
        ("heading", 1, "ACME CONFIDENTIAL"),  # a capitals line not after page noise is a heading
        ("section", 2, "Section 2.3"),
        ("exhibit", 1, "EXHIBIT A"),
        ("numbered", 2, "1.1"),  # mid-line markers in flattened text; level 2 below articles
        ("numbered", 2, "1.2"),
    ]


def test_capitals_line_after_page_noise_is_a_running_header():
    text = "1. Scope.\n\nThe parties agree.\n\nPage 2\n\nACME CORP\n\nThe parties further agree.\n\n2. Term."
    kinds = [u.kind for u in parse(doc(text))]
    assert kinds == ["numbered", "numbered"]


def test_contract_sections_and_provisions():
    text = CONTRACT
    units = parse(doc(text))
    by_start = {text[u.start:u.start + 11]: (i, u) for i, u in enumerate(units)}
    i_sec21, sec21 = by_start["Section 2.1"]
    i_art2, _ = by_start["ARTICLE II\n"]
    for key in ("(a) Beta sh", "(b) Beta sh", "(c) Beta sh", "(i) monthly", "(ii) return"):
        i, u = by_start[key]
        assert u.provision == i_sec21 and u.section == i_art2
    # the page break stays inside (b)
    _, b = by_start["(b) Beta sh"]
    assert "(30) days of invoice" in text[b.start:b.end]


def test_contract_without_blank_lines_starts_a_block_at_every_line():
    # ContractNLI layout: one paragraph per line, no blank line anywhere.
    text = (
        "NON-DISCLOSURE AGREEMENT\n"
        "This Agreement is made between Alpha and Beta.\n"
        "1. Background. The parties plan to meet.\n"
        "2. Non-Disclosure. The Recipient shall not\n"
        "disclose any information, including:\n"
        "(a) notes;\n"
        "(b) copies.\n"
    )
    units = parse(doc(text, source="legalbenchrag_contractnli"))
    assert [(u.kind, u.marker) for u in units] == [
        ("heading", "NON-DISCLOSURE AGREEMENT"),  # the preamble sentence stays in it
        ("numbered", "1."),
        ("numbered", "2."),  # the line starting lowercase continues it
        ("enumerated", "(a)"),
        ("enumerated", "(b)"),
    ]


def test_single_line_breaks_are_not_blocks_when_the_document_has_blank_lines():
    text = "AGREEMENT\n\nThe parties agree as follows:\n1. Payment. Alpha pays Beta.\n2. Term. One year."
    assert [u.kind for u in parse(doc(text))] == ["heading"]


def test_deep_numbers_may_close_with_a_parenthesis():
    text = '1) Definitions\n\n1.1) "Party" means Alpha or Beta.\n\n1.2) "Sample" means a test sample.'
    assert [(u.kind, u.level, u.marker) for u in parse(doc(text))] == [
        ("numbered", 1, "1)"),
        ("numbered", 2, "1.1)"),
        ("numbered", 2, "1.2)"),
    ]


def test_letter_i_after_h_is_a_letter():
    text = "\n\n".join(f"({c}) Item {c}." for c in "abcdefghij")
    units = [u for u in parse(doc("1. Items.\n\n" + text)) if u.kind == "enumerated"]
    assert {u.level for u in units} == {2}  # (i) continues the letters a-h


def test_units_are_ordered_trimmed_and_disjoint():
    units = parse(doc(CONTRACT))
    for a, b in zip(units, units[1:]):
        assert a.end <= b.start
    for u in units:
        assert not CONTRACT[u.start].isspace() and not CONTRACT[u.end - 1].isspace()


PRIVACY = """Privacy Policy
We respect your privacy. This policy explains what we collect.
1. Information We Collect
We collect your email address and
usage data when you use the app.
• Contact details
• Device identifiers
How We Use Information
We use data to provide the service.
"""


def test_privacy_policy_headings_paragraphs_and_bullets():
    units = parse(doc(PRIVACY, source="legalbenchrag_privacy_qa"))
    kinds = [(u.kind, PRIVACY[u.start:u.start + 14]) for u in units]
    assert kinds == [
        ("heading", "Privacy Policy"),
        ("paragraph", "We respect you"),
        ("heading", "1. Information"),
        ("paragraph", "We collect you"),  # the lowercase next line continues it
        ("enumerated", "• Contact deta"),
        ("enumerated", "• Device ident"),
        ("heading", "How We Use Inf"),
        ("paragraph", "We use data to"),
    ]
    bullets = [u for u in units if u.kind == "enumerated"]
    assert all(units[u.provision].kind == "paragraph" for u in bullets)


# --- chunkers -----------------------------------------------------------------


def check_partition(document, chunks):
    covered = [0] * len(document.text)
    for c in chunks:
        assert document.text[c.start_char:c.end_char] == c.text
        for i in range(c.start_char, c.end_char):
            covered[i] += 1
    assert all(n == 1 for ch, n in zip(document.text, covered) if not ch.isspace())


def test_struct_a_length_limits_and_partition():
    long_clause = "Section 3.1 Payment. " + " ".join(f"Sentence number {i} explains a payment rule." for i in range(40))
    d = doc(CONTRACT + "\n\n" + long_clause)
    chunks = chunk_struct_a(d, max_len=200, min_len=60)
    check_partition(d, chunks)
    assert max(c.end_char - c.start_char for c in chunks) <= 200
    long_parts = [c for c in chunks if c.text.startswith("Sentence") or c.text.startswith("Section 3.1")]
    assert len(long_parts) >= 5 and all(c.text.rstrip()[-1] == "." for c in long_parts)  # split at sentence ends


def test_struct_a_merges_short_units_within_a_section():
    d = doc(CONTRACT)
    chunks = chunk_struct_a(d, max_len=500, min_len=100)
    texts = [c.text for c in chunks]
    # "(ii) returns." is short: it joins "(i) monthly sales;" rather than standing alone
    assert any("(i) monthly sales;" in t and "(ii) returns." in t for t in texts)
    # the ARTICLE II heading joins the clause after it
    assert any(t.startswith("ARTICLE II") and "Section 2.1" in t for t in texts)


def test_struct_b_keeps_whole_provisions():
    d = doc(CONTRACT)
    chunks = chunk_struct_b(d, min_len=20)
    check_partition(d, chunks)
    # "ARTICLE II / LICENSE" is shorter than min_len and joins the provision after it
    section_21 = next(c for c in chunks if "Section 2.1" in c.text)
    assert section_21.text.startswith("ARTICLE II")
    assert "(ii) returns." in section_21.text and "Section 2.2" not in section_21.text


def test_split_span_prefers_paragraphs_then_sentences():
    text = "First sentence here. Second one.\n\nNew paragraph text."
    assert split_span(text, 0, len(text), 40) == [(0, 34), (34, len(text))]
    assert split_span(text, 0, 34, 25) == [(0, 21), (21, 34)]
    word = "x" * 30
    assert split_span(word, 0, 30, 12) == [(0, 12), (12, 24), (24, 30)]  # hard cut as a last resort
    assert len(SPLIT_LEVELS) == 4


def test_merge_short_respects_sections_and_max_len():
    pieces = [_Piece(0, 50, 0), _Piece(51, 60, 0), _Piece(61, 70, 1), _Piece(71, 200, 1)]
    merged = merge_short(pieces, min_len=20, max_len=150)
    assert merged == [_Piece(0, 60, 0), _Piece(61, 200, 1)]
    assert merge_short([_Piece(0, 10, 0), _Piece(11, 200, 0)], 20, 150) == [_Piece(0, 10, 0), _Piece(11, 200, 0)]


@pytest.mark.parametrize("seed", range(20))
def test_struct_chunkers_partition_random_documents(seed):
    rng = random.Random(seed)
    blocks = []
    for i in range(rng.randrange(5, 30)):
        marker = rng.choice(["", f"{i}. ", f"{i}.{rng.randrange(1, 9)} ", "(a) ", "Page 4", "WHEREAS, "])
        words = " ".join(rng.choice(["the", "Party", "shall", "pay.", "Term;", "x" * rng.randrange(1, 40)]) for _ in range(rng.randrange(0, 120)))
        blocks.append(marker + words)
    d = doc("\n\n".join(blocks))
    for chunks in (chunk_struct_a(d, max_len=300, min_len=50), chunk_struct_b(d, min_len=50)):
        check_partition(d, chunks)
    assert all(c.end_char - c.start_char <= 300 for c in chunk_struct_a(d, max_len=300, min_len=50))


# --- fragmentation ------------------------------------------------------------


def test_fragmentation_counts_spans_inside_one_passage():
    d = doc("a" * 1000)
    chunks = chunk_naive(d, chunk_size=500, chunk_overlap=50)  # [0,500) [450,950) [900,1000)
    queries = [
        Query("q1", "d", "?", [GoldSpan(460, 490)], "cuad"),  # inside the overlap: intact
        Query("q2", "d", "?", [GoldSpan(300, 700)], "cuad"),  # crosses: fragmented
        Query("q3", "d", "?", [GoldSpan(300, 700), GoldSpan(10, 20)], "cuad"),  # same span counted once
    ]
    (row,) = fragmentation_rows("cuad", "naive", {"d": d}, chunks, queries)
    assert (row["n_spans"], row["n_intact"]) == (3, 2)
    assert row["fragmentation_rate"] == pytest.approx(1 / 3)
    assert row["n_passages"] == 3


def test_fragmentation_ignores_whitespace_at_span_edges_and_splits_by_source():
    a = doc("  clause one.  clause two.", source="legalbenchrag_cuad", doc_id="a")
    b = doc("privacy text", source="legalbenchrag_privacy_qa", doc_id="b")
    chunks = chunk_struct_b(a, min_len=1) + chunk_struct_b(b, min_len=1)
    queries = [
        Query("q1", "a", "?", [GoldSpan(0, 14)], "legalbenchrag_cuad"),  # "  clause one. " with spaces
        Query("q2", "b", "?", [GoldSpan(0, 7)], "legalbenchrag_privacy_qa"),
    ]
    rows = fragmentation_rows("legalbenchrag", "struct_b", {"a": a, "b": b}, chunks, queries)
    assert [r["source"] for r in rows] == ["legalbenchrag_cuad", "legalbenchrag_privacy_qa", "all"]
    assert all(r["share_intact"] == 1.0 for r in rows)


# --- boundary review ------------------------------------------------------------


def test_review_tokens_round_trip_and_scoring():
    d = doc(CONTRACT)
    marks = boundary_review.boundaries(d)
    annotated = boundary_review.annotate(d.text, marks)
    detected = [p for p, _ in marks]
    assert boundary_review.score_text(d.text, detected, annotated) == {
        "n_detected": len(marks), "n_kept": len(marks), "n_missing": 0}

    # reviewer removes one token and marks one missed boundary before "Price list."
    first = annotated.index("⟦B:")
    edited = annotated[:first] + annotated[annotated.index("⟧", first) + 1:]
    edited = edited.replace("Price list.", "⟦+⟧Price list.")
    result = boundary_review.score_text(d.text, detected, edited)
    assert (result["n_kept"], result["n_missing"]) == (len(marks) - 1, 1)

    with pytest.raises(ValueError, match="changed"):
        boundary_review.score_text(d.text, detected, annotated.replace("Beta", "Gamma", 1))


def test_review_export_and_score(tmp_path):
    documents = {f"d{i}": doc(CONTRACT, doc_id=f"d{i}") for i in range(3)}
    assert boundary_review.export(documents, tmp_path, per_source=2, seed=1) == 2
    files = sorted((tmp_path / "cuad").glob("*.txt"))
    files[0].write_text(files[0].read_text(encoding="utf-8").replace("Price list.", "⟦+⟧Price list."), encoding="utf-8")
    rows = {r["source"]: r for r in boundary_review.score(tmp_path)}
    assert rows["all"]["n_docs"] == 2 and rows["all"]["precision"] == 1.0
    assert rows["all"]["recall"] == pytest.approx(rows["all"]["n_kept"] / (rows["all"]["n_kept"] + 1))
    with pytest.raises(SystemExit):
        boundary_review.export(documents, tmp_path)


def test_review_score_tolerates_bom_crlf_and_final_newline_from_editors(tmp_path):
    documents = {"d": doc(CONTRACT.rstrip("\n"), doc_id="d")}
    boundary_review.export(documents, tmp_path, per_source=1)
    (path,) = (tmp_path / "cuad").glob("*.txt")
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes().replace(b"\n", b"\r\n") + b"\r\n")
    (row,) = [r for r in boundary_review.score(tmp_path) if r["source"] == "all"]
    assert (row["precision"], row["recall"]) == (1.0, 1.0)


def test_missed_boundary_kind_and_context():
    text = "Terms:\n(a) first; and (b) second. “Affiliate” means any entity. 5.2 Price. WHEREAS X"
    assert boundary_review.missed_kind(text, text.index("(a)")) == "enumerated"
    assert boundary_review.missed_context(text, text.index("(a)")) == "line_start"
    assert boundary_review.missed_context(text, text.index("(b)")) == "inside_sentence"
    assert boundary_review.missed_kind(text, text.index("“Affiliate”")) == "definition"
    assert boundary_review.missed_context(text, text.index("“Affiliate”")) == "after_sentence"
    assert boundary_review.missed_kind(text, text.index("5.2")) == "numbered"
    assert boundary_review.missed_kind(text, text.index("WHEREAS")) == "recital"
    assert boundary_review.missed_context(text, 0) == "document_start"


def test_review_tables_match_score_and_type_parser_boundaries(tmp_path):
    documents = {f"d{i}": doc(CONTRACT, doc_id=f"d{i}") for i in range(3)}
    boundary_review.export(documents, tmp_path, per_source=3, seed=1)
    files = sorted((tmp_path / "cuad").glob("*.txt"))
    text = files[0].read_text(encoding="utf-8")
    first = text.index("⟦B:")
    text = text[:first] + text[text.index("⟧", first) + 1:]
    files[0].write_text(text.replace("Price list.", "⟦+⟧Price list."), encoding="utf-8")
    tables = boundary_review.score_tables(tmp_path, n_boot=200, log=lambda m: None)
    (row,) = [r for r in tables["summary"] if r["source"] == "all"]
    (expected,) = [r for r in boundary_review.score(tmp_path) if r["source"] == "all"]
    assert (row["precision"], row["recall"]) == (expected["precision"], expected["recall"])
    assert row["precision_lo"] <= row["precision"] <= row["precision_hi"]
    assert row["n_deleted"] == 1 and row["n_missing"] == 1
    kinds = tables["parser_kinds"]
    assert sum(r["n_detected"] for r in kinds if r["source"] == "all") == row["n_detected"]
    assert sum(r["n_deleted"] for r in kinds if r["source"] == "all") == 1
    assert sum(r["n_missing"] for r in tables["missed_kinds"] if r["source"] == "all") == 1
    boundary_review.write_tables(tables, tmp_path / "csv")
    assert (tmp_path / "csv" / "summary.csv").exists()
