from src.chunking.matched import chunk_matched
from src.chunking.structural import chunk_struct_a
from src.data.schema import Document

TEXT = "\n\n".join(
    f"{i}. Heading {i}. " + " ".join(f"Word{j} of clause {i} says something." for j in range(3 + 4 * (i % 5))) for i in range(1, 30)
)


def _doc(doc_id="d"):
    fields = {"doc_id": doc_id, "text": TEXT, "source": "cuad"}
    return Document(**fields)


def test_same_number_and_lengths_but_other_cuts():
    a, m = chunk_struct_a(_doc()), chunk_matched(_doc())
    assert len(a) == len(m)
    # Slots are permuted, trimming moves an edge by at most the whitespace at a cut.
    total_a, total_m = (sum(c.end_char - c.start_char for c in cs) for cs in (a, m))
    assert abs(total_a - total_m) <= 4 * len(a)
    assert {c.start_char for c in a} != {c.start_char for c in m}


def test_disjoint_and_offsets_match_text():
    m = chunk_matched(_doc())
    assert all(x.end_char <= y.start_char for x, y in zip(m, m[1:]))
    assert all(TEXT[c.start_char : c.end_char] == c.text for c in m)


def test_deterministic_per_document():
    assert chunk_matched(_doc()) == chunk_matched(_doc())
    assert [c.start_char for c in chunk_matched(_doc("e"))] != [c.start_char for c in chunk_matched(_doc())]
