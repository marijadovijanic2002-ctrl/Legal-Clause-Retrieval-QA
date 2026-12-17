import pandas as pd

from src.eval import paper_tables


def test_latex_typesets_signed_strings_as_numbers():
    df = pd.DataFrame({"retriever": ["BM25", "MPNet"], "A": ["-0.004", "+0.065*"], "x": [0.5, -0.25]})
    tex = paper_tables.latex(df, 3)
    assert tex.startswith("\\begin{tabular}{lrr}")
    assert "BM25 & $-$0.004 & 0.500 \\\\" in tex
    assert "MPNet & +0.065* & $-$0.250 \\\\" in tex


def test_write_numbers_defines_each_key(tmp_path):
    path = tmp_path / "numbers.tex"
    paper_tables.write_numbers(path, {"t3-lbr-mpnet-a-diff": "+0.065", "frag-lbr-a": "65.6\\%"}, {"cuad": "document"})
    text = path.read_text(encoding="utf-8")
    assert "\\@namedef{res@t3-lbr-mpnet-a-diff}{+0.065}" in text
    assert "\\@namedef{res@frag-lbr-a}{65.6\\%}" in text
    assert text.index("\\makeatletter") < text.index("\\@namedef") < text.index("\\makeatother")


def test_signed_formats_minus_for_latex():
    assert paper_tables.signed(0.0491) == "+0.049"
    assert paper_tables.signed(-0.1461) == "$-$0.146"
