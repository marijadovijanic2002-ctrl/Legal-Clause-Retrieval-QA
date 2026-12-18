import csv

import pytest

pytest.importorskip("openpyxl")

from src.annotation import span_types, to_xlsx


def test_roundtrip_matches_csv(tmp_path):
    header = ["span_id", "span_text", *span_types.TYPE_COLUMNS, span_types.COMMENT_COLUMN]
    rows = [["a1-001", "The Licensee shall not\nassign.", *(["1"] + [""] * (len(span_types.TYPE_COLUMNS) - 1)), "ok"],
            ["a1-002", "Text", *([""] * len(span_types.TYPE_COLUMNS)), ""]]
    src = tmp_path / "f.csv"
    with open(src, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([header, *rows])
    dst = tmp_path / "f.xlsx"
    assert to_xlsx.convert(src, dst, binary=list(span_types.TYPE_COLUMNS)) == 2
    assert span_types.read_annotations(dst) == span_types.read_annotations(src)
    with pytest.raises(FileExistsError):
        to_xlsx.convert(src, dst)


def test_numeric_cells_read_as_01(tmp_path):
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["span_id", *span_types.TYPE_COLUMNS, span_types.COMMENT_COLUMN])
    ws.append(["a1-1", 1, *([None] * (len(span_types.TYPE_COLUMNS) - 1)), None])
    path = tmp_path / "x.xlsx"
    wb.save(path)
    labels = span_types.read_annotations(path)["a1-1"]
    assert labels["done"] and labels["comment"] == ""
