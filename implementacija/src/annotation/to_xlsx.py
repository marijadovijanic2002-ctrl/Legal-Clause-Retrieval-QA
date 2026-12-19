"""Annotator spreadsheets as .xlsx instead of CSV.

    python -m src.annotation.to_xlsx IN.csv OUT.xlsx [--choices COL=a,b,c ...] [--binary COL ...]

Same columns and rows as the CSV. Long text columns wrap and are wide, the
header row is bold and frozen, ``--binary`` columns accept only empty, 0 or 1,
and ``--choices`` columns get a drop-down list. src.annotation.span_types
reads the result back with read_table. Refuses to overwrite OUT.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

LONG_TEXT = {"question", "context_before", "span_text", "context_after", "passage", "span", "komentar", "comment"}
WIDE = 60
NARROW = 14


def convert(src: Path, dst: Path, choices: dict[str, list[str]] | None = None, binary: list[str] | None = None,
            wide: list[str] | None = None) -> int:
    """``wide``: further columns laid out like the long text columns (wide, wrapped)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    if dst.exists():
        raise FileExistsError(f"{dst} exists; not overwriting")
    with open(src, encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        f.seek(0)
        reader = csv.reader(f, delimiter=";" if first.count(";") > first.count(",") else ",")
        header = next(reader)
        rows = list(reader)
    choices, binary = choices or {}, binary or []

    wb = Workbook()
    ws = wb.active
    ws.title = "anotacija"
    ws.append(header)
    for row in rows:
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "B2"
    n = len(rows) + 1
    for i, name in enumerate(header, start=1):
        letter = get_column_letter(i)
        long_text = name in LONG_TEXT or name in (wide or [])
        ws.column_dimensions[letter].width = WIDE if long_text else NARROW
        if long_text:
            for (cell,) in ws.iter_rows(min_row=2, max_row=n, min_col=i, max_col=i):
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        if name in binary:
            dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True, showErrorMessage=True,
                                errorTitle="Samo 0 ili 1", error="Upisati 1 (ima tip) ili ostaviti prazno.")
        elif name in choices:
            dv = DataValidation(type="list", formula1='"' + ",".join(choices[name]) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Nepoznata vrednost", error="Izabrati sa liste.")
        else:
            continue
        ws.add_data_validation(dv)
        dv.add(f"{letter}2:{letter}{n}")
    wb.save(dst)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--choices", nargs="*", default=[], help="COL=a,b,c")
    parser.add_argument("--binary", nargs="*", default=[])
    args = parser.parse_args(argv)
    choices = {c.split("=", 1)[0]: c.split("=", 1)[1].split(",") for c in args.choices}
    n = convert(args.src, args.dst, choices, args.binary)
    print(f"to_xlsx: {args.src} -> {args.dst} ({n} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
