"""Compare reproduced outputs with the committed or earlier ones (plan step O13.5).

    python scripts/compare_outputs.py <reference_dir> <reproduced_dir> [--tol 1e-9] [--log runs/x.log]

Every file of the reference directory is looked up in the reproduced one and
classified as

- identical: the same bytes;
- same-numbers: the bytes differ, but the text with every number taken out is
  the same and every number agrees within --tol (CSV float formatting, the
  order-preserving text of .tex/.md tables);
- same-content: SVG equal but for dc:date and generated ids; PDF the same bytes once CreationDate/ModDate/ID and the xref
  offsets (which move with the date's length) are removed;
- different: anything else, with the first differing lines or numbers;
- missing: not reproduced.

Files only in the reproduced directory are listed as extra. Exit status 1 if
any file is different or missing.
"""

from __future__ import annotations

import argparse
import filecmp
import re
import sys
from pathlib import Path

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
# Creation date and file ID, and the byte offsets that move when the date's length changes.
PDF_VOLATILE = re.compile(
    rb"/(?:CreationDate|ModDate)\s*\(D:[^)]*\)|/ID\s*\[\s*<[0-9A-Fa-f]+>\s*<[0-9A-Fa-f]+>\s*\]"
    rb"|\nxref\n.*?\ntrailer|startxref\s*\d+",
    re.S,
)
TEXT_SUFFIXES = {".csv", ".tex", ".md", ".json", ".txt", ".svg"}
MAX_TEXT_BYTES = 200_000_000  # larger text files are compared byte for byte only


def numbers_and_skeleton(text: str) -> tuple[str, list[float]]:
    return NUMBER.sub("#", text), [float(x) for x in NUMBER.findall(text)]


SVG_DATE = re.compile(r"<dc:date>[^<]*</dc:date>")
SVG_ID = re.compile(r"\b[hmp][0-9a-f]{10}\b")  # random hatch, marker and clip-path ids (svg.hashsalt unset)


def svg_canonical(text: str) -> str:
    seen: dict[str, str] = {}
    text = SVG_DATE.sub("<dc:date/>", text)
    return SVG_ID.sub(lambda m: seen.setdefault(m.group(0), f"id{len(seen)}"), text)


def compare_text(a: Path, b: Path, tol: float) -> tuple[str, str]:
    ta, tb = a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")
    if a.suffix == ".svg":  # matplotlib stamps the creation time
        ta, tb = svg_canonical(ta), svg_canonical(tb)
        if ta == tb:
            return "same-content", "only dc:date and generated ids differ"
    la, lb = ta.splitlines(), tb.splitlines()
    if len(la) != len(lb):
        return "different", f"{len(la)} vs {len(lb)} lines"
    worst, where, n_diff_lines = 0.0, "", 0
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x == y:
            continue
        n_diff_lines += 1
        sx, nx = numbers_and_skeleton(x)
        sy, ny = numbers_and_skeleton(y)
        if sx != sy or len(nx) != len(ny):
            return "different", f"line {i}: {x[:160]!r} vs {y[:160]!r}"
        for u, v in zip(nx, ny):
            d = abs(u - v)
            if d > worst:
                worst, where = d, f"line {i}: {u!r} vs {v!r}"
    if worst <= tol:
        return "same-numbers", f"{n_diff_lines} lines differ in number formatting only (max |diff| {worst:.3g})"
    return "different", f"{n_diff_lines} lines differ; max |diff| {worst:.3g} at {where}"


def compare_file(a: Path, b: Path, tol: float) -> tuple[str, str]:
    if not b.exists():
        return "missing", ""
    if a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False):
        return "identical", ""
    if a.suffix == ".pdf":
        if PDF_VOLATILE.sub(b"", a.read_bytes()) == PDF_VOLATILE.sub(b"", b.read_bytes()):
            return "same-content", "only CreationDate/ModDate/ID and xref offsets differ"
        return "different", "PDF content differs (check visually)"
    if a.suffix in TEXT_SUFFIXES and max(a.stat().st_size, b.stat().st_size) <= MAX_TEXT_BYTES:
        return compare_text(a, b, tol)
    return "different", f"bytes differ ({a.stat().st_size} vs {b.stat().st_size} bytes)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("reproduced", type=Path)
    parser.add_argument("--tol", type=float, default=1e-9, help="Largest absolute difference between numbers")
    parser.add_argument("--only", nargs="+", default=None, help="Compare only these file names (globs)")
    parser.add_argument("--log", type=Path, default=None, help="Also append the report here")
    args = parser.parse_args(argv)

    log_file = open(args.log, "a", encoding="utf-8") if args.log else None

    def say(line: str) -> None:
        print(line, flush=True)
        if log_file:
            log_file.write(line + "\n")
            log_file.flush()

    ref_files = sorted(p for p in args.reference.rglob("*") if p.is_file())
    if args.only:
        ref_files = [p for p in ref_files if any(p.match(g) for g in args.only)]
    say(f"compare: {args.reference} (reference, {len(ref_files)} files) vs {args.reproduced}")
    counts: dict[str, int] = {}
    for i, a in enumerate(ref_files, 1):
        rel = a.relative_to(args.reference)
        status, detail = compare_file(a, args.reproduced / rel, args.tol)
        counts[status] = counts.get(status, 0) + 1
        say(f"  [{i}/{len(ref_files)}] {status:<12} {rel}" + (f"  ({detail})" if detail else ""))
    extra = sorted(
        p.relative_to(args.reproduced) for p in args.reproduced.rglob("*")
        if p.is_file() and not (args.reference / p.relative_to(args.reproduced)).exists()
        and (not args.only or any(p.match(g) for g in args.only))
    )
    for rel in extra:
        say(f"  extra        {rel}")
    say("compare: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + f", extra {len(extra)}")
    if log_file:
        log_file.close()
    return 1 if counts.get("different") or counts.get("missing") else 0


if __name__ == "__main__":
    sys.exit(main())
