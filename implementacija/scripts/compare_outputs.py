"""Compare reproduced outputs with the committed or earlier ones (plan step O13.5).

    python scripts/compare_outputs.py <reference_dir> <reproduced_dir> [--tol 1e-9] [--log runs/x.log]
        [--alias REPRODUCED=REFERENCE ...] [--ignore-keys KEY ...] [--only GLOB ...] [--stale GLOB ...] [--dpi 100]

Every file of the reference directory is looked up in the reproduced one and
classified as

- identical: the same bytes;
- same-numbers: the bytes differ, but the text with every number taken out is
  the same and every number agrees within --tol (CSV float formatting, the
  order-preserving text of .tex/.md tables);
- same-content: SVG equal but for dc:date and generated ids; PDF the same bytes once CreationDate/ModDate/ID and the xref
  offsets (which move with the date's length) are removed; text equal once
  the --alias paths are read back; JSON equal without the --ignore-keys
  keys; ``\\@namedef{res@...}`` macro files (``numbers.tex``) with the same
  keys and values in another order;
- same-pixels: PDF pages that render (pdftoppm, --dpi) to the same pixels, PNG
  images with the same pixels (Pillow);
- different: anything else, with the first differing lines or numbers;
- missing: not reproduced;
- stale: not reproduced, and named by ``--stale``: a file of the reference
  directory that the current code no longer writes (an older name).

``--alias REPRODUCED=REFERENCE`` reads the text REPRODUCED in a reproduced
text file as REFERENCE (applied in the order given), for paths that the
reproduction writes into its outputs (``runs/repro-x/paper2-corpus`` for
``runs/paper2-corpus``). ``--ignore-keys`` drops keys (at any depth) from
both sides of a JSON file, for provenance that changes with every run
(``created_at``, ``git``, ``environment``).

Macro files are also compared key by key: keys only in one of them and
values that differ are counted and the first ones shown.

Files only in the reproduced directory are listed as extra. Exit status 1 if
any file is different or missing (stale files do not count). Two files can
be given instead of two directories.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
# Creation date and file ID, and the byte offsets that move when the date's length changes.
PDF_VOLATILE = re.compile(
    rb"/(?:CreationDate|ModDate)\s*\(D:[^)]*\)|/ID\s*\[\s*<[0-9A-Fa-f]+>\s*<[0-9A-Fa-f]+>\s*\]"
    rb"|\nxref\n.*?\ntrailer|startxref\s*\d+",
    re.S,
)
TEXT_SUFFIXES = {".csv", ".tex", ".md", ".json", ".jsonl", ".txt", ".svg", ".log", ".yaml", ".yml"}
MAX_TEXT_BYTES = 200_000_000  # larger text files are compared byte for byte only
MACRO = re.compile(r"^\\@namedef\{res@([^}]*)\}\{(.*)\}\s*$")
MAX_SHOWN = 5  # differing keys shown per macro file


@dataclass
class Options:
    tol: float = 1e-9
    aliases: list[tuple[str, str]] = field(default_factory=list)  # (reproduced text, reference text)
    ignore_keys: frozenset[str] = frozenset()
    dpi: int = 100


def numbers_and_skeleton(text: str) -> tuple[str, list[float]]:
    return NUMBER.sub("#", text), [float(x) for x in NUMBER.findall(text)]


SVG_DATE = re.compile(r"<dc:date>[^<]*</dc:date>")
SVG_ID = re.compile(r"\b[hmp][0-9a-f]{10}\b")  # random hatch, marker and clip-path ids (svg.hashsalt unset)


def svg_canonical(text: str) -> str:
    seen: dict[str, str] = {}
    text = SVG_DATE.sub("<dc:date/>", text)
    return SVG_ID.sub(lambda m: seen.setdefault(m.group(0), f"id{len(seen)}"), text)


def parse_alias(item: str) -> tuple[str, str]:
    reproduced, sep, reference = item.partition("=")
    if not sep or not reproduced:
        raise argparse.ArgumentTypeError(f"--alias wants REPRODUCED=REFERENCE, got {item!r}")
    return reproduced, reference


def apply_aliases(text: str, aliases: list[tuple[str, str]]) -> str:
    for reproduced, reference in aliases:
        text = text.replace(reproduced, reference)
    return text


def drop_keys(value, keys: frozenset[str]):
    if isinstance(value, dict):
        return {k: drop_keys(v, keys) for k, v in value.items() if k not in keys}
    if isinstance(value, list):
        return [drop_keys(v, keys) for v in value]
    return value


def compare_lines(ta: str, tb: str, tol: float) -> tuple[str, str]:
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
    if n_diff_lines == 0:
        return "same-content", "equal line by line"
    if worst <= tol:
        return "same-numbers", f"{n_diff_lines} lines differ in number formatting only (max |diff| {worst:.3g})"
    return "different", f"{n_diff_lines} lines differ; max |diff| {worst:.3g} at {where}"


def macros(text: str) -> tuple[dict[str, str], list[str], int]:
    """``\\@namedef{res@key}{value}`` lines as a dict, the other lines, and
    the number of macro lines (more than the dict if a key repeats)."""
    found, other, n = {}, [], 0
    for line in text.splitlines():
        m = MACRO.match(line)
        if m:
            found[m.group(1)] = m.group(2)
            n += 1
        else:
            other.append(line)
    return found, other, n


def compare_macros(ta: str, tb: str, tol: float) -> tuple[str, str]:
    ma, oa, na = macros(ta)
    mb, ob, nb = macros(tb)
    only_ref = sorted(set(ma) - set(mb))
    only_rep = sorted(set(mb) - set(ma))
    differ, worst = [], 0.0
    for key in sorted(set(ma) & set(mb)):
        if ma[key] == mb[key]:
            continue
        sx, nx = numbers_and_skeleton(ma[key])
        sy, ny = numbers_and_skeleton(mb[key])
        if sx == sy and len(nx) == len(ny):
            d = max((abs(u - v) for u, v in zip(nx, ny)), default=0.0)
            if d <= tol:
                worst = max(worst, d)
                continue
        differ.append(key)
    repeats = (na - len(ma)) + (nb - len(mb))
    if not (only_ref or only_rep or differ or repeats) and oa == ob:
        if ma == mb:
            return "same-content", f"same {len(ma)} keys and values, in another order"
        return "same-numbers", f"same {len(ma)} keys; values differ in number formatting only (max |diff| {worst:.3g})"
    parts = [f"{len(ma)} vs {len(mb)} keys"]
    if only_ref:
        parts.append(f"{len(only_ref)} only in reference (first: {', '.join(only_ref[:MAX_SHOWN])})")
    if only_rep:
        parts.append(f"{len(only_rep)} only reproduced (first: {', '.join(only_rep[:MAX_SHOWN])})")
    if differ:
        shown = "; ".join(f"{k}: {ma[k][:60]!r} vs {mb[k][:60]!r}" for k in differ[:MAX_SHOWN])
        parts.append(f"{len(differ)} values differ (first: {shown})")
    if repeats:
        parts.append(f"{repeats} repeated keys")
    if oa != ob:
        parts.append("other lines differ")
    return "different", "; ".join(parts)


def compare_text(a: Path, b: Path, opts: Options) -> tuple[str, str]:
    ta, tb = a.read_text(encoding="utf-8"), b.read_text(encoding="utf-8")
    aliased = apply_aliases(tb, opts.aliases)
    if aliased == ta:
        return "same-content", "equal once the --alias paths are read back"
    tb = aliased
    if a.suffix == ".svg":  # matplotlib stamps the creation time
        ta, tb = svg_canonical(ta), svg_canonical(tb)
        if ta == tb:
            return "same-content", "only dc:date and generated ids differ"
    if a.suffix == ".json" and opts.ignore_keys:
        try:
            ja, jb = json.loads(ta), json.loads(tb)
        except json.JSONDecodeError:
            pass
        else:
            ja, jb = drop_keys(ja, opts.ignore_keys), drop_keys(jb, opts.ignore_keys)
            if ja == jb:
                return "same-content", f"equal without the keys {', '.join(sorted(opts.ignore_keys))}"
            ta, tb = (json.dumps(j, indent=1, sort_keys=True, ensure_ascii=False) for j in (ja, jb))
    if a.suffix == ".tex" and "\\@namedef{res@" in ta:
        return compare_macros(ta, tb, opts.tol)
    return compare_lines(ta, tb, opts.tol)


def render_pdf(path: Path, out_dir: Path, dpi: int) -> list[Path]:
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(path), str(out_dir / "page")],
                   check=True, capture_output=True)
    return sorted(out_dir.glob("page*.png"))


def compare_pdf_pixels(a: Path, b: Path, dpi: int) -> tuple[str, str]:
    if shutil.which("pdftoppm") is None:
        return "different", "PDF content differs (pdftoppm not found; check visually)"
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return "different", "PDF content differs (Pillow not installed; check visually)"
    with tempfile.TemporaryDirectory(prefix="compare-pdf-") as tmp:
        (Path(tmp) / "a").mkdir()
        (Path(tmp) / "b").mkdir()
        try:
            pa = render_pdf(a, Path(tmp) / "a", dpi)
            pb = render_pdf(b, Path(tmp) / "b", dpi)
        except subprocess.CalledProcessError as err:
            return "different", f"PDF does not render: {err.stderr.decode(errors='replace')[:200]}"
        if len(pa) != len(pb):
            return "different", f"{len(pa)} vs {len(pb)} pages"
        for i, (x, y) in enumerate(zip(pa, pb), 1):
            with Image.open(x) as ix, Image.open(y) as iy:
                if ix.size != iy.size:
                    return "different", f"page {i}: {ix.size} vs {iy.size} pixels at {dpi} dpi"
                box = ImageChops.difference(ix.convert("RGB"), iy.convert("RGB")).getbbox()
                if box is not None:
                    return "different", f"page {i}: pixels differ in {box} at {dpi} dpi (check visually)"
    return "same-pixels", f"{len(pa)} pages render to the same pixels at {dpi} dpi"


def compare_png_pixels(a: Path, b: Path) -> tuple[str, str]:
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return "different", "PNG bytes differ (Pillow not installed; check visually)"
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size != ib.size:
            return "different", f"{ia.size} vs {ib.size} pixels"
        box = ImageChops.difference(ia.convert("RGBA"), ib.convert("RGBA")).getbbox(alpha_only=False)
    if box is not None:
        return "different", f"pixels differ in {box} (check visually)"
    return "same-pixels", "PNG bytes differ, pixels are the same"


def compare_file(a: Path, b: Path, opts: Options | float) -> tuple[str, str]:
    if not isinstance(opts, Options):  # the earlier signature: a tolerance
        opts = Options(tol=opts)
    if not b.exists():
        return "missing", ""
    if a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False):
        return "identical", ""
    if a.suffix == ".pdf":
        if PDF_VOLATILE.sub(b"", a.read_bytes()) == PDF_VOLATILE.sub(b"", b.read_bytes()):
            return "same-content", "only CreationDate/ModDate/ID and xref offsets differ"
        return compare_pdf_pixels(a, b, opts.dpi)
    if a.suffix == ".png":
        return compare_png_pixels(a, b)
    if a.suffix in TEXT_SUFFIXES and max(a.stat().st_size, b.stat().st_size) <= MAX_TEXT_BYTES:
        return compare_text(a, b, opts)
    return "different", f"bytes differ ({a.stat().st_size} vs {b.stat().st_size} bytes)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("reproduced", type=Path)
    parser.add_argument("--tol", type=float, default=1e-9, help="Largest absolute difference between numbers")
    parser.add_argument("--only", nargs="+", default=None, help="Compare only these file names (globs)")
    parser.add_argument("--stale", nargs="+", default=[], metavar="GLOB",
                        help="Reference files the current code no longer writes (older names): "
                             "stale, not missing, when they are not reproduced")
    parser.add_argument("--alias", type=parse_alias, action="append", default=[], metavar="REPRODUCED=REFERENCE",
                        help="Read this text of a reproduced file as that of the reference (repeatable, in order)")
    parser.add_argument("--ignore-keys", nargs="+", default=[], metavar="KEY",
                        help="JSON keys (at any depth) left out on both sides")
    parser.add_argument("--dpi", type=int, default=100, help="Resolution of the PDF pixel check")
    parser.add_argument("--log", type=Path, default=None, help="Also append the report here")
    args = parser.parse_args(argv)
    opts = Options(tol=args.tol, aliases=args.alias, ignore_keys=frozenset(args.ignore_keys), dpi=args.dpi)

    log_file = open(args.log, "a", encoding="utf-8") if args.log else None

    def say(line: str) -> None:
        print(line, flush=True)
        if log_file:
            log_file.write(line + "\n")
            log_file.flush()

    if args.reference.is_file():  # one pair of files
        pairs = [(args.reference, args.reproduced, Path(args.reference.name))]
    else:
        ref_files = sorted(p for p in args.reference.rglob("*") if p.is_file())
        if args.only:
            ref_files = [p for p in ref_files if any(p.match(g) for g in args.only)]
        pairs = [(a, args.reproduced / a.relative_to(args.reference), a.relative_to(args.reference)) for a in ref_files]
    say(f"compare: {args.reference} (reference, {len(pairs)} files) vs {args.reproduced}")
    counts: dict[str, int] = {}
    for i, (a, b, rel) in enumerate(pairs, 1):
        status, detail = compare_file(a, b, opts)
        if status == "missing" and any(rel.match(g) for g in args.stale):
            status, detail = "stale", "not written by the current code (an older name)"
        counts[status] = counts.get(status, 0) + 1
        say(f"  [{i}/{len(pairs)}] {status:<12} {rel}" + (f"  ({detail})" if detail else ""))
    extra = [] if args.reference.is_file() or not args.reproduced.is_dir() else sorted(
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
