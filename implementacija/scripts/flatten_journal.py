"""Flatten the journal into single .tex files for submission (plan step A9).

The Springer Nature template asks: "Please do not use \\input{...} to include other tex files. Submit
your LaTeX manuscript as one .tex document." Figures and the .bib go up as separate files.

From implementacija/:

    python scripts/flatten_journal.py --out runs/latex_tools/submission/<label> [--blind] [--build]

What it writes into --out (which must not exist):
- main.tex: the manuscript in one file. Every \\input of a section or table is inlined; every
  \\fittable{W}{tables/x} becomes \\fittablebody{W}{<content of tables/x.tex>}, the same box with the table
  inline. The generated number files (tables/numbers.tex has about 108,000 keys) are replaced by the
  definitions of the keys the text uses. Comment text is dropped (a % that ends a line stays, so the
  spacing does not change), so no working note reaches the editor.
- title_page.tex: the separate title page (authors, abstract, declarations), flattened the same way.
- the figures, next to the .tex files, with \\includegraphics pointing to the bare file names (submission
  systems keep the uploaded files in one folder); refs.bib, sn-jnl.cls and sn-basic.bst.

--blind defines \\blindmanuscript, so the manuscript hides authors and declarations, and leaves
sections/authors.tex and sections/declarations.tex out of main.tex altogether; the script then checks
that no author name or e-mail address is left in main.tex.

--build compiles both files in --out (pdflatex, bibtex, pdflatex twice; LaTeX packages missing from the
local TeX Live are taken from runs/latex_tools/texpkgs, see scripts/build_journal.sh). Compare the result
with the modular build of scripts/build_journal.sh, e.g. with pdftotext.

Log: runs/flatten-journal.log, appended line by line.
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # implementacija/
JOURNAL = HERE.parent / "journal"
LOG = HERE / "runs" / "flatten-journal.log"
NUMBER_FILES = ("tables/numbers.tex", "tables/category_examples_numbers.tex")
OMIT_BLIND = ("sections/authors", "sections/declarations")
FITTABLE_END = r"  \begin{tabular}{@{}c@{}}\usebox{\fittablebox}\end{tabular}}"
FITTABLE_BODY = (
    "% \\fittablebody: \\fittable with the table given inline instead of as a file name.\n"
    "\\newcommand{\\fittablebody}[2]{\\begingroup\n"
    "  \\@ifundefined{TPTsav@tabular}{}{\\let\\tabular\\TPTsav@tabular\\let\\endtabular\\TPTsav@endtabular}%\n"
    "  \\global\\setbox\\fittablebox\\hbox{\\resizebox{#1}{!}{#2}}\\endgroup\n"
    "  \\begin{tabular}{@{}c@{}}\\usebox{\\fittablebox}\\end{tabular}}"
)

INPUT = re.compile(r"\\input\{([^{}#]+)\}")
FITTABLE = re.compile(r"\\fittable\{([^{}]*)\}\{([^{}#]+)\}")
IFFILE = re.compile(r"\\IfFileExists\{([^{}]+)\}\{\\input\{[^{}]+\}\}\{\}")
GRAPHICS = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?\{)([^{}]+)\}")
RES = re.compile(r"\\res\{([^{}]+)\}")
NAMEDEF = re.compile(r"^\\@namedef\{res@([^{}]+)\}\{.*\}\s*$", re.M)


def log(msg: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} flatten: {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def strip_comments(text: str) -> str:
    """Drop the text of every comment. A line that was only a comment disappears; a comment after
    text keeps its %, which still swallows the end of the line."""
    out = []
    for line in text.split("\n"):
        m = re.search(r"(?<!\\)(?:\\\\)*%", line)
        if m is None:
            out.append(line)
            continue
        cut = m.end() - 1                                   # position of the %
        if line[:cut].strip() == "":
            continue                                        # a whole-line comment: no tokens, no paragraph break
        out.append(line[:cut + 1])
    return "\n".join(out)


def read_tex(rel: str) -> str:
    path = JOURNAL / (rel if rel.endswith(".tex") else rel + ".tex")
    return path.read_text(encoding="utf-8")


def flatten(rel: str, blind: bool, seen: list[str]) -> str:
    seen.append(rel)
    text = strip_comments(read_tex(rel))

    def number_marker(m: re.Match) -> str:
        assert m.group(1) in NUMBER_FILES, m.group(1)
        return f"\\FLATTENNUMBERS{{{m.group(1)}}}"

    text = IFFILE.sub(number_marker, text)

    def fittable(m: re.Match) -> str:
        body = flatten(m.group(2), blind, seen)            # verbatim, final newline included, as \input reads it
        return f"\\fittablebody{{{m.group(1)}}}{{{body}}}"

    text = FITTABLE.sub(fittable, text)

    def inline(m: re.Match) -> str:
        target = m.group(1)
        if blind and target in OMIT_BLIND:
            return ""
        body = flatten(target, blind, seen)
        return body[:-1] if body.endswith("\n") else body   # the \input line's own end of line follows
    return INPUT.sub(inline, text)


def number_block(text: str, files: list[str]) -> tuple[str, int]:
    """The \\@namedef lines of the keys used in text, from the generated number files."""
    defs: dict[str, str] = {}
    for rel in files:
        for m in NAMEDEF.finditer((JOURNAL / rel).read_text(encoding="utf-8")):
            defs.setdefault(m.group(1), m.group(0).rstrip())
    used = set(RES.findall(text))
    missing = sorted(used - set(defs))
    if missing:
        raise SystemExit(f"keys used but not generated: {missing[:20]}")
    lines = [defs[k] for k in sorted(used)]
    return "\\makeatletter\n" + "\n".join(lines) + "\n\\makeatother", len(lines)


def build_one(text: str, blind: bool, out: Path, figures: set[str]) -> tuple[str, int]:
    files = [f for f in NUMBER_FILES if f"\\FLATTENNUMBERS{{{f}}}" in text]
    block, n_keys = number_block(text, files)
    first = True
    for f in NUMBER_FILES:
        marker = f"\\FLATTENNUMBERS{{{f}}}"
        if marker in text:
            text = text.replace(marker, block if first else "", 1)
            first = False
    assert "\\FLATTENNUMBERS" not in text

    def graphics(m: re.Match) -> str:
        name = Path(m.group(2)).name
        figures.add(m.group(2))
        return f"{m.group(1)}{name}}}"

    text = GRAPHICS.sub(graphics, text)
    if "\\fittablebody{" in text:
        assert text.count(FITTABLE_END) == 1, "the definition of \\fittable changed; update FITTABLE_END"
        text = text.replace(FITTABLE_END, FITTABLE_END + "\n" + FITTABLE_BODY, 1)
    if blind:
        text = "\\def\\blindmanuscript{}\n" + text
    return text, n_keys


def author_strings() -> list[str]:
    """Names (as typed in sections/authors.tex) and e-mail addresses of the authors."""
    src = (JOURNAL / "sections" / "authors.tex").read_text(encoding="utf-8")
    names = re.findall(r"\\fnm\{([^{}]+)\}", src) + re.findall(r"\\sur\{([^{}]+)\}", src)
    mails = re.findall(r"\\email\{([^{}]+)\}", src)
    return names + mails


def compile_tex(out: Path, stem: str, bib: bool) -> None:
    env = dict(os.environ, TEXINPUTS=f".:{HERE / 'runs' / 'latex_tools' / 'texpkgs'}//:")
    steps = [["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"]]
    if bib:
        steps.append(["bibtex", stem])
    steps += [["pdflatex", "-interaction=nonstopmode", f"{stem}.tex"]] * 2
    for cmd in steps:
        r = subprocess.run(cmd, cwd=out, env=env, capture_output=True, text=True)
        pages = re.findall(r"Output written on \S+ \((\d+) pages", r.stdout)
        log(f"{' '.join(cmd)}: exit {r.returncode}" + (f", {pages[-1]} pages" if pages else ""))
    errors = sorted(set(re.findall(r"^! .*$", (out / f"{stem}.log").read_text(errors="replace"), re.M)))
    log(f"{stem}.log errors: {errors}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="output folder (must not exist)")
    ap.add_argument("--blind", action="store_true", help="anonymised manuscript for double-anonymous review")
    ap.add_argument("--build", action="store_true", help="compile main.tex and title_page.tex in --out")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new folder")
    args.out.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    log(f"start: out {args.out}, blind {args.blind}, journal {JOURNAL}, commit {commit}")

    figures: set[str] = set()
    for stem, blind in (("main", args.blind), ("title_page", False)):
        seen: list[str] = []
        text, n_keys = build_one(flatten(stem, blind, seen), blind, args.out, figures)
        leftovers = INPUT.findall(text) + FITTABLE.findall(text)
        if leftovers:
            raise SystemExit(f"{stem}: unresolved inputs {leftovers[:5]}")
        (args.out / f"{stem}.tex").write_text(text, encoding="utf-8")
        log(f"{stem}.tex: {len(seen)} files inlined, {n_keys} number keys, {len(text):,} characters")
        if stem == "main" and blind:
            found = [s for s in author_strings() if s in text]
            if found:
                raise SystemExit(f"blind manuscript still contains {found}")
            log("blind check: no author name or e-mail address in main.tex")

    for rel in sorted(figures):
        shutil.copy2(JOURNAL / rel, args.out / Path(rel).name)
    for name in ("refs.bib", "sn-jnl.cls", "sn-basic.bst"):
        shutil.copy2(JOURNAL / name, args.out / name)
    log(f"copied {len(figures)} figures, refs.bib, sn-jnl.cls, sn-basic.bst")

    if args.build:
        compile_tex(args.out, "main", bib=True)
        compile_tex(args.out, "title_page", bib=False)
    log("done")


if __name__ == "__main__":
    sys.exit(main())
