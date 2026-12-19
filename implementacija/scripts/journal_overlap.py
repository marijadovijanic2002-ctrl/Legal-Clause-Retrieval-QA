"""Verbatim overlap between the journal article and earlier papers (submission check, A9 and A10).

From implementacija/:

    python scripts/journal_overlap.py --journal runs/latex_tools/build/<label>/main.pdf \
        --source icist_1=../icist_1/paper1.pdf --source icist_2=../icist_2/paper2.pdf \
        --out runs/journal-icist-overlap

Similarity checkers report the share of a manuscript's words that lie in long verbatim matches with
published text. This approximates it from the PDFs (pdftotext): line-end hyphens and hyphens are
removed, ligatures unfolded (NFKC), words lower-cased, and every document's reference list is left
out. A journal word counts as matched when it lies in a run of at least --min-words (default 8)
consecutive words that also occurs in a source.

Writes into --out (must not exist):
- summary.csv: matched words and their share per source and for all sources together, for the main
  text (up to the first appendix) and for the appendices;
- passages.csv: every matched passage, longest first, with its journal page, part and source(s).
Log: runs/journal-icist-overlap.log, appended line by line.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "runs" / "journal-icist-overlap.log"


def log(msg: str) -> None:
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} overlap: {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def pages_of(pdf: Path) -> list[str]:
    text = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return [unicodedata.normalize("NFKC", p) for p in text.split("\f")]


def words(text: str) -> list[str]:
    text = re.sub(r"-\s*\n\s*", "", text).replace("-", "")
    return re.findall(r"[a-z0-9]+", text.lower())


def cut_references(pages: list[str]) -> list[str]:
    """Pages up to the last heading line 'References' (that page is cut at the heading)."""
    for i in range(len(pages) - 1, -1, -1):
        m = list(re.finditer(r"(?m)^\s*References\s*$", pages[i]))
        if m:
            return pages[:i] + [pages[i][:m[-1].start()]]
    raise SystemExit("no 'References' heading found")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--journal", type=Path, required=True)
    ap.add_argument("--source", action="append", required=True, metavar="NAME=PDF")
    ap.add_argument("--min-words", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new --out")
    n = args.min_words
    log(f"start: journal {args.journal}, sources {args.source}, min words {n}")

    jpages = cut_references(pages_of(args.journal))
    tokens, page_of, part_of = [], [], []
    part = "main"
    for p, text in enumerate(jpages, start=1):
        m = re.search(r"(?m)^\s*Appendix A\b", text)
        if part == "main" and m:
            before = words(text[:m.start()])
            tokens += before; page_of += [p] * len(before); part_of += ["main"] * len(before)
            text, part = text[m.start():], "appendix"
        w = words(text)
        tokens += w; page_of += [p] * len(w); part_of += [part] * len(w)
    log(f"journal: {len(jpages)} pages before the references, {part_of.count('main')} words in the main text, "
        f"{part_of.count('appendix')} in the appendices")

    covered: dict[str, list[bool]] = {}
    for item in args.source:
        name, pdf = item.split("=", 1)
        sw = words("\n".join(cut_references(pages_of(Path(pdf)))))
        grams = {tuple(sw[i:i + n]) for i in range(len(sw) - n + 1)}
        cov = [False] * len(tokens)
        for i in range(len(tokens) - n + 1):
            if tuple(tokens[i:i + n]) in grams:
                for j in range(i, i + n):
                    cov[j] = True
        covered[name] = cov
        log(f"{name}: {len(sw)} words without references, {sum(cov)} journal words matched")
    covered["all"] = [any(c[i] for c in covered.values()) for i in range(len(tokens))]

    args.out.mkdir(parents=True)
    with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "part", "words", "matched_words", "share"])
        for name, cov in covered.items():
            for prt in ("main", "appendix", "all"):
                idx = [i for i in range(len(tokens)) if prt == "all" or part_of[i] == prt]
                k = sum(cov[i] for i in idx)
                wr.writerow([name, prt, len(idx), k, f"{k / len(idx):.4f}" if idx else ""])
                log(f"{name} {prt}: {k} of {len(idx)} words matched ({k / max(len(idx), 1):.1%})")

    passages, i, cov = [], 0, covered["all"]
    while i < len(tokens):
        if not cov[i]:
            i += 1
            continue
        j = i
        while j < len(tokens) and cov[j]:
            j += 1
        srcs = [name for name, c in covered.items() if name != "all" and any(c[i:j])]
        passages.append((j - i, page_of[i], part_of[i], "+".join(srcs), " ".join(tokens[i:j])))
        i = j
    passages.sort(key=lambda r: (-r[0], r[1]))
    with open(args.out / "passages.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["words", "page", "part", "sources", "text"])
        wr.writerows(passages)
    log(f"{len(passages)} matched passages; longest {passages[0][0] if passages else 0} words; written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
