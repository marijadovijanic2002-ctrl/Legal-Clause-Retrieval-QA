"""Build the repository README from docs/README.template.md.

The template holds the prose. Every result in it is a placeholder that this
script fills from files the paper scripts generate, so nothing is typed in by
hand:

- ``{{1:key}}`` and ``{{2:key}}``: the value of ``\\res{key}`` in the
  ``numbers.tex`` of paper 1 and paper 2;
- ``{{table:name.md}}``: a Markdown table written by ``paper_tables``;
- figures: PNGs from ``runs/``, scaled down and copied to ``docs/figures/``.

An unknown key or a missing file stops the build.

    python -m src.eval.readme
"""

from __future__ import annotations

import argparse
import datetime
import re
from pathlib import Path

NUMBER = re.compile(r"\\@namedef\{res@([^}]+)\}\{(.*)\}\s*$", re.M)
PLACEHOLDER = re.compile(r"\{\{(1|2|table):([^}]+)\}\}")

# name in docs/figures/ -> file under runs/
FIGURES = {
    "paper1_rerank.png": "paper1-tables/figure_rerank.png",
    "paper1_sample.png": "paper1-tables/figure_sample.png",
    "paper2_fragmentation.png": "paper-tables/main/figure1_fragmentation.png",
    "paper2_budget.png": "paper-tables/main/figure2_budget.png",
    "paper2_rerank.png": "paper-tables/main/figure4_rerank.png",
}
FIGURE_WIDTH = 1600


def load_numbers(path: Path) -> dict[str, str]:
    """``\\res`` keys and values of a generated numbers.tex."""
    return dict(NUMBER.findall(Path(path).read_text(encoding="utf-8")))


def plain(value: str) -> str:
    """A numbers.tex value as plain text."""
    value = value.replace("$-$", "\u2212").replace("\\%", "%").replace("--", "\u2013")
    return value.replace("$", "").replace("\\,", "")


def fill(template: str, numbers: dict[str, dict[str, str]], tables: Path) -> str:
    """Replace every placeholder; raise on a key or table that does not exist."""

    def value(match: re.Match) -> str:
        kind, name = match.group(1), match.group(2).strip()
        if kind == "table":
            return (Path(tables) / name).read_text(encoding="utf-8").strip()
        if name not in numbers[kind]:
            raise KeyError(f"paper {kind} has no number {name!r}")
        return plain(numbers[kind][name])

    return PLACEHOLDER.sub(value, template)


def copy_figures(runs: Path, out: Path, log) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    for i, (name, source) in enumerate(FIGURES.items(), 1):
        image = Image.open(Path(runs) / source).convert("RGB")
        if image.width > FIGURE_WIDTH:
            height = round(image.height * FIGURE_WIDTH / image.width)
            image = image.resize((FIGURE_WIDTH, height), Image.LANCZOS)
        image.save(out / name, optimize=True)
        log(f"figure {i}/{len(FIGURES)}: {source} -> {out / name} ({image.width}x{image.height})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, default=Path("../docs/README.template.md"))
    parser.add_argument("--out", type=Path, default=Path("../README.md"))
    parser.add_argument("--paper1", type=Path, default=Path("../icist_1/tables/numbers.tex"))
    parser.add_argument("--paper2", type=Path, default=Path("../icist_2/tables/numbers.tex"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--tables", type=Path, default=None, help="default: <runs>/paper-tables/main")
    parser.add_argument("--figures-out", type=Path, default=Path("../docs/figures"))
    parser.add_argument("--log", type=Path, default=None, help="default: <runs>/readme.log")
    args = parser.parse_args(argv)

    log_path = args.log or args.runs / "readme.log"
    with open(log_path, "a", encoding="utf-8") as log_file:

        def log(message: str) -> None:
            line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} readme: {message}"
            print(line, flush=True)
            log_file.write(line + "\n")
            log_file.flush()

        numbers = {"1": load_numbers(args.paper1), "2": load_numbers(args.paper2)}
        log(f"numbers: paper 1 {len(numbers['1'])}, paper 2 {len(numbers['2'])}")
        template = args.template.read_text(encoding="utf-8")
        used = PLACEHOLDER.findall(template)
        text = fill(template, numbers, args.tables or args.runs / "paper-tables" / "main")
        log(f"filled {len(used)} placeholders from {args.template}")
        copy_figures(args.runs, args.figures_out, log)
        args.out.write_text(text, encoding="utf-8")
        log(f"wrote {args.out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
