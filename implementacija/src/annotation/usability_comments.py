"""Themes of the legal expert's comments on the usability ratings and the comments quoted in the paper
(plan step A4.6).

    python -m src.annotation.usability_comments runs/a4-usability --out runs/a4-usability/comments

This step was not fixed before the ratings were returned (the fixed analysis is
``usability analyze``); it is descriptive. It reads ``ratings.csv`` written by
``usability analyze`` and gives each rated set with a comment one theme by fixed
keyword rules on the Serbian comment, the first rule that matches (``THEMES``):

- ``other_document``: every passage comes from other documents;
- ``cut_off``: the relevant provision is cut off by a passage boundary;
- ``outside_text``: the answer depends on a definition or a provision that is not shown;
- ``absent``: the provision asked for is not among the passages;
- ``not_answering``: the passages are on a related provision that does not answer;
- ``incomplete``: the rest (the relevant text is shown, but an element is missing).

Outputs: ``themes.csv`` (one row per set with a comment), ``theme_counts.csv``
(sets per theme and rating, per dataset and over both), ``full_coverage.csv``
(the sets whose passages hold every gold character, R_unique = 1, by rating) and
``selection.csv``, the comments for the paper by a fixed rule:

1. for each rating with comments, the most frequent theme, and within it the
   comment text given for the most sets of that rating (ties: first rating id);
2. among the sets with R_unique = 1 rated below 3, the same rule.

A comment chosen twice is listed once. Translations for the paper are kept by hand
in a separate file and matched to the Serbian text by ``journal_tables``.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

from src.annotation import span_types as st

THEMES = [
    ("other_document", r"drugih dokumenata"),
    ("cut_off", r"prekid|prekin|odseč|nedostaje kraj|nedostaje početak|vidi se samo deo"),
    ("outside_text", r"definicij|nije prikazan|upućivanj|prethodn"),
    ("absent", r"^(nema|nije navedeno|nisu navedene|nije naveden|nije utvrđeno)\b"),
    ("not_answering", r"\bne (daje odgovor|pokazuje|govori|razjašnjava|utvrđuju|potvrđuju)\b"),
    ("incomplete", r""),
]
THEME_NAMES = [t for t, _ in THEMES]
FULL = 0.9999  # R_unique at or above this counts as every gold character shown


def theme(comment: str) -> str:
    for name, pattern in THEMES:
        if re.search(pattern, comment, flags=re.IGNORECASE):
            return name
    return THEME_NAMES[-1]


def read_sets(ratings_csv: Path) -> list[dict]:
    """One row per rated set (a set shown for several systems appears once)."""
    with open(ratings_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sets: dict[str, dict] = {}
    for r in rows:
        if r["rating_id"] not in sets:
            sets[r["rating_id"]] = {"rating_id": r["rating_id"], "dataset": r["dataset"], "rating": int(r["rating"]),
                                    "r_unique": float(r["r_unique"]), "comment": r["comment"].strip(),
                                    "systems": r["system"]}
        else:
            sets[r["rating_id"]]["systems"] += ";" + r["system"]
    return list(sets.values())


def themed(sets: list[dict]) -> list[dict]:
    return [{**s, "theme": theme(s["comment"])} for s in sets if s["comment"]]


def counts(sets: list[dict], rows: list[dict]) -> list[dict]:
    out = []
    for dataset in sorted({s["dataset"] for s in sets}) + ["all"]:
        for rating in (1, 2, 3):
            n_sets = sum(1 for s in sets if dataset in ("all", s["dataset"]) and s["rating"] == rating)
            sel = [r for r in rows if dataset in ("all", r["dataset"]) and r["rating"] == rating]
            c = Counter(r["theme"] for r in sel)
            for name in THEME_NAMES:
                out.append({"dataset": dataset, "rating": rating, "n_sets": n_sets, "n_comments": len(sel),
                            "theme": name, "count": c[name],
                            "share_of_comments": round(c[name] / len(sel), 4) if sel else ""})
    return out


def full_coverage(sets: list[dict]) -> list[dict]:
    out = []
    for dataset in sorted({s["dataset"] for s in sets}) + ["all"]:
        sel = [s for s in sets if dataset in ("all", s["dataset"]) and s["r_unique"] >= FULL]
        c = Counter(s["rating"] for s in sel)
        out.append({"dataset": dataset, "n_full": len(sel), **{f"rating_{k}": c[k] for k in (1, 2, 3)}})
    return out


def pick(rows: list[dict]) -> dict | None:
    """Most frequent theme, then the comment text given for the most sets (ties: first rating id)."""
    if not rows:
        return None
    by_theme = Counter(r["theme"] for r in rows)
    top = max(THEME_NAMES, key=lambda t: (by_theme[t], -THEME_NAMES.index(t)))
    sel = sorted((r for r in rows if r["theme"] == top), key=lambda r: r["rating_id"])
    by_text = Counter(r["comment"] for r in sel)
    best = max(sel, key=lambda r: (by_text[r["comment"]], -sel.index(r)))
    return {**best, "theme_count": by_theme[top], "n_rows": len(rows), "n_sets_same_text": by_text[best["comment"]]}


def selection(rows: list[dict], questions: dict[str, str] | None = None) -> list[dict]:
    out, seen = [], set()
    groups = [(f"rating {k}", [r for r in rows if r["rating"] == k]) for k in (1, 2, 3)]
    groups.append(("R_unique = 1, rating below 3", [r for r in rows if r["r_unique"] >= FULL and r["rating"] < 3]))
    for rule, items in groups:
        chosen = pick(items)
        if chosen is None or chosen["comment"] in seen:
            continue
        seen.add(chosen["comment"])
        out.append({"rule": rule, **{k: chosen[k] for k in ("rating_id", "dataset", "rating", "r_unique", "systems",
                                                             "theme", "theme_count", "n_rows", "n_sets_same_text",
                                                             "comment")},
                    "question": (questions or {}).get(chosen["rating_id"], "")})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis", type=Path, help="output folder of usability analyze (ratings.csv)")
    parser.add_argument("--out", type=Path, default=None, help="default: <analysis>/comments")
    parser.add_argument("--questions", type=Path, default=Path("annotations/a4/ocene.csv"),
                        help="the rating table given out (rating_id, pitanje): the question of each selected comment")
    parser.add_argument("--log", type=Path, default=Path("runs/a4-usability-comments.log"))
    args = parser.parse_args(argv)
    log = st.Log(args.log)
    try:
        out = args.out or args.analysis / "comments"
        out.mkdir(parents=True, exist_ok=True)
        sets = read_sets(args.analysis / "ratings.csv")
        rows = themed(sets)
        questions = {}
        if args.questions and Path(args.questions).exists():
            _, qrows = st.read_table(args.questions)
            questions = {r["rating_id"]: r.get("pitanje", "") for r in qrows}
        log(f"usability_comments: {len(sets)} sets, {len(rows)} with a comment; themes {dict(Counter(r['theme'] for r in rows))}")
        tables = {"themes.csv": rows, "theme_counts.csv": counts(sets, rows), "full_coverage.csv": full_coverage(sets),
                  "selection.csv": selection(rows, questions)}
        for name, table in tables.items():
            write_csv(out / name, table)
            log(f"usability_comments: wrote {out / name} ({len(table)} rows)")
        for r in tables["selection.csv"]:
            log(f"usability_comments: {r['rule']}: {r['rating_id']} ({r['theme']}): {r['comment']}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
