"""Manual cause labels of the O11 sample against the rule-based indicators (plan steps O11.2 and O11.4).

    python -m src.eval.error_labels --demoted annotations/o11/odgovori/potisnuti.xlsx \
        --missed annotations/o11/odgovori/promaseni.xlsx --auto runs/o11-causes --out runs/o11-manual

People labelled the 80 sampled cases of ``error_sample`` (40 relevant passages that
the reranker drops from the first five, 40 gold spans that no configuration finds)
with one main cause each (``general_answer``, ``boundary_cut``,
``needs_definition``, ``lexical_mismatch``, ``other``) and a comment, without
language models. This script only reads the returned files and the indicators that
``error_causes`` computed for the same cases (``sample_auto.csv``); it labels nothing.

The returned files are validated first: 40 rows each, the sample ids and every
column except ``cause`` and ``comment`` equal to the files given out
(``annotations/o11/{demoted,missed}.csv``), one valid cause per row.

Outputs (``--out``):

- ``labels.csv``: one row per case, the manual label next to its indicators and the
  relative position of the text in its document (0 = first character);
- ``causes.csv``: count and share of each cause per sample (demoted, missed), per
  collection, and for demoted passages per splitter and per first stage;
- ``agreement.csv``: for each cause that has a rule-based indicator, how often the
  indicator fires for cases with that label and for the other cases, the agreement
  of the two binary variables and Cohen's kappa; for the continuous indicators
  (generality, query coverage) their mean per group;
- ``flags.csv``: comments that mention or question the gold annotation, and
  comments that say no cause is visible in the text, found by fixed keyword rules
  (``FLAG_PATTERNS``) on the Serbian comments;
- ``examples.csv``: the examples for the paper (O11.4) by a fixed rule: for each of
  the three named causes (not ``other``) most frequent over both samples, the case
  with the shortest text (passage or span) of at least MIN_EXAMPLE_CHARS characters
  (shorter gold spans are single names or words) among those whose indicator agrees
  with the label (all such cases of the cause if none agrees), ties broken by sample id.

Indicators per cause (``error_causes``): ``boundary_cut`` - ``fragment`` for a
passage, and for a span ``fragment_naive`` or ``fragment_struct_a`` (no passage of
that splitter holds the whole span); ``needs_definition`` - ``ext_definition`` or
``ext_reference``; ``lexical_mismatch`` - ``lexical_zero`` (and the mean
``query_coverage``); ``general_answer`` - the mean ``entrant_generality`` of the
passages that replace a demoted one, and ``generality_top5`` for a span. A label is
one main cause, while indicators are not exclusive, so the share of a cause's cases
in which its indicator fires is the informative measure; kappa is given for
completeness. Descriptive only: 40 cases per sample, no tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from src.annotation import span_types as st

CAUSES = ["general_answer", "boundary_cut", "needs_definition", "lexical_mismatch", "other"]
KINDS = {"demoted": "demoted", "missed": "missed"}
DATASETS = ["legalbenchrag", "cuad"]
N_PER_SAMPLE = 40
MIN_EXAMPLE_CHARS = 80  # as the rule for the CUAD category examples (80 to 300 characters)

# Binary indicator per cause and sample kind: a function of the sample_auto row.
def _flag(row: dict, field: str) -> int | None:
    v = (row.get(field) or "").strip()
    return None if v == "" else int(float(v))


def indicator(cause: str, kind: str, row: dict) -> int | None:
    """1 if the rule-based indicator of ``cause`` fires for the case, 0 if not, None if undefined."""
    if cause == "boundary_cut":
        if kind == "demoted":
            return _flag(row, "fragment")
        parts = [_flag(row, "fragment_naive"), _flag(row, "fragment_struct_a")]
        return None if all(p is None for p in parts) else int(any(p == 1 for p in parts))
    if cause == "needs_definition":
        parts = [_flag(row, "ext_definition"), _flag(row, "ext_reference")]
        return None if all(p is None for p in parts) else int(any(p == 1 for p in parts))
    if cause == "lexical_mismatch":
        return _flag(row, "lexical_zero")
    return None


CONTINUOUS = {  # cause -> {kind: field}
    "general_answer": {"demoted": "entrant_generality", "missed": "generality_top5"},
    "lexical_mismatch": {"demoted": "query_coverage", "missed": "query_coverage"},
}
BINARY_CAUSES = ["boundary_cut", "needs_definition", "lexical_mismatch"]

# Keyword rules on the Serbian comments (case-insensitive).
FLAG_PATTERNS = {
    # the comment mentions the gold annotation ("oznaka", "označen", "obeležen") or calls the case disputed
    "gold_questioned": r"\bsporn|slab dokaz|\boznaka\b|\boznačen|\bobeležen",
    # the annotator sees no cause in the text
    "no_visible_cause": r"uzrok nije vidljiv|ne vidi uzrok|nema vidljivog razloga|ne može (se )?(objasniti|pripisati)",
}


def flags(comment: str) -> dict[str, int]:
    return {name: int(bool(re.search(p, comment, flags=re.IGNORECASE))) for name, p in FLAG_PATTERNS.items()}


def kappa(a: list[int], b: list[int]) -> float | None:
    """Cohen's kappa of two binary variables; None if undefined (expected agreement 1)."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def validate(returned: list[dict], given: list[dict], kind: str) -> list[str]:
    problems = []
    if len(returned) != N_PER_SAMPLE or len(given) != N_PER_SAMPLE:
        problems.append(f"{kind}: {len(returned)} returned and {len(given)} given rows, expected {N_PER_SAMPLE}")
    for r, g in zip(returned, given):
        for col in g:
            if col in ("cause", "comment"):
                continue
            if (r.get(col) or "").strip() != (g.get(col) or "").strip():
                problems.append(f"{kind} {g.get('sample_id')}: column {col} changed")
        if (r.get("cause") or "").strip() not in CAUSES:
            problems.append(f"{kind} {r.get('sample_id')}: cause {r.get('cause')!r} is not one of {CAUSES}")
    return problems


def merge(returned: dict[str, list[dict]], auto: dict[str, dict], texts: dict | None = None) -> list[dict]:
    """One row per case: manual label, indicators and relative position."""
    rows = []
    for kind, items in returned.items():
        for r in items:
            a = auto[r["sample_id"]]
            start, end = (a["start"], a["end"]) if kind == "demoted" else (a["span_start"], a["span_end"])
            start, end = int(start), int(end)
            doc_len = len(texts[(a["dataset"], a["doc_id"])]) if texts else None
            comment = (r.get("comment") or "").strip()
            row = {"sample_id": r["sample_id"], "kind": kind, "dataset": a["dataset"], "source": a["source"],
                   "category": a["category"], "doc_id": a["doc_id"], "chunking": a.get("chunking", ""),
                   "retriever": a.get("retriever", ""), "first_rank": a.get("first_rank", ""),
                   "rerank_rank": a.get("rerank_rank", ""), "start": start, "end": end, "length": end - start,
                   "position": round(start / doc_len, 4) if doc_len else "",
                   "cause": r["cause"].strip(), "comment": comment, "question": r.get("question", ""),
                   "text": r.get("passage") if kind == "demoted" else r.get("span", "")}
            for cause in BINARY_CAUSES:
                v = indicator(cause, kind, a)
                row[f"ind_{cause}"] = "" if v is None else v
            for cause, fields in CONTINUOUS.items():
                v = (a.get(fields[kind]) or "").strip()
                row[f"cont_{cause}"] = "" if v == "" else float(v)
            row.update(flags(comment))
            rows.append(row)
    return rows


def cause_counts(rows: list[dict]) -> list[dict]:
    """Count and share of each cause per sample kind, overall, per collection, per splitter and per first stage."""
    out = []
    for kind in KINDS:
        sel = [r for r in rows if r["kind"] == kind]
        groups = [("all", "all", sel)]
        groups += [("dataset", d, [r for r in sel if r["dataset"] == d]) for d in DATASETS]
        if kind == "demoted":
            for field in ("chunking", "retriever"):
                for value in sorted({r[field] for r in sel}):
                    groups.append((field, value, [r for r in sel if r[field] == value]))
                    for d in DATASETS:
                        groups.append((f"dataset+{field}", f"{d}+{value}",
                                       [r for r in sel if r[field] == value and r["dataset"] == d]))
        for group, value, items in groups:
            c = Counter(r["cause"] for r in items)
            for cause in CAUSES:
                out.append({"kind": kind, "group": group, "value": value, "n": len(items), "cause": cause,
                            "count": c[cause], "share": round(c[cause] / len(items), 4) if items else ""})
    return out


def agreement(rows: list[dict]) -> list[dict]:
    out = []
    for kind in KINDS:
        for dataset in ["all"] + DATASETS:
            sel = [r for r in rows if r["kind"] == kind and dataset in ("all", r["dataset"])]
            for cause in BINARY_CAUSES:
                pairs = [(int(r["cause"] == cause), int(r[f"ind_{cause}"])) for r in sel if r[f"ind_{cause}"] != ""]
                lab = [p for p in pairs if p[0] == 1]
                oth = [p for p in pairs if p[0] == 0]
                k = kappa([p[0] for p in pairs], [p[1] for p in pairs])
                out.append({
                    "kind": kind, "dataset": dataset, "cause": cause, "measure": "binary indicator",
                    "n": len(pairs), "n_label": len(lab), "n_indicator": sum(p[1] for p in pairs),
                    "fires_label": sum(p[1] for p in lab), "fires_other": sum(p[1] for p in oth),
                    "share_fires_label": round(sum(p[1] for p in lab) / len(lab), 4) if lab else "",
                    "share_fires_other": round(sum(p[1] for p in oth) / len(oth), 4) if oth else "",
                    "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4) if pairs else "",
                    "kappa": "" if k is None else round(k, 4),
                })
            for cause in CONTINUOUS:
                vals = [(r["cause"] == cause, r[f"cont_{cause}"]) for r in sel if r[f"cont_{cause}"] != ""]
                lab = [v for is_c, v in vals if is_c]
                oth = [v for is_c, v in vals if not is_c]
                out.append({
                    "kind": kind, "dataset": dataset, "cause": cause, "measure": CONTINUOUS[cause][kind],
                    "n": len(vals), "n_label": len(lab),
                    "mean_label": round(sum(lab) / len(lab), 4) if lab else "",
                    "mean_other": round(sum(oth) / len(oth), 4) if oth else "",
                })
    return out


def flag_counts(rows: list[dict]) -> list[dict]:
    out = []
    for kind in KINDS:
        for cause in ["all"] + CAUSES:
            sel = [r for r in rows if r["kind"] == kind and cause in ("all", r["cause"])]
            row = {"kind": kind, "cause": cause, "n": len(sel)}
            for name in FLAG_PATTERNS:
                row[name] = sum(r[name] for r in sel)
            row["either"] = sum(max(r[name] for name in FLAG_PATTERNS) for r in sel)
            out.append(row)
    return out


def select_examples(rows: list[dict], n: int = 3, min_chars: int = MIN_EXAMPLE_CHARS) -> list[dict]:
    """The case with the shortest text of at least ``min_chars`` characters for each of the ``n`` named causes
    most frequent over both samples, among the cases whose indicator agrees with the label (all such cases of
    the cause if none agrees)."""
    counts = Counter(r["cause"] for r in rows if r["cause"] != "other")
    top = sorted(counts, key=lambda c: (-counts[c], CAUSES.index(c)))[:n]
    out = []
    for rank, cause in enumerate(top, 1):
        cases = [r for r in rows if r["cause"] == cause and r["length"] >= min_chars]
        if not cases:
            continue
        agree = [r for r in cases if r.get(f"ind_{cause}") == 1]
        pool = agree or cases
        best = min(pool, key=lambda r: (r["length"], r["sample_id"]))
        out.append({"rank": rank, "cause": cause, "n_cause": counts[cause], "indicator_agrees": int(bool(agree)),
                    **{k: best[k] for k in ("sample_id", "kind", "dataset", "source", "category", "chunking",
                                            "retriever", "first_rank", "rerank_rank", "length", "position", "comment",
                                            "question", "text")}})
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demoted", type=Path, default=Path("annotations/o11/odgovori/potisnuti.xlsx"))
    parser.add_argument("--missed", type=Path, default=Path("annotations/o11/odgovori/promaseni.xlsx"))
    parser.add_argument("--given", type=Path, default=Path("annotations/o11"),
                        help="folder with the files given out (demoted.csv, missed.csv)")
    parser.add_argument("--auto", type=Path, default=Path("runs/o11-causes"))
    parser.add_argument("--out", type=Path, default=Path("runs/o11-manual"))
    parser.add_argument("--no-texts", action="store_true", help="skip the documents (no relative positions)")
    parser.add_argument("--log", type=Path, default=Path("runs/o11-manual.log"))
    args = parser.parse_args(argv)
    log = st.Log(args.log)
    try:
        returned, problems = {}, []
        for kind, path in (("demoted", args.demoted), ("missed", args.missed)):
            _, rows = st.read_table(path)
            with open(args.given / f"{kind}.csv", encoding="utf-8") as f:
                given = list(csv.DictReader(f))
            problems += validate(rows, given, kind)
            returned[kind] = rows
            log(f"error_labels: {path}: {len(rows)} rows, causes {dict(Counter(r.get('cause') for r in rows))}")
        for p in problems[:20]:
            log(f"error_labels: problem: {p}")
        if problems:
            log(f"error_labels: {len(problems)} problems; not analysed")
            return 1
        auto = {}
        for d in DATASETS:
            with open(args.auto / d / "sample_auto.csv", encoding="utf-8") as f:
                auto.update({r["sample_id"]: r for r in csv.DictReader(f)})
        log(f"error_labels: {len(auto)} cases with indicators from {args.auto}")
        texts = None if args.no_texts else st.load_texts(DATASETS)
        rows = merge(returned, auto, texts)
        args.out.mkdir(parents=True, exist_ok=True)
        tables = {"labels.csv": rows, "causes.csv": cause_counts(rows), "agreement.csv": agreement(rows),
                  "flags.csv": flag_counts(rows), "examples.csv": select_examples(rows)}
        for name, table in tables.items():
            write_csv(args.out / name, table)
            log(f"error_labels: wrote {args.out / name} ({len(table)} rows)")
        for r in tables["agreement.csv"]:
            if r["dataset"] == "all" and r["measure"] == "binary indicator":
                log(f"error_labels: {r['kind']} {r['cause']}: indicator fires for {r['fires_label']}/{r['n_label']} "
                    f"labelled and {r['fires_other']}/{r['n'] - r['n_label']} other cases, kappa {r['kappa']}")
        for r in tables["examples.csv"]:
            log(f"error_labels: example {r['rank']}: {r['cause']} -> {r['sample_id']} ({r['length']} chars)")
        settings = {"demoted": str(args.demoted), "demoted_sha256": st.sha256(args.demoted),
                    "missed": str(args.missed), "missed_sha256": st.sha256(args.missed), "auto": str(args.auto),
                    "flag_patterns": FLAG_PATTERNS}
        (args.out / "settings.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
