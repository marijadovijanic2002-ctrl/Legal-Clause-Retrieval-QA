"""Cause indicators by legal span type (plan step O11.3).

    python -m src.eval.error_types --types annotations/span_types.csv --causes runs/o11-causes --out runs/o11-types

Links the rule-based indicators of ``error_causes`` (O11.2), computed there
for every gold span and every relevant top-K passage of the two
collections, with the legal span types of A1 on the annotated sample (the
team's final labels, ``span_types merge``). Nothing is retrieved or
recomputed here: the script joins the stored files and averages.

**EXPLORATORY.** Like the rest of O11.2, this analysis was not fixed in
advance. It gives estimates with 95% percentile intervals from a bootstrap
over documents and no significance tests, p-values or multiplicity
correction. Every output carries ``status = EXPLORATORY``.

Spans (``span_links.csv``, ``by_type.csv``)
    Each A1 span is joined to its row of
    ``<causes>/<dataset>/missed_spans.csv`` by dataset, query, document and
    both offsets. ``error_causes`` merges the gold spans of a query before it
    computes the indicators, so an A1 span that touches or overlaps another
    gold span of its query has no row of its own. Such a span is listed with
    ``join = none`` and the reason, and is left out of the span table,
    because the stored indicators would describe the merged span.

    Measures, as defined in ``error_causes`` and read for the span itself:

    - ``missed``: no configuration of the dataset's main run returns a
      character of the span in its top 10;
    - ``fragment_naive``, ``fragment_struct_a``: no passage of that splitter
      contains the whole span;
    - ``ext_definition``: the span uses a defined term whose definition lies
      outside the span (terms defined in most documents do not count);
    - ``ext_reference``: the span holds a cross-reference that is unresolved
      or whose target lies outside the span;
    - ``lexical_zero``: no content word of the question occurs in the span;
      ``query_coverage`` is the share of the question's content words that
      occur;
    - ``span_len``: characters of the span without surrounding white space.

Rows of both tables (``type`` column)
    The eight span types (multi-label: a span counts in every type it has),
    ``all``, the four A1.7 groups as ``group:<name>``
    (``qualification_test.a17_group``; they partition the spans) and, for
    each type, ``rest:<type>``: the spans that do not have it. Difference
    rows: ``diff:qualification-general_rule``, the two groups that the paper
    compares, and ``diff:<type>-rest`` for each type. A difference is taken
    inside each bootstrap draw, so it is paired on the drawn documents.

Weighting
    ``weighted`` uses the sample column ``weight`` (sum w x / sum w within
    the row), which estimates the collection; ``equal`` repeats everything
    with equal weights as a check. A passage carries the weight of its span.

Passages (``passages_by_type.csv``)
    Rows of ``<causes>/<dataset>/demoted_cases.csv`` (a passage of the gold
    document that overlaps the query's gold spans and is in the first-stage
    top 5, for fixed windows or variant A and any retriever) whose passage
    shares at least one character with the A1 span of the same query. This
    is the rule by which ``error_causes`` calls a passage relevant, applied
    to the typed span instead of to all gold spans of the query: a passage
    that overlaps only another gold span says nothing about the typed span
    and is left out, and a stricter rule (most of the passage, or the whole
    span) would drop the passages that carry a piece of a long span, which
    are the ones boundaries cut. Rows are pooled over retrievers (one row
    per passage and retriever), separately per splitter, so a retriever
    counts in proportion to the relevant passages it puts in its top 5.
    ``demoted`` is the share of these passages that the reranker drops from
    the top 5 (``base = passages``); each mechanism of ``error_causes`` is a
    share of the demoted passages (``base = demoted``).

Intervals
    One set of draws per dataset (``stats.DocResampler``): the documents of
    the dataset's A1 spans are drawn with replacement, each with all its
    spans and passages. The draws are shared by both tables and by every
    row, measure and weighting. A draw in which a row has no unit gives no
    value and is dropped (``n_boot_valid``). ``n_spans``, ``n_passages``,
    ``n_positive`` and ``n_docs`` stay in every row, so thin cells are
    visible.

Manual sample (``sample_overlap.csv``)
    The 80 cases people label for O11.2 (``annotations/o11``), each with its
    link to the A1 sample: a missed span that is an A1 span (same query and
    offsets), or a demoted passage that overlaps the A1 span of its query.
    The passage offsets come from ``demoted_cases.csv`` (same key as
    ``error_causes.sample_rows``). The count tells whether the manual causes
    can be related to the span types directly.

Outputs in ``--out``: the four CSV files above and ``settings.json`` (input
checksums, git commit, seed, draws, counts). Log: ``runs/<out name>.log``,
appended. A non-empty output folder is refused unless ``--overwrite``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from src.annotation import qualification_test as qt
from src.annotation import span_types as st
from src.annotation import type_coverage as tc
from src.eval import provenance
from src.eval.error_causes import MECHANISMS
from src.eval.error_sample import DEMOTED_CHUNKINGS

STATUS = "EXPLORATORY"
STATUS_NOTE = ("not fixed in advance; estimates with 95% percentile intervals from a bootstrap over documents, "
               "no significance tests, p-values or multiplicity correction")
DEFAULT_CAUSES = Path("runs/o11-causes")
DEFAULT_OUT = Path("runs/o11-types")
DEFAULT_SAMPLES = Path("annotations/o11")
DEFAULT_N_BOOT = 10_000
DATASETS = ("cuad", "legalbenchrag")

SPAN_BINARY = ["missed", "fragment_naive", "fragment_struct_a", "ext_definition", "ext_reference", "lexical_zero"]
SPAN_MEANS = ["query_coverage", "span_len"]
SPAN_MEASURES = SPAN_BINARY + SPAN_MEANS
# columns of missed_spans.csv copied to span_links.csv
CAUSE_COLUMNS = ["missed", "span_len", "fragment_naive", "fragment_struct_a", "ext_definition", "ext_reference",
                 "lexical_zero", "query_coverage", "generality_top5", "doc_hit_share", "doc_never", "query_spans",
                 "sibling_found", "duplicate_found"]
DEMOTED = "demoted"
PASSAGE_MEASURES = [DEMOTED, *MECHANISMS]

GROUP_ROWS = [tc.GROUP_PREFIX + g for g in qt.GROUPS]
TYPE_ROWS = [*st.TYPE_KEYS, tc.ALL, *GROUP_ROWS]
REST_PREFIX = "rest:"  # the spans without a type
LEVEL_ROWS = TYPE_ROWS + [REST_PREFIX + t for t in st.TYPE_KEYS]
DIFF = f"diff:{qt.QUALIFICATION}-{qt.GENERAL_RULE}"
# difference row -> (row, reference row)
DIFFS = {DIFF: (tc.GROUP_PREFIX + qt.QUALIFICATION, tc.GROUP_PREFIX + qt.GENERAL_RULE),
         **{f"diff:{t}-rest": (t, REST_PREFIX + t) for t in st.TYPE_KEYS}}
WEIGHTINGS = ["weighted", "equal"]

JOINED, NOT_JOINED = "exact", "none"
PASSAGE_COUNTS = [f"{kind}_{c}" for c in DEMOTED_CHUNKINGS for kind in ("passages", DEMOTED)]
LINK_FIELDS = ["status", "span_id", "dataset", "source", "category", "query_id", "doc_id", "start", "end", "weight",
               *st.TYPE_KEYS, "group", "join", "join_note", *CAUSE_COLUMNS, *PASSAGE_COUNTS]
TYPE_FIELDS = ["status", "dataset", "weighting", "type", "measure", "n_spans", "n_positive", "n_docs", "sum_weight",
               "n_spans_ref", "n_docs_ref", "value", "ci_low", "ci_high", "n_boot_valid"]
PASSAGE_FIELDS = ["status", "dataset", "weighting", "chunking", "type", "measure", "base", "n_passages",
                  "n_positive", "n_spans", "n_docs", "sum_weight", "n_passages_ref", "n_spans_ref", "n_docs_ref",
                  "value", "ci_low", "ci_high", "n_boot_valid"]
SAMPLE_FIELDS = ["status", "sample_id", "kind", "dataset", "query_id", "chunking", "retriever", "first_rank",
                 "start", "end", "link", "span_id", "span_start", "span_end"]
# links of a manually labelled case to the A1 sample
LINK_SPAN, LINK_PASSAGE, LINK_QUERY, LINK_NONE, LINK_UNMATCHED = "same_span", "overlaps_span", "same_query", "none", "unmatched"


# --- reading and joining ------------------------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def members(span: dict) -> list[str]:
    """TYPE_ROWS a span belongs to: each of its types, ``all`` and its A1.7 group."""
    out = tc.type_members(span)  # leaves the excluded group out
    if qt.a17_group(span) == qt.EXCLUDED:
        out.append(tc.GROUP_PREFIX + qt.EXCLUDED)
    return out


def _span_key(row: dict, start: str, end: str) -> tuple[str, str, str, int, int]:
    return row["dataset"], row["query_id"], row["doc_id"], int(row[start]), int(row[end])


def link_spans(spans: Sequence[dict], cause_rows: Sequence[dict]) -> list[dict]:
    """A1 spans with the indicators of their ``missed_spans.csv`` row.

    The join is exact (dataset, query, document, both offsets). A span
    without a row gets ``join = none`` and ``join_note`` with the reason."""
    by_key: dict[tuple, dict] = {}
    by_query: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in cause_rows:
        key = _span_key(r, "span_start", "span_end")
        if key in by_key:
            raise ValueError(f"missed_spans.csv lists a span twice: {key}")
        by_key[key] = r
        by_query[(r["dataset"], r["query_id"])].append(r)
    out = []
    for s in spans:
        row = {**s, "status": STATUS, "group": qt.a17_group(s), "join": JOINED, "join_note": ""}
        cause = by_key.get(_span_key(s, "start", "end"))
        if cause is not None:
            row.update({c: cause.get(c, "") for c in CAUSE_COLUMNS})
        else:
            row["join"] = NOT_JOINED
            row["join_note"] = _why_not_joined(s, by_query.get((s["dataset"], s["query_id"]), []))
        out.append(row)
    return out


def _why_not_joined(span: dict, query_rows: Sequence[dict]) -> str:
    a, b = int(span["start"]), int(span["end"])
    if not query_rows:
        return "the query has no row in missed_spans.csv"
    same_doc = [(int(r["span_start"]), int(r["span_end"])) for r in query_rows if r["doc_id"] == span["doc_id"]]
    if not same_doc:
        return "the rows of the query are about another document"
    inside = [(s, e) for s, e in same_doc if s <= a and b <= e]
    if inside:
        return f"lies inside the merged gold span [{inside[0][0]}, {inside[0][1]}) of the query"
    over = [(s, e) for s, e in same_doc if s < b and a < e]
    if over:
        return "overlaps the merged gold spans " + ", ".join(f"[{s}, {e})" for s, e in over)
    return "no span with these offsets (white space only, or another gold file)"


def link_passages(spans: Sequence[dict], case_rows: Sequence[dict]) -> list[dict]:
    """Rows of ``demoted_cases.csv`` whose passage shares a character with the A1 span of the same query."""
    by_query: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in spans:
        by_query[(s["dataset"], s["query_id"])].append(s)
    out = []
    for r in case_rows:
        start, end = int(r["start"]), int(r["end"])
        for s in by_query.get((r["dataset"], r["query_id"]), ()):
            if r["doc_id"] == s["doc_id"] and start < int(s["end"]) and int(s["start"]) < end:
                out.append({**r, "span_id": s["span_id"]})
    return out


def sample_overlap(spans: Sequence[dict], case_rows: Sequence[dict], sample_dir: Path) -> list[dict]:
    """The manually labelled O11 cases with their link to the A1 sample."""
    by_query: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in spans:
        by_query[(s["dataset"], s["query_id"])].append(s)
    demoted = {(r["dataset"], r["query_id"], r["chunking"], r["retriever"], int(r["first_rank"])): r
               for r in case_rows if int(r["demoted"])}
    out = []
    for kind in ("demoted", "missed"):
        path = Path(sample_dir) / f"{kind}.csv"
        for c in read_csv(path) if path.exists() else []:
            row = {"status": STATUS, "sample_id": c["sample_id"], "kind": kind, "dataset": c["dataset"],
                   "query_id": c["query_id"], "link": LINK_NONE}
            candidates = by_query.get((c["dataset"], c["query_id"]), [])
            if kind == "missed":
                start, end = int(c["span_start"]), int(c["span_end"])
                hit = [s for s in candidates if (int(s["start"]), int(s["end"])) == (start, end)]
                link = LINK_SPAN
            else:
                row.update({k: c[k] for k in ("chunking", "retriever", "first_rank")})
                passage = demoted.get((c["dataset"], c["query_id"], c["chunking"], c["retriever"], int(c["first_rank"])))
                if passage is None:
                    out.append({**row, "link": LINK_UNMATCHED})
                    continue
                start, end = int(passage["start"]), int(passage["end"])
                hit = [s for s in candidates if s["doc_id"] == passage["doc_id"]
                       and start < int(s["end"]) and int(s["start"]) < end]
                link = LINK_PASSAGE
            row.update({"start": start, "end": end})
            linked = hit or candidates
            if linked:
                row.update({"link": link if hit else LINK_QUERY, "span_id": linked[0]["span_id"],
                            "span_start": linked[0]["start"], "span_end": linked[0]["end"]})
            out.append(row)
    return out


# --- statistics -----------------------------------------------------------------------------


def _number(value) -> float:
    return math.nan if value in ("", None) else float(value)


class Units:
    """The spans and passages of one dataset on one set of bootstrap draws.

    Units are the joined A1 spans followed by the linked passages. A measure
    is a vector over all units with nan wherever it is not defined (the
    other kind of unit, another splitter, a passage that was not demoted, a
    missing indicator), so every statistic is a weighted mean over the units
    of a row with a defined value."""

    def __init__(self, spans: Sequence[dict], passages: Sequence[dict], n_boot: int, seed: int):
        from src.eval.stats import DocResampler

        by_id = {s["span_id"]: s for s in spans}
        self.spans = list(spans)
        self.passages = list(passages)
        owners = self.spans + [by_id[p["span_id"]] for p in self.passages]
        self.docs = np.array([u["doc_id"] for u in owners], dtype=object)
        self.span_ids = np.array([u["span_id"] for u in owners], dtype=object)
        self.weights = {"weighted": np.array([float(u["weight"]) for u in owners]), "equal": np.ones(len(owners))}
        unit_members = [members(u) for u in owners]
        self.masks = {t: np.array([t in m for m in unit_members], dtype=bool) for t in TYPE_ROWS}
        self.masks.update({REST_PREFIX + t: ~self.masks[t] for t in st.TYPE_KEYS})
        # every document of the dataset's A1 spans is drawn, also those without a joined span or a passage
        self.res = DocResampler(list(self.docs), n_boot, 0, np.random.default_rng(seed))
        self.n_spans = len(self.spans)

    def span_measure(self, name: str) -> np.ndarray:
        x = np.full(len(self.docs), np.nan)
        x[: self.n_spans] = [_number(s.get(name)) if s["join"] == JOINED else np.nan for s in self.spans]
        return x

    def passage_measure(self, name: str, chunking: str) -> np.ndarray:
        """``demoted`` over the passages of a splitter; a mechanism over its demoted passages."""
        x = np.full(len(self.docs), np.nan)
        for i, p in enumerate(self.passages, start=self.n_spans):
            if p["chunking"] != chunking:
                continue
            if name == DEMOTED:
                x[i] = float(int(p["demoted"]))
            elif int(p["demoted"]):
                x[i] = float(p["mechanism"] == name)
        return x

    def stat(self, values: np.ndarray, weighting: str, row: str) -> dict:
        """Weighted mean of the defined values in one row, its bootstrap draws and the counts."""
        valid = ~np.isnan(values)
        mask = self.masks[row] & valid
        weights = self.weights[weighting]
        filled = np.where(valid, values, 0.0)[:, None]
        boot = qt._boot_wmean(self.res, filled, weights, mask)[:, 0]
        mean = float(qt._wmean(filled[mask], weights[mask])[0]) if mask.any() else math.nan
        return {"mean": mean, "boot": boot, "n": int(mask.sum()), "n_positive": float(values[mask].sum()),
                "n_spans": len(set(self.span_ids[mask])), "n_docs": len(set(self.docs[mask])),
                "sum_weight": float(weights[mask].sum())}


def _interval(observed: float, boot: np.ndarray) -> dict:
    """Percentile interval of the valid draws (the p-value of ``_interval_p`` is not used: no tests here)."""
    ip = qt._interval_p(observed, boot)
    return {"ci_low": ip["ci_low"], "ci_high": ip["ci_high"], "n_boot_valid": ip["n_boot_valid"]}


def _rows(units: Units, values: np.ndarray, binary: bool, count: str) -> list[dict]:
    """One measure for every weighting and row, plus the difference rows of DIFFS.

    ``count`` names the column with the number of units ("n_spans" or "n_passages")."""
    out = []
    for weighting in WEIGHTINGS:
        stats = {t: units.stat(values, weighting, t) for t in LEVEL_ROWS}
        for t, s in stats.items():
            out.append({"weighting": weighting, "type": t, count: s["n"],
                        "n_positive": int(round(s["n_positive"])) if binary else "",
                        "n_spans": s["n_spans"] if count != "n_spans" else s["n"], "n_docs": s["n_docs"],
                        "sum_weight": s["sum_weight"], "value": s["mean"], **_interval(s["mean"], s["boot"])})
        for name, (row, reference) in DIFFS.items():
            a, b = stats[row], stats[reference]
            estimable = a["n"] > 0 and b["n"] > 0
            diff = a["mean"] - b["mean"] if estimable else math.nan
            out.append({"weighting": weighting, "type": name, count: a["n"], "n_positive": "",
                        "n_spans": a["n_spans"] if count != "n_spans" else a["n"], "n_docs": a["n_docs"],
                        "sum_weight": "", f"{count}_ref": b["n"],
                        "n_spans_ref": b["n_spans"] if count != "n_spans" else b["n"], "n_docs_ref": b["n_docs"],
                        "value": diff, **_interval(diff, a["boot"] - b["boot"])})
    return out


def dataset_tables(dataset: str, linked: Sequence[dict], passages: Sequence[dict], n_boot: int = DEFAULT_N_BOOT,
                   seed: int = 0, log: Callable[[str], None] | None = None) -> tuple[list[dict], list[dict]]:
    """Rows of ``by_type.csv`` and ``passages_by_type.csv`` for one dataset.

    ``linked``: rows of link_spans; ``passages``: rows of link_passages."""
    spans = [s for s in linked if s["dataset"] == dataset]
    if not spans:
        return [], []
    units = Units(spans, [p for p in passages if p["dataset"] == dataset], n_boot, seed)
    base = {"status": STATUS, "dataset": dataset}
    by_type, by_passage = [], []
    for i, measure in enumerate(SPAN_MEASURES, 1):
        rows = _rows(units, units.span_measure(measure), measure in SPAN_BINARY, "n_spans")
        by_type += [{**base, "measure": measure, **r} for r in rows]
        if log:
            log(f"error_types: {dataset}: span measure {i}/{len(SPAN_MEASURES)} ({measure})")
    for chunking in DEMOTED_CHUNKINGS:
        for measure in PASSAGE_MEASURES:
            rows = _rows(units, units.passage_measure(measure, chunking), True, "n_passages")
            by_passage += [{**base, "chunking": chunking, "measure": measure,
                            "base": "passages" if measure == DEMOTED else DEMOTED, **r} for r in rows]
        if log:
            log(f"error_types: {dataset}: passage measures of {chunking} done")
    return by_type, by_passage


# --- output ---------------------------------------------------------------------------------


def _clean(row: dict) -> dict:
    """nan as an empty cell."""
    return {k: ("" if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}


def passage_counts(passages: Sequence[dict]) -> dict[str, dict[str, int]]:
    """span_id -> number of linked passages and of demoted ones, per splitter."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(PASSAGE_COUNTS, 0))
    for p in passages:
        if p["chunking"] in DEMOTED_CHUNKINGS:
            counts[p["span_id"]][f"passages_{p['chunking']}"] += 1
            counts[p["span_id"]][f"{DEMOTED}_{p['chunking']}"] += int(p["demoted"])
    return counts


def _fmt(row: dict) -> str:
    if row["value"] == "" or (isinstance(row["value"], float) and math.isnan(row["value"])):
        return "n/a"
    return f"{row['value']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"


def log_summary(log: Callable[[str], None], by_type: Sequence[dict], by_passage: Sequence[dict]) -> None:
    """The weighted main numbers, so the log can be read without the tables."""
    pick = lambda rows, **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    type_diffs = [d for d in DIFFS if d != DIFF]
    for dataset in dict.fromkeys(r["dataset"] for r in by_type):
        for measure in SPAN_MEASURES:
            parts = []
            for t in (*DIFFS[DIFF], DIFF):
                r = pick(by_type, dataset=dataset, weighting="weighted", type=t, measure=measure)[0]
                n = f"n={r['n_spans']}" + (f", positive={r['n_positive']}" if r["n_positive"] != "" else "")
                parts.append(f"{t.removeprefix(tc.GROUP_PREFIX)} {_fmt(r)} ({n})")
            log(f"error_types: {dataset} weighted {measure}: " + "; ".join(parts))
            # the type furthest from the spans without it, as a pointer into by_type.csv
            rows = [r for d in type_diffs for r in pick(by_type, dataset=dataset, weighting="weighted", type=d,
                                                        measure=measure) if not math.isnan(r["value"])]
            if rows:
                r = max(rows, key=lambda r: abs(r["value"]))
                log(f"error_types: {dataset} weighted {measure}: largest type difference {r['type']} {_fmt(r)} "
                    f"(n={r['n_spans']} against {r['n_spans_ref']})")
        for chunking in DEMOTED_CHUNKINGS:
            parts = []
            for t in (*DIFFS[DIFF], DIFF):
                r = pick(by_passage, dataset=dataset, weighting="weighted", chunking=chunking, type=t, measure=DEMOTED)[0]
                parts.append(f"{t.removeprefix(tc.GROUP_PREFIX)} {_fmt(r)} (passages={r['n_passages']}, spans={r['n_spans']})")
            log(f"error_types: {dataset} weighted share demoted, {chunking}: " + "; ".join(parts))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--types", type=Path, default=st.SPAN_TYPES_FILE, help="final A1 labels (span_types merge)")
    parser.add_argument("--causes", type=Path, default=DEFAULT_CAUSES, help="output folder of error_causes")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES, help="the manually labelled O11 sample")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="write into a non-empty output folder")
    parser.add_argument("--log", type=Path, help="default: runs/<out name>.log")
    args = parser.parse_args(argv)
    log = st.Log(args.log or Path("runs") / f"{args.out.name}.log")
    try:
        return run(args, log)
    finally:
        log.close()


def run(args, log: Callable[[str], None]) -> int:
    log(f"error_types: {STATUS} ({STATUS_NOTE}); types {args.types}, causes {args.causes}, samples {args.samples}, "
        f"out {args.out}, n_boot {args.n_boot}, seed {args.seed}")
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        log(f"error_types: {args.out} is not empty; refusing to overwrite (use --overwrite or another --out)")
        return 1
    spans = read_csv(args.types)
    datasets = [d for d in DATASETS if any(s["dataset"] == d for s in spans)]
    unknown = sorted({s["dataset"] for s in spans} - set(DATASETS))
    if unknown:
        log(f"error_types: unknown datasets in {args.types}: {unknown}")
        return 1
    inputs = [args.types]
    cause_rows, case_rows = [], []
    for dataset in datasets:
        files = [args.causes / dataset / "missed_spans.csv", args.causes / dataset / "demoted_cases.csv"]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            log(f"error_types: missing input: {', '.join(missing)}")
            return 1
        inputs += files
        cause_rows += read_csv(files[0])
        case_rows += read_csv(files[1])
        log(f"error_types: {dataset}: {sum(r['dataset'] == dataset for r in cause_rows)} span rows and "
            f"{sum(r['dataset'] == dataset for r in case_rows)} passage rows read from {args.causes / dataset}")
    log(f"error_types: {len(spans)} A1 spans from {args.types}: "
        + ", ".join(f"{d} {sum(s['dataset'] == d for s in spans)}" for d in datasets))

    linked = link_spans(spans, cause_rows)
    join = {d: dict(Counter(s["join"] for s in linked if s["dataset"] == d)) for d in datasets}
    for d in datasets:
        log(f"error_types: {d}: join with missed_spans.csv: {join[d].get(JOINED, 0)} exact, "
            f"{join[d].get(NOT_JOINED, 0)} not joined")
    for s in linked:
        if s["join"] == NOT_JOINED:
            log(f"error_types: not joined: {s['span_id']} ({s['dataset']}, {s['query_id']}, [{s['start']}, {s['end']})): "
                f"{s['join_note']}")
    for d in datasets:
        groups = Counter(s["group"] for s in linked if s["dataset"] == d and s["join"] == JOINED)
        log(f"error_types: {d}: joined spans per A1.7 group: " + ", ".join(f"{g} {groups.get(g, 0)}" for g in qt.GROUPS)
            + f"; documents {len({s['doc_id'] for s in linked if s['dataset'] == d})}")

    passages = link_passages(spans, case_rows)
    counts = passage_counts(passages)
    for s in linked:
        s.update(counts.get(s["span_id"], dict.fromkeys(PASSAGE_COUNTS, 0)))
    passage_summary: dict[str, dict] = {}
    for d in datasets:
        passage_summary[d] = {}
        for c in DEMOTED_CHUNKINGS:
            rows = [p for p in passages if p["dataset"] == d and p["chunking"] == c]
            passage_summary[d][c] = {
                "passages": len(rows), DEMOTED: sum(int(p["demoted"]) for p in rows),
                "spans": len({p["span_id"] for p in rows}), "spans_total": sum(s["dataset"] == d for s in spans),
                "by_retriever": dict(sorted(Counter(p["retriever"] for p in rows).items()))}
            ps = passage_summary[d][c]
            log(f"error_types: {d} {c}: {ps['passages']} relevant top-5 passages overlap an A1 span "
                f"({ps[DEMOTED]} demoted), for {ps['spans']} of {ps['spans_total']} A1 spans; "
                f"by retriever: {ps['by_retriever']}")
        any_passage = len({p["span_id"] for p in passages if p["dataset"] == d})
        passage_summary[d]["spans_with_a_passage"] = any_passage
        log(f"error_types: {d}: {any_passage} A1 spans have such a passage under at least one splitter")

    by_type, by_passage = [], []
    for i, d in enumerate(datasets, 1):
        log(f"error_types: bootstrap {i}/{len(datasets)}: {d}, {args.n_boot} draws over documents")
        rows_t, rows_p = dataset_tables(d, linked, passages, args.n_boot, args.seed, log)
        by_type += rows_t
        by_passage += rows_p
    log_summary(log, by_type, by_passage)

    overlap = sample_overlap(spans, case_rows, args.samples)
    inputs += [f for f in (args.samples / "demoted.csv", args.samples / "missed.csv") if f.exists()]
    overlap_summary = {kind: dict(sorted(Counter(r["link"] for r in overlap if r["kind"] == kind).items()))
                       for kind in ("demoted", "missed")}
    log(f"error_types: manual O11 sample ({len(overlap)} cases) against the A1 sample: {overlap_summary}")

    args.out.mkdir(parents=True, exist_ok=True)
    st.write_csv(args.out / "span_links.csv", [_clean(r) for r in linked], LINK_FIELDS)
    st.write_csv(args.out / "by_type.csv", [_clean(r) for r in by_type], TYPE_FIELDS)
    st.write_csv(args.out / "passages_by_type.csv", [_clean(r) for r in by_passage], PASSAGE_FIELDS)
    st.write_csv(args.out / "sample_overlap.csv", overlap, SAMPLE_FIELDS)
    settings = {
        "status": STATUS, "status_note": STATUS_NOTE,
        "types": str(args.types), "causes": str(args.causes), "samples": str(args.samples),
        "sha256": {str(p): provenance.file_sha256(p) for p in inputs},
        "git": provenance.git_state(), "n_boot": args.n_boot, "seed": args.seed,
        "rows": LEVEL_ROWS + list(DIFFS), "weightings": WEIGHTINGS, "span_measures": SPAN_MEASURES,
        "passage_measures": PASSAGE_MEASURES, "chunkings": list(DEMOTED_CHUNKINGS),
        "join": join, "not_joined": [{"span_id": s["span_id"], "reason": s["join_note"]}
                                     for s in linked if s["join"] == NOT_JOINED],
        "passages": passage_summary, "sample_overlap": overlap_summary,
        "span_join": "exact: dataset, query, document and both offsets of a row of missed_spans.csv",
        "passage_rule": "a row of demoted_cases.csv whose passage shares at least one character with the A1 span "
                        "of the same query; pooled over retrievers, per splitter; a passage carries its span's weight",
        "interval": "95% percentile, bootstrap over the documents of the dataset's A1 spans, one draw set per "
                    "dataset shared by both tables; a difference row is taken inside each draw",
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log(f"error_types: wrote {args.out}: {len(linked)} spans, {len(by_type)} rows by type, "
        f"{len(by_passage)} passage rows, {len(overlap)} sampled cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
