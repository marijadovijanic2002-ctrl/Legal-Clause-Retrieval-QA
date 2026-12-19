"""Legal typology of gold spans (plan step A1).

Subcommands (run from ``implementacija/``)::

    python -m src.annotation.span_types sample      # draws annotations/a1/sample.csv
    python -m src.annotation.span_types export      # annotator spreadsheets in annotations/a1/
    python -m src.annotation.span_types kappa A.csv B.csv --out annotations/a1/kappa_pilot.csv
    python -m src.annotation.span_types merge F1.csv [F2.csv ...] --out annotations/span_types.csv
    python -m src.annotation.span_types resolve     # + settled disagreements -> annotations/span_types_resolved.csv
    python -m src.annotation.span_types span-recall runs/<id> --types annotations/span_types.csv

Unit of annotation: one gold span, i.e. one ``[start, end)`` pair of one query.
A span can have several types (multi-label, one 0/1 column per type).

Sampling (step A1.2), ``SAMPLE_SIZE`` = 500 spans:

- standalone CUAD: ``CUAD_PER_CATEGORY`` (5) spans in each of the 41 CUAD
  categories (category = query_id suffix after ``__``), 205 spans;
- LegalBench-RAG: the other 295 spans over its four sub-collections, each
  gets at least ``LBR_MINIMUM`` (40), the rest goes in proportion to the
  square root of the number of queries in the sub-collection (largest
  remainder rounding). The square root keeps the small sub-collections
  (PrivacyQA has 194 queries) from being represented by a handful of spans.
- Within a stratum, queries are shuffled with the seed and one span is drawn
  per query (so a query never contributes two spans); a document is used at
  most once per stratum while unused documents remain. A span whose text
  (whitespace collapsed, case ignored) was already drawn is skipped, since
  standalone CUAD and LegalBench-RAG's CUAD part share contracts.
- ``weight`` = stratum queries / stratum sample size, for estimates over
  the whole collection.

The pilot (step A1.3) is 50 spans and the lawyer's subset (A1.4, A4.2) is
100 other spans; both are spread over the sub-collections in proportion to
the sample (largest remainder) and drawn with the same seed. The pilot is
labelled under draft guidelines, so it is kept out of the lawyer's subset.

Per-span recall (step A1.6). R_unique is per query, but types are per span,
so for a span ``[s, e)`` and a cut of a ranking (top k or a character
budget, as in ``src.eval.tables``)::

    span_recall = |union of retrieved passages in the gold document ∩ [s, e)| / (e - s)

Precision is not defined for one span; rows carry the query's precision
without duplicates (``metrics.unique_precision_recall``), and per type it is
the mean over the sampled spans of that type (one span per query).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

# --- constants ---------------------------------------------------------------

# (key in span_types.csv, column name in the annotator spreadsheet)
TYPES: list[tuple[str, str]] = [
    ("obligation", "obaveza"),
    ("prohibition_rule", "zabrana_pravilo"),
    ("exception", "izuzetak"),
    ("condition", "uslov"),
    ("definition", "definicija"),
    ("deadline_duration", "rok_trajanje"),
    ("cross_reference", "upucivanje"),
    ("other", "ostalo"),
]
TYPE_KEYS = [k for k, _ in TYPES]
TYPE_COLUMNS = [c for _, c in TYPES]
COLUMN_TO_KEY = {c: k for k, c in TYPES}
COMMENT_COLUMN = "komentar"

SAMPLE_SIZE = 500
CUAD_PER_CATEGORY = 5
LBR_MINIMUM = 40
PILOT_SIZE = 50
LAWYER_SIZE = 100
CONTEXT_CHARS = 300
DEFAULT_SEED = 2027

LBR_SOURCES = ["legalbenchrag_cuad", "legalbenchrag_contractnli", "legalbenchrag_maud", "legalbenchrag_privacy_qa"]

OUT_DIR = Path("annotations/a1")
SAMPLE_FILE = OUT_DIR / "sample.csv"
SPAN_TYPES_FILE = Path("annotations/span_types.csv")
DEFAULT_GOLD = Path("runs/paper2-corpus/gold.jsonl")

EXPORT_FIELDS = ["span_id", "dataset", "source", "category", "question", "context_before", "span_text",
                 "context_after", *TYPE_COLUMNS, COMMENT_COLUMN]


# --- logging -----------------------------------------------------------------


class Log:
    """Appends to runs/<name>.log and flushes after every line."""

    def __init__(self, path: Path | None):
        self.f = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()

    def close(self) -> None:
        if self.f:
            self.f.close()


# --- gold spans ----------------------------------------------------------------


@dataclass(frozen=True)
class GoldSpanRef:
    dataset: str
    query_id: str
    span_index: int
    source: str
    category: str  # CUAD category for standalone CUAD, else ""
    doc_id: str
    question: str
    start: int
    end: int


def cuad_category(query_id: str) -> str:
    return query_id.split("__", 1)[1] if "__" in query_id else ""


def stratum_of(source: str, category: str) -> str:
    return f"{source}/{category}" if category else source


def read_gold_records(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def span_refs(records: Iterable[dict]) -> list[GoldSpanRef]:
    out = []
    for r in records:
        category = cuad_category(r["query_id"]) if r["source"] == "cuad" else ""
        for i, (s, e) in enumerate(r["spans"]):
            out.append(GoldSpanRef(r["dataset"], r["query_id"], i, r["source"], category, r["doc_id"],
                                   r["question"], s, e))
    return out


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# --- allocation ----------------------------------------------------------------


def largest_remainder(weights: dict[str, float], n: int, capacity: dict[str, int] | None = None) -> dict[str, int]:
    """Splits n in proportion to weights (Hamilton rounding, ties by key).
    A stratum never gets more than its capacity; the excess goes to the others."""
    capacity = capacity or {}
    alloc = {k: 0 for k in weights}
    open_keys = [k for k, w in weights.items() if w > 0 and capacity.get(k, n) > 0]
    remaining = n
    while remaining > 0 and open_keys:
        total = sum(weights[k] for k in open_keys)
        quotas = {k: remaining * weights[k] / total for k in open_keys}
        base = {k: math.floor(q) for k, q in quotas.items()}
        left = remaining - sum(base.values())
        for k in sorted(open_keys, key=lambda k: (-(quotas[k] - base[k]), k))[:left]:
            base[k] += 1
        over = [k for k in open_keys if alloc[k] + base[k] > capacity.get(k, math.inf)]
        if not over:
            for k in open_keys:
                alloc[k] += base[k]
            break
        for k in over:  # fill capped strata, then split the rest again
            remaining -= capacity[k] - alloc[k]
            alloc[k] = capacity[k]
        open_keys = [k for k in open_keys if k not in over]
    return alloc


def allocation(refs: Sequence[GoldSpanRef], sample_size: int = SAMPLE_SIZE, per_category: int = CUAD_PER_CATEGORY,
               lbr_minimum: int = LBR_MINIMUM) -> dict[str, int]:
    """Spans per stratum (see module docstring)."""
    queries: dict[str, set] = defaultdict(set)
    for r in refs:
        queries[stratum_of(r.source, r.category)].add(r.query_id)
    cuad = {s: min(per_category, len(q)) for s, q in queries.items() if s.startswith("cuad/")}
    lbr = {s: len(q) for s, q in queries.items() if s in LBR_SOURCES}
    n_lbr = sample_size - sum(cuad.values())
    base = {s: min(lbr_minimum, n) for s, n in lbr.items()}  # a stratum smaller than the minimum is taken whole
    if n_lbr < sum(base.values()):
        raise ValueError("sample too small for the LegalBench-RAG minimum")
    extra = largest_remainder({s: math.sqrt(n) for s, n in lbr.items()}, n_lbr - sum(base.values()),
                              {s: n - base[s] for s, n in lbr.items()})
    return {**cuad, **{s: base[s] + extra[s] for s in lbr}}


# --- sampling ------------------------------------------------------------------


@dataclass
class SampledSpan:
    span_id: str
    dataset: str
    query_id: str
    span_index: int
    source: str
    category: str
    doc_id: str
    start: int
    end: int
    length: int
    stratum: str
    stratum_queries: int
    stratum_sample: int
    weight: float
    pilot: int
    lawyer: int


def draw_sample(refs: Sequence[GoldSpanRef], texts: dict[tuple[str, str], str], seed: int = DEFAULT_SEED,
                sample_size: int = SAMPLE_SIZE, per_category: int = CUAD_PER_CATEGORY,
                lbr_minimum: int = LBR_MINIMUM, pilot_size: int = PILOT_SIZE,
                lawyer_size: int = LAWYER_SIZE) -> list[SampledSpan]:
    """texts: (dataset, doc_id) -> document text, used only to skip repeated span texts."""
    rng = np.random.default_rng(seed)
    alloc = allocation(refs, sample_size, per_category, lbr_minimum)
    by_stratum: dict[str, dict[str, list[GoldSpanRef]]] = defaultdict(lambda: defaultdict(list))
    for r in refs:
        by_stratum[stratum_of(r.source, r.category)][r.query_id].append(r)

    seen_text: set[str] = set()
    chosen: list[tuple[str, GoldSpanRef]] = []
    for stratum in sorted(alloc):  # fixed order, so the text dedup is reproducible
        need = alloc[stratum]
        qids = sorted(by_stratum[stratum])
        order = [qids[i] for i in rng.permutation(len(qids))]
        picks: dict[str, int] = {qid: int(rng.integers(len(by_stratum[stratum][qid]))) for qid in order}
        got: list[GoldSpanRef] = []
        used_docs: set[str] = set()
        for allow_doc_reuse in (False, True):
            for qid in order:
                if len(got) == need:
                    break
                ref = by_stratum[stratum][qid][picks[qid]]
                if any(g.query_id == qid for g in got) or (not allow_doc_reuse and ref.doc_id in used_docs):
                    continue
                key = normalize_text(texts[(ref.dataset, ref.doc_id)][ref.start:ref.end])
                if key in seen_text:
                    continue
                seen_text.add(key)
                used_docs.add(ref.doc_id)
                got.append(ref)
        if len(got) < need:
            raise ValueError(f"stratum {stratum}: only {len(got)} of {need} distinct spans")
        chosen.extend((stratum, g) for g in got)

    n_queries = {s: len(q) for s, q in by_stratum.items()}
    out = [
        SampledSpan(
            span_id=f"a1-{i:03d}", dataset=r.dataset, query_id=r.query_id, span_index=r.span_index, source=r.source,
            category=r.category, doc_id=r.doc_id, start=r.start, end=r.end, length=r.end - r.start, stratum=s,
            stratum_queries=n_queries[s], stratum_sample=alloc[s], weight=n_queries[s] / alloc[s], pilot=0, lawyer=0,
        )
        for i, (s, r) in enumerate(chosen, start=1)
    ]
    mark_subsets(out, rng, pilot_size, lawyer_size)
    return out


def mark_subsets(sample: list[SampledSpan], rng: np.random.Generator, pilot_size: int, lawyer_size: int) -> None:
    """Pilot and lawyer subsets, disjoint, each spread over sub-collections in
    proportion to the sample."""
    by_source: dict[str, list[SampledSpan]] = defaultdict(list)
    for s in sample:
        by_source[s.source].append(s)
    shuffled = {src: [spans[i] for i in rng.permutation(len(spans))] for src, spans in sorted(by_source.items())}
    sizes = {src: len(v) for src, v in shuffled.items()}
    pilot = largest_remainder({k: float(v) for k, v in sizes.items()}, pilot_size, sizes)
    lawyer = largest_remainder({k: float(v) for k, v in sizes.items()}, lawyer_size,
                               {k: sizes[k] - pilot[k] for k in sizes})
    for src, spans in shuffled.items():
        for s in spans[: pilot[src]]:
            s.pilot = 1
        for s in spans[pilot[src]: pilot[src] + lawyer[src]]:
            s.lawyer = 1


SAMPLE_FIELDS = [f.name for f in fields(SampledSpan)]


def write_sample(path: Path, sample: Sequence[SampledSpan]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SAMPLE_FIELDS)
        w.writeheader()
        w.writerows(asdict(s) for s in sample)


def read_sample(path: Path) -> list[SampledSpan]:
    ints = {"span_index", "start", "end", "length", "stratum_queries", "stratum_sample", "pilot", "lawyer"}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [SampledSpan(**{k: (int(v) if k in ints else float(v) if k == "weight" else v) for k, v in r.items()})
            for r in rows]


def allocation_table(sample: Sequence[SampledSpan]) -> list[dict]:
    """Per sub-collection: queries, spans in sample, pilot, lawyer."""
    rows: dict[str, dict] = {}
    strata_queries: dict[str, dict[str, int]] = defaultdict(dict)
    for s in sample:
        r = rows.setdefault(s.source, {"source": s.source, "queries": 0, "sample": 0, "pilot": 0, "lawyer": 0})
        r["sample"] += 1
        r["pilot"] += s.pilot
        r["lawyer"] += s.lawyer
        strata_queries[s.source][s.stratum] = s.stratum_queries
    for src, r in rows.items():
        r["queries"] = sum(strata_queries[src].values())
    return [rows[k] for k in sorted(rows)]


# --- export ----------------------------------------------------------------------


def context(text: str, start: int, end: int, chars: int = CONTEXT_CHARS) -> tuple[str, str]:
    lo, hi = max(0, start - chars), min(len(text), end + chars)
    before = ("…" if lo > 0 else "") + text[lo:start]
    after = text[end:hi] + ("…" if hi < len(text) else "")
    return before, after


def export_rows(spans: Sequence[SampledSpan], texts: dict[tuple[str, str], str], questions: dict[tuple[str, str], str],
                rng: np.random.Generator) -> list[dict]:
    """Annotator rows in a shuffled order; type columns and comment left empty."""
    rows = []
    for i in rng.permutation(len(spans)):
        s = spans[i]
        text = texts[(s.dataset, s.doc_id)]
        before, after = context(text, s.start, s.end)
        rows.append({
            "span_id": s.span_id, "dataset": s.dataset, "source": s.source, "category": s.category,
            "question": questions[(s.dataset, s.query_id)], "context_before": before,
            "span_text": text[s.start:s.end], "context_after": after,
            **{c: "" for c in TYPE_COLUMNS}, COMMENT_COLUMN: "",
        })
    return rows


def write_annotator_file(path: Path, rows: Sequence[dict], force: bool = False) -> None:
    """UTF-8 with BOM, so spreadsheets show the Serbian letters correctly.
    Refuses to overwrite: a returned file may already be there."""
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; use --force only if it holds no annotations")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_FIELDS)
        w.writeheader()
        w.writerows(rows)


EXPORT_PARTS = {
    # file name -> which sampled spans
    "pilot_anotator_1.csv": lambda s: s.pilot == 1,
    "pilot_anotator_2.csv": lambda s: s.pilot == 1,
    "glavna_anotacija.csv": lambda s: s.pilot == 0,
    "pravnik.csv": lambda s: s.lawyer == 1,
}


# --- reading returned files ----------------------------------------------------------

TRUE_VALUES = {"1", "1.0", "x", "da", "yes", "true", "✓"}
FALSE_VALUES = {"", "0", "0.0", "ne", "no", "false"}


def parse_cell(value: str | None) -> int:
    v = (value or "").strip().lower()
    if v in TRUE_VALUES:
        return 1
    if v in FALSE_VALUES:
        return 0
    raise ValueError(f"cannot read '{value}' as 0/1")


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    """Header and rows of an annotator file: .xlsx (first sheet) or CSV.
    CSV may be comma- or semicolon-separated, UTF-8 (with or without BOM)
    or Windows-1250, as spreadsheets save them."""
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        sheet = load_workbook(path, read_only=True, data_only=True).worksheets[0]
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            return [], []
        header = ["" if h is None else str(h).strip() for h in rows[0]]
        cell = lambda v: "" if v is None else (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))  # noqa: E731
        return header, [dict(zip(header, map(cell, r))) for r in rows[1:]]
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1250")
    first = content.split("\n", 1)[0]
    delimiter = ";" if first.count(";") > first.count(",") else ","
    reader = csv.DictReader(content.splitlines(keepends=True), delimiter=delimiter)
    return list(reader.fieldnames or []), list(reader)


def read_annotations(path: Path) -> dict[str, dict]:
    """span_id -> {type key: 0/1, ..., 'comment': str, 'done': bool}.
    Reads .xlsx or CSV (see read_table). Only span_id, the type
    columns and the comment are read, so edits to the text columns do not matter."""
    fieldnames, reader = read_table(path)
    missing = [c for c in ["span_id", *TYPE_COLUMNS] if c not in fieldnames]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    out: dict[str, dict] = {}
    for line_no, row in enumerate(reader, start=2):
        sid = (row["span_id"] or "").strip()
        if not sid:
            continue
        if sid in out:
            raise ValueError(f"{path}: span {sid} appears twice")
        try:
            labels = {COLUMN_TO_KEY[c]: parse_cell(row[c]) for c in TYPE_COLUMNS}
        except ValueError as e:
            raise ValueError(f"{path}, line {line_no}: {e}") from None
        labels["comment"] = (row.get(COMMENT_COLUMN) or "").strip()
        labels["done"] = any(labels[k] for k in TYPE_KEYS)
        out[sid] = labels
    return out


def label_problems(labels: dict) -> list[str]:
    """Decision rules the guidelines impose on one span's labels."""
    problems = []
    if not labels["done"]:
        problems.append("no type marked")
    if labels["other"] and any(labels[k] for k in TYPE_KEYS if k != "other"):
        problems.append("'ostalo' together with another type")
    return problems


# --- agreement ------------------------------------------------------------------------


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa for two binary label vectors; nan when chance agreement is 1
    (both annotators gave one and the same label to every span)."""
    a_arr, b_arr = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a_arr) != len(b_arr) or len(a_arr) == 0:
        raise ValueError("need two non-empty vectors of equal length")
    po = float(np.mean(a_arr == b_arr))
    pa, pb = a_arr.mean(), b_arr.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def agreement(a: dict[str, dict], b: dict[str, dict]) -> tuple[list[dict], dict]:
    """Per-type kappa over spans both annotators finished, plus overall figures."""
    common = sorted(sid for sid in a.keys() & b.keys() if a[sid]["done"] and b[sid]["done"])
    info = {
        "spans_a": len(a), "spans_b": len(b), "compared": len(common),
        "only_in_one": len(a.keys() ^ b.keys()),
        "unfinished": len([s for s in a.keys() & b.keys() if not (a[s]["done"] and b[s]["done"])]),
    }
    if not common:
        raise ValueError("no span finished by both annotators")
    rows = []
    for key, col in TYPES:
        x = [a[s][key] for s in common]
        y = [b[s][key] for s in common]
        rows.append({
            "type": key, "column": col, "n": len(common), "positive_a": sum(x), "positive_b": sum(y),
            "both": sum(1 for i, j in zip(x, y) if i and j),
            "observed_agreement": float(np.mean(np.array(x) == np.array(y))), "kappa": cohen_kappa(x, y),
        })
    sets_a = [frozenset(k for k in TYPE_KEYS if a[s][k]) for s in common]
    sets_b = [frozenset(k for k in TYPE_KEYS if b[s][k]) for s in common]
    info["exact_match"] = float(np.mean([x == y for x, y in zip(sets_a, sets_b)]))
    info["mean_jaccard"] = float(np.mean([len(x & y) / len(x | y) for x, y in zip(sets_a, sets_b)]))
    kappas = [r["kappa"] for r in rows if not math.isnan(r["kappa"])]
    info["mean_kappa"] = float(np.mean(kappas)) if kappas else float("nan")
    info["disagreements"] = [s for s, x, y in zip(common, sets_a, sets_b) if x != y]
    return rows, info


# --- merge -----------------------------------------------------------------------------

SPAN_TYPES_FIELDS = ["span_id", "dataset", "query_id", "span_index", "source", "category", "doc_id", "start", "end",
                     "weight", *TYPE_KEYS, "n_types", "files", "comment"]


def merge(files: Sequence[Path], sample: Sequence[SampledSpan], partial: bool = False) -> list[dict]:
    """Final labels for the sample. A span labelled in several files must have
    the same types everywhere (disagreements are resolved before merging).
    The lawyer's file is for agreement only and is not passed here."""
    by_id = {s.span_id: s for s in sample}
    labels: dict[str, dict] = {}
    sources: dict[str, list[str]] = defaultdict(list)
    errors = []
    for path in files:
        for sid, lab in read_annotations(path).items():
            if sid not in by_id:
                errors.append(f"{path.name}: {sid} is not in the sample")
                continue
            if not lab["done"]:
                continue
            for p in label_problems(lab):
                errors.append(f"{path.name}: {sid}: {p}")
            if sid in labels and any(labels[sid][k] != lab[k] for k in TYPE_KEYS):
                errors.append(f"{sid}: {', '.join(sources[sid])} and {path.name} disagree")
            labels.setdefault(sid, lab)
            if lab["comment"] and lab["comment"] not in labels[sid]["comment"]:
                labels[sid]["comment"] = "; ".join(x for x in (labels[sid]["comment"], lab["comment"]) if x)
            sources[sid].append(path.name)
    missing = [sid for sid in by_id if sid not in labels]
    if missing and not partial:
        errors.append(f"{len(missing)} sampled spans have no labels (first: {missing[:5]}); use --partial")
    if errors:
        raise ValueError("cannot merge:\n  " + "\n  ".join(errors))
    rows = []
    for s in sample:
        if s.span_id not in labels:
            continue
        lab = labels[s.span_id]
        rows.append({
            "span_id": s.span_id, "dataset": s.dataset, "query_id": s.query_id, "span_index": s.span_index,
            "source": s.source, "category": s.category, "doc_id": s.doc_id, "start": s.start, "end": s.end,
            "weight": s.weight, **{k: lab[k] for k in TYPE_KEYS}, "n_types": sum(lab[k] for k in TYPE_KEYS),
            "files": "|".join(sources[s.span_id]), "comment": lab["comment"],
        })
    return rows


# --- settled disagreements (A4.2) -------------------------------------------------------
#
# The team and the legal expert settled the spans on which they disagreed
# (``qualification_test disagreements`` -> neslaganja_pravnik.xlsx); the
# returned table has the final type set of every span in ``odluka``
# (comma-separated annotator column names, e.g. "zabrana_pravilo, izuzetak")
# and the rule behind it in ``napomena``. The resolved labels are the team's
# final labels (``merge``) with these sets substituted. They are a check:
# ``annotations/span_types.csv`` stays the pre-registered labels.

DECISIONS_FILE = OUT_DIR / "odgovori" / "neslaganja_odluke.xlsx"
SPAN_TYPES_RESOLVED_FILE = Path("annotations/span_types_resolved.csv")
DECISION_COLUMN = "odluka"
RULE_COLUMN = "napomena"


def parse_label_list(value: str | None) -> dict[str, int]:
    """'zabrana_pravilo, izuzetak' -> {type key: 0/1}; unknown, repeated or no labels raise."""
    names = [x.strip().lower() for x in (value or "").replace(";", ",").split(",") if x.strip()]
    unknown = [x for x in names if x not in COLUMN_TO_KEY]
    if unknown:
        raise ValueError(f"unknown labels {unknown} (allowed: {', '.join(TYPE_COLUMNS)})")
    if not names:
        raise ValueError("no label given")
    if len(set(names)) != len(names):
        raise ValueError(f"repeated label in '{value}'")
    return {k: int(c in names) for k, c in TYPES}


def read_decisions(path: Path) -> dict[str, dict]:
    """span_id -> {type key: 0/1, 'rule': napomena, plus the annotators' sets if
    the table has them}. Every row with a span_id must have a valid decision."""
    fieldnames, reader = read_table(Path(path))
    missing = [c for c in ("span_id", DECISION_COLUMN) if c not in fieldnames]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    out: dict[str, dict] = {}
    errors = []
    for line_no, row in enumerate(reader, start=2):
        sid = (row.get("span_id") or "").strip()
        if not sid:
            continue
        if sid in out:
            errors.append(f"line {line_no}: span {sid} appears twice")
            continue
        try:
            labels = parse_label_list(row.get(DECISION_COLUMN))
        except ValueError as e:
            errors.append(f"line {line_no}, {sid}: {e}")
            continue
        labels["done"] = True
        errors += [f"line {line_no}, {sid}: {p}" for p in label_problems(labels)]
        labels.pop("done")
        rule = (row.get(RULE_COLUMN) or "").strip()
        labels["rule"] = "" if rule.lower() == "nan" else rule
        labels["annotator_sets"] = {c: row[c] for c in fieldnames
                                    if c not in ("span_id", DECISION_COLUMN, RULE_COLUMN) and c in ("pravnik", "tim")}
        out[sid] = labels
    if errors:
        raise ValueError(f"{path}: invalid decisions:\n  " + "\n  ".join(errors))
    return out


def type_set(labels: dict) -> frozenset[str]:
    return frozenset(k for k in TYPE_KEYS if int(labels.get(k, 0) or 0))


def decision_sources(decisions: dict[str, dict]) -> Counter:
    """How many decisions equal each annotator's set ('pravnik', 'tim', 'both', 'other')."""
    out: Counter = Counter()
    for d in decisions.values():
        sets = {name: type_set(parse_label_list(v)) for name, v in d["annotator_sets"].items() if (v or "").strip()}
        same = sorted(name for name, s in sets.items() if s == type_set(d))
        out["both" if len(same) > 1 else (same[0] if same else "other")] += 1
    return out


def apply_decisions(rows: list[dict], decisions: dict[str, dict], name: str = "decisions") -> list[dict]:
    """Substitute the settled type sets into ``rows`` (span_types rows, from
    ``merge`` or read from span_types.csv), in place. Every decided span must
    be among the rows; otherwise nothing is changed. Returns one record per
    decided span: span_id, types before and after, rule."""
    by_id = {r["span_id"]: r for r in rows}
    unknown = sorted(sid for sid in decisions if sid not in by_id)
    if unknown:
        raise ValueError(f"{name}: spans not among the labelled spans: {unknown}")
    changes = []
    for sid, d in sorted(decisions.items()):
        row = by_id[sid]
        before = type_set(row)
        row.update({k: d[k] for k in TYPE_KEYS})
        for k in TYPE_KEYS:
            if not isinstance(row[k], int):
                row[k] = int(row[k])
        row["n_types"] = sum(d[k] for k in TYPE_KEYS)
        row["files"] = "|".join(x for x in (str(row.get("files", "") or ""), f"decision:{name}") if x)
        changes.append({"span_id": sid, "before": before, "after": type_set(d), "rule": d["rule"]})
    return changes


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# --- per-span recall (A1.6) ----------------------------------------------------------------


def span_recall(retrieved, doc_id: str, start: int, end: int) -> float:
    """Share of the span's characters covered by the retrieved passages (Chunks)
    of its gold document; overlapping passages count once."""
    from src.eval.metrics import intersection_length, merge_intervals

    if end <= start:
        raise ValueError("empty span")
    merged = merge_intervals((c.start_char, c.end_char) for c in retrieved if c.doc_id == doc_id)
    return intersection_length(merged, [(start, end)]) / (end - start)


def iter_query_logs(path: Path, wanted: set[tuple[str, str]]) -> Iterator:
    """Streams a candidates file, parsing only the wanted queries
    (full-collection files are several hundred MB)."""
    from src.eval.runlog import Candidate, QueryLog

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            # cheap pre-filter: parse only the fields before the candidate list
            cut = line.find(', "candidates"')
            try:
                head = json.loads(line[:cut] + "}") if cut > 0 else None
            except json.JSONDecodeError:
                head = None
            if head is not None and (head.get("dataset"), head.get("query_id")) not in wanted:
                continue
            record = json.loads(line)
            if (record["dataset"], record["query_id"]) not in wanted:
                continue
            record["candidates"] = [Candidate(**c) for c in record["candidates"]]
            yield QueryLog(**record)


SPAN_RECALL_FIELDS = ["span_id", "dataset", "source", "category", "doc_id", "query_id", "chunking", "retriever",
                      "rerank", "cut", "depth", "span_recall", "query_precision_unique", "query_recall_unique"]


def span_recall_rows(run_dir: Path, spans: Sequence[dict], chunkings: Sequence[str] | None = None,
                     retrievers: Sequence[str] | None = None, log: Log | None = None) -> list[dict]:
    """One row per sampled span x configuration x cut, for the cuts of
    ``src.eval.tables``: top k (``k_values``) and character budgets (``budgets``)."""
    from src.eval import runlog
    from src.eval.metrics import cut_to_budget, unique_precision_recall

    run_dir = Path(run_dir)
    config = runlog.read_run_config(run_dir)["config"]
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    k_values, budgets = config["k_values"], config.get("budgets", [])
    by_query: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in spans:
        by_query[(s["dataset"], s["query_id"])].append(s)
    for key, ss in by_query.items():
        q = gold.get(key)
        if q is None:
            raise ValueError(f"query {key} is not in {run_dir}")
        for s in ss:
            g = q.gold_spans[int(s["span_index"])]
            if (g.start_char, g.end_char) != (int(s["start"]), int(s["end"])) or q.doc_id != s["doc_id"]:
                raise ValueError(f"span {s['span_id']} does not match the run's gold")
    rows = []
    for dataset in config["datasets"]:
        wanted = {k for k in by_query if k[0] == dataset}
        if not wanted:
            continue
        for chunking in config["chunking"]:
            if chunkings and chunking not in chunkings:
                continue
            for retriever in config["retrievers"]:
                if retrievers and retriever not in retrievers:
                    continue
                path = runlog.candidates_path(run_dir, dataset, chunking, retriever)
                if not path.exists():
                    continue
                started = time.perf_counter()
                n = 0
                for qlog in iter_query_logs(path, wanted):
                    query = gold[(qlog.dataset, qlog.query_id)]
                    settings = [r for r in config["rerank"] if not r or any(c.rerank_rank is not None for c in qlog.candidates)]
                    for rerank in settings:
                        ranked = runlog.as_chunks(runlog.ranking(qlog, rerank))
                        cuts = [("k", k, ranked[:k]) for k in k_values] + [("chars", b, cut_to_budget(ranked, b)) for b in budgets]
                        for cut, depth, retrieved in cuts:
                            p_u, r_u = unique_precision_recall(retrieved, query.gold_spans, query.doc_id)
                            for s in by_query[(qlog.dataset, qlog.query_id)]:
                                rows.append({
                                    "span_id": s["span_id"], "dataset": dataset, "source": s["source"],
                                    "category": s["category"], "doc_id": s["doc_id"], "query_id": s["query_id"],
                                    "chunking": chunking, "retriever": retriever, "rerank": rerank, "cut": cut,
                                    "depth": depth,
                                    "span_recall": span_recall(retrieved, query.doc_id, int(s["start"]), int(s["end"])),
                                    "query_precision_unique": p_u, "query_recall_unique": r_u,
                                })
                    n += 1
                if n != len(wanted):
                    raise ValueError(f"{path.name}: found {n} of {len(wanted)} sampled queries")
                if log:
                    log(f"{path.name}: {n} queries, {time.perf_counter() - started:.1f} s")
    return rows


TYPE_SUMMARY_FIELDS = ["type", "dataset", "chunking", "retriever", "rerank", "cut", "depth", "n_spans", "n_docs",
                       "span_recall", "span_recall_low", "span_recall_high", "precision_unique", "precision_low",
                       "precision_high"]


def type_summary(recall_rows: Sequence[dict], span_types: Sequence[dict], n_boot: int = 10_000,
                 seed: int = 0) -> list[dict]:
    """Mean per-span recall and query precision per type and configuration,
    with 95% percentile intervals from the bootstrap over documents used in
    O3 (``stats.DocResampler``). Unweighted means over the sampled spans."""
    from src.eval.stats import DocResampler

    types_by_id = {t["span_id"]: t for t in span_types}
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in recall_rows:
        t = types_by_id.get(r["span_id"])
        if t is None:
            continue
        for key in TYPE_KEYS:
            if int(t[key]):
                groups[(key, r["dataset"], r["chunking"], r["retriever"], r["rerank"], r["cut"], r["depth"])].append(r)
    out = []
    for gkey in sorted(groups, key=lambda g: (TYPE_KEYS.index(g[0]), *map(str, g[1:]))):
        rows = groups[gkey]
        rng = np.random.default_rng(seed)
        res = DocResampler([r["doc_id"] for r in rows], n_boot, 1, rng)
        values = np.array([[float(r["span_recall"]), float(r["query_precision_unique"])] for r in rows])
        boot = res.boot_means(res.doc_sums(values))
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        mean = values.mean(axis=0)
        out.append(dict(zip(TYPE_SUMMARY_FIELDS, [*gkey, len(rows), res.n_docs, mean[0], low[0], high[0],
                                                  mean[1], low[1], high[1]])))
    return out


# --- data loading ---------------------------------------------------------------------------


def load_texts(datasets: Iterable[str]) -> dict[tuple[str, str], str]:
    from src.data import cuad_loader, legalbenchrag_loader

    texts = {}
    for d in set(datasets):
        if d == "legalbenchrag":
            docs = legalbenchrag_loader.load_documents()
        elif d == "cuad":
            docs, _ = cuad_loader.load_cuad()
        else:
            raise ValueError(f"unknown dataset {d}")
        texts.update({(d, doc_id): doc.text for doc_id, doc in docs.items()})
    return texts


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- CLI ------------------------------------------------------------------------------------


def cmd_sample(args) -> int:
    log = Log(Path(args.log))
    log(f"A1 sample: gold={args.gold} (sha256 {sha256(args.gold)[:12]}), seed={args.seed}, size={args.size}")
    if Path(args.out).exists() and not args.force:
        log(f"{args.out} exists; refusing to overwrite (annotations refer to its span ids)")
        return 1
    records = read_gold_records(args.gold)
    refs = span_refs(records)
    log(f"{len(records)} queries, {len(refs)} gold spans")
    texts = load_texts(r["dataset"] for r in records)
    for r in refs:
        t = texts[(r.dataset, r.doc_id)]
        if not 0 <= r.start < r.end <= len(t):
            raise ValueError(f"span outside document: {r}")
    sample = draw_sample(refs, texts, seed=args.seed, sample_size=args.size)
    write_sample(Path(args.out), sample)
    log(f"wrote {len(sample)} spans to {args.out}")
    log("source | queries | sample | pilot | lawyer")
    for row in allocation_table(sample):
        log(f"{row['source']} | {row['queries']} | {row['sample']} | {row['pilot']} | {row['lawyer']}")
    per_cat = Counter(s.category for s in sample if s.source == "cuad")
    log(f"standalone CUAD: {len(per_cat)} categories, spans per category {sorted(set(per_cat.values()))}")
    log(f"span length median {int(np.median([s.length for s in sample]))}, max {max(s.length for s in sample)}")
    log.close()
    return 0


def cmd_export(args) -> int:
    log = Log(Path(args.log))
    sample = read_sample(Path(args.sample))
    records = read_gold_records(args.gold)
    questions = {(r["dataset"], r["query_id"]): r["question"] for r in records}
    texts = load_texts(s.dataset for s in sample)
    rng = np.random.default_rng(args.seed)
    for name, select in EXPORT_PARTS.items():
        part = [s for s in sample if select(s)]
        rows = export_rows(part, texts, questions, np.random.default_rng(rng.integers(2**32)))
        write_annotator_file(Path(args.out_dir) / name, rows, force=args.force)
        log(f"exported {len(rows)} spans to {Path(args.out_dir) / name}")
    log.close()
    return 0


def cmd_kappa(args) -> int:
    log = Log(Path(args.log))
    a, b = read_annotations(Path(args.a)), read_annotations(Path(args.b))
    rows, info = agreement(a, b)
    log(f"kappa {args.a} vs {args.b}: compared {info['compared']} spans "
        f"(only in one file {info['only_in_one']}, unfinished {info['unfinished']})")
    for r in rows:
        log(f"  {r['column']:16s} +A={r['positive_a']:3d} +B={r['positive_b']:3d} both={r['both']:3d} "
            f"agree={r['observed_agreement']:.3f} kappa={r['kappa']:.3f}")
    log(f"  exact match {info['exact_match']:.3f}, mean Jaccard {info['mean_jaccard']:.3f}, "
        f"mean kappa {info['mean_kappa']:.3f}")
    log(f"  disagreements: {', '.join(info['disagreements']) or 'none'}")
    for name, labels in (("A", a), ("B", b)):
        for sid, lab in sorted(labels.items()):
            for p in label_problems(lab) if lab["done"] else []:
                log(f"  warning {name} {sid}: {p}")
    if args.out:
        write_csv(Path(args.out), rows, list(rows[0]))
        log(f"wrote {args.out}")
    log.close()
    return 0


def cmd_merge(args) -> int:
    log = Log(Path(args.log))
    sample = read_sample(Path(args.sample))
    rows = merge([Path(f) for f in args.files], sample, partial=args.partial)
    write_csv(Path(args.out), rows, SPAN_TYPES_FIELDS)
    counts = {k: sum(r[k] for r in rows) for k in TYPE_KEYS}
    log(f"merged {len(rows)} of {len(sample)} spans from {len(args.files)} files into {args.out}: {counts}")
    log.close()
    return 0


def cmd_resolve(args) -> int:
    log = Log(Path(args.log))
    base, decisions_path, out = Path(args.types), Path(args.decisions), Path(args.out)
    log(f"resolve: labels {base} (sha256 {sha256(base)[:12]}), decisions {decisions_path} "
        f"(sha256 {sha256(decisions_path)[:12]}), out {out}")
    if out.resolve() == base.resolve() or out.resolve() == SPAN_TYPES_FILE.resolve():
        log(f"{out} holds the pre-registered labels; refusing to overwrite it")
        log.close()
        return 1
    if out.exists() and not args.force:
        log(f"{out} exists; refusing to overwrite (use --force)")
        log.close()
        return 1
    with open(base, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.update({k: int(r[k]) for k in TYPE_KEYS})
    decisions = read_decisions(decisions_path)
    log(f"{len(decisions)} decisions; equal to: {dict(sorted(decision_sources(decisions).items()))}")
    changes = apply_decisions(rows, decisions, decisions_path.name)
    changed = [c for c in changes if c["before"] != c["after"]]
    log(f"{len(changed)} of {len(rows)} spans get another type set")
    for c in changed:
        log(f"  {c['span_id']}: {','.join(sorted(c['before']))} -> {','.join(sorted(c['after']))}")
    write_csv(out, rows, SPAN_TYPES_FIELDS)
    counts = {k: sum(r[k] for r in rows) for k in TYPE_KEYS}
    log(f"wrote {len(rows)} spans to {out}: {counts}")
    log.close()
    return 0


def cmd_span_recall(args) -> int:
    run_dir = Path(args.run_dir)
    log = Log(Path(args.log or f"runs/a1-span-recall-{run_dir.name}.log"))
    with open(args.types, newline="", encoding="utf-8") as f:
        spans = list(csv.DictReader(f))
    if args.dataset:
        spans = [s for s in spans if s["dataset"] == args.dataset]
    log(f"span recall: {run_dir}, {len(spans)} spans from {args.types}")
    rows = span_recall_rows(run_dir, spans, args.chunking, args.retriever, log)
    out_dir = Path(args.out_dir or run_dir / "a1")
    write_csv(out_dir / "span_recall.csv", rows, SPAN_RECALL_FIELDS)
    log(f"wrote {len(rows)} rows to {out_dir / 'span_recall.csv'}")
    if all(k in spans[0] for k in TYPE_KEYS):
        summary = type_summary(rows, spans, n_boot=args.n_boot, seed=args.seed)
        write_csv(out_dir / "type_summary.csv", summary, TYPE_SUMMARY_FIELDS)
        log(f"wrote {len(summary)} rows to {out_dir / 'type_summary.csv'}")
    log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="draw the stratified sample")
    s.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--size", type=int, default=SAMPLE_SIZE)
    s.add_argument("--out", default=str(SAMPLE_FILE))
    s.add_argument("--log", default="runs/a1-sample.log")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_sample)

    e = sub.add_parser("export", help="write annotator spreadsheets")
    e.add_argument("--sample", default=str(SAMPLE_FILE))
    e.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    e.add_argument("--out-dir", default=str(OUT_DIR))
    e.add_argument("--seed", type=int, default=DEFAULT_SEED)
    e.add_argument("--log", default="runs/a1-sample.log")
    e.add_argument("--force", action="store_true")
    e.set_defaults(func=cmd_export)

    k = sub.add_parser("kappa", help="per-type Cohen's kappa between two annotator files")
    k.add_argument("a")
    k.add_argument("b")
    k.add_argument("--out")
    k.add_argument("--log", default="runs/a1-kappa.log")
    k.set_defaults(func=cmd_kappa)

    m = sub.add_parser("merge", help="final labels into annotations/span_types.csv")
    m.add_argument("files", nargs="+")
    m.add_argument("--sample", default=str(SAMPLE_FILE))
    m.add_argument("--out", default=str(SPAN_TYPES_FILE))
    m.add_argument("--partial", action="store_true", help="allow spans without labels")
    m.add_argument("--log", default="runs/a1-merge.log")
    m.set_defaults(func=cmd_merge)

    v = sub.add_parser("resolve", help="final labels with the settled disagreements (A4.2) substituted")
    v.add_argument("--types", default=str(SPAN_TYPES_FILE), help="pre-registered labels (span_types merge)")
    v.add_argument("--decisions", default=str(DECISIONS_FILE))
    v.add_argument("--out", default=str(SPAN_TYPES_RESOLVED_FILE))
    v.add_argument("--force", action="store_true")
    v.add_argument("--log", default="runs/a1-resolve.log")
    v.set_defaults(func=cmd_resolve)

    r = sub.add_parser("span-recall", help="per-span recall from a run's candidate logs")
    r.add_argument("run_dir")
    r.add_argument("--types", default=str(SPAN_TYPES_FILE), help="span_types.csv, or sample.csv without types")
    r.add_argument("--dataset", choices=["legalbenchrag", "cuad"])
    r.add_argument("--chunking", nargs="*")
    r.add_argument("--retriever", nargs="*")
    r.add_argument("--out-dir")
    r.add_argument("--n-boot", type=int, default=10_000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--log")
    r.set_defaults(func=cmd_span_recall)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
