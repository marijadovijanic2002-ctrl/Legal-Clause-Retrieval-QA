"""A3.5: how the A3 expansion changes the coverage of typed gold spans (A1 sample).

    python -m src.eval.expansion_types [--types annotations/span_types.csv]
        [--corpus runs/paper2-corpus] [--doc runs/paper2-doc-fixed]
        [--out runs/a3-expansion-types]

Plan step A3.5 asks how the expansion of A3 (the definitions of the defined
terms a passage uses and the provisions it cites, ``src.eval.expansion``)
changes R_unique overall and for gold spans of type definition and
cross-reference. The stored expansion runs keep query-level metrics only,
so the expanded character sets are rebuilt here for the queries of the
typed spans of A1 (``annotations/span_types.csv``) and the coverage of the
sampled span itself is measured.

**Runs.** LegalBench-RAG comes from ``--corpus`` (corpus scope) and
standalone CUAD from ``--doc`` (document scope), as in A1.6 and A1.7
(``qualification_test.RUNS``). Splitters, retrievers, rerank settings,
budgets, modes and the caps on one addition are those of the stored run
(``<run>/expansion/settings.json``, or ``--stored-corpus`` /
``--stored-doc``) unless given on the command line, so a later expansion
run with other settings is analysed by pointing at its folder. The cut
itself is ``expansion.cut``; a new argument of that function has to be
passed in ``span_rows`` as well.

**Rebuilding.** For every sampled query and setting (splitter x retriever x
rerank x mode x budget) the logged ranking is cut with ``expansion.cut``
and measured with ``expansion.query_metrics``, the two calls that
``expansion.per_query_rows`` makes, and the sampled span is measured with
``span_types.span_recall``: the share of its characters in the kept text,
overlaps counted once (span-level R_unique, as in A1.6).

**Reproduction check.** Before any statistic is computed, the query-level
values of this code path are compared with the stored ``per_query.csv`` for
every sampled query and setting (``reproduction.csv``; R_unique and
precision_unique, and the sizes of the cut). If a value is missing in the
stored run or differs by more than ``--tolerance``, only that file is
written and the exit code is 2.

**Effects** (``effects.csv``: coverage of the sampled span;
``precision_effects.csv``: unique precision of its query). Mode minus
``none``, paired by span, per dataset, budget and type row: each of the
eight span types (multi-label: a span counts for each of its types),
``all`` (every sampled span) and the four A1.7 groups
(``group:<name>``, a partition). ``status`` says what was fixed in advance:
``planned`` for definition and cross-reference, the two types the plan step
names; ``overall`` for ``all``; ``exploratory`` for the other types and the
groups.

- ``scope = setting``: one splitter x retriever x rerank setting.
- ``scope = pooled``: per span, the unweighted mean of its values over all
  those settings (every setting has the same weight), then the same
  statistics.
- ``weighting``: ``weighted`` uses the sample column ``weight``
  (sum w d / sum w within the type row, an estimate for the collection);
  ``equal`` repeats everything with equal weights.
- Interval: 95% percentile, paired bootstrap over documents
  (``stats.DocResampler``: documents drawn with replacement with all their
  spans; one draw set per dataset, shared by both measures, all type rows,
  weightings and settings). A draw without any span of a type row gives no
  value for it and is dropped (``n_boot_valid``).
- p-value: two-sided sign-flip test over documents (``stats.p_values``): the
  sign of each document's summed weighted differences is flipped, the
  denominator sum w stays fixed. Under the null hypothesis "the mode does
  not change the coverage of these spans" the differences are symmetric
  around zero, which is what the flips assume.
- Holm: the convention of A1.6 (``type_coverage.apply_type_holm``): over
  the eight span types x retrievers of one effect, where an effect is one
  mode, budget, splitter and rerank setting, per dataset and weighting
  (pooled rows: over the eight span types, per mode, budget, dataset and
  weighting). ``all`` and the group rows are reported without correction.

**Added text** (``added.csv``, descriptive, one budget): per type row and
mode, the characters and the number of additions kept after the cut, and
the share of sampled queries with at least one addition, means over the
settings.

Outputs in ``--out`` (refused if the folder is not empty, unless
``--overwrite``): ``span_recall.csv`` (one row per span x setting),
``reproduction.csv``, ``effects.csv``, ``precision_effects.csv``,
``added.csv``, ``settings.json``. Log: ``runs/<out name>.log``. Run folders
are only read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.annotation import qualification_test as qt
from src.annotation import span_types as st
from src.annotation import type_coverage as tc
from src.eval import expansion, runlog, stats

DEFAULT_OUT = Path("runs/a3-expansion-types")
RUN_ARG = {"legalbenchrag": "corpus", "cuad": "doc"}  # dataset -> the argument that names its run
SCOPE = {"corpus": "corpus", "doc": "document"}  # the retrieval scope that run must have
BASE = "none"
POOLED = "pooled"
GROUP_EXCLUDED = tc.GROUP_PREFIX + qt.EXCLUDED
TYPE_ROWS = [*tc.TYPE_ROWS, GROUP_EXCLUDED]
PLANNED = ("definition", "cross_reference")  # the two types plan step A3.5 names
SPAN_FIELD, PRECISION_FIELD, RECALL_FIELD = "span_recall", "query_precision_unique", "query_recall_unique"
METRIC_NAMES = {SPAN_FIELD: "span_r_unique", PRECISION_FIELD: "query_p_unique"}
REQUIRED = ["recall_unique", "precision_unique"]  # the stored values that must be reproduced
STORED_TO_ROW = {"recall_unique": RECALL_FIELD, "precision_unique": PRECISION_FIELD}
DEFAULT_N_BOOT = 10_000
DEFAULT_N_PERM = 100_000
DEFAULT_TOLERANCE = 1e-9
ADDED_BUDGET = 2500
MAX_PROBLEMS = 20  # differing values listed in the log

ROW_FIELDS = ["span_id", "dataset", "source", "category", "doc_id", "query_id", "chunking", "retriever", "rerank",
              "mode", "budget", SPAN_FIELD, PRECISION_FIELD, RECALL_FIELD, *expansion.SIZE_FIELDS]
REPRODUCTION_FIELDS = ["dataset", "field", "required", "n_query_settings", "n_missing_in_stored", "n_compared",
                       "n_different", "max_abs_diff", "tolerance", "status"]
EFFECT_FIELDS = ["dataset", "metric", "weighting", "type", "status", "scope", "chunking", "retriever", "rerank",
                 "budget", "mode", "effect", "n_spans", "n_docs", "sum_weight", "level_none", "level_mode",
                 "mean_diff", "ci_low", "ci_high", "n_boot_valid", "n_up", "n_down", "p_value", "p_holm", "holm_m",
                 "significant"]
ADDED_FIELDS = ["dataset", "weighting", "type", "mode", "budget", "n_spans", "n_settings", "mean_added_chars",
                "mean_n_added", "share_added", "share_added_any_setting"]


# --- inputs ------------------------------------------------------------------------


def read_spans(path: Path) -> list[dict]:
    """Rows of ``annotations/span_types.csv`` (``span_types.merge``)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    needed = {"span_id", "dataset", "query_id", "span_index", "doc_id", "start", "end", "weight", *st.TYPE_KEYS}
    if not rows or not needed <= set(rows[0]):
        raise ValueError(f"{path}: expected the columns {sorted(needed)}")
    if len({r["span_id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: span ids repeat")
    unknown = sorted({r["dataset"] for r in rows} - set(RUN_ARG))
    if unknown:
        raise ValueError(f"{path}: no run is defined for the datasets {unknown}")
    for r in rows:
        qt.a17_group(r)  # raises for a span without any type
    return rows


def type_rows_of(span: dict) -> list[str]:
    """TYPE_ROWS entries of a span: its types, ``all`` and its A1.7 group (the excluded group included)."""
    out = tc.type_members(span)
    if qt.a17_group(span) == qt.EXCLUDED:
        out.append(GROUP_EXCLUDED)
    return out


def status_of(type_row: str) -> str:
    if type_row in PLANNED:
        return "planned"
    return "overall" if type_row == tc.ALL else "exploratory"


def stored_settings(folder: Path) -> dict:
    """Arguments of a stored ``src.eval.expansion`` run."""
    path = Path(folder) / "settings.json"
    with open(path, encoding="utf-8") as f:
        settings = json.load(f)
    if settings.get("max_queries"):
        raise ValueError(f"{path}: a run cut to {settings['max_queries']} queries cannot be the reference")
    return settings


def resolve_settings(stored: dict, config: dict, args) -> dict:
    """What is rebuilt: the command line where given, otherwise the stored run."""
    rerank = args.rerank or stored.get("rerank") or "both"
    modes = list(args.modes or stored["modes"])
    if BASE not in modes:
        modes = [BASE, *modes]  # the baseline of every difference
    pick = lambda given, key: given if given is not None else stored[key]  # noqa: E731
    return {
        "chunking": list(args.chunking or stored.get("chunking") or config["chunking"]),
        "retriever": list(args.retriever or stored.get("retriever") or config["retrievers"]),
        "rerank": [r for r in config["rerank"] if rerank == "both" or r == (rerank == "yes")],
        "budgets": [int(b) for b in (args.budgets or stored["budgets"])],
        "modes": modes,
        "max_def_chars": int(pick(args.max_def_chars, "max_def_chars")),
        "max_ref_chars": int(pick(args.max_ref_chars, "max_ref_chars")),
        "stoplist": stored.get("stoplist_terms"),  # the stop-list of the excluding modes, as the stored run used it
    }


def load_documents(dataset: str, subset) -> dict:
    """The documents the stored run expanded (``expansion.main``)."""
    from src.eval.run_experiments import load_dataset

    return load_dataset(dataset, subset)[0]


def check_spans(spans: Sequence[dict], gold: dict, dataset: str, run_dir: Path) -> None:
    """Every sampled span must be a gold span of the run it is measured in."""
    for s in spans:
        query = gold.get((dataset, s["query_id"]))
        if query is None:
            raise ValueError(f"query {s['query_id']} of span {s['span_id']} is not in {run_dir}")
        index = int(s["span_index"])
        g = query.gold_spans[index] if 0 <= index < len(query.gold_spans) else None
        if g is None or (g.start_char, g.end_char) != (int(s["start"]), int(s["end"])) or query.doc_id != s["doc_id"]:
            raise ValueError(f"span {s['span_id']} does not match the gold of {run_dir}")


# --- rebuilding the expanded sets ------------------------------------------------------


def span_rows(run_dir: Path, dataset: str, spans: Sequence[dict], documents: dict, settings: dict,
              log=None) -> list[dict]:
    """One row per sampled span x splitter x retriever x rerank x mode x budget:
    the coverage of the span and the query-level values of ``expansion``."""
    run_dir = Path(run_dir)
    spans = [s for s in spans if s["dataset"] == dataset]
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    check_spans(spans, gold, dataset, run_dir)
    by_query: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in spans:
        by_query[(dataset, s["query_id"])].append(s)
    extractions = expansion.Extractions(documents)
    texts = {doc_id: d.text for doc_id, d in documents.items()}
    stoplist = frozenset(settings["stoplist"]) if settings.get("stoplist") is not None else None
    files = [(c, r) for c in settings["chunking"] for r in settings["retriever"]]
    per_file = len(settings["rerank"]) * len(settings["modes"]) * len(settings["budgets"])
    rows: list[dict] = []
    for i, (chunking, retriever) in enumerate(files, 1):
        path = runlog.candidates_path(run_dir, dataset, chunking, retriever)
        if not path.exists():
            raise FileNotFoundError(f"{path}: no candidates for {dataset}/{chunking}/{retriever}")
        started = time.perf_counter()
        logs = list(st.iter_query_logs(path, set(by_query)))
        if len(logs) != len(by_query):
            raise ValueError(f"{path.name}: found {len(logs)} of {len(by_query)} sampled queries")
        if True in settings["rerank"] and not runlog.has_rerank(logs):
            raise ValueError(f"{path.name}: the run has no rerank scores")
        for qlog in logs:
            query = gold[(qlog.dataset, qlog.query_id)]
            for rerank in settings["rerank"]:
                ranked = runlog.as_chunks(runlog.ranking(qlog, rerank))
                for mode in settings["modes"]:
                    for budget in settings["budgets"]:
                        chunks = expansion.cut(ranked, mode, budget, extractions, texts,
                                               settings["max_def_chars"], settings["max_ref_chars"], stoplist)
                        metrics = expansion.query_metrics(chunks, query)
                        for s in by_query[(qlog.dataset, qlog.query_id)]:
                            rows.append({
                                "span_id": s["span_id"], "dataset": dataset, "source": s.get("source", qlog.source),
                                "category": s.get("category", ""), "doc_id": s["doc_id"], "query_id": s["query_id"],
                                "chunking": chunking, "retriever": retriever, "rerank": rerank, "mode": mode,
                                "budget": budget,
                                SPAN_FIELD: st.span_recall(chunks, query.doc_id, int(s["start"]), int(s["end"])),
                                PRECISION_FIELD: metrics["precision_unique"],
                                RECALL_FIELD: metrics["recall_unique"],
                                **{f: metrics[f] for f in expansion.SIZE_FIELDS},
                            })
        if log:
            log(f"{dataset}: file {i}/{len(files)} {path.name}: {len(logs)} queries, settings "
                f"{i * per_file}/{len(files) * per_file}, {len(extractions)} documents extracted, "
                f"{time.perf_counter() - started:.1f} s")
    return rows


# --- reproduction of the stored run -----------------------------------------------------


def read_stored(path: Path, dataset: str, query_ids: set[str], chunksize: int = 500_000) -> list[dict]:
    """Rows of a stored ``expansion`` ``per_query.csv`` for the given queries."""
    import pandas as pd

    columns = [*expansion.CONFIG_FIELDS, "query_id", *REQUIRED, *expansion.SIZE_FIELDS]
    parts = []
    # keep_default_na: a query id or a mode that reads like a missing value stays text
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize, dtype={"query_id": str, "mode": str},
                             keep_default_na=False):
        keep = chunk[(chunk["dataset"] == dataset) & chunk["query_id"].isin(query_ids)]
        if len(keep):
            parts.append(keep)
    return pd.concat(parts).to_dict("records") if parts else []


def _setting_key(row: dict) -> tuple:
    return (row["chunking"], row["retriever"], str(row["rerank"]) == "True", row["mode"], int(row["budget"]),
            row["query_id"])


def reproduction(rows: Sequence[dict], stored: Sequence[dict], dataset: str,
                 tolerance: float = DEFAULT_TOLERANCE) -> tuple[list[dict], list[str]]:
    """The query-level values rebuilt here against the stored run, per field;
    also the first differing or missing values, as text for the log."""
    computed: dict[tuple, dict] = {}
    for r in rows:
        if r["dataset"] == dataset:
            computed.setdefault(_setting_key(r), r)  # the spans of one query share its query-level values
    reference = {_setting_key(r): r for r in stored}
    table, problems = [], []
    for field in [*REQUIRED, *expansion.SIZE_FIELDS]:
        mine = STORED_TO_ROW.get(field, field)
        missing = compared = different = 0
        worst = 0.0
        for key, row in computed.items():
            ref = reference.get(key)
            if ref is None:
                missing += 1
                if len(problems) < MAX_PROBLEMS and field == REQUIRED[0]:
                    problems.append(f"{dataset} {key}: not in the stored run")
                continue
            diff = abs(float(row[mine]) - float(ref[field]))
            compared += 1
            if not diff <= tolerance:  # a nan fails too
                different += 1
                if len(problems) < MAX_PROBLEMS:
                    problems.append(f"{dataset} {key} {field}: here {row[mine]!r}, stored {ref[field]!r}")
            if diff > worst or math.isnan(diff):
                worst = diff
        ok = compared > 0 and missing == 0 and different == 0
        table.append({"dataset": dataset, "field": field, "required": field in REQUIRED,
                      "n_query_settings": len(computed), "n_missing_in_stored": missing, "n_compared": compared,
                      "n_different": different, "max_abs_diff": worst if compared else math.nan,
                      "tolerance": tolerance, "status": "OK" if ok else "FAILED"})
    return table, problems


# --- statistics ---------------------------------------------------------------------------


def _cube(spans: Sequence[dict], rows: Sequence[dict], field: str, dataset: str):
    """values[span, setting, budget, mode] with mode 0 = none; every cell must be present."""
    settings = sorted({(r["chunking"], r["retriever"], bool(r["rerank"])) for r in rows})
    budgets = sorted({int(r["budget"]) for r in rows})
    present = {r["mode"] for r in rows}
    if BASE not in present:
        raise ValueError(f"{dataset}: no rows of mode '{BASE}' to compare with")
    modes = [BASE, *(m for m in expansion.ALL_MODES if m != BASE and m in present)]
    index = {s["span_id"]: i for i, s in enumerate(spans)}
    si, bi, mi = ({v: j for j, v in enumerate(axis)} for axis in (settings, budgets, modes))
    cube = np.full((len(spans), len(settings), len(budgets), len(modes)), np.nan)
    for r in rows:
        cube[index[r["span_id"]], si[(r["chunking"], r["retriever"], bool(r["rerank"]))], bi[int(r["budget"])],
             mi[r["mode"]]] = float(r[field])
    if np.isnan(cube).any():
        raise ValueError(f"{dataset}: some span x setting values of {field} are missing")
    return cube, settings, budgets, modes


def effect_rows(spans: Sequence[dict], rows: Sequence[dict], dataset: str, field: str = SPAN_FIELD,
                n_boot: int = DEFAULT_N_BOOT, n_perm: int = DEFAULT_N_PERM, seed: int = 0, res=None,
                log=None) -> list[dict]:
    """Mode minus ``none`` on ``field`` per type row, weighting, budget and
    setting, and pooled over the settings (see the module docstring)."""
    spans = [s for s in spans if s["dataset"] == dataset]
    rows = [r for r in rows if r["dataset"] == dataset]
    if not spans or not rows:
        return []
    cube, settings, budgets, modes = _cube(spans, rows, field, dataset)
    columns, base, variant = [], [], []
    for b, budget in enumerate(budgets):
        for m, mode in enumerate(modes[1:], 1):
            for s, (chunking, retriever, rerank) in enumerate(settings):
                columns.append({"scope": "setting", "chunking": chunking, "retriever": retriever, "rerank": rerank,
                                "budget": budget, "mode": mode,
                                "effect": f"{mode}-{BASE}|B={budget}|{chunking}|rerank={rerank}"})
                base.append(cube[:, s, b, 0])
                variant.append(cube[:, s, b, m])
            columns.append({"scope": POOLED, "chunking": POOLED, "retriever": POOLED, "rerank": POOLED,
                            "budget": budget, "mode": mode, "effect": f"{mode}-{BASE}|B={budget}|{POOLED}"})
            base.append(cube[:, :, b, 0].mean(axis=1))  # every setting has the same weight
            variant.append(cube[:, :, b, m].mean(axis=1))
    if not columns:
        return []
    level_none, level_mode = np.column_stack(base), np.column_stack(variant)
    diff = level_mode - level_none

    if res is None:
        res = stats.DocResampler([s["doc_id"] for s in spans], n_boot, n_perm, np.random.default_rng(seed))
    exact = res.exact_signs is not None
    docs = np.array([s["doc_id"] for s in spans])
    members = [type_rows_of(s) for s in spans]
    weightings = {"weighted": np.array([float(s["weight"]) for s in spans]), "equal": np.ones(len(spans))}
    out: list[dict] = []
    done, total = 0, len(weightings) * len(TYPE_ROWS)
    for weighting, weights in weightings.items():
        for t in TYPE_ROWS:
            done += 1
            mask = np.array([t in m for m in members])
            if not mask.any():
                continue
            mean = qt._wmean(diff[mask], weights[mask])
            none, mode_level = qt._wmean(level_none[mask], weights[mask]), qt._wmean(level_mode[mask], weights[mask])
            boot = qt._boot_wmean(res, diff, weights, mask)
            valid = boot[~np.isnan(boot[:, 0])]
            low, high = np.quantile(valid, [0.025, 0.975], axis=0) if len(valid) else (
                np.full(diff.shape[1], math.nan), np.full(diff.shape[1], math.nan))
            masked = np.where(mask, weights, 0.0)
            sums = res.doc_sums(diff * masked[:, None])
            # flip_means divides by the number of spans; the weighted mean of the type row divides by its weight
            null = res.flip_means(sums, exact) * (res.n_queries / masked.sum())
            p = stats.p_values(mean, null, exact)
            del null
            up, down = (diff[mask] > stats.EPS).sum(axis=0), (diff[mask] < -stats.EPS).sum(axis=0)
            for j, column in enumerate(columns):
                out.append({"dataset": dataset, "metric": METRIC_NAMES.get(field, field), "weighting": weighting,
                            "type": t, "status": status_of(t), **column, "n_spans": int(mask.sum()),
                            "n_docs": len(set(docs[mask])), "sum_weight": float(weights[mask].sum()),
                            "level_none": float(none[j]), "level_mode": float(mode_level[j]),
                            "mean_diff": float(mean[j]), "ci_low": float(low[j]), "ci_high": float(high[j]),
                            "n_boot_valid": len(valid), "n_up": int(up[j]), "n_down": int(down[j]),
                            "p_value": float(p[j])})
            if log:
                log(f"{dataset} {METRIC_NAMES.get(field, field)}: type rows {done}/{total} ({weighting}, {t}, "
                    f"{int(mask.sum())} spans)")
    tc.apply_type_holm(out)  # Holm over the eight span types x retrievers of one effect; all and groups uncorrected
    return out


def added_rows(spans: Sequence[dict], rows: Sequence[dict], dataset: str, budget: int = ADDED_BUDGET) -> list[dict]:
    """Descriptive: what the modes add at one budget, per type row (means over the settings)."""
    spans = [s for s in spans if s["dataset"] == dataset]
    rows = [r for r in rows if r["dataset"] == dataset and int(r["budget"]) == budget]
    if not spans or not rows:
        return []
    chars, settings, _, modes = _cube(spans, rows, "added_chars", dataset)
    count = _cube(spans, rows, "n_added", dataset)[0]
    chars, count = chars[:, :, 0, :], count[:, :, 0, :]  # one budget
    per_span = {"mean_added_chars": chars.mean(axis=1), "mean_n_added": count.mean(axis=1),
                "share_added": (count > 0).mean(axis=1), "share_added_any_setting": (count > 0).any(axis=1) * 1.0}
    members = [type_rows_of(s) for s in spans]
    weightings = {"weighted": np.array([float(s["weight"]) for s in spans]), "equal": np.ones(len(spans))}
    out = []
    for weighting, weights in weightings.items():
        for t in TYPE_ROWS:
            mask = np.array([t in m for m in members])
            if not mask.any():
                continue
            means = {name: qt._wmean(values[mask], weights[mask]) for name, values in per_span.items()}
            for m, mode in enumerate(modes[1:], 1):
                out.append({"dataset": dataset, "weighting": weighting, "type": t, "mode": mode, "budget": budget,
                            "n_spans": int(mask.sum()), "n_settings": len(settings),
                            **{name: float(value[m]) for name, value in means.items()}})
    return out


# --- command line ------------------------------------------------------------------------


def _summary_lines(effects: Sequence[dict], budget: int) -> list[str]:
    lines = []
    for r in effects:
        if (r["scope"] == POOLED and r["weighting"] == "weighted" and int(r["budget"]) == budget
                and (r["status"] != "exploratory" or r["type"].startswith(tc.GROUP_PREFIX))):
            lines.append(f"  {r['dataset']:14s} {r['metric']:15s} {r['mode']:4s} {r['type']:28s} n={r['n_spans']:3d} "
                         f"none {r['level_none']:.4f} -> {r['level_mode']:.4f}  diff {r['mean_diff']:+.4f} "
                         f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p={r['p_value']:.4g}")
    return lines


def run(args, out: Path, log) -> int:
    started = time.time()
    log(f"A3.5 expansion by span type: types {args.types}, corpus {args.corpus}, doc {args.doc}, out {out}, "
        f"n_boot {args.n_boot}, n_perm {args.n_perm}, seed {args.seed}")
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        log(f"{out} is not empty; refusing to write (use --overwrite or another --out)")
        return 1
    spans = read_spans(Path(args.types))
    datasets = [d for d in RUN_ARG if any(s["dataset"] == d for s in spans)]
    log(f"{len(spans)} typed spans: " + ", ".join(f"{d} {sum(s['dataset'] == d for s in spans)}" for d in datasets))

    rows: list[dict] = []
    checks: list[dict] = []
    info: dict[str, dict] = {}
    failed = False
    for dataset in datasets:
        which = RUN_ARG[dataset]
        run_dir = Path(getattr(args, which))
        run_config = runlog.read_run_config(run_dir)
        scope = run_config.get("retrieval_scope", "corpus")  # runs made before the option are corpus runs
        if scope != SCOPE[which]:
            raise ValueError(f"{run_dir} has retrieval scope '{scope}', but --{which} takes a {SCOPE[which]} run")
        stored_dir = Path(getattr(args, f"stored_{which}") or run_dir / expansion.OUT_DIR)
        stored = stored_settings(stored_dir)
        if stored.get("dataset") != dataset:
            raise ValueError(f"{stored_dir} is an expansion run of '{stored.get('dataset')}', not of {dataset}")
        settings = resolve_settings(stored, run_config["config"], args)
        log(f"{dataset}: run {run_dir} ({scope} scope), stored expansion {stored_dir}, settings {settings}")
        ds_spans = [s for s in spans if s["dataset"] == dataset]
        documents = load_documents(dataset, run_config.get("subset"))
        log(f"{dataset}: {len(documents)} documents, {len(ds_spans)} spans in "
            f"{len({s['doc_id'] for s in ds_spans})} documents")
        ds_rows = span_rows(run_dir, dataset, ds_spans, documents, settings, log)
        del documents
        rows += ds_rows
        log(f"{dataset}: {len(ds_rows)} span x setting rows; reading {stored_dir / 'per_query.csv'}")
        stored_rows = read_stored(stored_dir / "per_query.csv", dataset, {s["query_id"] for s in ds_spans})
        table, problems = reproduction(ds_rows, stored_rows, dataset, args.tolerance)
        checks += table
        for c in table:
            log(f"{dataset}: reproduction of {c['field']}: {c['n_compared']} values compared, "
                f"{c['n_missing_in_stored']} missing in the stored run, {c['n_different']} differ, "
                f"largest difference {c['max_abs_diff']:.3g} -> {c['status']}")
        for line in problems:
            log(f"  {line}")
        failed = failed or any(c["status"] != "OK" for c in table)
        info[dataset] = {
            "run_dir": str(run_dir), "retrieval_scope": scope, "gold_sha256": st.sha256(run_dir / runlog.GOLD_FILE),
            "stored_expansion": str(stored_dir), "stored_per_query_sha256": st.sha256(stored_dir / "per_query.csv"),
            "stored_settings": stored, "settings": settings, "n_spans": len(ds_spans),
            "n_documents": len({s["doc_id"] for s in ds_spans}),
        }

    out.mkdir(parents=True, exist_ok=True)
    st.write_csv(out / "reproduction.csv", checks, REPRODUCTION_FIELDS)
    if failed:
        log(f"the stored run is NOT reproduced; wrote only {out / 'reproduction.csv'} and stopped")
        return 2
    log(f"the stored run is reproduced for every sampled query and setting ({time.time() - started:.0f} s)")

    effects, precision, added = [], [], []
    for dataset in datasets:
        ds_spans = [s for s in spans if s["dataset"] == dataset]
        res = stats.DocResampler([s["doc_id"] for s in ds_spans], args.n_boot, args.n_perm,
                                 np.random.default_rng(args.seed))
        log(f"{dataset}: statistics over {res.n_docs} documents ({args.n_boot} bootstrap draws, "
            f"{'exact enumeration' if res.exact_signs is not None else f'{args.n_perm} sign flips'})")
        effects += effect_rows(spans, rows, dataset, SPAN_FIELD, res=res, log=log)
        precision += effect_rows(spans, rows, dataset, PRECISION_FIELD, res=res, log=log)
        added += added_rows(spans, rows, dataset, args.added_budget)
        del res
    if not added:
        log(f"no rows at the budget {args.added_budget}; added.csv is empty")

    st.write_csv(out / "span_recall.csv", rows, ROW_FIELDS)
    st.write_csv(out / "effects.csv", effects, EFFECT_FIELDS)
    st.write_csv(out / "precision_effects.csv", precision, EFFECT_FIELDS)
    st.write_csv(out / "added.csv", added, ADDED_FIELDS)
    from src.eval.provenance import git_state

    summary = {
        "types": str(args.types), "types_sha256": st.sha256(Path(args.types)), "runs": info,
        "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed, "alpha": qt.ALPHA,
        "tolerance": args.tolerance, "added_budget": args.added_budget, "type_rows": TYPE_ROWS,
        "planned_types": list(PLANNED),
        "span_r_unique": "share of the sampled span's characters in the text kept at the budget, overlaps once "
                         "(span_types.span_recall)",
        "query_p_unique": "unique precision of the span's query at the budget (expansion.query_metrics)",
        "effect": "mode minus none, paired by span",
        "pooled": "per span the unweighted mean over all splitter x retriever x rerank settings (equal weights of "
                  "settings), then the same statistics",
        "weighting": "weighted: sum w d / sum w with the sample column weight; equal: all weights 1",
        "interval": "95% percentile, paired bootstrap over documents, one draw set per dataset shared by both "
                    "measures",
        "p_value": "two-sided sign-flip test over documents on the weighted mean difference (stats.p_values)",
        "holm": "type_coverage.apply_type_holm: over the eight span types x retrievers of one effect (mode, "
                "budget, splitter, rerank), per dataset and weighting; pooled rows: over the eight span types per "
                "mode, budget, dataset and weighting; 'all' and the group rows uncorrected",
        "status": "planned: definition and cross_reference (named in plan step A3.5); overall: all; exploratory: "
                  "the other types and the A1.7 groups",
        "git": git_state(), "command": sys.argv,
    }
    (out / "settings.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    budget = args.added_budget
    log(f"pooled over settings, weighted, B = {budget} (planned, overall and group rows):")
    for line in _summary_lines(effects, budget) + _summary_lines(precision, budget):
        log(line)
    log(f"wrote {out}: {len(rows)} span rows, {len(effects)} effects, {len(precision)} precision effects, "
        f"{len(added)} added rows ({time.time() - started:.0f} s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--types", default=str(st.SPAN_TYPES_FILE), help="merged span types (span_types merge)")
    p.add_argument("--corpus", default=str(qt.RUNS["legalbenchrag"]), help="corpus-scope run (LegalBench-RAG)")
    p.add_argument("--doc", default=str(qt.RUNS["cuad"]), help="document-scope run (standalone CUAD)")
    p.add_argument("--stored-corpus", help="stored expansion of --corpus (default: <run>/expansion)")
    p.add_argument("--stored-doc", help="stored expansion of --doc (default: <run>/expansion)")
    p.add_argument("--chunking", nargs="+", help="default: the stored run's")
    p.add_argument("--retriever", nargs="+", help="default: the stored run's")
    p.add_argument("--rerank", choices=["both", "yes", "no"], help="default: the stored run's")
    p.add_argument("--budgets", type=int, nargs="+", help="default: the stored run's")
    p.add_argument("--modes", nargs="+", choices=expansion.ALL_MODES, help="default: the stored run's")
    p.add_argument("--max-def-chars", type=int, help="default: the stored run's")
    p.add_argument("--max-ref-chars", type=int, help="default: the stored run's")
    p.add_argument("--added-budget", type=int, default=ADDED_BUDGET, help="budget of added.csv")
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="largest accepted difference "
                   "from the stored run")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--overwrite", action="store_true", help="write into a folder that is not empty")
    p.add_argument("--log", help="default: runs/<out name>.log")
    args = p.parse_args(argv)
    out = Path(args.out)
    log = st.Log(Path(args.log or f"runs/{out.name}.log"))
    try:
        return run(args, out, log)
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        raise
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
