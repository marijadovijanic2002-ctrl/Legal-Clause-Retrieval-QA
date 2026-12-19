"""A1.6: coverage per span type (R_unique and P_unique per type, weighted, with intervals).

    python -m src.annotation.type_coverage [--labels F1 F2 ...] [--decisions D.xlsx] [--out-dir runs/a1-span-types]

Labels are the final labels of the main annotation (``span_types.merge``
over the pilot and the main file, 500 spans). ``--decisions`` substitutes the settled
disagreements of A4.2 (``span_types.apply_decisions``), a check that must
go to another ``--out-dir`` than the default one. Each dataset comes from its
main-scope run, as in the A1.7 test (``qualification_test.RUNS``: CUAD from
``runs/paper2-doc-fixed``, LegalBench-RAG from ``runs/paper2-corpus``), for
every splitter, retriever and rerank setting of the run and every cut of
``src.eval.tables`` (k and character budgets).

**Types are multi-label**: a span counts for each of its types (``type``
column), and once more in ``all`` (every annotated span). The A1.7 groups
(``qualification_test.a17_group``) are added as ``group:<name>`` rows, so the
same table carries the levels of the pre-registered test.

**Measures**, per span:

- ``r_unique``: share of the span's characters covered by the passages kept
  at the cut, overlaps counted once (``span_types.span_recall``);
- ``p_unique``: unique precision of the span's query at the cut
  (``metrics.unique_precision_recall``, over all gold spans of the query).

**Means** are weighted with the sample column ``weight`` (sum w R / sum w
within the type), so they estimate the collection; ``weighting = equal``
repeats them with equal weights.

**Intervals**: 95% percentile, paired bootstrap over documents
(``stats.DocResampler``: documents drawn with replacement with all their
spans; one draw set per dataset, shared by all types, configurations and
cuts). A draw without any span of a type gives no value for it and is
dropped (``n_boot_valid``).

Outputs in ``--out-dir``: ``span_types.csv`` (merged labels), ``span_recall.csv``
(one row per span x configuration x cut), ``type_counts.csv`` (spans and
weighted share per type and dataset), ``type_summary.csv``,
``type_effects.csv`` (reranking with fixed windows and with A, and A minus
fixed windows, on r_unique at B = 2500 per type and retriever: paired
differences on the same draws, exploratory, Holm over the 8 types x 5
retrievers) and ``settings.json``. Log: ``runs/<out-dir name>.log``. A non-empty output
folder is refused unless ``--force``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.annotation import qualification_test as qt
from src.annotation import span_types as st

DEFAULT_LABELS = [st.OUT_DIR / "pilot_konacno.csv", st.OUT_DIR / "odgovori" / "glavna_anotacija.xlsx"]
DEFAULT_OUT = Path("runs/a1-span-types")
ALL = "all"
GROUP_PREFIX = "group:"
TYPE_ROWS = [*st.TYPE_KEYS, ALL, *(GROUP_PREFIX + g for g in (qt.QUALIFICATION, qt.GENERAL_RULE,
                                                              qt.DEFINITION_REFERENCE))]
WEIGHTINGS = ["weighted", "equal"]
METRICS = ["r_unique", "p_unique"]

SUMMARY_FIELDS = ["dataset", "weighting", "type", "chunking", "retriever", "rerank", "cut", "depth", "n_spans",
                  "n_docs", "sum_weight", "r_unique", "r_unique_low", "r_unique_high", "p_unique", "p_unique_low",
                  "p_unique_high", "n_boot_valid"]
COUNT_FIELDS = ["dataset", "type", "n_spans", "n_docs", "share", "weighted_share"]
EFFECT_FIELDS = ["dataset", "weighting", "type", "retriever", "effect", "budget", "n_spans", "n_docs", "level_base",
                 "level_variant", "mean_diff", "ci_low", "ci_high", "p_value", "n_boot_valid", "p_holm", "holm_m",
                 "significant"]
BUDGET = 2500
# effect -> (base configuration, variant configuration): (chunking, rerank)
EFFECTS = {"rerank_fixed": (("naive", False), ("naive", True)),
           "rerank_a": (("struct_a", False), ("struct_a", True)),
           "a_minus_fixed": (("naive", False), ("struct_a", False))}
EFFECT_HOLM_KEYS = ("dataset", "weighting", "effect")


def type_members(span: dict) -> list[str]:
    """TYPE_ROWS entries a span belongs to: each of its types, ``all`` and its A1.7 group."""
    out = [k for k in st.TYPE_KEYS if int(span[k])]
    out.append(ALL)
    g = qt.a17_group(span)
    if g != qt.EXCLUDED:
        out.append(GROUP_PREFIX + g)
    return out


def type_counts(spans: Sequence[dict]) -> list[dict]:
    rows = []
    for d in sorted({s["dataset"] for s in spans}):
        ds = [s for s in spans if s["dataset"] == d]
        total_w = sum(float(s["weight"]) for s in ds)
        for t in TYPE_ROWS:
            members = [s for s in ds if t in type_members(s)]
            rows.append({"dataset": d, "type": t, "n_spans": len(members),
                         "n_docs": len({s["doc_id"] for s in members}), "share": len(members) / len(ds),
                         "weighted_share": sum(float(s["weight"]) for s in members) / total_w})
    return rows


def summarize_dataset(spans: Sequence[dict], recall_rows: Sequence[dict], dataset: str, n_boot: int = 10_000,
                      seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Weighted and equal-weight means of r_unique and p_unique per type and
    configuration x cut, with bootstrap intervals over documents; and the
    paired effects of EFFECTS on r_unique at B = BUDGET per type and
    retriever (same draws; exploratory, p from the centred bootstrap as in
    qualification_test, Holm over the 8 types x retrievers per effect)."""
    from src.eval.stats import DocResampler

    spans = [s for s in spans if s["dataset"] == dataset]
    if not spans:
        return [], []
    index = {s["span_id"]: i for i, s in enumerate(spans)}
    columns = sorted({(r["chunking"], r["retriever"], bool(r["rerank"]), r["cut"], int(r["depth"]))
                      for r in recall_rows if r["dataset"] == dataset},
                     key=lambda c: (c[0], c[1], c[2], c[3], c[4]))
    col_index = {c: j for j, c in enumerate(columns)}
    values = np.full((len(spans), 2 * len(columns)), np.nan)
    for r in recall_rows:
        if r["dataset"] != dataset:
            continue
        i = index[r["span_id"]]
        j = col_index[(r["chunking"], r["retriever"], bool(r["rerank"]), r["cut"], int(r["depth"]))]
        values[i, j] = float(r["span_recall"])
        values[i, len(columns) + j] = float(r["query_precision_unique"])
    if np.isnan(values).any():
        raise ValueError(f"{dataset}: some span x configuration values are missing")
    res = DocResampler([s["doc_id"] for s in spans], n_boot, 0, np.random.default_rng(seed))
    docs = np.array([s["doc_id"] for s in spans])
    members = [type_members(s) for s in spans]
    weightings = {"weighted": np.array([float(s["weight"]) for s in spans]), "equal": np.ones(len(spans))}
    out, effects = [], []
    retrievers = sorted({c[1] for c in columns})
    for weighting, weights in weightings.items():
        for t in TYPE_ROWS:
            mask = np.array([t in m for m in members])
            if not mask.any():
                continue
            mean = qt._wmean(values[mask], weights[mask])
            boot = qt._boot_wmean(res, values, weights, mask)
            valid = boot[~np.isnan(boot[:, 0])]
            low, high = np.quantile(valid, [0.025, 0.975], axis=0) if len(valid) else (
                np.full(values.shape[1], math.nan), np.full(values.shape[1], math.nan))
            for j, (c, r, rr, cut, depth) in enumerate(columns):
                k = len(columns) + j
                out.append({"dataset": dataset, "weighting": weighting, "type": t, "chunking": c, "retriever": r,
                            "rerank": rr, "cut": cut, "depth": depth, "n_spans": int(mask.sum()),
                            "n_docs": len(set(docs[mask])), "sum_weight": float(weights[mask].sum()),
                            "r_unique": float(mean[j]), "r_unique_low": float(low[j]),
                            "r_unique_high": float(high[j]), "p_unique": float(mean[k]),
                            "p_unique_low": float(low[k]), "p_unique_high": float(high[k]),
                            "n_boot_valid": len(valid)})
            for effect, (base, variant) in EFFECTS.items():
                for r in retrievers:
                    jb = col_index.get((base[0], r, base[1], "chars", BUDGET))
                    jv = col_index.get((variant[0], r, variant[1], "chars", BUDGET))
                    if jb is None or jv is None:
                        continue
                    ip = qt._interval_p(float(mean[jv] - mean[jb]), boot[:, jv] - boot[:, jb])
                    effects.append({"dataset": dataset, "weighting": weighting, "type": t, "retriever": r,
                                    "effect": effect, "budget": BUDGET, "n_spans": int(mask.sum()),
                                    "n_docs": len(set(docs[mask])), "level_base": float(mean[jb]),
                                    "level_variant": float(mean[jv]), "mean_diff": float(mean[jv] - mean[jb]),
                                    **ip})
    apply_type_holm(effects)
    return out, effects


def apply_type_holm(rows: list[dict], alpha: float = qt.ALPHA) -> None:
    """Holm over the eight span types x retrievers of one effect (``all`` and
    the group rows are reported without correction)."""
    from collections import defaultdict

    from src.eval.stats import holm

    families: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        r.update({"p_holm": math.nan, "holm_m": 0, "significant": ""})
        if r["type"] in st.TYPE_KEYS and not math.isnan(r["p_value"]):
            families[tuple(r[k] for k in EFFECT_HOLM_KEYS)].append(i)
    for members in families.values():
        for i, p in zip(members, holm([rows[i]["p_value"] for i in members])):
            rows[i].update({"p_holm": float(p), "holm_m": len(members), "significant": bool(p < alpha)})


def cmd_run(args) -> int:
    labels = [Path(p) for p in (args.labels or DEFAULT_LABELS)]
    out_dir = Path(args.out_dir)
    log = st.Log(Path(args.log or f"runs/{out_dir.name}.log"))
    log(f"A1.6 coverage per span type: labels {[str(p) for p in labels]}, out {out_dir}, "
        f"n_boot {args.n_boot}, seed {args.seed}")
    if args.decisions and out_dir.resolve() == DEFAULT_OUT.resolve():
        log(f"{out_dir} holds the analysis with the pre-registered labels; --decisions needs another --out-dir")
        log.close()
        return 1
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        log(f"{out_dir} is not empty; refusing to overwrite (use --force or another --out-dir)")
        log.close()
        return 1
    sample = st.read_sample(Path(args.sample))
    spans = st.merge(labels, sample)
    decisions_info = None
    if args.decisions:
        changes = st.apply_decisions(spans, st.read_decisions(Path(args.decisions)), Path(args.decisions).name)
        decisions_info = {"file": str(args.decisions), "sha256": st.sha256(Path(args.decisions)),
                          "spans": len(changes), "type_sets_changed": sum(c["before"] != c["after"] for c in changes)}
        log(f"decisions: {decisions_info['spans']} spans from {args.decisions}, "
            f"type sets changed {decisions_info['type_sets_changed']}")
    log(f"{len(spans)} labelled spans of {len(sample)}")
    counts = type_counts(spans)
    for c in counts:
        log(f"  {c['dataset']:14s} {c['type']:28s} n={c['n_spans']:3d} weighted share={c['weighted_share']:.3f}")
    recall_rows = []
    runs = {d: Path(p) for d, p in qt.RUNS.items()}
    for i, (dataset, run) in enumerate(runs.items()):
        ds = [s for s in spans if s["dataset"] == dataset]
        log(f"span recall {i + 1}/{len(runs)}: {dataset}, {len(ds)} spans from {run}")
        recall_rows += st.span_recall_rows(run, ds, log=log)
    log(f"{len(recall_rows)} span x configuration x cut rows")
    summary, effects = [], []
    for i, dataset in enumerate(runs):
        log(f"bootstrap {i + 1}/{len(runs)}: {dataset}")
        rows, eff = summarize_dataset(spans, recall_rows, dataset, args.n_boot, args.seed)
        summary += rows
        effects += eff
    out_dir.mkdir(parents=True, exist_ok=True)
    st.write_csv(out_dir / "span_types.csv", spans, st.SPAN_TYPES_FIELDS)
    st.write_csv(out_dir / "span_recall.csv", recall_rows, st.SPAN_RECALL_FIELDS)
    st.write_csv(out_dir / "type_counts.csv", counts, COUNT_FIELDS)
    st.write_csv(out_dir / "type_summary.csv", summary, SUMMARY_FIELDS)
    st.write_csv(out_dir / "type_effects.csv", effects, EFFECT_FIELDS)
    for e in EFFECTS:
        for w in WEIGHTINGS:
            sig = [r for r in effects if r["effect"] == e and r["weighting"] == w and r["significant"] is True]
            log(f"  {e} ({w}): significant after Holm: " +
                (", ".join(f"{r['dataset']}/{r['type']}/{r['retriever']} {r['mean_diff']:+.3f}" for r in sig) or "none"))
    settings = {
        "labels": [str(p) for p in labels], "label_sha256": {str(p): st.sha256(p) for p in labels},
        "sample": str(args.sample), "runs": {d: str(p) for d, p in runs.items()}, "n_boot": args.n_boot,
        "seed": args.seed, "types": TYPE_ROWS, "weightings": WEIGHTINGS,
        "r_unique": "share of the span's characters covered at the cut (span_types.span_recall)",
        "p_unique": "unique precision of the span's query at the cut",
        "interval": "95% percentile, paired bootstrap over documents, one draw set per dataset",
        "effects": {e: {"base": b, "variant": v} for e, (b, v) in EFFECTS.items()}, "effect_budget": BUDGET,
        "effect_p_value": "two-sided bootstrap p from the centred bootstrap distribution (exploratory)",
        "effect_holm": "over the 8 span types x retrievers per dataset, weighting and effect",
    }
    if decisions_info:
        settings["decisions"] = decisions_info
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log(f"wrote {out_dir}: {len(summary)} summary rows")
    log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--labels", nargs="*", help="final label files (default: pilot_konacno.csv odgovori/glavna_anotacija.xlsx)")
    p.add_argument("--sample", default=str(st.SAMPLE_FILE))
    p.add_argument("--decisions", help="settled disagreements (A4.2) substituted into the final labels")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--log")
    args = p.parse_args(argv)
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
