"""The Legal SBERT 2x2 table (plan step O9.8, seeds as in O9.9).

Cells, from ``o9_cells`` of the run config (``configs/o9_eval.yaml``):

    (a) bert-base-uncased, untrained     (b) bert-base-uncased, trained
    (c) LEGAL-BERT, untrained            (d) LEGAL-BERT, trained (Legal SBERT)

and, optionally, ``mpnet`` (all-mpnet-base-v2, paper 2's MPNet) and (e),
MPNet with the same training. A trained cell is the per-query mean of its
seeds; its seed range is the lowest and highest mean of a single seed.

Contrasts (plan O9.8): pretraining (c) − (a) and (d) − (b); training
(b) − (a) and (d) − (c); interaction (d) − (b) − (c) + (a); and, to say
which factor explains the gap between MPNet and LEGAL-BERT, MPNet − (c),
(e) − MPNet and (d) − MPNet. For a contrast with trained cells the seed
range pairs the cells by seed position (b seed 42 with d seed 42).

Statistics as in O3 (``src.eval.stats``): 95% paired bootstrap interval
over documents, two-sided document-level sign-flip test, Holm within each
contrast x metric x kind of depth. ``dataset = pooled`` is the mean of the
collections with equal weight, collections resampled independently, as
O3's pooled contrasts.

    python -m src.eval.o9_tables runs/o9-eval-corpus runs/o9-eval-doc \\
        --n-perm 100000 --out runs/o9-tables

reads ``tables/per_query.csv`` of each run (one collection per run: each in
its own retrieval scope) and writes ``o9_cells.csv``, ``o9_contrasts.csv``
and ``o9_2x2.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import runlog, stats, tables

FAMILIES = ("dense", "hybrid")
CONTRASTS: dict[str, dict[str, int]] = {
    "pretraining_untrained": {"c": 1, "a": -1},
    "pretraining_trained": {"d": 1, "b": -1},
    "training_bert": {"b": 1, "a": -1},
    "training_legalbert": {"d": 1, "c": -1},
    "interaction": {"d": 1, "b": -1, "c": -1, "a": 1},
    "mpnet_minus_legalbert": {"mpnet": 1, "c": -1},
    "training_mpnet": {"e": 1, "mpnet": -1},
    "legal_sbert_minus_mpnet": {"d": 1, "mpnet": -1},
}
SETTING_FIELDS = ["dataset", "family", "chunking", "rerank", "cut", "depth", "metric"]
RESULT_FIELDS = ["n_queries", "n_docs", "mean", "ci_low", "ci_high", "n_seeds", "seed_min", "seed_max"]
CELL_FIELDS = SETTING_FIELDS + ["cell", "models"] + RESULT_FIELDS
CONTRAST_FIELDS = (
    SETTING_FIELDS
    + ["contrast", "formula"]
    + RESULT_FIELDS
    + ["n_better", "n_worse", "n_ties", "p_value", "p_exact", "p_holm", "holm_m", "significant"]
)
HOLM_KEYS = ("contrast", "metric", "cut")
# The 2x2 tables in o9_2x2.md: paper 2's main budget and k = 10.
MAIN_METRIC = "recall_unique"
MAIN_DEPTHS = (("chars", 2500), ("k", 10))
READ_COLUMNS = tables.CONFIG_FIELDS + ["query_id", "doc_id"] + tables.METRIC_FIELDS


def formula(weights: Mapping[str, int]) -> str:
    out = ""
    for cell, w in weights.items():
        out += ("" if not out and w > 0 else " + " if w > 0 else " − ") + f"({cell})"
    return out


def split_retriever(name: str) -> tuple[str, str] | None:
    family, _, key = name.partition("_")
    return (family, key) if family in FAMILIES and key else None


def read_per_query(run_dir: Path, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Per-query rows of the dense and hybrid retrievers of one run, long format."""
    path = Path(run_dir) / tables.TABLES_DIR / "per_query.csv"
    parts = []
    for chunk in pd.read_csv(path, usecols=READ_COLUMNS, chunksize=chunksize):
        parts.append(chunk[chunk["retriever"].map(lambda r: split_retriever(r) is not None)])
        print(f"o9_tables: read {sum(len(p) for p in parts):,} rows of {path}", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows["rerank"] = rows["rerank"].astype(str) == "True"
    rows["family"] = rows["retriever"].map(lambda r: split_retriever(r)[0])
    rows["model"] = rows["retriever"].map(lambda r: split_retriever(r)[1])
    return rows


def wide_settings(rows: pd.DataFrame) -> dict[tuple, tuple[pd.DataFrame, np.ndarray]]:
    """Per setting (SETTING_FIELDS): queries x models, and the queries' documents."""
    long = rows.melt(
        id_vars=["dataset", "family", "chunking", "rerank", "cut", "depth", "query_id", "doc_id", "model"],
        value_vars=tables.METRIC_FIELDS,
        var_name="metric",
    )
    out = {}
    for key, part in long.groupby(SETTING_FIELDS, sort=False):
        wide = part.pivot_table(index=["query_id", "doc_id"], columns="model", values="value", sort=False)
        if wide.isna().any().any():
            raise ValueError(f"{key}: some model lacks queries")
        out[key] = (wide, wide.index.get_level_values("doc_id").to_numpy())
    return out


def cell_values(wide: pd.DataFrame, cells: Mapping[str, Sequence[str]]) -> dict[str, np.ndarray]:
    """Per cell present in ``wide``: queries x seeds."""
    out = {}
    for cell, models in cells.items():
        if all(m in wide.columns for m in models):
            out[cell] = wide[list(models)].to_numpy(dtype=float)
    return out


def combine(values: Mapping[str, np.ndarray], weights: Mapping[str, int]) -> tuple[np.ndarray, list[float]]:
    """Per-query value of a weighted sum of cells (each the mean of its seeds),
    and the mean of the sum for each seed position."""
    per_query = sum(w * values[c].mean(axis=1) for c, w in weights.items())
    n_seeds = max(values[c].shape[1] for c in weights)
    for c in weights:
        if values[c].shape[1] not in (1, n_seeds):
            raise ValueError(f"Cell ({c}) has {values[c].shape[1]} models, others {n_seeds}: cannot pair seeds")
    seeds = [
        float(sum(w * values[c][:, s if values[c].shape[1] > 1 else 0] for c, w in weights.items()).mean())
        for s in range(n_seeds)
    ]
    return per_query, seeds


class Tester:
    """One DocResampler per collection, built from the first setting's documents."""

    def __init__(self, n_boot: int, n_perm: int, seed: int):
        self.rng = np.random.default_rng(seed)
        self.n_boot, self.n_perm = n_boot, n_perm
        self.resamplers: dict[str, tuple[np.ndarray, stats.DocResampler]] = {}

    def resampler(self, dataset: str, doc_ids: np.ndarray) -> stats.DocResampler:
        if dataset not in self.resamplers:
            self.resamplers[dataset] = (doc_ids, stats.DocResampler(list(doc_ids), self.n_boot, self.n_perm, self.rng))
        known, r = self.resamplers[dataset]
        if not np.array_equal(known, doc_ids):
            raise ValueError(f"{dataset}: settings differ in their queries")
        return r

    def test(self, parts: Sequence[tuple[str, np.ndarray, np.ndarray]], with_p: bool) -> dict:
        """Mean over collections (equal weight) of the mean per-query value;
        ``parts`` are (dataset, per-query values, doc ids)."""
        n = len(parts)
        observed, boot, null = 0.0, 0.0, 0.0
        exact = n == 1
        for dataset, x, doc_ids in parts:
            r = self.resampler(dataset, doc_ids)
            exact = exact and r.exact_signs is not None
        for dataset, x, doc_ids in parts:
            r = self.resampler(dataset, doc_ids)
            sums = r.doc_sums(x)
            observed += x.mean() / n
            boot = boot + r.boot_means(sums) / n
            if with_p:
                null = null + r.flip_means(sums[:, None], exact)[:, 0] / n
        low, high = np.quantile(boot, [0.025, 0.975])
        out = {
            "n_queries": sum(len(x) for _, x, _ in parts),
            "n_docs": sum(self.resamplers[d][1].n_docs for d, _, _ in parts),
            "mean": float(observed),
            "ci_low": float(low),
            "ci_high": float(high),
        }
        if with_p:
            out["p_value"] = float(stats.p_values(np.array([observed]), null[:, None], exact)[0])
            out["p_exact"] = exact
            per_query = np.concatenate([x for _, x, _ in parts]) if n == 1 else None
            if per_query is not None:
                out.update(stats._counts(per_query))
        return out


def compute(
    rows: pd.DataFrame, cells: Mapping[str, Sequence[str]], n_boot: int, n_perm: int, seed: int
) -> tuple[list[dict], list[dict]]:
    tester = Tester(n_boot, n_perm, seed)
    settings = wide_settings(rows)
    datasets = list(dict.fromkeys(k[0] for k in settings))
    cell_rows, contrast_rows = [], []

    # setting without dataset -> per dataset: (cell values, doc ids)
    grouped: dict[tuple, dict[str, tuple[dict, np.ndarray]]] = {}
    for key, (wide, doc_ids) in settings.items():
        grouped.setdefault(key[1:], {})[key[0]] = (cell_values(wide, cells), doc_ids)

    for i, (rest, by_dataset) in enumerate(grouped.items()):
        targets = [(d, [d]) for d in by_dataset] + ([("pooled", list(by_dataset))] if len(by_dataset) > 1 else [])
        for label, members in targets:
            setting = dict(zip(SETTING_FIELDS, (label, *rest)))
            present = set.intersection(*(set(by_dataset[d][0]) for d in members))
            for cell in [c for c in cells if c in present]:
                parts = [(d, by_dataset[d][0][cell].mean(axis=1), by_dataset[d][1]) for d in members]
                seeds = [np.mean([by_dataset[d][0][cell][:, s].mean() for d in members])
                         for s in range(by_dataset[members[0]][0][cell].shape[1])]
                cell_rows.append({**setting, "cell": cell, "models": " ".join(cells[cell]),
                                  **tester.test(parts, with_p=False), **_seed_fields(seeds)})
            for name, weights in CONTRASTS.items():
                if not set(weights) <= present:
                    continue
                parts, seed_means = [], []
                for d in members:
                    per_query, seeds = combine(by_dataset[d][0], weights)
                    parts.append((d, per_query, by_dataset[d][1]))
                    seed_means.append(seeds)
                seeds = list(np.mean(seed_means, axis=0))
                contrast_rows.append({**setting, "contrast": name, "formula": formula(weights),
                                      **tester.test(parts, with_p=True), **_seed_fields(seeds)})
        print(f"o9_tables: setting {i + 1}/{len(grouped)} ({', '.join(datasets)}) {rest}", flush=True)
    _holm(contrast_rows)
    return cell_rows, contrast_rows


def _seed_fields(seeds: Sequence[float]) -> dict:
    return {"n_seeds": len(seeds), "seed_min": float(min(seeds)), "seed_max": float(max(seeds))}


def _holm(rows: list[dict]) -> None:
    families: dict[tuple, list[int]] = {}
    for i, row in enumerate(rows):
        families.setdefault(tuple(row[k] for k in HOLM_KEYS), []).append(i)
    for members in families.values():
        for i, p in zip(members, stats.holm([rows[i]["p_value"] for i in members])):
            rows[i]["p_holm"], rows[i]["holm_m"], rows[i]["significant"] = float(p), len(members), bool(p < stats.ALPHA)


# --- markdown ---------------------------------------------------------------


def _value(row: dict | None) -> str:
    if row is None:
        return "–"
    text = f"{row['mean']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
    if row["n_seeds"] > 1:
        text += f" ({row['seed_min']:.3f}–{row['seed_max']:.3f})"
    if row.get("significant"):
        text += "*"
    return text


def markdown(cell_rows: Sequence[dict], contrast_rows: Sequence[dict], cells: Sequence[str]) -> str:
    """One table per main depth: a row per collection, family and rerank; the
    cells and the contrasts as columns."""
    def index(rows, name_field):
        return {(r["dataset"], r["family"], r["rerank"], r["cut"], r["depth"], r["metric"], r[name_field]): r for r in rows}

    by_cell, by_contrast = index(cell_rows, "cell"), index(contrast_rows, "contrast")
    contrasts = [c for c in CONTRASTS if any(r["contrast"] == c for r in contrast_rows)]
    lines = [
        "# O9: Legal SBERT 2x2",
        "",
        f"{MAIN_METRIC}; mean [95% bootstrap interval over documents] (range of single-seed means);",
        "\\* = Holm-adjusted sign-flip p < 0.05. Trained cells: per-query mean over seeds.",
        "Contrasts: " + "; ".join(f"{c} = {formula(CONTRASTS[c])}" for c in contrasts) + ".",
    ]
    keys = list(dict.fromkeys((r["dataset"], r["family"], r["rerank"]) for r in cell_rows))
    for cut, depth in MAIN_DEPTHS:
        lines += ["", f"## {'B' if cut == 'chars' else 'k'} = {depth}", ""]
        header = ["collection", "retriever", "rerank"] + [f"({c})" for c in cells] + contrasts
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for dataset, family, rerank in keys:
            base = (dataset, family, rerank, cut, depth, MAIN_METRIC)
            values = [_value(by_cell.get(base + (c,))) for c in cells] + [_value(by_contrast.get(base + (c,))) for c in contrasts]
            lines.append("| " + " | ".join([dataset, family, "yes" if rerank else "no"] + values) + " |")
    return "\n".join(lines) + "\n"


# --- driver -----------------------------------------------------------------


def run_cells(run_dirs: Sequence[Path]) -> dict[str, list[str]]:
    cells = None
    for run_dir in run_dirs:
        found = runlog.read_run_config(run_dir)["config"].get("o9_cells")
        if not found:
            raise SystemExit(f"{run_dir}: run config has no o9_cells (configs/o9_eval.yaml)")
        if cells is not None and found != cells:
            raise SystemExit(f"{run_dir}: o9_cells differ from the other runs")
        cells = found
    return cells


def write(out: Path, cell_rows, contrast_rows, cells, settings: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (("o9_cells", CELL_FIELDS, cell_rows), ("o9_contrasts", CONTRAST_FIELDS, contrast_rows)):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (out / "o9_2x2.md").write_text(markdown(cell_rows, contrast_rows, list(cells)), encoding="utf-8")
    (out / "o9_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="One run per collection, e.g. runs/o9-eval-corpus runs/o9-eval-doc")
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=None, help="Default: the first run's seed")
    parser.add_argument("--out", type=Path, required=True, help="e.g. runs/o9-tables")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty; runs/ is never overwritten, pick another --out")
    cells = run_cells(args.run_dirs)
    seed = args.seed if args.seed is not None else runlog.read_run_config(args.run_dirs[0]).get("seed", 0)

    parts = [read_per_query(d) for d in args.run_dirs]
    for d, p in zip(args.run_dirs, parts):
        print(f"o9_tables: {d}: datasets {sorted(p['dataset'].unique())}", flush=True)
    seen = [ds for p in parts for ds in p["dataset"].unique()]
    if len(seen) != len(set(seen)):
        raise SystemExit("A collection appears in more than one run; give one run per collection")
    cell_rows, contrast_rows = compute(pd.concat(parts, ignore_index=True), cells, args.n_boot, args.n_perm, seed)
    settings = {
        "runs": [str(d) for d in args.run_dirs],
        "cells": cells,
        "contrasts": {k: formula(v) for k, v in CONTRASTS.items()},
        "n_boot": args.n_boot,
        "n_perm": args.n_perm,
        "seed": seed,
        "holm_families": list(HOLM_KEYS),
        "pooled": "mean of the collections with equal weight; collections resampled independently",
        "seeds": "trained cell = per-query mean over seeds; seed_min/max = range of single-seed means, paired by seed position",
    }
    write(args.out, cell_rows, contrast_rows, cells, settings)
    print(f"Wrote o9_cells.csv, o9_contrasts.csv, o9_2x2.md to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
