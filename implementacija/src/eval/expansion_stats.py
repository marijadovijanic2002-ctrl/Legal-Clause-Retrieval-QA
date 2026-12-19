"""Statistics for the A3 expansion (definitions and reference targets).

    python -m src.eval.expansion_stats runs/paper2-doc-fixed
    python -m src.eval.expansion_stats runs/paper2-corpus
    python -m src.eval.expansion_stats runs/paper2-doc-fixed --expansion-dir runs/paper2-doc-fixed/expansion-v2

Reads ``runs/<id>/expansion/per_query.csv`` (written by src.eval.expansion)
(or ``--expansion-dir``) and compares every expansion mode in it (defs,
refs, both; the excluding modes of the second run) with no expansion,
paired by query, in each setting (chunking, retriever, rerank, budget).
95% bootstrap interval over documents and a two-sided sign-flip test by
document, as in src.eval.stats; Holm over the settings of each mode and
metric. Writes ``effects.csv`` into the same folder.

For standalone CUAD it also writes ``category_effects.csv``: the same
comparison per clause category at one budget (default 2500), with Holm over
the categories of each (setting, mode, metric). It shows whether the gain
from definitions comes only from categories whose gold text is itself a
definition or a party name.

Run files are only read; the output files are new.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import expansion, stats

METRICS = ["recall_unique", "precision_unique"]
MODES = ["defs", "refs", "both"]  # the modes of the first run; any other mode in the file is compared too
SETTING = ["chunking", "retriever", "rerank", "budget"]
FIELDS = [
    "category", *SETTING, "mode", "metric", "n_queries", "base_mean", "mode_mean", "mean_diff", "ci_low", "ci_high",
    "n_better", "n_worse", "p_value", "p_holm", "significant",
]


def load(path: Path) -> pd.DataFrame:
    cols = ["dataset", *SETTING, "mode", "query_id", "doc_id", *METRICS]
    df = pd.read_csv(path, usecols=cols)
    df["rerank"] = df["rerank"].astype(str) == "True"
    return df


def compare(rows: pd.DataFrame, category: str, n_boot: int, n_perm: int, seed: int) -> list[dict]:
    """All (setting, mode, metric) comparisons with none inside ``rows``; one resampler per document set."""
    wide = rows.pivot_table(index=["query_id", "doc_id"], columns=[*SETTING, "mode"], values=METRICS).reset_index()
    resampler = stats.DocResampler(list(wide["doc_id"]), n_boot, n_perm, np.random.default_rng(seed))
    exact = resampler.exact_signs is not None
    settings = rows[SETTING].drop_duplicates().itertuples(index=False, name=None)
    present = set(rows["mode"])
    modes = [m for m in expansion.ALL_MODES if m != "none" and m in present]
    out = []
    for setting in sorted(settings):
        for mode in modes:
            for metric in METRICS:
                base_key, mode_key = (metric, *setting, "none"), (metric, *setting, mode)
                if base_key not in wide or mode_key not in wide:
                    continue
                base, var = wide[base_key].to_numpy(float), wide[mode_key].to_numpy(float)
                if np.isnan(base).any() or np.isnan(var).any():
                    raise ValueError(f"missing queries for {setting} {mode} {metric}")
                diff = var - base
                sums = resampler.doc_sums(diff)
                observed = diff.mean()
                boot = resampler.boot_means(sums)
                null = resampler.flip_means(sums, exact)
                out.append({
                    "category": category, **dict(zip(SETTING, setting)), "mode": mode, "metric": metric,
                    "n_queries": len(diff), "base_mean": float(base.mean()),
                    "mode_mean": float(var.mean()), "mean_diff": float(observed),
                    "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
                    "n_better": int((diff > stats.EPS).sum()), "n_worse": int((diff < -stats.EPS).sum()),
                    "p_value": float(stats.p_values(np.array([observed]), null[:, None], exact)[0]),
                })
    return out


def apply_holm(rows: list[dict], family_keys: list[str]) -> None:
    families: dict[tuple, list[int]] = {}
    for i, row in enumerate(rows):
        families.setdefault(tuple(row[k] for k in family_keys), []).append(i)
    for idx in families.values():
        for i, p in zip(idx, stats.holm([rows[i]["p_value"] for i in idx])):
            rows[i]["p_holm"] = float(p)
            rows[i]["significant"] = bool(p < stats.ALPHA)


def write(rows: list[dict], path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; not overwriting")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expansion-dir", type=Path, help="folder of per_query.csv (default: <run_dir>/expansion)")
    parser.add_argument("--category-budget", type=int, default=2500)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731

    started = time.time()
    out = args.expansion_dir or args.run_dir / "expansion"
    df = load(out / "per_query.csv")
    dataset = df["dataset"].iloc[0]
    log(f"expansion_stats: {len(df)} rows, dataset {dataset}, {df['query_id'].nunique()} queries")

    effects = compare(df, "", args.n_boot, args.n_perm, args.seed)
    apply_holm(effects, ["mode", "metric"])
    write(effects, out / "effects.csv")
    log(f"expansion_stats: wrote {len(effects)} effects ({time.time() - started:.0f} s)")

    if dataset == "cuad":
        sub = df[df["budget"] == args.category_budget].copy()
        sub["category"] = sub["query_id"].str.split("__", n=1).str[1]
        rows: list[dict] = []
        categories = sorted(sub["category"].unique())
        for i, cat in enumerate(categories, 1):
            rows += compare(sub[sub["category"] == cat], cat, args.n_boot, args.n_perm, args.seed + i)
            log(f"expansion_stats: category {i}/{len(categories)} {cat} ({time.time() - started:.0f} s)")
        apply_holm(rows, [*SETTING, "mode", "metric"])
        write(rows, out / "category_effects.csv")
        log(f"expansion_stats: wrote {len(rows)} category effects")
    log(f"expansion_stats: done ({time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
