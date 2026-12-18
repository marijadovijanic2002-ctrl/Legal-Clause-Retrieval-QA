"""Results per CUAD clause category (plan step A2).

    python -m src.eval.cuad_categories runs/paper2-doc-fixed

Standalone CUAD has one query per contract and annotated clause category;
the category is the part of the query id after "__". Reads the run's
``tables/per_query.csv`` at one cut (default: budget B = 2500, as in paper
2) and writes to ``runs/<id>/cuad_categories/``:

- summary.csv: mean R_unique and precision without duplicates per category
  and configuration (chunking, retriever, rerank).
- effects.csv: per category, the effect of reranking (on minus off, for
  fixed windows and variant A) and of the splitter (RCTS and A minus fixed
  windows, without reranking), per retriever and metric. Paired by query;
  95% bootstrap interval over contracts; two-sided sign-flip test; Holm
  over the categories of each effect (same retriever, splitter and metric).
  ``few_queries`` marks categories with fewer than MIN_QUERIES queries,
  which are reported but not interpreted.

CUAD's main scope is the document (Odluke, 17. 12. 2026), so the default
run is paper2-doc-fixed. Run files are only read.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import stats

DATASET = "cuad"
OUT_DIR = "cuad_categories"
MIN_QUERIES = 5
METRICS = ["recall_unique", "precision_unique"]
RERANK_CHUNKINGS = ["naive", "struct_a"]
SPLITTER_VARIANTS = ["rcts", "struct_a"]
EFFECT_FIELDS = [
    "category", "effect", "retriever", "chunking", "baseline", "variant", "metric", "n_queries", "few_queries",
    "baseline_mean", "variant_mean", "mean_diff", "ci_low", "ci_high", "n_better", "n_worse", "p_value", "p_holm",
    "significant",
]


def category(query_id: str) -> str:
    return query_id.split("__", 1)[1]


def load(run_dir: Path, cut: str, depth: int) -> pd.DataFrame:
    cols = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "doc_id", *METRICS]
    parts = []
    for chunk in pd.read_csv(run_dir / "tables" / "per_query.csv", usecols=cols, chunksize=2_000_000):
        parts.append(chunk[(chunk["dataset"] == DATASET) & (chunk["cut"] == cut) & (chunk["depth"] == depth)])
    df = pd.concat(parts, ignore_index=True)
    df["rerank"] = df["rerank"].astype(str) == "True"
    df["category"] = df["query_id"].map(category)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["category", "chunking", "retriever", "rerank"])
        .agg(n_queries=("query_id", "size"), **{m: (m, "mean") for m in METRICS})
        .reset_index()
    )


def effect_pairs(retrievers: list[str]) -> list[dict]:
    """Each effect: its name and the two (chunking, rerank) settings it compares, per retriever."""
    pairs = []
    for retriever in retrievers:
        for chunking in RERANK_CHUNKINGS:
            pairs.append({"effect": "rerank", "retriever": retriever, "chunking": chunking,
                          "baseline": (chunking, False), "variant": (chunking, True)})
        for variant in SPLITTER_VARIANTS:
            pairs.append({"effect": "splitter", "retriever": retriever, "chunking": "",
                          "baseline": ("naive", False), "variant": (variant, False)})
    return pairs


def category_effects(cat: str, rows: pd.DataFrame, pairs: list[dict], n_boot: int, n_perm: int, seed: int) -> list[dict]:
    wide = rows.pivot_table(index=["query_id", "doc_id"], columns=["chunking", "retriever", "rerank"], values=METRICS)
    wide = wide.reset_index()
    resampler = stats.DocResampler(list(wide["doc_id"]), n_boot, n_perm, np.random.default_rng(seed))
    exact = resampler.exact_signs is not None
    out = []
    for pair in pairs:
        for metric in METRICS:
            base_key = (metric, pair["baseline"][0], pair["retriever"], pair["baseline"][1])
            var_key = (metric, pair["variant"][0], pair["retriever"], pair["variant"][1])
            if base_key not in wide or var_key not in wide:
                continue
            base, var = wide[base_key].to_numpy(float), wide[var_key].to_numpy(float)
            diff = var - base
            sums = resampler.doc_sums(diff)
            boot = resampler.boot_means(sums)
            null = resampler.flip_means(sums, exact)
            observed = diff.mean()
            out.append({
                "category": cat, "effect": pair["effect"], "retriever": pair["retriever"], "chunking": pair["chunking"],
                "baseline": "/".join(map(str, pair["baseline"])), "variant": "/".join(map(str, pair["variant"])),
                "metric": metric, "n_queries": len(diff), "few_queries": len(diff) < MIN_QUERIES,
                "baseline_mean": base.mean(), "variant_mean": var.mean(), "mean_diff": observed,
                "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
                "n_better": int((diff > stats.EPS).sum()), "n_worse": int((diff < -stats.EPS).sum()),
                "p_value": float(stats.p_values(np.array([observed]), null[:, None], exact)[0]),
            })
    return out


def apply_holm(effects: list[dict]) -> None:
    """Holm over the categories of each effect (same effect, retriever, splitter, variant, metric)."""
    families: dict[tuple, list[int]] = {}
    for i, row in enumerate(effects):
        families.setdefault((row["effect"], row["retriever"], row["chunking"], row["variant"], row["metric"]), []).append(i)
    for idx in families.values():
        for i, p in zip(idx, stats.holm([effects[i]["p_value"] for i in idx])):
            effects[i]["p_holm"] = float(p)
            effects[i]["significant"] = bool(p < stats.ALPHA)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--cut", default="chars", choices=["k", "chars"])
    parser.add_argument("--depth", type=int, default=2500)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731

    started = time.time()
    df = load(args.run_dir, args.cut, args.depth)
    log(f"cuad_categories: {len(df)} rows, {df['category'].nunique()} categories, cut {args.cut} {args.depth}")
    out = args.run_dir / OUT_DIR
    out.mkdir(exist_ok=True)
    summary(df).to_csv(out / "summary.csv", index=False)

    pairs = effect_pairs(sorted(df["retriever"].unique()))
    effects: list[dict] = []
    categories = sorted(df["category"].unique())
    for i, cat in enumerate(categories, 1):
        effects += category_effects(cat, df[df["category"] == cat], pairs, args.n_boot, args.n_perm, args.seed + i)
        log(f"cuad_categories: {i}/{len(categories)} {cat} ({time.time() - started:.0f} s)")
    apply_holm(effects)
    with open(out / "effects.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EFFECT_FIELDS)
        writer.writeheader()
        writer.writerows(effects)
    log(f"cuad_categories: wrote {len(effects)} effects to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
