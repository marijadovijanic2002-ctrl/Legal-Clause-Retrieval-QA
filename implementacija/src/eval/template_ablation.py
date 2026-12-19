"""Per-source effects of a query-template ablation (O11 on LegalBench-RAG).

Reads ``tables/per_query.csv`` of a ``rerank_compare`` run whose rescored
state reads a rewritten question (``run_config.json``: ``query_rewrite`` and
``label``, e.g. ``lbr_core`` and ``msmarco_core``), and at one character
budget, per source (sub-collection), splitter and retriever:

- the mean R_unique of the three rerank states (``template_levels.csv``);
- three paired comparisons (``template_comparisons.csv``), with the
  document-level statistics of ``subsets``: bootstrap intervals and the
  sign-flip test over the source's documents, Holm within each comparison
  over all sources, splitters and retrievers:
  ``rewrite-orig`` (rerank with the rewritten question minus rerank with
  the original), ``orig-none`` (rerank with the original minus first stage)
  and ``rewrite-none``.

    python -m src.eval.template_ablation runs/o11-lbr-template-ablation-doc --n-perm 100000

The whole-collection statistics are ``rerank_compare``'s own
(``tables/stats_comparisons.csv``). The two files are new; existing ones
are not overwritten.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import runlog, stats, subsets, tables

METRIC = subsets.METRIC
NONE, ORIGINAL = "none", "msmarco"
COLUMNS = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "source", "doc_id", METRIC]
LEVEL_FIELDS = ["source", "chunking", "retriever", "rerank", "n_queries", "n_docs", METRIC]
LEVELS_FILE = "template_levels.csv"
COMPARISONS_FILE = "template_comparisons.csv"


def pairs(label: str) -> list[tuple[str, str, str]]:
    """(family, baseline, variant) of the three comparisons."""
    return [("rewrite-orig", ORIGINAL, label), ("orig-none", NONE, ORIGINAL), ("rewrite-none", NONE, label)]


def read_rows(path: Path, dataset: str, budget: int, chunksize: int = 2_000_000) -> pd.DataFrame:
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize, dtype={"rerank": str})):
        keep = (chunk["dataset"] == dataset) & (chunk["cut"] == "chars") & (chunk["depth"] == budget)
        parts.append(chunk[keep])
        print(f"template_ablation: read {(i + 1) * chunksize:,} rows of {path.name}", flush=True)
    return pd.concat(parts, ignore_index=True)


def comparisons(rows: pd.DataFrame, label: str) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """(description, per-query differences, doc ids) per source, setting and comparison."""
    out = []
    for source, part in rows.groupby("source"):
        wide = part.pivot_table(index=["query_id", "doc_id"], columns=["chunking", "retriever", "rerank"], values=METRIC)
        if wide.isna().any().any():
            raise ValueError(f"{source}: some configuration lacks queries")
        doc_ids = wide.index.get_level_values("doc_id").to_numpy()
        settings = sorted({(c, r) for c, r, _ in wide.columns})
        for chunking, retriever in settings:
            for family, base, variant in pairs(label):
                if (chunking, retriever, base) not in wide or (chunking, retriever, variant) not in wide:
                    raise ValueError(f"{source} {chunking} {retriever}: missing rerank state {base} or {variant}")
                diff = wide[(chunking, retriever, variant)] - wide[(chunking, retriever, base)]
                desc = {"family": family, "source": source, "retriever": retriever, "chunking": chunking,
                        "baseline": base, "variant": variant}
                out.append((desc, diff.to_numpy(), doc_ids))
    return out


def levels(rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rows.groupby(["source", "chunking", "retriever", "rerank"])
        .agg(n_queries=("query_id", "nunique"), n_docs=("doc_id", "nunique"), **{METRIC: (METRIC, "mean")})
        .reset_index()[LEVEL_FIELDS]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="A rerank_compare run with a rewritten question")
    parser.add_argument("--dataset", default="legalbenchrag")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: <run_dir>/tables")
    args = parser.parse_args(argv)
    config = runlog.read_run_config(args.run_dir)
    if config.get("query_rewrite", "none") == "none":
        raise SystemExit(f"{args.run_dir} has no rewritten question (query_rewrite)")
    label = config["label"]
    out_dir = args.out_dir or args.run_dir / tables.TABLES_DIR
    targets = [out_dir / LEVELS_FILE, out_dir / COMPARISONS_FILE]
    if any(p.exists() for p in targets):
        raise SystemExit(f"{out_dir} already has {LEVELS_FILE} or {COMPARISONS_FILE}; not overwritten")

    rows = read_rows(args.run_dir / tables.TABLES_DIR / "per_query.csv", args.dataset, args.budget)
    print(f"template_ablation: {config['query_rewrite']} as {label}; {len(rows):,} rows at budget {args.budget}; "
          f"sources {sorted(rows['source'].unique())}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels(rows).to_csv(targets[0], index=False)
    results = subsets.test(comparisons(rows, label), args.n_boot, args.n_perm, args.seed)
    with open(targets[1], "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=subsets.COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    for family in [f for f, _, _ in pairs(label)]:
        members = [r for r in results if r["family"] == family]
        print(f"\n{family} (R_unique, B={args.budget}): significant {sum(r['significant'] for r in members)}"
              f"/{len(members)}, positive {sum(r['mean_diff'] > 0 for r in members)}", flush=True)
        for r in members:
            print(f"  {r['source']:<28} {r['chunking']:<9} {r['retriever']:<17} {r['mean_diff']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] n_docs={r['n_docs']} sig={r['significant']}", flush=True)
    print(f"Wrote {LEVELS_FILE} and {COMPARISONS_FILE} to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
