"""Share of queries whose gold text is missed entirely (R_unique = 0).

    python -m src.eval.zero_coverage runs/paper2-corpus --dataset legalbenchrag \\
        --out runs/zero-coverage/legalbenchrag-corpus.csv

Reads ``tables/per_query.csv`` of a run and, per configuration (chunking,
retriever, rerank) and character budget, counts the queries with
R_unique = 0, i.e. no gold character among the passages that fit the budget.
Rows are given per source of the dataset and for the whole dataset
(``source = all``). Run files are only read; the output file is new.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.eval import tables

METRIC = "recall_unique"
COLUMNS = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "source", METRIC]
KEYS = ["dataset", "source", "chunking", "retriever", "rerank", "depth"]
FIELDS = KEYS + ["n_queries", "n_zero", "share_zero", "mean_" + METRIC]
EPS = 1e-12


def read_rows(path: Path, dataset: str, budgets: list[int], chunksize: int = 2_000_000) -> pd.DataFrame:
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize)):
        keep = (chunk["dataset"] == dataset) & (chunk["cut"] == "chars") & chunk["depth"].isin(budgets)
        parts.append(chunk[keep])
        print(f"zero_coverage: read {(i + 1) * chunksize:,} rows of {path.name}", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows["rerank"] = rows["rerank"].astype(str) == "True"
    return rows


def zero_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and budget, per source and over all sources."""
    rows = rows.assign(zero=rows[METRIC] <= EPS)
    both = pd.concat([rows, rows.assign(source="all")], ignore_index=True)
    out = (both.groupby(KEYS)
           .agg(n_queries=("query_id", "nunique"), n_zero=("zero", "sum"), **{"mean_" + METRIC: (METRIC, "mean")})
           .reset_index())
    if (both.groupby(KEYS)["query_id"].size().to_numpy() != out["n_queries"].to_numpy()).any():
        raise ValueError("a query occurs twice in one configuration")
    out["n_zero"] = out["n_zero"].astype(int)
    out["share_zero"] = out["n_zero"] / out["n_queries"]
    return out[FIELDS]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[500, 2500, 5000])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists; choose a new --out")
    rows = read_rows(args.run_dir / tables.TABLES_DIR / "per_query.csv", args.dataset, args.budgets)
    print(f"zero_coverage: {len(rows):,} rows of {args.dataset} at budgets {args.budgets}", flush=True)
    out = zero_shares(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"zero_coverage: wrote {len(out)} rows to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
