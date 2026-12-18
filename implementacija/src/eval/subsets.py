"""Results per LegalBench-RAG sub-collection (plan step O5, for paper 2).

Reads ``tables/per_query.csv`` of a run (it carries each query's ``source``)
and, per sub-collection, at one character budget:

- the mean R_unique of every configuration (``subsets_levels.csv``);
- paired comparisons with document-level statistics, as in ``stats``:
  every splitter minus fixed windows without reranking, and reranking on
  minus off for fixed windows and variant A (``subsets_comparisons.csv``).
  Intervals are bootstrap intervals over the sub-collection's documents,
  p-values come from the sign-flip test over the same documents, and Holm
  corrects within each kind of comparison over all sub-collections and
  retrievers.

    python -m src.eval.subsets runs/paper2-corpus --n-perm 100000 \\
        --out-dir runs/paper2-corpus/tables-perm100k

Nothing in the run is overwritten: the two files are new.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import runlog, stats, tables

DATASET = "legalbenchrag"
METRIC = "recall_unique"
BASELINE = "naive"
RERANK_CHUNKINGS = ("naive", "struct_a")
COLUMNS = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "source", "doc_id", METRIC]
LEVEL_FIELDS = ["source", "chunking", "retriever", "rerank", "n_queries", "n_docs", METRIC]
COMPARISON_FIELDS = ["family", "source", "retriever", "chunking", "baseline", "variant"] + stats.RESULT_FIELDS


def read_rows(path: Path, budget: int, chunksize: int = 2_000_000) -> pd.DataFrame:
    """The rows of one budget of LegalBench-RAG, read in chunks (the file is large)."""
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize)):
        keep = (chunk["dataset"] == DATASET) & (chunk["cut"] == "chars") & (chunk["depth"] == budget)
        parts.append(chunk[keep])
        print(f"subsets: read {(i + 1) * chunksize:,} rows of {path.name}", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows["rerank"] = rows["rerank"].astype(str) == "True"
    return rows


def comparisons(rows: pd.DataFrame) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    """(description, per-query differences, doc ids) per source, retriever and pair."""
    out = []
    for source, part in rows.groupby("source"):
        wide = part.pivot_table(index=["query_id", "doc_id"], columns=["chunking", "retriever", "rerank"], values=METRIC)
        if wide.isna().any().any():
            raise ValueError(f"{source}: some configuration lacks queries")
        doc_ids = wide.index.get_level_values("doc_id").to_numpy()
        chunkings = wide.columns.get_level_values("chunking").unique()
        for retriever in wide.columns.get_level_values("retriever").unique():
            for variant in [c for c in chunkings if c != BASELINE]:
                diff = wide[(variant, retriever, False)] - wide[(BASELINE, retriever, False)]
                out.append(({"family": "chunking", "source": source, "retriever": retriever, "chunking": "",
                             "baseline": BASELINE, "variant": variant}, diff.to_numpy(), doc_ids))
            for chunking in RERANK_CHUNKINGS:
                if (chunking, retriever, True) in wide:
                    diff = wide[(chunking, retriever, True)] - wide[(chunking, retriever, False)]
                    out.append(({"family": "rerank", "source": source, "retriever": retriever, "chunking": chunking,
                                 "baseline": False, "variant": True}, diff.to_numpy(), doc_ids))
    return out


def test(items, n_boot: int, n_perm: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    resamplers: dict[str, stats.DocResampler] = {}
    rows = []
    for i, (desc, diff, doc_ids) in enumerate(items):
        r = resamplers.get(desc["source"])
        if r is None:
            r = resamplers[desc["source"]] = stats.DocResampler(list(doc_ids), n_boot, n_perm, rng)
        exact = r.exact_signs is not None
        sums = r.doc_sums(diff)
        low, high = np.quantile(r.boot_means(sums), [0.025, 0.975])
        observed = diff.mean()
        p = stats.p_values(np.array([observed]), r.flip_means(sums[:, None], exact), exact)[0]
        rows.append({**desc, "n_queries": r.n_queries, "n_docs": r.n_docs, "mean_diff": float(observed),
                     "ci_low": float(low), "ci_high": float(high), **stats._counts(diff),
                     "p_value": float(p), "p_exact": exact})
        print(f"subsets: tested {i + 1}/{len(items)} {desc['source']} {desc['family']} {desc['retriever']}", flush=True)
    for family in {r["family"] for r in rows}:
        members = [r for r in rows if r["family"] == family]
        for r, p in zip(members, stats.holm([r["p_value"] for r in members])):
            r["p_holm"], r["holm_m"], r["significant"] = float(p), len(members), bool(p < stats.ALPHA)
    return rows


def levels(rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rows.groupby(["source", "chunking", "retriever", "rerank"])
        .agg(n_queries=("query_id", "nunique"), n_docs=("doc_id", "nunique"), **{METRIC: (METRIC, "mean")})
        .reset_index()[LEVEL_FIELDS]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=None, help="Default: the run's seed")
    parser.add_argument("--out-dir", type=Path, required=True, help="e.g. runs/<id>/tables-perm100k")
    args = parser.parse_args(argv)
    seed = args.seed if args.seed is not None else runlog.read_run_config(args.run_dir).get("seed", 0)

    rows = read_rows(args.run_dir / tables.TABLES_DIR / "per_query.csv", args.budget)
    print(f"subsets: {len(rows):,} rows at budget {args.budget}; sources {sorted(rows['source'].unique())}", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    levels(rows).to_csv(args.out_dir / "subsets_levels.csv", index=False)
    results = test(comparisons(rows), args.n_boot, args.n_perm, seed)
    with open(args.out_dir / "subsets_comparisons.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote subsets_levels.csv and subsets_comparisons.csv to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
