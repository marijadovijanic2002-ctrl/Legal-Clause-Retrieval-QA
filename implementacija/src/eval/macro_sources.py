"""Macro average over the LegalBench-RAG sources (plan step O5, step 3).

The main results average R_unique over all LegalBench-RAG queries, so each
source counts by its number of queries (the CUAD part holds most of them).
This module puts next to that query-weighted mean the macro mean: the mean
of the four per-source means (ContractNLI, CUAD part, MAUD, PrivacyQA),
each source with weight 1/4.

Reads ``tables/per_query.csv`` of a run (column ``source``) at the given
character budgets and writes to ``--out``:

- ``levels.csv``: per budget and configuration, the query-weighted mean,
  the macro mean, the mean of every source and the rank of the
  configuration under both averages;
- ``comparisons.csv``: per budget, every splitter minus fixed windows
  without reranking, and reranking on minus off for every splitter, per
  retriever; the difference under both averages with a stratified document
  bootstrap interval (documents drawn with replacement within each source,
  each bringing all of its queries) and a document-level sign-flip p-value
  (all queries of a document flip together). Holm corrects within each
  kind of comparison and budget, separately for each average.

The query-weighted mean of a configuration equals the mean in the run's
``summary.csv``; the per-source means equal ``subsets_levels.csv``.

    python -m src.eval.macro_sources runs/paper2-corpus --out runs/macro-sources

Log: runs/macro-sources.log (pass --log).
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
BUDGETS = (500, 2500, 5000)
COLUMNS = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "source", "doc_id", METRIC]
AVERAGES = ("weighted", "macro")
COMPARISON_FIELDS = ["budget", "family", "retriever", "chunking", "baseline", "variant", "n_queries", "n_docs",
                     "n_sources"] + [f"{a}_{f}" for a in AVERAGES for f in
                                     ("diff", "ci_low", "ci_high", "p_value", "p_holm", "significant")]


def read_rows(path: Path, budgets, log=print, chunksize: int = 2_000_000) -> pd.DataFrame:
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize)):
        keep = (chunk["dataset"] == DATASET) & (chunk["cut"] == "chars") & (chunk["depth"].isin(list(budgets)))
        parts.append(chunk[keep])
        log(f"macro_sources: read {(i + 1) * chunksize:,} rows of {path.name}")
    rows = pd.concat(parts, ignore_index=True)
    rows["rerank"] = rows["rerank"].astype(str) == "True"
    return rows


def wide_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Queries (index: source, doc_id, query_id) x configurations (chunking, retriever, rerank)."""
    wide = rows.pivot_table(index=["source", "doc_id", "query_id"], columns=["chunking", "retriever", "rerank"],
                            values=METRIC)
    if wide.isna().any().any():
        raise ValueError("some configuration lacks queries")
    return wide.sort_index()


def averages(values: np.ndarray, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Query-weighted and macro mean over the rows of ``values`` (n_queries x m)."""
    weighted = values.mean(axis=0)
    macro = np.mean([values[sources == s].mean(axis=0) for s in np.unique(sources)], axis=0)
    return weighted, macro


def levels(wide: pd.DataFrame, budget: int) -> pd.DataFrame:
    sources = wide.index.get_level_values("source").to_numpy()
    values = wide.to_numpy()
    weighted, macro = averages(values, sources)
    out = pd.DataFrame(list(wide.columns), columns=["chunking", "retriever", "rerank"])
    out.insert(0, "budget", budget)
    out["weighted"], out["macro"] = weighted, macro
    for s in np.unique(sources):
        out[s] = values[sources == s].mean(axis=0)
    out["rank_weighted"] = out["weighted"].rank(ascending=False, method="min").astype(int)
    out["rank_macro"] = out["macro"].rank(ascending=False, method="min").astype(int)
    return out


def comparisons(wide: pd.DataFrame) -> tuple[list[dict], np.ndarray]:
    """Descriptions and per-query differences (n_queries x m)."""
    cols = set(wide.columns)
    chunkings = list(dict.fromkeys(wide.columns.get_level_values("chunking")))
    retrievers = list(dict.fromkeys(wide.columns.get_level_values("retriever")))
    descs, diffs = [], []
    for retriever in retrievers:
        for variant in chunkings:
            if variant != BASELINE and (variant, retriever, False) in cols:
                descs.append({"family": "chunking", "retriever": retriever, "chunking": "",
                              "baseline": BASELINE, "variant": variant})
                diffs.append(wide[(variant, retriever, False)] - wide[(BASELINE, retriever, False)])
        for chunking in chunkings:
            if (chunking, retriever, True) in cols and (chunking, retriever, False) in cols:
                descs.append({"family": "rerank", "retriever": retriever, "chunking": chunking,
                              "baseline": False, "variant": True})
                diffs.append(wide[(chunking, retriever, True)] - wide[(chunking, retriever, False)])
    return descs, np.column_stack([d.to_numpy() for d in diffs])


class StratifiedResampler:
    """Document bootstrap within each source and document sign flips, for both averages.

    The order of the documents is that of ``doc_ids``; ``sources`` gives the source of every query."""

    def __init__(self, sources: np.ndarray, doc_ids: np.ndarray, n_boot: int, n_perm: int, rng: np.random.Generator):
        keys = list(dict.fromkeys(zip(sources, doc_ids)))
        index = {k: i for i, k in enumerate(keys)}
        self.doc_index = np.array([index[k] for k in zip(sources, doc_ids)])
        self.n_docs = len(keys)
        self.n_queries = len(doc_ids)
        doc_source = np.array([k[0] for k in keys])
        self.sources = list(dict.fromkeys(doc_source))
        self.per_doc = np.bincount(self.doc_index, minlength=self.n_docs).astype(float)
        self.members = {s: np.flatnonzero(doc_source == s) for s in self.sources}
        self.boot = {s: rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=n_boot).astype(float)
                     for s, m in self.members.items()}
        self.signs = rng.choice([-1.0, 1.0], size=(n_perm, self.n_docs))
        # Weight of a document sum in each average.
        self.w_weighted = np.full(self.n_docs, 1 / self.n_queries)
        self.w_macro = np.zeros(self.n_docs)
        for s, m in self.members.items():
            self.w_macro[m] = 1 / (len(self.sources) * self.per_doc[m].sum())

    def doc_sums(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_docs,) + x.shape[1:])
        np.add.at(out, self.doc_index, x)
        return out

    def boot_means(self, sums: np.ndarray) -> dict[str, np.ndarray]:
        """n_boot x m bootstrap means under both averages."""
        per_source, totals, counts = [], 0.0, 0.0
        for s, m in self.members.items():
            w = self.boot[s]
            num, den = w @ sums[m], w @ self.per_doc[m]
            per_source.append(num / den[:, None])
            totals, counts = totals + num, counts + den
        return {"weighted": totals / counts[:, None], "macro": np.mean(per_source, axis=0)}

    def flip_means(self, sums: np.ndarray, average: str) -> np.ndarray:
        w = self.w_weighted if average == "weighted" else self.w_macro
        return self.signs @ (sums * w[:, None])


def test(wide: pd.DataFrame, budget: int, n_boot: int, n_perm: int, rng: np.random.Generator, log=print) -> list[dict]:
    descs, diffs = comparisons(wide)
    sources = wide.index.get_level_values("source").to_numpy()
    doc_ids = wide.index.get_level_values("doc_id").to_numpy()
    r = StratifiedResampler(sources, doc_ids, n_boot, n_perm, rng)
    sums = r.doc_sums(diffs)
    boot = r.boot_means(sums)
    observed = dict(zip(AVERAGES, averages(diffs, sources)))
    rows = [{"budget": budget, **d, "n_queries": r.n_queries, "n_docs": r.n_docs, "n_sources": len(r.sources)}
            for d in descs]
    for a in AVERAGES:
        low, high = np.quantile(boot[a], [0.025, 0.975], axis=0)
        p = stats.p_values(observed[a], r.flip_means(sums, a), exact=False)
        for i, row in enumerate(rows):
            row.update({f"{a}_diff": float(observed[a][i]), f"{a}_ci_low": float(low[i]),
                        f"{a}_ci_high": float(high[i]), f"{a}_p_value": float(p[i])})
        for family in {row["family"] for row in rows}:
            members = [row for row in rows if row["family"] == family]
            for row, ph in zip(members, stats.holm([m[f"{a}_p_value"] for m in members])):
                row[f"{a}_p_holm"], row[f"{a}_significant"] = float(ph), bool(ph < stats.ALPHA)
        log(f"macro_sources: B={budget}: {len(rows)} comparisons tested ({a})")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=list(BUDGETS))
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=None, help="Default: the run's seed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=None, help="Also append the progress to this file")
    args = parser.parse_args(argv)

    log_file = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(msg: str) -> None:
        print(msg, flush=True)
        if log_file:
            log_file.write(msg + "\n")
            log_file.flush()

    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} exists and is not empty")
    seed = args.seed if args.seed is not None else runlog.read_run_config(args.run_dir).get("seed", 0)
    log(f"macro_sources: {args.run_dir}, budgets {args.budgets}, n_boot {args.n_boot}, n_perm {args.n_perm}, seed {seed}")
    rows = read_rows(args.run_dir / tables.TABLES_DIR / "per_query.csv", args.budgets, log)
    rng = np.random.default_rng(seed)
    all_levels, all_comp = [], []
    for budget in args.budgets:
        wide = wide_table(rows[rows["depth"] == budget])
        log(f"macro_sources: B={budget}: {wide.shape[0]:,} queries x {wide.shape[1]} configurations")
        all_levels.append(levels(wide, budget))
        all_comp.extend(test(wide, budget, args.n_boot, args.n_perm, rng, log))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.concat(all_levels, ignore_index=True).to_csv(args.out / "levels.csv", index=False)
    with open(args.out / "comparisons.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(all_comp)
    log(f"macro_sources: wrote levels.csv and comparisons.csv to {args.out}")
    if log_file:
        log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
