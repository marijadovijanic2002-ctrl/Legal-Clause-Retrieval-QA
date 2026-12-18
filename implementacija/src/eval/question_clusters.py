"""Sensitivity of the main comparisons to repeated question texts.

    python -m src.eval.question_clusters --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \\
        --n-perm 100000 --out runs/question-clusters

The main statistics (``stats``) resample documents: all queries of a document
move together. Queries that share a question text across documents are not
independent either: standalone CUAD asks one question per clause category
(41 texts), and every LegalBench-RAG question is "Consider <document>; <question>",
where the part after the document reference repeats across documents of a
source (ContractNLI: the 17 hypotheses; the CUAD part, MAUD and PrivacyQA:
their own lists). A *question cluster* is that part of the question (for
LegalBench-RAG, together with its source); for standalone CUAD it is the
whole question.

For the main comparisons at one character budget (R_unique, B = 2500; each
dataset from its main scope, LegalBench-RAG corpus and CUAD document):

- splitter: A minus fixed windows, per retriever, without and with reranking;
- reranking: on minus off, per retriever, for fixed windows and A;

three resampling schemes are compared, all paired by query:

- ``doc``: bootstrap and sign-flip test over documents (as ``stats``; own
  draws, so values differ from the main tables only by Monte Carlo error);
- ``question``: the same over question clusters (all queries with one
  question text move together, and flip sign together);
- ``twoway``: crossed bootstrap over documents and question clusters
  (Owen's pigeonhole bootstrap): each draw resamples documents and question
  clusters independently with replacement, and a query weighs the product of
  its document's and its cluster's counts. It accounts for both sources of
  dependence and is slightly conservative. There is no matching permutation
  test, so its p-value is the two-sided bootstrap percentile p-value
  (twice the smaller share of draws on either side of zero).

Holm corrects within each kind of comparison (splitter, rerank) and scheme
over both datasets, the retrievers and the other factor (20 tests); a
comparison is significant in a scheme when its Holm-adjusted p is below
0.05 (for ``twoway``, the bootstrap p). The main tables' result for the same
comparison (``<run>/<stats-dir>/stats_comparisons.csv``, Holm over 600 or 150
tests) is joined as ``main_*``.

Writes ``comparisons.csv`` (one row per comparison, columns per scheme) and
``clusters.csv`` (queries per question cluster) to --out, which must be new.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import stats, tables

METRIC = "recall_unique"
MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
CHUNKINGS = ("naive", "struct_a")
COLUMNS = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "source", "doc_id", METRIC]
SCHEMES = ("doc", "question", "twoway")
BATCH = 500  # bootstrap draws per block of the two-way bootstrap
PREFIX = re.compile(r"^Consider\b.*?;\s*", flags=re.S)


def question_key(question: str, source: str) -> str:
    """The question cluster: the question without its document reference."""
    if source.startswith("legalbenchrag"):
        return f"{source}|{PREFIX.sub('', question, count=1).strip()}"
    return f"{source}|{question.strip()}"


def read_questions(gold_path: Path, dataset: str) -> dict[str, str]:
    """query_id -> question cluster, for one dataset of a run's gold file."""
    out = {}
    with open(gold_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["dataset"] == dataset:
                    out[r["query_id"]] = question_key(r["question"], r["source"])
    return out


def read_rows(path: Path, dataset: str, budget: int, chunksize: int = 2_000_000) -> pd.DataFrame:
    parts = []
    for i, chunk in enumerate(pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize)):
        keep = ((chunk["dataset"] == dataset) & (chunk["cut"] == "chars") & (chunk["depth"] == budget)
                & chunk["chunking"].isin(CHUNKINGS))
        parts.append(chunk[keep])
        print(f"question_clusters: read {(i + 1) * chunksize:,} rows of {path}", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    rows["rerank"] = rows["rerank"].astype(str) == "True"
    return rows


def comparisons(rows: pd.DataFrame) -> tuple[list[dict], np.ndarray, pd.DataFrame]:
    """Descriptions, per-query differences (n_queries x n_comparisons) and the
    query index (query_id, doc_id, cluster) of one dataset."""
    wide = rows.pivot_table(index=["query_id", "doc_id", "cluster"], columns=["chunking", "retriever", "rerank"],
                            values=METRIC)
    if wide.isna().any().any():
        raise ValueError("some configuration lacks queries")
    descs, diffs = [], []
    for retriever in sorted(wide.columns.get_level_values("retriever").unique()):
        for rerank in (False, True):
            descs.append({"family": "chunking", "retriever": retriever, "chunking": "", "rerank": rerank,
                          "baseline": "naive", "variant": "struct_a"})
            diffs.append(wide[("struct_a", retriever, rerank)] - wide[("naive", retriever, rerank)])
        for chunking in CHUNKINGS:
            descs.append({"family": "rerank", "retriever": retriever, "chunking": chunking, "rerank": "",
                          "baseline": False, "variant": True})
            diffs.append(wide[(chunking, retriever, True)] - wide[(chunking, retriever, False)])
    return descs, np.column_stack([d.to_numpy() for d in diffs]), wide.index.to_frame(index=False)


def bootstrap_p(draws: np.ndarray) -> np.ndarray:
    """Two-sided percentile p-value of zero, per column of the bootstrap draws."""
    n = draws.shape[0]
    below = ((draws <= 0).sum(axis=0) + 1) / (n + 1)
    above = ((draws >= 0).sum(axis=0) + 1) / (n + 1)
    return np.minimum(1.0, 2 * np.minimum(below, above))


def twoway_draws(doc_index: np.ndarray, cluster_index: np.ndarray, x: np.ndarray, n_boot: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Pigeonhole bootstrap: weighted means of the columns of x, (n_boot, m)."""
    n_docs, n_clusters = doc_index.max() + 1, cluster_index.max() + 1
    out = np.empty((n_boot, x.shape[1]))
    for start in range(0, n_boot, BATCH):
        b = min(BATCH, n_boot - start)
        wd = rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=b).astype(float)
        wq = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=b).astype(float)
        w = wd[:, doc_index] * wq[:, cluster_index]  # (b, n_queries)
        total = w.sum(axis=1)
        total = np.where(total == 0, np.nan, total)  # no drawn document meets a drawn cluster: draw dropped
        out[start:start + b] = (w @ x) / total[:, None]
    return out[~np.isnan(out).any(axis=1)]


def resampler_results(ids: np.ndarray, x: np.ndarray, n_boot: int, n_perm: int,
                      rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Bootstrap interval, bootstrap p and sign-flip p over the clusters in ids."""
    r = stats.DocResampler(list(ids), n_boot, n_perm, rng)
    exact = r.exact_signs is not None
    sums = r.doc_sums(x)
    draws = r.boot_means(sums)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    p_flip = stats.p_values(x.mean(axis=0), r.flip_means(sums, exact), exact)
    return {"n": r.n_docs, "ci_low": low, "ci_high": high, "p_boot": bootstrap_p(draws), "p_flip": p_flip}


def analyse(rows: pd.DataFrame, n_boot: int, n_perm: int, rng: np.random.Generator) -> list[dict]:
    """All comparisons of one dataset under the three schemes (rows carry ``cluster``)."""
    descs, x, index = comparisons(rows)
    doc_codes = pd.factorize(index["doc_id"])[0]
    cluster_codes = pd.factorize(index["cluster"])[0]
    res = {"doc": resampler_results(index["doc_id"].to_numpy(), x, n_boot, n_perm, rng),
           "question": resampler_results(index["cluster"].to_numpy(), x, n_boot, n_perm, rng)}
    draws = twoway_draws(doc_codes, cluster_codes, x, n_boot, rng)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    res["twoway"] = {"ci_low": low, "ci_high": high, "p_boot": bootstrap_p(draws), "n_draws": len(draws)}
    out = []
    for j, desc in enumerate(descs):
        d = x[:, j]
        row = {**desc, "n_queries": len(d), "n_docs": res["doc"]["n"], "n_questions": res["question"]["n"],
               "mean_diff": float(d.mean()), **stats._counts(d)}
        for scheme in SCHEMES:
            for field in ("ci_low", "ci_high", "p_boot"):
                row[f"{scheme}_{field}"] = float(res[scheme][field][j])
            row[f"{scheme}_p"] = float(res[scheme]["p_flip"][j]) if scheme != "twoway" else row[f"{scheme}_p_boot"]
        out.append(row)
    return out


def apply_holm(rows: list[dict]) -> None:
    for family in {r["family"] for r in rows}:
        members = [r for r in rows if r["family"] == family]
        for scheme in SCHEMES:
            adjusted = stats.holm([r[f"{scheme}_p"] for r in members])
            for r, p in zip(members, adjusted):
                r[f"{scheme}_p_holm"] = float(p)
                r[f"{scheme}_significant"] = bool(p < stats.ALPHA)
                r[f"{scheme}_excludes_zero"] = bool(r[f"{scheme}_ci_low"] > 0 or r[f"{scheme}_ci_high"] < 0)


def join_main(rows: list[dict], main: pd.DataFrame, budget: int) -> None:
    """The main tables' interval and Holm significance for the same comparison."""
    m = main[(main["metric"] == METRIC) & (main["cut"] == "chars") & (main["depth"] == budget)]
    for r in rows:
        sel = m[(m["family"] == r["family"]) & (m["dataset"] == r["dataset"]) & (m["retriever"] == r["retriever"])]
        if r["family"] == "chunking":
            sel = sel[(sel["baseline"] == "naive") & (sel["variant"] == "struct_a")
                      & (sel["rerank"].astype(str) == str(r["rerank"]))]
        else:
            sel = sel[sel["chunking"] == r["chunking"]]
        if len(sel) != 1:
            raise ValueError(f"main stats: {len(sel)} rows for {r}")
        s = sel.iloc[0]
        if abs(float(s["mean_diff"]) - r["mean_diff"]) > 1e-9:
            raise ValueError(f"main stats disagree on the mean difference for {r}")
        r.update({"main_ci_low": float(s["ci_low"]), "main_ci_high": float(s["ci_high"]),
                  "main_p_holm": float(s["p_holm"]), "main_significant": str(s["significant"]) == "True"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stats-dir", default="tables-perm100k")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} exists and is not empty; choose a new --out")
    runs = {"corpus": args.corpus, "document": args.doc}
    rng = np.random.default_rng(args.seed)
    results, clusters = [], []
    for dataset, scope in MAIN_SCOPE.items():
        run = runs[scope]
        questions = read_questions(run / "gold.jsonl", dataset)
        rows = read_rows(run / tables.TABLES_DIR / "per_query.csv", dataset, args.budget)
        rows["cluster"] = rows["query_id"].map(questions)
        if rows["cluster"].isna().any():
            raise ValueError(f"{dataset}: queries without a question in gold.jsonl")
        sizes = rows.drop_duplicates("query_id").groupby(["source", "cluster"]).size().rename("n_queries").reset_index()
        clusters.append(sizes.assign(dataset=dataset))
        print(f"question_clusters: {dataset} ({scope}): {rows['query_id'].nunique():,} queries, "
              f"{rows['doc_id'].nunique()} documents, {len(sizes)} question clusters", flush=True)
        part = analyse(rows, args.n_boot, args.n_perm, rng)
        for r in part:
            r["dataset"], r["scope"] = dataset, scope
        join_main(part, pd.read_csv(run / args.stats_dir / "stats_comparisons.csv"), args.budget)
        results += part
        print(f"question_clusters: {dataset}: {len(part)} comparisons done", flush=True)
    apply_holm(results)
    args.out.mkdir(parents=True, exist_ok=True)
    front = ["dataset", "scope", "family", "retriever", "chunking", "rerank", "baseline", "variant"]
    df = pd.DataFrame(results)
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(args.out / "comparisons.csv", index=False)
    pd.concat(clusters, ignore_index=True).to_csv(args.out / "clusters.csv", index=False)
    for r in results:
        flags = " ".join(f"{s}={'sig' if r[f'{s}_significant'] else 'ns'}" for s in ("main",) + SCHEMES)
        print(f"question_clusters: {r['dataset']} {r['family']} {r['retriever']} {r['chunking'] or r['rerank']}: "
              f"{r['mean_diff']:+.4f} {flags}", flush=True)
    print(f"question_clusters: wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
