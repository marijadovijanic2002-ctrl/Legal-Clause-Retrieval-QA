"""The O9 2x2 contrasts when question texts are resampled as well as documents.

    python -m src.eval.o9_question_clusters runs/o9-eval-corpus runs/o9-eval-doc \\
        --train-pairs data/processed/legal_sbert/split/train.jsonl --o9-tables runs/o9-tables \\
        --n-perm 100000 --out runs/o9-question-clusters

The trained encoders of O9 never saw a held-out document, but they did see the
held-out documents' question texts on other documents (the 41 CUAD questions,
the ContractNLI hypotheses and other repeated LegalBench-RAG questions). The
document-level statistics of ``o9_tables`` treat the questions as fixed. Here
every contrast of ``o9_tables.CONTRASTS`` at one budget (R_unique, B = 2500)
is tested per collection, family (dense, hybrid) and rerank under the three
schemes of ``question_clusters``: documents (``doc``), question clusters
(``question``) and the crossed bootstrap over both (``twoway``). A trained
cell is the per-query mean over its seeds, as in ``o9_tables``.

Holm corrects within each contrast and scheme over the collections, families
and rerank settings (8 tests). With ``--o9-tables`` the document-level result
of ``o9_tables`` (Holm over its larger family) is joined as ``main_*`` and its
mean must agree. With ``--train-pairs`` each question cluster is marked
``in_train`` if its question text (without the document reference) is the
anchor of a training pair, and ``seen_unseen.csv`` gives, per collection and
group (question seen in training or not), the queries, documents and the mean
of every contrast (descriptive, no test: the unseen group is small).

Writes ``comparisons.csv``, ``clusters.csv`` (and ``seen_unseen.csv``) to
--out, which must be new.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import o9_tables, stats, tables
from src.eval import question_clusters as qc

METRIC = "recall_unique"
SCHEMES = qc.SCHEMES
COLUMNS = ["dataset", "retriever", "rerank", "cut", "depth", "query_id", "doc_id", METRIC]


def question_text(cluster: str) -> str:
    """The question text of a cluster key, without its source."""
    return cluster.split("|", 1)[1]


def train_questions(path: Path) -> set[str]:
    """Question texts (document reference stripped) of the training anchors."""
    out = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.add(question_text(qc.question_key(r["anchor"], "legalbenchrag")))
    return out


def read_rows(run_dir: Path, budget: int, chunksize: int = 2_000_000, log=print) -> pd.DataFrame:
    """Per-query R_unique at budget of the dense and hybrid retrievers of one run."""
    path = Path(run_dir) / tables.TABLES_DIR / "per_query.csv"
    parts = []
    for chunk in pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize):
        keep = (chunk["cut"] == "chars") & (chunk["depth"] == budget)
        keep &= chunk["retriever"].map(lambda r: o9_tables.split_retriever(r) is not None)
        parts.append(chunk[keep])
        log(f"o9_question_clusters: read {sum(len(p) for p in parts):,} kept rows of {path}")
    rows = pd.concat(parts, ignore_index=True)
    rows["rerank"] = rows["rerank"].astype(str) == "True"
    rows["family"] = rows["retriever"].map(lambda r: o9_tables.split_retriever(r)[0])
    rows["model"] = rows["retriever"].map(lambda r: o9_tables.split_retriever(r)[1])
    return rows


def contrast_matrix(rows: pd.DataFrame, cells: dict[str, list[str]]) -> tuple[list[dict], np.ndarray, pd.DataFrame]:
    """Descriptions, per-query contrast values (n_queries x n_contrasts) and the
    query index (query_id, doc_id, cluster) of one collection."""
    wide = rows.pivot_table(index=["query_id", "doc_id", "cluster"], columns=["family", "rerank", "model"],
                            values=METRIC)
    if wide.isna().any().any():
        raise ValueError("some model lacks queries")
    descs, cols = [], []
    for family in o9_tables.FAMILIES:
        for rerank in (False, True):
            if (family, rerank) not in {c[:2] for c in wide.columns}:
                continue
            sub = wide[(family, rerank)]
            values = o9_tables.cell_values(sub, cells)
            for name, weights in o9_tables.CONTRASTS.items():
                if not set(weights) <= set(values):
                    continue
                per_query, _ = o9_tables.combine(values, weights)
                descs.append({"family": family, "rerank": rerank, "contrast": name,
                              "formula": o9_tables.formula(weights)})
                cols.append(np.asarray(per_query, dtype=float))
    return descs, np.column_stack(cols), wide.index.to_frame(index=False)


def analyse(rows: pd.DataFrame, cells: dict[str, list[str]], n_boot: int, n_perm: int,
            rng: np.random.Generator) -> list[dict]:
    """All contrasts of one collection under the three schemes (rows carry ``cluster``)."""
    descs, x, index = contrast_matrix(rows, cells)
    res = {"doc": qc.resampler_results(index["doc_id"].to_numpy(), x, n_boot, n_perm, rng),
           "question": qc.resampler_results(index["cluster"].to_numpy(), x, n_boot, n_perm, rng)}
    draws = qc.twoway_draws(pd.factorize(index["doc_id"])[0], pd.factorize(index["cluster"])[0], x, n_boot, rng)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    res["twoway"] = {"ci_low": low, "ci_high": high, "p_boot": qc.bootstrap_p(draws)}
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


def seen_unseen(rows: pd.DataFrame, cells: dict[str, list[str]], trained: set[str]) -> list[dict]:
    """Mean of every contrast over the queries whose question was or was not seen in training."""
    descs, x, index = contrast_matrix(rows, cells)
    seen = index["cluster"].map(lambda c: question_text(c) in trained).to_numpy()
    out = []
    for flag in (True, False):
        mask = seen == flag
        if not mask.any():
            continue
        for j, desc in enumerate(descs):
            out.append({**desc, "seen_in_training": flag, "n_queries": int(mask.sum()),
                        "n_docs": int(index.loc[mask, "doc_id"].nunique()),
                        "n_questions": int(index.loc[mask, "cluster"].nunique()),
                        "mean_diff": float(x[mask, j].mean())})
    return out


def apply_holm(rows: list[dict]) -> None:
    """Holm within each contrast and scheme (over collections, families and rerank)."""
    for contrast in dict.fromkeys(r["contrast"] for r in rows):
        members = [r for r in rows if r["contrast"] == contrast]
        for scheme in SCHEMES:
            for r, p in zip(members, stats.holm([r[f"{scheme}_p"] for r in members])):
                r[f"{scheme}_p_holm"] = float(p)
                r[f"{scheme}_significant"] = bool(p < stats.ALPHA)
                r[f"{scheme}_excludes_zero"] = bool(r[f"{scheme}_ci_low"] > 0 or r[f"{scheme}_ci_high"] < 0)


def join_main(rows: list[dict], main: pd.DataFrame, budget: int) -> None:
    """o9_tables' document-level interval and Holm result for the same contrast."""
    m = main[(main["metric"] == METRIC) & (main["cut"] == "chars") & (main["depth"] == budget)]
    for r in rows:
        sel = m[(m["dataset"] == r["dataset"]) & (m["family"] == r["family"])
                & (m["rerank"].astype(str) == str(r["rerank"])) & (m["contrast"] == r["contrast"])]
        if len(sel) != 1:
            raise ValueError(f"o9 tables: {len(sel)} rows for {r['dataset']} {r['family']} {r['rerank']} {r['contrast']}")
        s = sel.iloc[0]
        if abs(float(s["mean"]) - r["mean_diff"]) > 1e-9:
            raise ValueError(f"o9 tables disagree on the mean of {r['dataset']} {r['family']} {r['contrast']}")
        r.update({"main_ci_low": float(s["ci_low"]), "main_ci_high": float(s["ci_high"]),
                  "main_p_holm": float(s["p_holm"]), "main_significant": str(s["significant"]) == "True"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", type=Path, nargs="+", help="runs/o9-eval-corpus runs/o9-eval-doc")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--train-pairs", type=Path, default=None)
    parser.add_argument("--o9-tables", type=Path, default=None, help="o9_tables output (o9_contrasts.csv)")
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} exists and is not empty; choose a new --out")
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    cells = o9_tables.run_cells(args.run_dirs)
    trained = train_questions(args.train_pairs) if args.train_pairs else None
    if trained is not None:
        log(f"o9_question_clusters: {len(trained):,} distinct training questions in {args.train_pairs}")
    rng = np.random.default_rng(args.seed)
    results, clusters, groups = [], [], []
    for run in args.run_dirs:
        rows = read_rows(run, args.budget, log=log)
        for dataset, part in rows.groupby("dataset", sort=False):
            questions = qc.read_questions(run / "gold.jsonl", dataset)
            part = part.copy()
            part["cluster"] = part["query_id"].map(questions)
            if part["cluster"].isna().any():
                raise ValueError(f"{dataset}: queries without a question in gold.jsonl")
            sizes = part.drop_duplicates("query_id").groupby("cluster").size().rename("n_queries").reset_index()
            sizes["dataset"] = dataset
            if trained is not None:
                sizes["in_train"] = sizes["cluster"].map(lambda c: question_text(c) in trained)
                share = sizes.loc[sizes["in_train"], "n_queries"].sum() / sizes["n_queries"].sum()
                log(f"o9_question_clusters: {dataset}: {int(sizes['in_train'].sum())} of {len(sizes)} question "
                    f"clusters ({100 * share:.1f}% of queries) occur in training")
            clusters.append(sizes)
            log(f"o9_question_clusters: {dataset} ({run}): {part['query_id'].nunique():,} queries, "
                f"{part['doc_id'].nunique()} documents, {len(sizes)} question clusters")
            if trained is not None:
                groups += [{**g, "dataset": dataset} for g in seen_unseen(part, cells, trained)]
            res = analyse(part, cells, args.n_boot, args.n_perm, rng)
            for r in res:
                r["dataset"] = dataset
            results += res
            log(f"o9_question_clusters: {dataset}: {len(res)} contrasts done")
    apply_holm(results)
    if args.o9_tables:
        join_main(results, pd.read_csv(args.o9_tables / "o9_contrasts.csv"), args.budget)
    args.out.mkdir(parents=True, exist_ok=True)
    front = ["dataset", "family", "rerank", "contrast", "formula"]
    df = pd.DataFrame(results)
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(args.out / "comparisons.csv", index=False)
    pd.concat(clusters, ignore_index=True).to_csv(args.out / "clusters.csv", index=False)
    if groups:
        g = pd.DataFrame(groups)
        g = g[["dataset", "seen_in_training"] + [c for c in g.columns if c not in ("dataset", "seen_in_training")]]
        g.to_csv(args.out / "seen_unseen.csv", index=False)
        for r in groups:
            if not r["seen_in_training"] and r["family"] == "dense" and not r["rerank"]:
                log(f"o9_question_clusters: {r['dataset']} unseen questions ({r['n_queries']} queries, "
                    f"{r['n_docs']} documents) dense {r['contrast']}: {r['mean_diff']:+.4f}")
    for r in results:
        schemes = (("main",) if "main_significant" in r else ()) + SCHEMES
        flags = " ".join(f"{s}={'sig' if r[f'{s}_significant'] else 'ns'}" for s in schemes)
        log(f"o9_question_clusters: {r['dataset']} {r['family']} rerank={r['rerank']} {r['contrast']}: "
            f"{r['mean_diff']:+.4f} question [{r['question_ci_low']:+.3f}, {r['question_ci_high']:+.3f}] {flags}")
    log(f"o9_question_clusters: wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
