"""Appendix tables for the journal article, read only from run outputs.

    python -m src.eval.journal_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out runs/journal-tables

Each dataset comes from its main scope (LegalBench-RAG: corpus, CUAD:
document). Writes CSV, Markdown and LaTeX per table (paper_tables.write):

- appendix_ir_metrics: nDCG@10 (graded and binary), MRR@10 and document
  recall@10 per dataset, retriever, rerank and splitter (plan O6.3; from
  ``ir_metrics/summary.csv``).
- appendix_cuad_categories: per CUAD category, queries and the mean effect
  over the five retrievers of reranking (fixed windows, A) and of A minus
  fixed windows on R_unique at B = 2500, with the number of retrievers where
  it is significant after Holm (plan A2.4; from ``cuad_categories/effects.csv``).
- appendix_rerank_lift: gold text the reranker lifts from first-stage ranks
  11-50, per dataset, splitter (fixed, A) and retriever at k = 5, 10 and
  B = 2500 (plan O4.3; from ``runs/rerank-lift/per_setting.csv``), if present.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.eval.paper_tables import CHUNKING_NAMES, DATASET_NAMES, RETRIEVER_NAMES, write

MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
CHUNKINGS = list(CHUNKING_NAMES)
RETRIEVERS = list(RETRIEVER_NAMES)


def main_rows(runs: dict[str, Path], relative: str) -> pd.DataFrame:
    parts = []
    for dataset, scope in MAIN_SCOPE.items():
        df = pd.read_csv(runs[scope] / relative)
        parts.append(df[df["dataset"] == dataset])
    return pd.concat(parts, ignore_index=True)


def ir_table(runs: dict[str, Path]) -> pd.DataFrame:
    s = main_rows(runs, "ir_metrics/summary.csv")
    s["rerank"] = s["rerank"].astype(str) == "True"
    rows = []
    for metric, label in (("ndcg_graded", "nDCG graded"), ("ndcg_binary", "nDCG binary"), ("mrr", "MRR"),
                          ("doc_recall_10", "doc R@10")):
        wide = s.pivot_table(index=["dataset", "retriever", "rerank"], columns="chunking", values=metric).reset_index()
        wide.insert(0, "metric", label)
        rows.append(wide)
    df = pd.concat(rows, ignore_index=True)
    df["dataset"] = df["dataset"].map(DATASET_NAMES)
    df["retriever"] = df["retriever"].map(RETRIEVER_NAMES)
    df["rerank"] = df["rerank"].map({True: "yes", False: "no"})
    df = df.rename(columns=CHUNKING_NAMES)
    return df[["metric", "dataset", "retriever", "rerank", *CHUNKING_NAMES.values()]]


def category_table(doc_run: Path) -> pd.DataFrame:
    e = pd.read_csv(doc_run / "cuad_categories" / "effects.csv")
    e = e[e["metric"] == "recall_unique"]
    effects = {
        "rerank Fixed": (e["effect"] == "rerank") & (e["variant"] == "naive/True"),
        "rerank A": (e["effect"] == "rerank") & (e["variant"] == "struct_a/True"),
        "A - Fixed": (e["effect"] == "splitter") & (e["variant"] == "struct_a/False"),
    }
    out = e.groupby("category")["n_queries"].first().rename("queries").to_frame()
    for name, mask in effects.items():
        grouped = e[mask].groupby("category")
        out[name] = grouped["mean_diff"].mean()
        out[f"{name} sig+"] = grouped.apply(lambda g: int((g["significant"] & (g["mean_diff"] > 0)).sum()))
        out[f"{name} sig-"] = grouped.apply(lambda g: int((g["significant"] & (g["mean_diff"] < 0)).sum()))
    return out.reset_index().sort_values("rerank A").reset_index(drop=True)


def lift_table(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df[df["chunking"].isin(["naive", "struct_a"])
            & (((df["cut"] == "k") & df["depth"].isin([5, 10])) | ((df["cut"] == "chars") & (df["depth"] == 2500)))]
    df = df.assign(cutname=df["cut"].map({"k": "k=", "chars": "B="}) + df["depth"].astype(str))
    wide = df.pivot_table(index=["dataset", "chunking", "retriever"], columns="cutname",
                          values=["lifted", "lifted_share_of_recall"]).reset_index()
    wide.columns = [" ".join(str(x) for x in c if x).strip() for c in wide.columns]
    wide["dataset"] = wide["dataset"].map(DATASET_NAMES)
    wide["chunking"] = wide["chunking"].map(CHUNKING_NAMES)
    wide["retriever"] = wide["retriever"].map(RETRIEVER_NAMES)
    return wide


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--lift", type=Path, default=Path("runs/rerank-lift/per_setting.csv"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = {"corpus": args.corpus, "document": args.doc}
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {"appendix_ir_metrics": ir_table(runs), "appendix_cuad_categories": category_table(args.doc)}
    lift = lift_table(args.lift)
    if lift is not None:
        tables["appendix_rerank_lift"] = lift
    for name, df in tables.items():
        write(args.out, name, df)
        print(f"journal_tables: {name}: {len(df)} rows", flush=True)
    print(f"journal_tables: wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
