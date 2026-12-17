"""Tables and the figure for paper 2, read only from the runs' tables/.

    python -m src.eval.paper_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \\
        --out ../paper/generated/main                   # main results
    python -m src.eval.paper_tables ... --other-scope --out ../paper/generated/other   # each dataset's other scope

Each dataset is read from the run of its main retrieval scope (decided
17. 12. 2026): LegalBench-RAG questions name their contract, so it is read
from the corpus-scope run; standalone CUAD questions do not (41 texts for
6,702 queries), so it is read from the document-scope run. ``--other-scope``
swaps the two. Every table is per dataset, since its rows can come from
different runs.

Writes one CSV, one Markdown and one LaTeX (booktabs tabular) file per
table, and figure1 as PNG and SVG. Nothing is typed in by hand.

- table1_fragmentation: share of gold spans inside one passage, per splitter and sub-collection (RQ2)
- table2_double_credit: rerank and fixed->RCTS differences under R_k and R_unique, at depth k and budget (RQ1)
- figure1_budget: R_unique against the character budget per splitter, one retriever, no rerank (RQ1, RQ2)
- table3_chunking: each splitter minus fixed windows at budget B, no rerank, with interval and Holm p (RQ2)
- table4a_candidates: candidate recall (R_unique of the first-stage top 20/50/100) (RQ3)
- table4b_rerank: rerank decomposition at budget B (RQ3)
- table5_scope: R_unique at budget B, no rerank, in both scopes and their difference
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import tables

CHUNKINGS = ["naive", "rcts", "struct_a", "struct_b", "struct_c"]
CHUNKING_NAMES = {"naive": "Fixed", "rcts": "RCTS", "struct_a": "A", "struct_b": "B", "struct_c": "C"}
RETRIEVERS = ["bm25", "dense_generic", "dense_legalbert", "hybrid_generic", "hybrid_legalbert"]
RETRIEVER_NAMES = {
    "bm25": "BM25",
    "dense_generic": "MPNet",
    "dense_legalbert": "LEGAL-BERT",
    "hybrid_generic": "BM25+MPNet",
    "hybrid_legalbert": "BM25+LEGAL-BERT",
}
DATASETS = ["legalbenchrag", "cuad"]
DATASET_NAMES = {"legalbenchrag": "LegalBench-RAG", "cuad": "CUAD"}
MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
SCOPES = ["corpus", "document"]
# Categorical slots 1-5 of the validated default palette (dataviz skill), with markers as a second channel.
SERIES = {
    "naive": ("#257de0", "o"),
    "rcts": ("#f47230", "s"),
    "struct_a": ("#00b894", "^"),
    "struct_b": ("#f2a600", "D"),
    "struct_c": ("#ee7fac", "v"),
}

Reader = Callable[[str], pd.DataFrame]


STATS_DIR = tables.TABLES_DIR  # set from --stats-dir; stats_* files are read from there


def read(run_dir: Path, name: str) -> pd.DataFrame:
    folder = STATS_DIR if name.startswith("stats_") else tables.TABLES_DIR
    return pd.read_csv(run_dir / folder / f"{name}.csv")


def reader(run_of: dict[str, Path]) -> Reader:
    """Reads a table with each dataset's rows taken from that dataset's run."""

    def read_rows(name: str) -> pd.DataFrame:
        return pd.concat([read(run, name).query("dataset == @dataset") for dataset, run in run_of.items()], ignore_index=True)

    return read_rows


# --- output ---------------------------------------------------------------


def latex(df: pd.DataFrame, decimals: int) -> str:
    """A booktabs tabular for \\input inside a table environment of the paper."""

    def cell(v) -> str:
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{decimals}f}".replace("-", "$-$") if pd.notna(v) else "--"
        return str(v).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")

    align = "".join(
        "r" if pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t) else "l" for t in df.dtypes
    )
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(cell(c) for c in df.columns) + " \\\\", "\\midrule"]
    lines += [" & ".join(cell(v) for v in row) + " \\\\" for row in df.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(out: Path, name: str, df: pd.DataFrame, decimals: int = 3) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(df.round(decimals).to_markdown(index=False) + "\n", encoding="utf-8")
    (out / f"{name}.tex").write_text(latex(df, decimals), encoding="utf-8")


def rename(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, names in (("chunking", CHUNKING_NAMES), ("retriever", RETRIEVER_NAMES), ("dataset", DATASET_NAMES)):
        if col in df:
            df[col] = df[col].map(lambda v, names=names: names.get(v, v))
    for col in ("baseline", "variant"):
        if col in df:
            df[col] = df[col].map(lambda v: CHUNKING_NAMES.get(v, RETRIEVER_NAMES.get(v, v)))
    return df


def order(df: pd.DataFrame, **columns) -> pd.DataFrame:
    """Sorts by fixed category orders (e.g. chunking=CHUNKINGS) instead of alphabetically."""
    keys = [f"_{c}" for c in columns]
    return (
        df.assign(**{f"_{c}": pd.Categorical(df[c], categories=cats, ordered=True) for c, cats in columns.items()})
        .sort_values(keys)
        .drop(columns=keys)
    )


# --- tables ---------------------------------------------------------------


def table1_fragmentation(read_rows: Reader) -> pd.DataFrame:
    frag = read_rows("fragmentation")
    wide = frag.pivot_table(index="chunking", columns="source", values="share_intact")
    wide.columns = [c.replace("legalbenchrag_", "LBR ") for c in wide.columns]
    lengths = frag.groupby("chunking")["mean_passage_len"].mean().rename("mean length")
    return rename(order(wide.join(lengths).reset_index(), chunking=CHUNKINGS))


def table2_double_credit(read_rows: Reader) -> pd.DataFrame:
    """Paper 1's Table 3 per dataset (rerank on minus off over fixed windows
    and RCTS; RCTS minus fixed windows) under R_k and R_unique. n counts the
    settings: chunking or rerank x depths."""
    comp = read_rows("comparisons")
    comp = comp[(comp["metric"] == "recall") & comp["cut"].isin(["k", "chars"])]
    rerank = comp[(comp["family"] == "rerank") & comp["chunking"].isin(["naive", "rcts"])]
    chunking = comp[(comp["family"] == "chunking") & (comp["baseline"] == "naive") & (comp["variant"] == "rcts")]
    df = (
        pd.concat([rerank, chunking])
        .groupby(["dataset", "family", "retriever", "cut"])
        .agg(
            n=("diff", "size"),
            diff_R=("diff", "mean"),
            diff_R_unique=("diff_unique", "mean"),
            positive_R=("diff", lambda d: int((d > 0).sum())),
            positive_R_unique=("diff_unique", lambda d: int((d > 0).sum())),
            direction_changes=("direction_changes", "sum"),
        )
        .reset_index()
    )
    return rename(order(df, dataset=DATASETS, family=["rerank", "chunking"], retriever=RETRIEVERS, cut=["k", "chars"]))


def table3_chunking(read_rows: Reader, budget: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each splitter minus fixed windows at budget B, no rerank: the long form
    with intervals, and a compact form (difference, * when Holm p < .05)."""
    stats = read_rows("stats_comparisons")
    df = stats[
        (stats["family"] == "chunking") & (stats["baseline"] == "naive") & (stats["cut"] == "chars")
        & (stats["depth"] == budget) & (stats["metric"] == "recall_unique") & (stats["rerank"].astype(str) == "False")
    ]
    long = order(
        df[["dataset", "retriever", "variant", "n_queries", "n_docs", "mean_diff", "ci_low", "ci_high", "p_holm", "significant"]],
        dataset=DATASETS, retriever=RETRIEVERS, variant=CHUNKINGS,
    )
    compact = long.assign(cell=[f"{d:+.3f}{'*' if s else ''}" for d, s in zip(long["mean_diff"], long["significant"])])
    compact = compact.pivot(index=["dataset", "retriever"], columns="variant", values="cell").reset_index()
    compact = order(compact, dataset=DATASETS, retriever=RETRIEVERS)[["dataset", "retriever"] + [c for c in CHUNKINGS if c in compact]]
    compact.columns = [CHUNKING_NAMES.get(c, c) for c in compact.columns]
    return rename(long), rename(compact)


def table4a_candidates(read_rows: Reader) -> pd.DataFrame:
    summary = read_rows("summary")
    df = summary[(summary["cut"] == "candidates") & (~summary["rerank"])]
    wide = df.pivot_table(index=["retriever", "chunking"], columns=["dataset", "depth"], values="recall_unique")
    wide = wide.reindex(columns=[c for d in DATASETS for c in wide.columns if c[0] == d])
    wide.columns = [f"{DATASET_NAMES[d]} {n}" for d, n in wide.columns]
    return rename(order(wide.reset_index(), retriever=RETRIEVERS, chunking=CHUNKINGS))


def table4b_rerank(read_rows: Reader, budget: int) -> pd.DataFrame:
    dec = read_rows("rerank_decomposition")
    df = dec[(dec["cut"] == "chars") & (dec["depth"] == budget)]
    cols = ["dataset", "retriever", "chunking", "recall_first", "recall_rerank", "gained", "lost", "missed_candidates", "missed_order"]
    return rename(order(df[cols], dataset=DATASETS, retriever=RETRIEVERS, chunking=CHUNKINGS))


def table5_scope(runs: dict[str, Path], budget: int) -> pd.DataFrame:
    keys = ["dataset", "chunking", "retriever"]
    parts = []
    for scope in SCOPES:
        s = read(runs[scope], "summary")
        s = s[(s["cut"] == "chars") & (s["depth"] == budget) & (~s["rerank"])]
        parts.append(s[keys + ["recall_unique"]].rename(columns={"recall_unique": scope}))
    df = parts[0].merge(parts[1], on=keys)
    df["document - corpus"] = df["document"] - df["corpus"]
    return rename(order(df, dataset=DATASETS, chunking=CHUNKINGS, retriever=RETRIEVERS))


def figure1_budget(read_rows: Reader, out: Path, scope_of: dict[str, str]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = read_rows("summary")
    chars = summary[(summary["cut"] == "chars") & (~summary["rerank"])]
    # One retriever for both panels: the best mean R_unique over datasets and budgets.
    best = chars.groupby("retriever")["recall_unique"].mean().idxmax()
    data = chars[chars["retriever"] == best]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(3.4 * len(DATASETS), 2.8))
    for ax, dataset in zip(axes, DATASETS):
        for chunking in CHUNKINGS:
            rows = data[(data["dataset"] == dataset) & (data["chunking"] == chunking)].sort_values("depth")
            if rows.empty:
                continue
            color, marker = SERIES[chunking]
            ax.plot(rows["depth"], rows["recall_unique"], color=color, marker=marker, markersize=5, linewidth=2,
                    label=CHUNKING_NAMES[chunking])
        ax.set_title(f"{DATASET_NAMES[dataset]} ({scope_of[dataset]} scope)", fontsize=9)
        ax.set_xlabel("Character budget B")
        ax.set_xticks(sorted(data["depth"].unique()))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.tick_params(colors="#555555")
    axes[0].set_ylabel(r"$R_{unique}$ at budget B")
    axes[-1].legend(title=f"{RETRIEVER_NAMES[best]}, no rerank", frameon=False, fontsize=8, title_fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"figure1_budget.{ext}", dpi=300)
    plt.close(fig)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True, help="Corpus-scope run, e.g. runs/paper2-corpus")
    parser.add_argument("--doc", type=Path, required=True, help="Document-scope run, e.g. runs/paper2-doc-fixed")
    parser.add_argument("--other-scope", action="store_true", help="Read each dataset from its non-main scope")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats-dir", default="tables-perm100k", help="Folder of each run holding stats_*.csv")
    args = parser.parse_args()
    global STATS_DIR
    STATS_DIR = args.stats_dir

    runs = {"corpus": args.corpus, "document": args.doc}
    other = {"corpus": "document", "document": "corpus"}
    scope_of = {d: other[s] if args.other_scope else s for d, s in MAIN_SCOPE.items()}
    read_rows = reader({d: runs[scope_of[d]] for d in DATASETS})
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Scopes: {scope_of}; runs: {runs}", flush=True)

    long3, compact3 = table3_chunking(read_rows, args.budget)
    outputs = {
        "table1_fragmentation": table1_fragmentation(read_rows),
        "table2_double_credit": table2_double_credit(read_rows),
        "table3_chunking": compact3,
        "table3_chunking_intervals": long3,
        "table4a_candidates": table4a_candidates(read_rows),
        "table4b_rerank": table4b_rerank(read_rows, args.budget),
        "table5_scope": table5_scope(runs, args.budget),
    }
    for name, df in outputs.items():
        write(args.out, name, df)
        print(f"{name}: {len(df)} rows", flush=True)
    best = figure1_budget(read_rows, args.out, scope_of)
    print(f"figure1_budget: {best}", flush=True)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
