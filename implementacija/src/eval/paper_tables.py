"""Tables and the figure for paper 2, read only from a run's tables/.

    python -m src.eval.paper_tables runs/paper2-corpus [--compare runs/paper2-doc] [--budget 2500] [--k 10]

Writes runs/<id>/paper/: one CSV and one Markdown file per table, and
figure1 as PNG and SVG. Nothing is typed in by hand; rerunning the script
on the same run gives the same files.

- table1_fragmentation: share of gold spans that fit in one passage, per splitter and sub-collection (motivation, RQ2)
- table2_double_credit: paper 1's Table 3 contrasts under R_k and R_unique, at depth k and at budget B (RQ1)
- figure1_budget: R_unique against the character budget per splitter, best retriever, no rerank (RQ1, RQ2)
- table3_chunking: each splitter against fixed windows at budget B, pooled per retriever, with interval and Holm p (RQ2)
- table4a_candidates: candidate recall (R_unique of the first-stage top 20/50/100) per splitter and retriever (RQ3)
- table4b_rerank: rerank decomposition at budget B (gained, lost, missed candidates, missed order) (RQ3)
- table5_scope (with --compare): R_unique at budget B in both runs and their difference
"""

import argparse
from pathlib import Path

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
DATASET_NAMES = {"legalbenchrag": "LegalBench-RAG", "cuad": "CUAD"}
# Categorical slots 1-5 of the validated default palette (dataviz skill), with markers as a second channel.
SERIES = {
    "naive": ("#257de0", "o"),
    "rcts": ("#f47230", "s"),
    "struct_a": ("#00b894", "^"),
    "struct_b": ("#f2a600", "D"),
    "struct_c": ("#ee7fac", "v"),
}


def read(run_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(run_dir / tables.TABLES_DIR / f"{name}.csv")


def latex(df: pd.DataFrame, decimals: int) -> str:
    """A booktabs tabular body for \\input inside a table environment of the paper."""

    def cell(v) -> str:
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.{decimals}f}".replace("-", "$-$") if pd.notna(v) else "--"
        return str(v).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")

    align = "".join("r" if pd.api.types.is_numeric_dtype(t) and not pd.api.types.is_bool_dtype(t) else "l" for t in df.dtypes)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(cell(c) for c in df.columns) + " \\\\", "\\midrule"]
    lines += [" & ".join(cell(v) for v in row) + " \\\\" for row in df.itertuples(index=False)]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def write(out: Path, name: str, df: pd.DataFrame, decimals: int = 4, latex_dir: Path | None = None) -> None:
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(df.round(decimals).to_markdown(index=False) + "\n", encoding="utf-8")
    if latex_dir is not None:
        (latex_dir / f"{name}.tex").write_text(latex(df, decimals), encoding="utf-8")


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
    keys = {col: pd.Categorical(df[col], categories=cats, ordered=True) for col, cats in columns.items()}
    return df.assign(**{f"_{c}": v for c, v in keys.items()}).sort_values([f"_{c}" for c in keys]).drop(
        columns=[f"_{c}" for c in keys]
    )


def table1_fragmentation(run_dir: Path) -> pd.DataFrame:
    frag = read(run_dir, "fragmentation")
    wide = frag.pivot_table(index="chunking", columns="source", values="share_intact")
    lengths = frag.groupby("chunking")[["n_passages", "mean_passage_len"]].agg({"n_passages": "sum", "mean_passage_len": "mean"})
    df = wide.join(lengths).reset_index()
    return rename(order(df, chunking=CHUNKINGS))


def table2_double_credit(run_dir: Path, budget: int, k: int) -> pd.DataFrame:
    """Paper 1's Table 3 (mean rerank and fixed->RCTS differences per retriever)
    with R_k and R_unique side by side; contrasts.csv pools every depth of a cut."""
    contrasts = read(run_dir, "contrasts")
    df = contrasts[
        (contrasts["metric"] == "recall")
        & (
            (contrasts["family"] == "rerank")
            | ((contrasts["family"] == "chunking") & (contrasts["baseline"] == "naive") & (contrasts["variant"] == "rcts"))
        )
        & contrasts["cut"].isin(["k", "chars"])
    ]
    cols = ["family", "retriever", "cut", "n", "mean_diff", "mean_diff_unique", "n_positive", "n_positive_unique", "n_direction_changes"]
    return rename(order(df[cols], family=["rerank", "chunking"], retriever=RETRIEVERS, cut=["k", "chars"]))


def figure1_budget(run_dir: Path, out: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = read(run_dir, "summary")
    chars = summary[(summary["cut"] == "chars") & (~summary["rerank"])]
    best = chars.groupby("retriever")["recall_unique"].mean().idxmax()
    data = chars[chars["retriever"] == best]
    datasets = [d for d in DATASET_NAMES if d in set(data["dataset"])]

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 2.8), sharey=True)
    axes = axes if len(datasets) > 1 else [axes]
    for ax, dataset in zip(axes, datasets):
        for chunking in CHUNKINGS:
            rows = data[(data["dataset"] == dataset) & (data["chunking"] == chunking)].sort_values("depth")
            if rows.empty:
                continue
            color, marker = SERIES[chunking]
            ax.plot(rows["depth"], rows["recall_unique"], color=color, marker=marker, markersize=5,
                    linewidth=2, label=CHUNKING_NAMES[chunking])
        ax.set_title(DATASET_NAMES[dataset], fontsize=9)
        ax.set_xlabel("Character budget B")
        ax.set_xticks(sorted(data["depth"].unique()))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.tick_params(colors="#555555")
    axes[0].set_ylabel(r"$R_{unique}$ at budget B")
    axes[-1].legend(title=f"{RETRIEVER_NAMES[best]}, no rerank", frameon=False, fontsize=8, title_fontsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out / f"figure1_budget.{ext}", dpi=300)
    plt.close(fig)
    return best


def table3_chunking(run_dir: Path, budget: int) -> pd.DataFrame:
    """Each splitter against fixed windows at budget B, pooled per retriever
    over datasets and rerank settings (stats_contrasts)."""
    stats = read(run_dir, "stats_contrasts")
    df = stats[
        (stats["family"] == "chunking") & (stats["baseline"] == "naive") & (stats["cut"] == "chars")
        & (stats["metric"] == "recall_unique")
    ]
    cols = ["retriever", "variant", "n_settings", "n_queries", "mean_diff", "ci_low", "ci_high", "n_better", "n_worse", "p_holm", "significant"]
    return rename(order(df[cols], retriever=RETRIEVERS, variant=CHUNKINGS))


def table3_by_dataset(run_dir: Path, budget: int) -> pd.DataFrame:
    """The same comparison per dataset at budget B, no rerank (stats_comparisons)."""
    stats = read(run_dir, "stats_comparisons")
    df = stats[
        (stats["family"] == "chunking") & (stats["baseline"] == "naive") & (stats["cut"] == "chars")
        & (stats["depth"] == budget) & (stats["metric"] == "recall_unique") & (stats["rerank"].astype(str) == "False")
    ]
    cols = ["dataset", "retriever", "variant", "n_queries", "n_docs", "mean_diff", "ci_low", "ci_high", "p_holm", "significant"]
    return rename(order(df[cols], dataset=list(DATASET_NAMES), retriever=RETRIEVERS, variant=CHUNKINGS))


def table4a_candidates(run_dir: Path) -> pd.DataFrame:
    summary = read(run_dir, "summary")
    df = summary[(summary["cut"] == "candidates") & (~summary["rerank"])]
    wide = df.pivot_table(index=["retriever", "chunking"], columns=["dataset", "depth"], values="recall_unique")
    wide.columns = [f"{DATASET_NAMES.get(d, d)} top-{n}" for d, n in wide.columns]
    wide = wide.reset_index()
    return rename(order(wide, retriever=RETRIEVERS, chunking=CHUNKINGS))


def table4b_rerank(run_dir: Path, budget: int) -> pd.DataFrame:
    dec = read(run_dir, "rerank_decomposition")
    df = dec[(dec["cut"] == "chars") & (dec["depth"] == budget)]
    cols = ["dataset", "retriever", "chunking", "recall_first", "recall_rerank", "change", "gained", "lost",
            "missed_candidates", "missed_order", "n_rose", "n_dropped"]
    return rename(order(df[cols], dataset=list(DATASET_NAMES), retriever=RETRIEVERS, chunking=CHUNKINGS))


def table5_scope(run_dir: Path, other_dir: Path, budget: int) -> pd.DataFrame:
    keys = ["dataset", "chunking", "retriever", "rerank"]

    def at_budget(d: Path) -> pd.DataFrame:
        s = read(d, "summary")
        return s[(s["cut"] == "chars") & (s["depth"] == budget)][keys + ["recall_unique"]]

    a, b = at_budget(run_dir), at_budget(other_dir)
    df = a.merge(b, on=keys, suffixes=(f"_{run_dir.name}", f"_{other_dir.name}"))
    df["diff"] = df[f"recall_unique_{other_dir.name}"] - df[f"recall_unique_{run_dir.name}"]
    return rename(order(df, dataset=list(DATASET_NAMES), chunking=CHUNKINGS, retriever=RETRIEVERS))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compare", type=Path, default=None, help="A second run, e.g. runs/paper2-doc (table 5)")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--latex-dir", type=Path, default=None, help="Also write LaTeX tables and the figure here, e.g. ../paper/generated/corpus")
    args = parser.parse_args()

    out = args.run_dir / "paper"
    out.mkdir(exist_ok=True)
    if args.latex_dir:
        args.latex_dir.mkdir(parents=True, exist_ok=True)
    steps = [
        ("table1_fragmentation", lambda: table1_fragmentation(args.run_dir)),
        ("table2_double_credit", lambda: table2_double_credit(args.run_dir, args.budget, args.k)),
        ("table3_chunking", lambda: table3_chunking(args.run_dir, args.budget)),
        ("table3_chunking_by_dataset", lambda: table3_by_dataset(args.run_dir, args.budget)),
        ("table4a_candidates", lambda: table4a_candidates(args.run_dir)),
        ("table4b_rerank", lambda: table4b_rerank(args.run_dir, args.budget)),
    ]
    if args.compare:
        steps.append(("table5_scope", lambda: table5_scope(args.run_dir, args.compare, args.budget)))
    for name, make in steps:
        df = make()
        write(out, name, df, latex_dir=args.latex_dir)
        print(f"{name}: {len(df)} rows", flush=True)
    best = figure1_budget(args.run_dir, out)
    if args.latex_dir:
        for ext in ("png", "svg"):
            (args.latex_dir / f"figure1_budget.{ext}").write_bytes((out / f"figure1_budget.{ext}").read_bytes())
    print(f"figure1_budget: best retriever by mean R_unique over budgets, no rerank: {best}", flush=True)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
