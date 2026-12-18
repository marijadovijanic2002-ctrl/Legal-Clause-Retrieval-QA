"""Tables and the figure for paper 2, read only from the runs' tables/.

    python -m src.eval.paper_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \\
        --out runs/paper-tables/main --latex-out ../icist_2/tables   # main results; the paper's files copied to icist_2/
    python -m src.eval.paper_tables ... --other-scope --out runs/paper-tables/other   # each dataset's other scope

Each dataset is read from the run of its main retrieval scope (decided
17. 12. 2026): LegalBench-RAG questions name their contract, so it is read
from the corpus-scope run; standalone CUAD questions do not (41 texts for
6,702 queries), so it is read from the document-scope run. ``--other-scope``
swaps the two. Every table is per dataset, since its rows can come from
different runs.

Writes one CSV, one Markdown and one LaTeX (booktabs tabular) file per
table and each figure as PNG, SVG and PDF; ``--latex-out`` copies the files
the paper includes (``PAPER_FILES``) into the paper folder. Nothing is typed
in by hand.

In the paper:
- figure1_fragmentation: share of gold spans inside one passage and mean passage length, per splitter and source (RQ2)
- table2_compact: rerank and fixed->RCTS differences under R_k and R_unique at depth k (RQ1)
- figure2_budget: R_unique against the character budget per splitter, one retriever, no rerank (RQ1, RQ2)
- table3_chunking: each splitter minus fixed windows at budget B, no rerank, * for Holm p < .05 (RQ2)
- figure3_candidates: candidate recall (R_unique of the first-stage top 20/50/100) (RQ3)
- figure4_rerank: rerank decomposition at budget B with variant A (RQ3)
- table5_compact: R_unique at budget B in both scopes, fixed windows and A
- table6_subsets: LegalBench-RAG per source, A minus fixed and rerank with A, with Holm stars (O5)
- numbers.tex: every number the paper's text quotes, as \\res{key}

Only in runs/paper-tables/: the full tables they are cut from (table1_fragmentation,
table2_double_credit, table3_chunking_intervals, table4a_candidates, table4b_rerank, table5_scope, ...).
"""

import argparse
import re
import shutil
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
SHORT_NAMES = {"legalbenchrag": "LBR", "cuad": "CUAD"}
FRAGMENT_COLUMNS = {
    "all": "LBR all", "legalbenchrag_contractnli": "LBR CNLI", "legalbenchrag_cuad": "LBR CUAD",
    "legalbenchrag_maud": "LBR MAUD", "legalbenchrag_privacy_qa": "LBR PQA", "cuad": "CUAD",
}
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


# The files main.tex includes; only these are copied into the paper folder.
PAPER_FILES = {  # file here -> name in the paper folder, numbered as in the paper
    "numbers.tex": "numbers.tex",
    "figure1_fragmentation.pdf": "figure1_fragmentation.pdf",
    "table2_compact.tex": "table1_double_credit.tex",
    "figure2_budget.pdf": "figure2_budget.pdf",
    "table3_chunking.tex": "table2_chunking.tex",
    "figure3_candidates.pdf": "figure3_candidates.pdf",
    "figure4_rerank.pdf": "figure4_rerank.pdf",
    "table5_compact.tex": "table3_scope.tex",
    "table6_subsets.tex": "table4_subsets.tex",
}

SIGNED = re.compile(r"^[+-]\d+\.\d+\*?$")


def latex(df: pd.DataFrame, decimals: int) -> str:
    """A booktabs tabular for \\input inside a table environment of the paper."""

    def cell(v) -> str:
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, (float, np.floating)):
            return f"{v:.{decimals}f}".replace("-", "$-$") if pd.notna(v) else "--"
        if isinstance(v, str) and SIGNED.match(v):  # e.g. "-0.004*" from a compact table
            return v.replace("-", "$-$")
        return str(v).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")

    def numeric(col: pd.Series) -> bool:
        if pd.api.types.is_bool_dtype(col):
            return False
        return pd.api.types.is_numeric_dtype(col) or col.map(lambda v: isinstance(v, str) and bool(SIGNED.match(v))).all()

    align = "".join("r" if numeric(df[c]) else "l" for c in df.columns)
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
    wide = wide.rename(columns=FRAGMENT_COLUMNS)[list(FRAGMENT_COLUMNS.values())]
    lengths = frag.groupby("chunking")["mean_passage_len"].mean().rename("length")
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
    wide.columns = [f"{SHORT_NAMES[d]} {n}" for d, n in wide.columns]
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


def short(df: pd.DataFrame) -> pd.DataFrame:
    """Short dataset names, so that the paper's tables fit the LNCS text width."""
    return df.assign(dataset=df["dataset"].map({DATASET_NAMES[d]: SHORT_NAMES[d] for d in DATASETS}))


def table2_compact(t2: pd.DataFrame) -> pd.DataFrame:
    """Table 2 at depth k, one row per dataset and retriever: the paper's version."""
    k = t2[t2["cut"] == "k"]
    wide = k.pivot_table(index=["dataset", "retriever"], columns="family", values=["diff_R", "diff_R_unique", "direction_changes"])
    df = pd.DataFrame({
        r"rerank $\Delta R$": wide[("diff_R", "rerank")], r"rerank $\Delta\Runique$": wide[("diff_R_unique", "rerank")],
        r"RCTS $\Delta R$": wide[("diff_R", "chunking")], r"RCTS $\Delta\Runique$": wide[("diff_R_unique", "chunking")],
        "flips": (wide[("direction_changes", "rerank")] + wide[("direction_changes", "chunking")]).astype(int),
    }).reset_index()
    return short(order(df, dataset=list(DATASET_NAMES.values()), retriever=list(RETRIEVER_NAMES.values())))


def table3_compact(compact: pd.DataFrame) -> pd.DataFrame:
    return short(compact)


def table4b_compact(t4b: pd.DataFrame) -> pd.DataFrame:
    """Table 4b for fixed windows and variant A only: the paper's version."""
    df = short(t4b[t4b["chunking"].isin(["Fixed", "A"])].reset_index(drop=True))
    return df.rename(columns={
        "chunking": "split", "recall_first": "first", "recall_rerank": "rerank",
        "missed_candidates": "miss cand.", "missed_order": "miss order",
    })


def table5_compact(t5: pd.DataFrame) -> pd.DataFrame:
    """R_unique per scope for fixed windows and A, one row per dataset and retriever: the paper's version."""
    df = t5[t5["chunking"].isin(["Fixed", "A"])]
    wide = df.pivot_table(index=["dataset", "retriever"], columns="chunking", values=["corpus", "document"])
    cols = [(s, c) for c in ("Fixed", "A") for s in SCOPES]
    wide = wide.reindex(columns=cols)
    wide.columns = [f"{c} {s[:3]}" for s, c in cols]
    return short(order(wide.reset_index(), dataset=list(DATASET_NAMES.values()), retriever=list(RETRIEVER_NAMES.values())))


SOURCE_NAMES = {
    "legalbenchrag_contractnli": "ContractNLI", "legalbenchrag_cuad": "CUAD part",
    "legalbenchrag_maud": "MAUD", "legalbenchrag_privacy_qa": "PrivacyQA",
}
SOURCE_SLUGS = {
    "legalbenchrag_contractnli": "contractnli", "legalbenchrag_cuad": "lbrcuad",
    "legalbenchrag_maud": "maud", "legalbenchrag_privacy_qa": "privacyqa",
}


def read_subsets(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """subsets_comparisons and subsets_levels from ``src.eval.subsets``, if the run has them."""
    folder = run_dir / STATS_DIR
    if not (folder / "subsets_comparisons.csv").exists():
        return None
    return pd.read_csv(folder / "subsets_comparisons.csv"), pd.read_csv(folder / "subsets_levels.csv")


def table6_subsets(comp: pd.DataFrame) -> pd.DataFrame:
    """Per LegalBench-RAG sub-collection at the budget: A minus fixed windows
    and reranking with A, per retriever (* when Holm p < .05)."""
    rows = []
    for source in SOURCE_NAMES:
        part = comp[comp["source"] == source]
        for label, sel in (
            ("A $-$ F", (part["family"] == "chunking") & (part["variant"] == "struct_a")),
            ("rerank", (part["family"] == "rerank") & (part["chunking"] == "struct_a")),
        ):
            cells = part[sel].set_index("retriever")
            row = {"source": SOURCE_NAMES[source], "comparison": label}
            for r in RETRIEVERS:
                d, sig = cells.loc[r, "mean_diff"], cells.loc[r, "significant"]
                row[RETRIEVER_NAMES[r]] = f"{d:+.3f}{'*' if str(sig) == 'True' else ''}"
            rows.append(row)
    return pd.DataFrame(rows)


def subset_numbers(comp: pd.DataFrame, lv: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in comp.to_dict("records"):
        src, ret = SOURCE_SLUGS[row["source"]], SLUG[RETRIEVER_NAMES[row["retriever"]]]
        what = SLUG[CHUNKING_NAMES[row["variant"]]] if row["family"] == "chunking" else f"rr{SLUG[CHUNKING_NAMES[row['chunking']]]}"
        key = f"sub-{src}-{ret}-{what}"
        out[f"{key}-diff"] = signed(row["mean_diff"])
        out[f"{key}-ci"] = f"[{plain(row['ci_low'])}, {plain(row['ci_high'])}]"
        out[f"subq-{src}"] = f"{row['n_queries']:,}"
        out[f"subdocs-{src}"] = str(row["n_docs"])
    for family, rows in comp.groupby("family"):
        out[f"subsig-{family}"] = str(int(rows["significant"].astype(str).eq("True").sum()))
        out[f"suball-{family}"] = str(len(rows))
    for row in lv.to_dict("records"):
        key = "-".join([SOURCE_SLUGS[row["source"]], SLUG[RETRIEVER_NAMES[row["retriever"]]],
                        SLUG[CHUNKING_NAMES[row["chunking"]]], "rr" if str(row["rerank"]) == "True" else "first"])
        out[f"sublv-{key}"] = plain(row["recall_unique"])
    return out


def candidate_budget_numbers(runs_of: dict[str, Path]) -> dict[str, str]:
    """Candidate recall at a character budget, from ``src.eval.candidate_budget``,
    each collection from its own run: candb-{ds}-{ret}-{chunk}-{budget}k,
    candbd-... (splitter minus fixed windows), candbsig-{ds}-{chunk}-{budget}k
    (significant gains over fixed windows, out of candbn-...) and
    candbshort-{ds}-{budget}k (largest share of queries whose top 100 is shorter
    than the budget, in percent)."""
    out: dict[str, str] = {}
    for ds, run in runs_of.items():
        folder = run / STATS_DIR
        if not (folder / "candidate_budget_levels.csv").exists():
            continue
        d = SLUG[DATASET_NAMES[ds]]
        lv = pd.read_csv(folder / "candidate_budget_levels.csv")
        lv = lv[lv["dataset"] == ds]
        for row in lv.to_dict("records"):
            key = f"{d}-{SLUG[RETRIEVER_NAMES[row['retriever']]]}-{SLUG[CHUNKING_NAMES[row['chunking']]]}-{row['budget'] // 1000}k"
            out[f"candb-{key}"] = plain(row["recall_unique"])
        for b, rows in lv.groupby("budget"):
            out[f"candbshort-{d}-{b // 1000}k"] = f"{100 * rows['share_short'].max():.0f}\%"
        comp = pd.read_csv(folder / "candidate_budget_comparisons.csv")
        comp = comp[comp["dataset"] == ds]
        for row in comp.to_dict("records"):
            key = f"{d}-{SLUG[RETRIEVER_NAMES[row['retriever']]]}-{SLUG[CHUNKING_NAMES[row['variant']]]}-{row['budget'] // 1000}k"
            out[f"candbd-{key}"] = signed(row["mean_diff"])
        for (variant, b), rows in comp.groupby(["variant", "budget"]):
            key = f"{d}-{SLUG[CHUNKING_NAMES[variant]]}-{b // 1000}k"
            sig = rows["significant"].astype(str).eq("True")
            out[f"candbsig-{key}"] = str(int((sig & (rows["mean_diff"] > 0)).sum()))
            out[f"candbworse-{key}"] = str(int((sig & (rows["mean_diff"] < 0)).sum()))
            out[f"candbn-{key}"] = str(len(rows))
    return out


def parent_window_numbers(runs_of: dict[str, Path], summary: pd.DataFrame) -> dict[str, str]:
    """Variant C with the cut around the hit clause, from ``src.eval.parent_window``:
    pw-{ds}-{ret}-{first|rr}-{budget}-{start|window}, pwd-... (window minus start),
    pwsig-{ds}-{budget} / pwworse-{ds}-{budget} / pwn-{ds}-{budget} (significant gains,
    significant losses, comparisons) and pwbelowa-{ds}-{budget} (settings where the
    window still stays below A with the same retriever and rerank)."""
    out: dict[str, str] = {}
    for ds, run in runs_of.items():
        folder = run / STATS_DIR
        if not (folder / "parent_window_levels.csv").exists():
            continue
        d = SLUG[DATASET_NAMES[ds]]
        lv = pd.read_csv(folder / "parent_window_levels.csv")
        lv = lv[lv["dataset"] == ds]
        a = summary[(summary["dataset"] == ds) & (summary["chunking"] == "struct_a") & (summary["cut"] == "chars")]
        a = {(r["retriever"], str(r["rerank"]), int(r["depth"])): r["recall_unique"] for r in a.to_dict("records")}
        below: dict[int, int] = {}
        for row in lv.to_dict("records"):
            rr = "rr" if str(row["rerank"]) == "True" else "first"
            out[f"pw-{d}-{SLUG[RETRIEVER_NAMES[row['retriever']]]}-{rr}-{row['budget']}-{row['cut']}"] = plain(row["recall_unique"])
            if row["cut"] == "window":
                below[row["budget"]] = below.get(row["budget"], 0) + int(
                    row["recall_unique"] < a[(row["retriever"], str(row["rerank"]), row["budget"])])
        for b, n in below.items():
            out[f"pwbelowa-{d}-{b}"] = str(n)
        comp = pd.read_csv(folder / "parent_window_comparisons.csv")
        comp = comp[comp["dataset"] == ds]
        for row in comp.to_dict("records"):
            rr = "rr" if str(row["rerank"]) == "True" else "first"
            out[f"pwd-{d}-{SLUG[RETRIEVER_NAMES[row['retriever']]]}-{rr}-{row['budget']}"] = signed(row["mean_diff"])
        for b, rows in comp.groupby("budget"):
            sig = rows["significant"].astype(str).eq("True")
            out[f"pwsig-{d}-{b}"] = str(int((sig & (rows["mean_diff"] > 0)).sum()))
            out[f"pwworse-{d}-{b}"] = str(int((sig & (rows["mean_diff"] < 0)).sum()))
            out[f"pwn-{d}-{b}"] = str(len(rows))
    return out


def paper_style(plt) -> None:
    """Figures are drawn at the LNCS text width (12.2 cm, 4.8 in) so that LaTeX
    does not scale them and the 8 pt text stays 8 pt."""
    plt.rcParams.update({
        "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        # Nimbus Roman is URW's Times, the face of newtx in the paper; math in the same face.
        "font.family": "serif", "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "serif", "mathtext.it": "serif:italic",
    })


# Parts of the gold text after reranking at a budget; they sum to 1 per query mean.
# missed_order contains lost, so lost is drawn as its own part and the rest of missed_order beside it.
RERANK_PARTS = [
    ("kept", "kept in the budget", "#257de0", None),
    ("gained", "lifted into the budget", "#00b894", None),
    ("lost", "pushed out of the budget", "#f47230", None),
    ("order_rest", "in the top 50, below the cut", "#c9c9c9", None),
    ("missed_candidates", "not in the top 50", "#ffffff", "////"),
]


def figure4_rerank(read_rows: Reader, out: Path, scope_of: dict[str, str], budget: int, chunking: str = "struct_a") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dec = read_rows("rerank_decomposition")
    dec = dec[(dec["cut"] == "chars") & (dec["depth"] == budget) & (dec["chunking"] == chunking)].copy()
    dec["kept"] = dec["recall_first"] - dec["lost"]
    dec["order_rest"] = dec["missed_order"] - dec["lost"]
    total = dec[[p for p, *_ in RERANK_PARTS]].sum(axis=1)
    if not np.allclose(total, 1, atol=1e-6):
        raise ValueError(f"rerank parts do not sum to 1: {total.min()}..{total.max()}")

    paper_style(plt)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4.8, 2.3), sharey=True)
    labels = [RETRIEVER_NAMES[r] for r in RETRIEVERS]
    y = np.arange(len(RETRIEVERS))[::-1]
    for ax, dataset in zip(axes, DATASETS):
        rows = dec[dec["dataset"] == dataset].set_index("retriever").reindex(RETRIEVERS)
        left = np.zeros(len(RETRIEVERS))
        for part, label, color, hatch in RERANK_PARTS:
            values = rows[part].to_numpy()
            ax.barh(y, values, left=left, height=0.62, color=color, hatch=hatch, edgecolor="white" if hatch is None else "#8a8a8a",
                    linewidth=0.6 if hatch is None else 0.4, label=label)
            left += values
        # Recall before and after reranking, at the right of each bar.
        for yi, (_, r) in zip(y, rows.iterrows()):
            ax.text(1.02, yi, f"{r['recall_first']:.2f}$\\to${r['recall_rerank']:.2f}", va="center", fontsize=7, clip_on=False)
        ax.set_title(f"{DATASET_NAMES[dataset]} ({scope_of[dataset]} scope)", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("share of gold text")
        ax.tick_params(colors="#555555", length=2)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, labels)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0),
               handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.17, 0.96, 1), w_pad=3.2)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"figure4_rerank.{ext}", dpi=600)
    plt.close(fig)


FRAGMENT_ROWS = [  # (source in fragmentation.csv, label); sub-collections indented under their benchmark
    ("all", "LegalBench-RAG"), ("legalbenchrag_contractnli", "ContractNLI"), ("legalbenchrag_cuad", "CUAD part"),
    ("legalbenchrag_maud", "MAUD"), ("legalbenchrag_privacy_qa", "PrivacyQA"), ("cuad", "CUAD"),
]
FRAGMENT_CHUNKINGS = ["naive", "rcts", "struct_a", "struct_b"]  # C returns B's passages


def figure1_fragmentation(read_rows: Reader, out: Path) -> None:
    """Share of gold spans inside one passage (left) and mean passage length
    (right) per splitter, for each collection and LegalBench-RAG source."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frag = read_rows("fragmentation").set_index(["source", "chunking"])
    paper_style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.5), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(len(FRAGMENT_ROWS))[::-1].astype(float)
    y[-1] -= 0.4  # a gap between LegalBench-RAG and standalone CUAD
    offsets = np.linspace(0.21, -0.21, len(FRAGMENT_CHUNKINGS))
    for ax, column in zip(axes, ["share_intact", "mean_passage_len"]):
        for yi in y:
            ax.axhline(yi, color="#eeeeee", linewidth=0.6, zorder=0)
        for chunking, dy in zip(FRAGMENT_CHUNKINGS, offsets):
            color, marker = SERIES[chunking]
            values = [frag.loc[(src, chunking), column] for src, _ in FRAGMENT_ROWS]
            ax.scatter(values, y + dy, color=color, marker=marker, s=20, zorder=3, edgecolor="white", linewidth=0.4,
                       label=CHUNKING_NAMES[chunking])
        ax.tick_params(colors="#555555", length=2)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_xlim(0, 1.02)
    axes[0].set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[0].set_xlabel("share of gold spans inside one passage")
    axes[1].set_xlim(0, None)
    axes[1].set_xlabel("mean passage length (characters)")
    labels = [label if src in ("all", "cuad") else "   " + label for src, label in FRAGMENT_ROWS]
    axes[0].set_yticks(y, labels)
    for tick, (src, _) in zip(axes[0].get_yticklabels(), FRAGMENT_ROWS):
        tick.set_color("#000000" if src in ("all", "cuad") else "#555555")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"figure1_fragmentation.{ext}", dpi=600)
    plt.close(fig)


def figure3_candidates(read_rows: Reader, out: Path, scope_of: dict[str, str]) -> None:
    """Candidate recall (R_unique of the first-stage top n, no rerank): a marker
    at n = 50, the pool the reranker sees, and a line from n = 20 to n = 100."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = read_rows("summary")
    cand = summary[(summary["cut"] == "candidates") & (~summary["rerank"])].set_index(["dataset", "retriever", "chunking", "depth"])
    paper_style(plt)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4.8, 2.6), sharey=True)
    y = np.arange(len(RETRIEVERS))[::-1].astype(float)
    offsets = np.linspace(0.28, -0.28, len(CHUNKINGS))
    for ax, dataset in zip(axes, DATASETS):
        for yi in y:
            ax.axhline(yi, color="#eeeeee", linewidth=0.6, zorder=0)
        for chunking, dy in zip(CHUNKINGS, offsets):
            color, marker = SERIES[chunking]
            at = {n: np.array([cand.loc[(dataset, r, chunking, n), "recall_unique"] for r in RETRIEVERS]) for n in (20, 50, 100)}
            ax.hlines(y + dy, at[20], at[100], color=color, linewidth=1.1, alpha=0.7, zorder=2)
            ax.scatter(at[50], y + dy, color=color, marker=marker, s=16, zorder=3, edgecolor="white", linewidth=0.4,
                       label=CHUNKING_NAMES[chunking])
        ax.set_title(f"{DATASET_NAMES[dataset]} ({scope_of[dataset]} scope)", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel(r"$R^{\mathrm{unique}}$ of the first-stage top $n$")
        ax.tick_params(colors="#555555", length=2)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [RETRIEVER_NAMES[r] for r in RETRIEVERS])
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"figure3_candidates.{ext}", dpi=600)
    plt.close(fig)


def figure2_budget(read_rows: Reader, out: Path, scope_of: dict[str, str]) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = read_rows("summary")
    chars = summary[(summary["cut"] == "chars") & (~summary["rerank"])]
    # One retriever for both panels: the best mean R_unique over datasets and budgets.
    best = chars.groupby("retriever")["recall_unique"].mean().idxmax()
    data = chars[chars["retriever"] == best]

    paper_style(plt)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(4.8, 2.4))
    for ax, dataset in zip(axes, DATASETS):
        for chunking in CHUNKINGS:
            rows = data[(data["dataset"] == dataset) & (data["chunking"] == chunking)].sort_values("depth")
            if rows.empty:
                continue
            color, marker = SERIES[chunking]
            ax.plot(rows["depth"], rows["recall_unique"], color=color, marker=marker, markersize=4, linewidth=1.5,
                    label=CHUNKING_NAMES[chunking])
        ax.set_title(f"{DATASET_NAMES[dataset]} ({scope_of[dataset]} scope)", fontsize=8)
        ax.set_xlabel("Character budget $B$")
        ax.set_xticks(sorted(data["depth"].unique()))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.tick_params(colors="#555555")
    axes[0].set_ylabel(r"$R^{\mathrm{unique}}$ at budget $B$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),  # retriever named in the caption
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "svg", "pdf"):
        fig.savefig(out / f"figure2_budget.{ext}", dpi=600)
    plt.close(fig)
    return best


# --- numbers for the text ---------------------------------------------------

SLUG = {
    "LegalBench-RAG": "lbr", "LBR": "lbr", "CUAD": "cuad",
    "BM25": "bm25", "MPNet": "mpnet", "LEGAL-BERT": "legalbert", "BM25+MPNet": "hybmpnet", "BM25+LEGAL-BERT": "hyblegalbert",
    "Fixed": "fixed", "RCTS": "rcts", "A": "a", "B": "b", "C": "c",
    "LBR all": "lbr", "LBR CNLI": "contractnli", "LBR CUAD": "lbrcuad", "LBR MAUD": "maud", "LBR PQA": "privacyqa",
}


def signed(v: float) -> str:
    return f"+{v:.3f}" if v >= 0 else f"$-${-v:.3f}"


def plain(v: float) -> str:
    return f"{v:.3f}".replace("-", "$-$")


def numbers(outputs: dict[str, pd.DataFrame], read_rows: Reader) -> dict[str, str]:
    """Every number the text quotes, under keys like t3-lbr-mpnet-a-diff."""
    out: dict[str, str] = {}
    for row in outputs["table1_fragmentation"].to_dict("records"):
        c = SLUG[row["chunking"]]
        for col, v in row.items():
            if col in SLUG and col != "chunking":
                out[f"frag-{SLUG[col]}-{c}"] = f"{100 * v:.1f}\\%"
    frag = read_rows("fragmentation")
    for row in frag.to_dict("records"):
        slug = {"all": "lbr", "cuad": "cuad"}.get(row["source"], SOURCE_SLUGS.get(row["source"]))
        out[f"len-{slug}-{SLUG[CHUNKING_NAMES[row['chunking']]]}"] = f"{row['mean_passage_len']:,.0f}"
    t2 = outputs["table2_double_credit"]
    for row in t2.to_dict("records"):
        key = f"{row['family']}-{SLUG[row['dataset']]}-{SLUG[row['retriever']]}-{row['cut']}"
        out[f"{key}-r"] = signed(row["diff_R"])
        out[f"{key}-ru"] = signed(row["diff_R_unique"])
    for ds, rows in t2.groupby("dataset"):
        out[f"dirchanges-{SLUG[ds]}"] = str(int(rows["direction_changes"].sum()))
        out[f"settings-{SLUG[ds]}"] = str(int(rows["n"].sum()))
    t3 = outputs["table3_chunking_intervals"]
    for row in t3.to_dict("records"):
        key = f"t3-{SLUG[row['dataset']]}-{SLUG[row['retriever']]}-{SLUG[row['variant']]}"
        out[f"{key}-diff"] = signed(row["mean_diff"])
        out[f"{key}-ci"] = f"[{plain(row['ci_low'])}, {plain(row['ci_high'])}]"
        out[f"{key}-p"] = f"{row['p_holm']:.3f}"
        out[f"queries-{SLUG[row['dataset']]}"] = f"{row['n_queries']:,}"
        out[f"docs-{SLUG[row['dataset']]}"] = f"{row['n_docs']:,}"
    for ds, rows in t3.groupby("dataset"):
        out[f"t3sig-{SLUG[ds]}"] = str(int(rows["significant"].astype(str).eq("True").sum()))
        out[f"t3all-{SLUG[ds]}"] = str(len(rows))
    for row in outputs["table4a_candidates"].to_dict("records"):
        for col, v in row.items():
            if col not in ("retriever", "chunking"):
                ds, n = col.rsplit(" ", 1)
                out[f"cand-{SLUG[ds]}-{SLUG[row['retriever']]}-{SLUG[row['chunking']]}-{n}"] = plain(v)
    for row in outputs["table4b_rerank"].to_dict("records"):
        key = f"rr-{SLUG[row['dataset']]}-{SLUG[row['retriever']]}-{SLUG[row['chunking']]}"
        for field in ("recall_first", "recall_rerank", "gained", "lost", "missed_candidates", "missed_order"):
            out[f"{key}-{field.replace('_', '')}"] = plain(row[field])
    for row in outputs["table5_scope"].to_dict("records"):
        key = f"scope-{SLUG[row['dataset']]}-{SLUG[row['retriever']]}-{SLUG[row['chunking']]}"
        out[f"{key}-corpus"] = plain(row["corpus"])
        out[f"{key}-document"] = plain(row["document"])
    comp = read_rows("comparisons")
    comp = comp[(comp["metric"] == "recall") & comp["cut"].isin(["k", "chars"])]
    for (ds, family), rows in comp.groupby(["dataset", "family"]):
        key = f"{family}-{SLUG[DATASET_NAMES[ds]]}"
        out[f"dc-{key}"] = str(int(rows["direction_changes"].sum()))
        out[f"n-{key}"] = str(len(rows))
        # R_k says the variant is worse, R_unique says it is better: double credit favoured the baseline.
        out[f"dcbase-{key}"] = str(int(((rows["diff"] < 0) & (rows["diff_unique"] > 0)).sum()))
    chunk = comp[(comp["family"] == "chunking") & (comp["rerank"].astype(str) == "False")]
    for row in chunk.to_dict("records"):
        key = "-".join([
            SLUG[DATASET_NAMES[row["dataset"]]], SLUG[RETRIEVER_NAMES[row["retriever"]]],
            SLUG[CHUNKING_NAMES[row["baseline"]]], SLUG[CHUNKING_NAMES[row["variant"]]], f"{row['cut']}{row['depth']}",
        ])
        out[f"cmp-{key}-r"] = signed(row["diff"])
        out[f"cmp-{key}-ru"] = signed(row["diff_unique"])
    for row in read_rows("summary").to_dict("records"):
        key = "-".join([
            SLUG[DATASET_NAMES[row["dataset"]]], SLUG[RETRIEVER_NAMES[row["retriever"]]], SLUG[CHUNKING_NAMES[row["chunking"]]],
            "rr" if row["rerank"] else "first", f"{row['cut']}{row['depth']}",
        ])
        out[f"ru-{key}"] = plain(row["recall_unique"])
    best = read_rows("best")
    best = best[best["cut"].isin(["k", "chars"])]
    for ds, rows in best.groupby("dataset"):
        out[f"bestrerank-{SLUG[DATASET_NAMES[ds]]}"] = str(int(rows["best"].str.endswith("/rerank").sum()))
        out[f"bestall-{SLUG[DATASET_NAMES[ds]]}"] = str(len(rows))
        for row in rows.to_dict("records"):
            chunking, retriever, rerank = row["best"].split("/")
            name = f"{CHUNKING_NAMES[chunking]}, {RETRIEVER_NAMES[retriever]}{' + rerank' if rerank == 'rerank' else ''}"
            key = f"{SLUG[DATASET_NAMES[ds]]}-{row['cut']}-{row['depth']}"
            out[f"best-{key}"] = name
            out[f"bestval-{key}"] = plain(row["recall_unique"])
    return out


def write_numbers(path: Path, values: dict[str, str], scope_of: dict[str, str]) -> None:
    """\\res{key} prints a value; an unknown key prints ??key?? in red."""
    lines = [
        "% Generated by python -m src.eval.paper_tables; do not edit.",
        f"% Scopes: {scope_of}",
        r"\makeatletter",
        r"\providecommand{\res}[1]{\@ifundefined{res@#1}{\textcolor{red}{??#1??}}{\@nameuse{res@#1}}}",
    ]
    lines += [f"\\@namedef{{res@{k}}}{{{v}}}" for k, v in sorted(values.items())]
    lines.append(r"\makeatother")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True, help="Corpus-scope run, e.g. runs/paper2-corpus")
    parser.add_argument("--doc", type=Path, required=True, help="Document-scope run, e.g. runs/paper2-doc-fixed")
    parser.add_argument("--other-scope", action="store_true", help="Read each dataset from its non-main scope")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats-dir", default="tables-perm100k", help="Folder of each run holding stats_*.csv")
    parser.add_argument("--latex-out", type=Path, help="Also copy the .tex files and the figure PDF here (the paper folder)")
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
        "table3_chunking": table3_compact(compact3),
        "table3_chunking_intervals": long3,
        "table4a_candidates": table4a_candidates(read_rows),
        "table4b_rerank": table4b_rerank(read_rows, args.budget),
        "table5_scope": table5_scope(runs, args.budget),
    }
    outputs["table2_compact"] = table2_compact(outputs["table2_double_credit"])
    outputs["table4b_compact"] = table4b_compact(outputs["table4b_rerank"])
    outputs["table5_compact"] = table5_compact(outputs["table5_scope"])
    subsets = read_subsets(runs[scope_of["legalbenchrag"]])
    if subsets is not None:
        outputs["table6_subsets"] = table6_subsets(subsets[0])
    for name, df in outputs.items():
        write(args.out, name, df)
        print(f"{name}: {len(df)} rows", flush=True)
    values = numbers(outputs, read_rows)
    if subsets is not None:
        values.update(subset_numbers(*subsets))
    values.update(candidate_budget_numbers({d: runs[scope_of[d]] for d in DATASETS}))
    values.update(parent_window_numbers({d: runs[scope_of[d]] for d in DATASETS}, read_rows("summary")))
    write_numbers(args.out / "numbers.tex", values, scope_of)
    print(f"numbers.tex: {len(values)} values", flush=True)
    best = figure2_budget(read_rows, args.out, scope_of)
    print(f"figure2_budget: {best}", flush=True)
    figure4_rerank(read_rows, args.out, scope_of, args.budget)
    figure1_fragmentation(read_rows, args.out)
    print("figure1_fragmentation", flush=True)
    print("figure4_rerank", flush=True)
    figure3_candidates(read_rows, args.out, scope_of)
    print("figure3_candidates", flush=True)
    print(f"Wrote {args.out}", flush=True)
    if args.latex_out:
        args.latex_out.mkdir(parents=True, exist_ok=True)
        files = {name: target for name, target in PAPER_FILES.items() if (args.out / name).exists()}
        for name, target in files.items():
            shutil.copy2(args.out / name, args.latex_out / target)
        print(f"Copied {len(files)} LaTeX files to {args.latex_out}", flush=True)


if __name__ == "__main__":
    main()
