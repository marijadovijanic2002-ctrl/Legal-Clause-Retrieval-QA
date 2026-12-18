"""Tables, figures and numbers for paper 1 on the full collections.

Paper 1 ("When Does Reranking Help?") keeps its grid and measures: fixed
windows and RCTS, five retrievers, reranking off and on, k in {1, 5, 10},
P_k and R_k of equation 2. Its numbers come from the full collections, as
paper 2's: LegalBench-RAG from the corpus-scope run, standalone CUAD from the
document-scope run (CUAD questions do not name a contract). The original
sample (75 queries) is kept for comparison, from ``runs/paper1-repro``.

    python -m src.eval.paper1_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \\
        --sample runs/paper1-repro --n-perm 100000 --out runs/paper1-tables --latex-out ../icist_1/tables

Statistics (document-level paired bootstrap and sign-flip test, Holm) are
those of ``src.eval.stats``, computed on this grid only: per setting, and per
retriever over its 12 settings with equal weights, as paper 1 averages them.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import stats

DATASETS = {"legalbenchrag": ("lbr", "LegalBench-RAG"), "cuad": ("cuad", "CUAD")}
CHUNKINGS = {"naive": ("fixed", "Fixed"), "rcts": ("rcts", "RCTS")}
RETRIEVERS = {  # paper 1 order
    "bm25": ("bm25", "BM25"),
    "dense_generic": ("mpnet", "MPNet"),
    "dense_legalbert": ("legalbert", "LEGAL-BERT"),
    "hybrid_generic": ("hybmpnet", "BM25 + MPNet"),
    "hybrid_legalbert": ("hyblegalbert", "BM25 + LEGAL-BERT"),
}
FIGURE_ORDER = ["dense_generic", "hybrid_generic", "hybrid_legalbert", "bm25", "dense_legalbert"]
DEPTHS = [1, 5, 10]
METRICS = {"precision": "p", "recall": "r"}
PAPER_FILES = ["numbers.tex", "table_runs.tex", "table_weights.tex", "table_changes.tex",
               "table_depth.tex", "table_best.tex", "recall.tex", "reranking.tex"]


def num(v: float, digits: int = 3) -> str:
    """Paper 1 style: .271, $-$.152."""
    s = f"{abs(v):.{digits}f}"
    s = s[1:] if s.startswith("0") else s
    return f"$-${s}" if v < 0 and float(s) != 0 else s


def sgn(v: float, digits: int = 3) -> str:
    s = num(abs(v), digits)
    return f"$-${s}" if v < 0 and float(s) != 0 else f"+{s}"


def read_per_query(run: Path, dataset: str) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(run / "tables" / "per_query.csv", chunksize=2_000_000,
                             dtype={"query_id": str, "doc_id": str}):
        keep = ((chunk["dataset"] == dataset) & chunk["chunking"].isin(list(CHUNKINGS))
                & (chunk["cut"] == "k") & chunk["depth"].isin(DEPTHS))
        parts.append(chunk[keep])
    df = pd.concat(parts, ignore_index=True)
    df["rerank"] = df["rerank"].astype(str) == "True"
    print(f"paper1_tables: {run.name} {dataset}: {len(df)} rows, {df['query_id'].nunique()} queries", flush=True)
    return df


def levels(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "chunking", "retriever", "rerank", "depth"]
    return df.groupby(keys)[list(METRICS)].mean().reset_index()


def picture(values: dict[str, dict[str, float]], signed: bool, scale: float) -> str:
    """The bar figures of paper 1 (picture environment), one panel per collection."""
    lines = [r"\begin{picture}(340,124)"]

    def put(x, y, body):
        lines.append(r"\put(%.2f,%.2f){%s}" % (x, y, body))

    for i, r in enumerate(FIGURE_ORDER):
        put(0, 94 - 20 * i, r"\makebox(0,0)[l]{%s}" % RETRIEVERS[r][1])
    for j, ds in enumerate(DATASETS):
        start = 100 + 124 * j
        zero = start + (66 if signed else 0)
        put(start + 57, 116, r"\makebox(0,0)[c]{\textbf{%s}}" % DATASETS[ds][1])
        put(zero, 5, r"\rule{.4pt}{99pt}")
        for i, r in enumerate(FIGURE_ORDER):
            v = values[ds][r]
            w, y = v * scale, 94 - 20 * i
            put(min(zero, zero + w), y - 3, r"\rule{%.2fpt}{6pt}" % abs(w))
            text = ("$%s$" % format(v, "+.3f")) if signed else ("$%.3f$" % v)
            side = "l" if v >= 0 else "r"
            put(zero + w + (3 if v >= 0 else -3), y, r"\makebox(0,0)[%s]{%s}" % (side, text))
    lines.append(r"\end{picture}")
    return "\n".join(lines) + "\n"


def tabular(columns: str, header: list[str], rows: list[list[str]], groups: list[int] | None = None) -> str:
    out = [r"\begin{tabular}{%s}" % columns, r"\hline", *header, r"\hline"]
    for i, row in enumerate(rows):
        out.append(" & ".join(row) + r"\\")
        if groups and i + 1 in groups:
            out.append(r"\hline")
    if not groups or len(rows) not in groups:
        out.append(r"\hline")
    out.append(r"\end{tabular}")
    return "\n".join(out) + "\n"


def bold_max(cells: list[float]) -> list[str]:
    best = max(cells)
    return [r"\textbf{%s}" % num(v) if v == best else num(v) for v in cells]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True, help="LegalBench-RAG run (corpus scope)")
    parser.add_argument("--doc", type=Path, required=True, help="CUAD run (document scope)")
    parser.add_argument("--sample", type=Path, required=True, help="Paper 1 sample run (paper1-repro)")
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latex-out", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    full = pd.concat([read_per_query(args.corpus, "legalbenchrag"), read_per_query(args.doc, "cuad")], ignore_index=True)
    lv = levels(full)
    lv.to_csv(args.out / "levels.csv", index=False)
    sample_lv = levels(pd.read_csv(args.sample / "tables" / "per_query.csv", dtype={"query_id": str, "doc_id": str})
                       .query("cut == 'k' and chunking in @CHUNKINGS and depth in @DEPTHS")
                       .assign(rerank=lambda d: d["rerank"].astype(str) == "True"))

    print(f"paper1_tables: statistics, {args.n_perm} permutations", flush=True)
    rows = full[stats.CONFIG_FIELDS + ["query_id", "doc_id"] + list(stats.METRICS)].to_dict("records")
    result = stats.compute(rows, n_boot=args.n_boot, n_perm=args.n_perm)
    settings = pd.DataFrame(result["stats_comparisons"])
    pooled = pd.DataFrame(result["stats_contrasts"])
    settings.to_csv(args.out / "stats_comparisons.csv", index=False)
    pooled.to_csv(args.out / "stats_contrasts.csv", index=False)

    out: dict[str, str] = {}
    nq = full.groupby("dataset")["query_id"].nunique()
    nd = full.groupby("dataset")["doc_id"].nunique()
    for ds, (slug, _) in DATASETS.items():
        out[f"q-{slug}"] = f"{nq[ds]:,}"
        out[f"docs-{slug}"] = f"{nd[ds]:,}"
    out["q-all"] = f"{nq.sum():,}"
    weight_lbr = nq["legalbenchrag"] / nq.sum()
    out["weightgap"] = f"{abs(weight_lbr - 0.5):.3f}".lstrip("0")

    # Configuration levels.
    for row in lv.to_dict("records"):
        key = "-".join([DATASETS[row["dataset"]][0], CHUNKINGS[row["chunking"]][0], RETRIEVERS[row["retriever"]][0],
                        "rr" if row["rerank"] else "first", f"k{row['depth']}"])
        for m, s in METRICS.items():
            out[f"v-{key}-{s}"] = num(row[m], 4)

    # Means per retriever: per collection over 12 settings, overall with equal collection weights.
    by_ds = lv.groupby(["retriever", "dataset"])[list(METRICS)].mean()
    overall = by_ds.groupby("retriever").mean()
    sample_overall = sample_lv.groupby(["retriever", "dataset"])[list(METRICS)].mean().groupby("retriever").mean()
    for r, (rs, _) in RETRIEVERS.items():
        for m, s in METRICS.items():
            out[f"all-{rs}-{s}"] = num(overall.loc[r, m])
            out[f"sample-{rs}-{s}"] = num(sample_overall.loc[r, m])
            for ds, (dss, _) in DATASETS.items():
                out[f"m-{dss}-{rs}-{s}"] = num(by_ds.loc[(r, ds), m], 4)
            qw = weight_lbr * by_ds.loc[(r, "legalbenchrag"), m] + (1 - weight_lbr) * by_ds.loc[(r, "cuad"), m]
            out[f"qw-{rs}-{s}"] = num(qw, 4)
    # CUAD weight at which the second retriever overtakes the first (None if it never does).
    for m, s in METRICS.items():
        order = overall[m].sort_values(ascending=False).index
        top, second = order[0], order[1]
        d_l = by_ds.loc[(top, "legalbenchrag"), m] - by_ds.loc[(second, "legalbenchrag"), m]
        d_c = by_ds.loc[(top, "cuad"), m] - by_ds.loc[(second, "cuad"), m]
        out[f"flipw-{s}"] = f"{100 * d_l / (d_l - d_c):.0f}\\%" if d_l * d_c < 0 else "none"
        out[f"weight-lbr"] = f"{100 * weight_lbr:.1f}\\%"
    rank = overall["recall"].sort_values(ascending=False).index
    out["top-r"], out["second-r"] = RETRIEVERS[rank[0]][1], RETRIEVERS[rank[1]][1]
    rank_p = overall["precision"].sort_values(ascending=False).index
    out["top-p"], out["second-p"] = RETRIEVERS[rank_p[0]][1], RETRIEVERS[rank_p[1]][1]

    # Pooled and per-setting changes for reranking and splitting.
    fam = {"rerank": ("rr", "False", "True"), "chunking": ("sp", "naive", "rcts")}
    pooled_k = pooled[(pooled["cut"] == "k") & pooled["metric"].isin(list(METRICS))]
    set_k = settings[(settings["cut"] == "k") & settings["metric"].isin(list(METRICS))]
    change_rows = []
    for r, (rs, name) in RETRIEVERS.items():
        cells = [name]
        for family, (fs, base, var) in fam.items():
            for m, s in METRICS.items():
                p = pooled_k[(pooled_k["family"] == family) & (pooled_k["retriever"] == r) & (pooled_k["metric"] == m)
                             & (pooled_k["baseline"].astype(str) == base) & (pooled_k["variant"].astype(str) == var)].iloc[0]
                st = set_k[(set_k["family"] == family) & (set_k["retriever"] == r) & (set_k["metric"] == m)
                           & (set_k["baseline"].astype(str) == base) & (set_k["variant"].astype(str) == var)]
                sig = bool(p["significant"])
                key = f"{fs}-{rs}-{s}"
                out[f"{key}-diff"] = sgn(p["mean_diff"])
                out[f"{key}-ci"] = f"[{num(p['ci_low'])}, {num(p['ci_high'])}]"
                out[f"{key}-npos"] = str(int((st["mean_diff"] > 0).sum()))
                out[f"{key}-nsigpos"] = str(int(((st["mean_diff"] > 0) & st["significant"].astype(bool)).sum()))
                out[f"{key}-nsigneg"] = str(int(((st["mean_diff"] < 0) & st["significant"].astype(bool)).sum()))
                out[f"{key}-nsettings"] = str(len(st))
                cells += [sgn(p["mean_diff"]) + ("*" if sig else ""), str(int((st["mean_diff"] > 0).sum()))]
                for ds, (dss, _) in DATASETS.items():
                    part = st[st["dataset"] == ds]
                    out[f"{fs}ds-{dss}-{rs}-{s}"] = sgn(part["mean_diff"].mean())
                    out[f"{fs}ds-{dss}-{rs}-{s}-nsigpos"] = str(int(((part["mean_diff"] > 0) & part["significant"].astype(bool)).sum()))
                    out[f"{fs}ds-{dss}-{rs}-{s}-nsigneg"] = str(int(((part["mean_diff"] < 0) & part["significant"].astype(bool)).sum()))
        change_rows.append(cells)
    for family, (fs, _, _) in fam.items():
        for m, s in METRICS.items():
            st = set_k[(set_k["family"] == family) & (set_k["metric"] == m)]
            out[f"{fs}-sig-{s}"] = str(int(st["significant"].astype(bool).sum()))
            out[f"{fs}-all-{s}"] = str(len(st))

    # Best configuration per collection and cutoff, as paper 1's Table 5.
    best_rows, groups, n_rr = [], [], 0
    for ds, (dss, dname) in DATASETS.items():
        first = True
        for k in DEPTHS:
            part = lv[(lv["dataset"] == ds) & (lv["depth"] == k)]
            bp, br = part.loc[part["precision"].idxmax()], part.loc[part["recall"].idxmax()]
            winners = [(bp, "Both")] if bp.name == br.name else [(bp, "$P$"), (br, "$R$")]
            for row, label in winners:
                n_rr += int(row["rerank"])
                best_rows.append([dname if first else "", str(k), CHUNKINGS[row["chunking"]][1],
                                  RETRIEVERS[row["retriever"]][1] + (" + rerank" if row["rerank"] else ""),
                                  num(row["precision"], 4), num(row["recall"], 4), label])
                first = False
                key = f"{dss}-k{k}-{'both' if label == 'Both' else label.strip('$').lower()}"
                out[f"best-{key}"] = f"{CHUNKINGS[row['chunking']][1]}, {RETRIEVERS[row['retriever']][1]}" + (
                    " + rerank" if row["rerank"] else "")
        groups.append(len(best_rows))
    out["best-nrerank"] = str(n_rr)
    out["best-nrows"] = str(len(best_rows))

    # Mean recall change after reranking per collection (figure) and mean recall (figure).
    first_vs = lv.pivot_table(index=["dataset", "retriever"], columns="rerank", values="recall")
    rr_fig = {ds: {r: first_vs.loc[(ds, r), True] - first_vs.loc[(ds, r), False] for r in RETRIEVERS} for ds in DATASETS}
    rec_fig = {ds: {r: by_ds.loc[(r, ds), "recall"] for r in RETRIEVERS} for ds in DATASETS}
    for ds, (dss, _) in DATASETS.items():
        for r, (rs, _) in RETRIEVERS.items():
            out[f"rrfig-{dss}-{rs}"] = sgn(rr_fig[ds][r])
    sample_vs = sample_lv.pivot_table(index=["dataset", "retriever"], columns="rerank", values="recall")
    for ds, (dss, _) in DATASETS.items():
        diffs = {r: sample_vs.loc[(ds, r), True] - sample_vs.loc[(ds, r), False] for r in RETRIEVERS}
        for r, (rs, _) in RETRIEVERS.items():
            out[f"samplerr-{dss}-{rs}"] = sgn(diffs[r])
        out[f"samplerr-{dss}-nneg"] = str(sum(v < 0 for v in diffs.values()))
        out[f"rrfig-{dss}-nneg"] = str(sum(v < 0 for v in rr_fig[ds].values()))
    rec_scale = 90 / max(v for d in rec_fig.values() for v in d.values())
    rr_scale = 42 / max(abs(v) for d in rr_fig.values() for v in d.values())

    files = {
        "recall.tex": picture(rec_fig, signed=False, scale=rec_scale),
        "reranking.tex": picture(rr_fig, signed=True, scale=rr_scale),
        "table_runs.tex": tabular(
            "lrrrr",
            [r"&\multicolumn{2}{c}{Sample (60/15)}&\multicolumn{2}{c}{Full (%s/%s)}\\" % (out["q-lbr"], out["q-cuad"]),
             r"Retriever & $P$ & $R$ & $P$ & $R$\\"],
            [list(t) for t in zip([n for _, n in RETRIEVERS.values()],
                                  bold_max([sample_overall.loc[r, "precision"] for r in RETRIEVERS]),
                                  bold_max([sample_overall.loc[r, "recall"] for r in RETRIEVERS]),
                                  bold_max([overall.loc[r, "precision"] for r in RETRIEVERS]),
                                  bold_max([overall.loc[r, "recall"] for r in RETRIEVERS]))]),
        "table_weights.tex": tabular(
            "lrrrrrr",
            [r"&\multicolumn{2}{c}{LegalBench-RAG}&\multicolumn{2}{c}{CUAD}&\multicolumn{2}{c}{Query-weighted}\\",
             r"Retriever & $P$ & $R$ & $P$ & $R$ & $P$ & $R$\\"],
            [[n] + [out[f"m-lbr-{rs}-p"], out[f"m-lbr-{rs}-r"], out[f"m-cuad-{rs}-p"], out[f"m-cuad-{rs}-r"],
                    out[f"qw-{rs}-p"], out[f"qw-{rs}-r"]] for rs, n in RETRIEVERS.values()]),
        "table_changes.tex": tabular(
            "lrrrrrrrr",
            [r"&\multicolumn{4}{c}{Reranking}&\multicolumn{4}{c}{Splitting}\\",
             r"Retriever & $\Delta P$ & $n_P$ & $\Delta R$ & $n_R$ & $\Delta P$ & $n_P$ & $\Delta R$ & $n_R$\\"],
            change_rows),
        "table_depth.tex": tabular(
            "llrrrrrr",
            [r"&&\multicolumn{2}{c}{$k=1$}&\multicolumn{2}{c}{$k=5$}&\multicolumn{2}{c}{$k=10$}\\",
             r"Collection & Method & $P$ & $R$ & $P$ & $R$ & $P$ & $R$\\"],
            [[dname if i == 0 else "", name] + [out[f"v-{dss}-rcts-{rs}-first-k{k}-{s}"] for k in DEPTHS for s in "pr"]
             for dss, dname in DATASETS.values() for i, (rs, name) in enumerate([("mpnet", "MPNet"), ("hybmpnet", "Hybrid")])],
            groups=[2, 4]),
        "table_best.tex": tabular("lrllrrl", [r"Collection & $k$ & Splitter & Retriever & $P$ & $R$ & Best for\\"],
                                  best_rows, groups=groups),
    }
    for name, text in files.items():
        (args.out / name).write_text(text, encoding="utf-8")
    lines = ["% Generated by python -m src.eval.paper1_tables; do not edit.", r"\makeatletter",
             r"\providecommand{\res}[1]{\@ifundefined{res@#1}{\textbf{??#1??}}{\@nameuse{res@#1}}}"]
    lines += [f"\\@namedef{{res@{k}}}{{{v}}}" for k, v in sorted(out.items())]
    lines.append(r"\makeatother")
    (args.out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"paper1_tables: {len(out)} numbers, {len(files)} files in {args.out}", flush=True)
    if args.latex_out:
        args.latex_out.mkdir(parents=True, exist_ok=True)
        for name in PAPER_FILES:
            shutil.copy2(args.out / name, args.latex_out / name)
        print(f"paper1_tables: copied {len(PAPER_FILES)} files to {args.latex_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
