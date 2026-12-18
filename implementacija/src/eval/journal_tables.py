"""Appendix tables and text numbers for the journal article, read only from run outputs.

    python -m src.eval.journal_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \\
        --out runs/journal-tables-v2 --latex-out ../journal/tables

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
- appendix_template_ablation: A2 query-template ablation on standalone CUAD
  (``runs/a2-template-ablation/tables``): R_unique at B = 2500 without
  reranking, reranked with the original query and with the "Details" part
  only, and the three paired differences (* = significant after Holm).
- appendix_template_categories (+ template_category_effects.csv): the same
  three comparisons per CUAD category, paired by query, bootstrap and
  sign-flip test over contracts, Holm over the 41 categories of each
  comparison, setting and metric (cuad_categories.category_effects).
- appendix_expansion: A3 effect of adding definitions, reference targets or
  both on R_unique at B = 2500, per dataset and setting; for CUAD also the
  query-weighted effect without the four preamble categories (from
  ``expansion/{effects,category_effects}.csv``).
- appendix_expansion_categories: A3 effect per CUAD category, mean over the
  30 settings, with the number of settings where it is significant.
- appendix_dataset_counts: queries and documents per source
  (``dataset_counts.csv`` of the corpus run).

numbers.tex defines \\res{key} like icist_2/tables/numbers.tex; keys.md lists
every key with its value and meaning. An existing, non-empty output folder is
refused unless --overwrite is given (runs/ is never overwritten by default).
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import cuad_categories as cc
from src.eval.paper_tables import CHUNKING_NAMES, DATASET_NAMES, RETRIEVER_NAMES, plain, signed, write

MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
CHUNKINGS = list(CHUNKING_NAMES)
RETRIEVERS = list(RETRIEVER_NAMES)
BUDGET = 2500

DS_SLUG = {"legalbenchrag": "lbr", "cuad": "cuad"}
CHUNK_SLUG = {"naive": "fixed", "rcts": "rcts", "struct_a": "a", "struct_b": "b", "struct_c": "c"}
RETR_SLUG = {"bm25": "bm25", "dense_generic": "mpnet", "dense_legalbert": "legalbert",
             "hybrid_generic": "hybmpnet", "hybrid_legalbert": "hyblegalbert"}
SOURCE_SLUG = {
    ("legalbenchrag", "all"): "lbr", ("legalbenchrag", "legalbenchrag_contractnli"): "contractnli",
    ("legalbenchrag", "legalbenchrag_cuad"): "lbrcuad", ("legalbenchrag", "legalbenchrag_maud"): "maud",
    ("legalbenchrag", "legalbenchrag_privacy_qa"): "privacyqa", ("cuad", "all"): "cuad",
}
SOURCE_NAMES = {"lbr": "LegalBench-RAG (all)", "contractnli": "ContractNLI", "lbrcuad": "CUAD (LBR part)",
                "maud": "MAUD", "privacyqa": "PrivacyQA", "cuad": "CUAD (standalone)"}

# A2 query-template ablation: rerank labels of runs/a2-template-ablation and the comparisons reported.
TEMPLATE_LEVELS = {"none": "none", "msmarco": "orig", "msmarco_details": "details"}
TEMPLATE_COMPARISONS = {  # slug -> (baseline, variant, column label)
    "orig": ("none", "msmarco", "rerank orig - none"),
    "details": ("none", "msmarco_details", "rerank Details - none"),
    "gain": ("msmarco", "msmarco_details", "Details - orig"),
}
TEMPLATE_CHUNKINGS = ["naive", "struct_a"]

# A3: categories whose gold text is the preamble (title, parties, dates).
PREAMBLE_CATEGORIES = ["Agreement Date", "Document Name", "Effective Date", "Parties"]
EXPANSION_MODES = ["defs", "refs", "both"]


class Numbers:
    """Text numbers with a one-line meaning each, for numbers.tex and keys.md."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.meanings: dict[str, str] = {}

    def add(self, key: str, value: str, meaning: str) -> None:
        if key in self.values and self.values[key] != value:
            raise ValueError(f"key {key} defined twice with different values")
        self.values[key] = value
        self.meanings[key] = meaning

    def update(self, other: "Numbers") -> None:
        for k, v in other.values.items():
            self.add(k, v, other.meanings[k])


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def star(v: float, significant: bool) -> str:
    return f"{v:+.3f}{'*' if significant else ''}"


def ci(lo: float, hi: float) -> str:
    return f"[{plain(lo)}, {plain(hi)}]"


def as_bool(col: pd.Series) -> pd.Series:
    return col.astype(str) == "True"


# --- existing appendix tables ------------------------------------------------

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


def category_numbers(table: pd.DataFrame) -> Numbers:
    n = Numbers()
    n.add("a2-ncats", str(len(table)), "A2: number of CUAD categories")
    for name, key in (("rerank Fixed", "rrfixed"), ("rerank A", "rra"), ("A - Fixed", "afixed")):
        n.add(f"a2-{key}-negcats", str(int((table[f"{name} sig-"] > 0).sum())),
              f"A2: categories where '{name}' (R_unique, B=2500) is significantly negative for >=1 retriever")
        n.add(f"a2-{key}-poscats", str(int((table[f"{name} sig+"] > 0).sum())),
              f"A2: categories where '{name}' is significantly positive for >=1 retriever")
    return n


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


def lift_numbers(path: Path) -> Numbers:
    n = Numbers()
    if not path.exists():
        return n
    df = pd.read_csv(path)
    df = df[(df["cut"] == "chars") & (df["depth"] == BUDGET) & df["chunking"].isin(["naive", "struct_a"])]
    for row in df.to_dict("records"):
        key = f"lift-{DS_SLUG[row['dataset']]}-{CHUNK_SLUG[row['chunking']]}-{RETR_SLUG[row['retriever']]}"
        n.add(f"{key}-share", f"{100 * row['lifted_share_of_recall']:.0f}\\%",
              "O4.3: share of reranked R_unique (B=2500) covered only by first-stage ranks 11-50")
    return n


# --- dataset counts ----------------------------------------------------------

def counts_table(counts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in counts.to_dict("records"):
        s = SOURCE_SLUG.get((row["dataset"], row["source"]))
        if s is not None:
            rows.append({"source": SOURCE_NAMES[s], "queries": int(row["n_queries"]),
                         "documents": int(row["n_documents"])})
    order = [SOURCE_NAMES[s] for s in ("contractnli", "lbrcuad", "maud", "privacyqa", "lbr", "cuad")]
    return pd.DataFrame(rows).set_index("source").loc[order].reset_index()


def counts_numbers(counts: pd.DataFrame) -> Numbers:
    n = Numbers()
    for row in counts.to_dict("records"):
        s = SOURCE_SLUG.get((row["dataset"], row["source"]))
        if s is None:
            continue
        n.add(f"n-queries-{s}", f"{int(row['n_queries']):,}", f"queries in {SOURCE_NAMES[s]}")
        n.add(f"n-docs-{s}", f"{int(row['n_documents']):,}", f"documents in {SOURCE_NAMES[s]}")
    return n


# --- A2 query-template ablation ---------------------------------------------

def template_rows(comp: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    """stats_comparisons rows at B = budget, R_unique, one per (chunking, retriever, comparison)."""
    comp = comp[(comp["cut"] == "chars") & (comp["depth"] == budget) & (comp["metric"] == "recall_unique")]
    parts = []
    for key, (base, var, _) in TEMPLATE_COMPARISONS.items():
        rows = comp[(comp["baseline"] == base) & (comp["variant"] == var)].copy()
        rows["comparison"] = key
        parts.append(rows)
    out = pd.concat(parts, ignore_index=True)
    out["significant"] = as_bool(out["significant"])
    return out


def template_table(comp: pd.DataFrame, summary: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    rows = template_rows(comp, budget)
    s = summary[(summary["cut"] == "chars") & (summary["depth"] == budget)]
    out = []
    for chunking in TEMPLATE_CHUNKINGS:
        for retriever in RETRIEVERS:
            rec = {"chunking": CHUNKING_NAMES[chunking], "retriever": RETRIEVER_NAMES[retriever]}
            for level, label in (("none", "no rerank"), ("msmarco", "rerank orig"), ("msmarco_details", "rerank Details")):
                v = s[(s["chunking"] == chunking) & (s["retriever"] == retriever) & (s["rerank"] == level)]["recall_unique"]
                rec[label] = float(v.iloc[0]) if len(v) else np.nan
            for key, (_, _, label) in TEMPLATE_COMPARISONS.items():
                r = rows[(rows["chunking"] == chunking) & (rows["retriever"] == retriever) & (rows["comparison"] == key)]
                rec[label] = star(float(r["mean_diff"].iloc[0]), bool(r["significant"].iloc[0])) if len(r) else "--"
            out.append(rec)
    return pd.DataFrame(out)


def template_numbers(comp: pd.DataFrame, summary: pd.DataFrame, budget: int = BUDGET) -> Numbers:
    n = Numbers()
    rows = template_rows(comp, budget)
    for row in rows.to_dict("records"):
        key = f"tmpl-{CHUNK_SLUG[row['chunking']]}-{RETR_SLUG[row['retriever']]}-{row['comparison']}"
        what = TEMPLATE_COMPARISONS[row["comparison"]][2]
        n.add(f"{key}-diff", signed(row["mean_diff"]), f"A2 template: {what}, R_unique B={budget}, mean paired difference")
        n.add(f"{key}-ci", ci(row["ci_low"], row["ci_high"]), f"A2 template: {what}, 95% doc bootstrap CI")
    for key, rs in rows.groupby("comparison"):
        what = TEMPLATE_COMPARISONS[key][2]
        n.add(f"tmpl-{key}-min", signed(rs["mean_diff"].min()), f"A2 template: smallest '{what}' over 10 settings")
        n.add(f"tmpl-{key}-max", signed(rs["mean_diff"].max()), f"A2 template: largest '{what}' over 10 settings")
        n.add(f"tmpl-{key}-nsig", str(int(rs["significant"].sum())), f"A2 template: settings where '{what}' is significant (Holm)")
        n.add(f"tmpl-{key}-npos", str(int((rs["mean_diff"] > 0).sum())), f"A2 template: settings where '{what}' > 0")
        n.add(f"tmpl-{key}-n", str(len(rs)), "A2 template: settings compared (splitter x retriever)")
    s = summary[(summary["cut"] == "chars") & (summary["depth"] == budget)]
    for row in s[s["chunking"].isin(TEMPLATE_CHUNKINGS)].to_dict("records"):
        key = f"tmpl-{CHUNK_SLUG[row['chunking']]}-{RETR_SLUG[row['retriever']]}-{TEMPLATE_LEVELS[row['rerank']]}-ru"
        n.add(key, plain(row["recall_unique"]), f"A2 template: R_unique at B={budget} ({row['rerank']})")
    return n


def load_template_per_query(path: Path, budget: int = BUDGET) -> pd.DataFrame:
    cols = ["dataset", "chunking", "retriever", "rerank", "cut", "depth", "query_id", "doc_id", *cc.METRICS]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=2_000_000):
        parts.append(chunk[(chunk["dataset"] == "cuad") & (chunk["cut"] == "chars") & (chunk["depth"] == budget)])
    df = pd.concat(parts, ignore_index=True)
    df["rerank"] = df["rerank"].astype(str)
    df["category"] = df["query_id"].map(cc.category)
    return df


def template_pairs(retrievers: list[str]) -> list[dict]:
    """One effect name per comparison, so that cc.apply_holm keeps them in separate families."""
    return [
        {"effect": f"template-{key}", "retriever": r, "chunking": c, "baseline": (c, base), "variant": (c, var)}
        for key, (base, var, _) in TEMPLATE_COMPARISONS.items() for c in TEMPLATE_CHUNKINGS for r in retrievers
    ]


def template_category_effects(df: pd.DataFrame, n_boot: int, n_perm: int, seed: int, log=print) -> pd.DataFrame:
    pairs = template_pairs(sorted(df["retriever"].unique()))
    effects: list[dict] = []
    categories = sorted(df["category"].unique())
    started = time.time()
    for i, cat in enumerate(categories, 1):
        effects += cc.category_effects(cat, df[df["category"] == cat], pairs, n_boot, n_perm, seed + i)
        log(f"journal_tables: template categories {i}/{len(categories)} {cat} ({time.time() - started:.0f} s)")
    cc.apply_holm(effects)
    out = pd.DataFrame(effects, columns=cc.EFFECT_FIELDS)
    out["comparison"] = out["effect"].str.removeprefix("template-")
    return out


def template_category_table(effects: pd.DataFrame) -> pd.DataFrame:
    e = effects[effects["metric"] == "recall_unique"]
    out = e.groupby("category")["n_queries"].first().rename("queries").to_frame()
    for key, (_, _, label) in TEMPLATE_COMPARISONS.items():
        g = e[e["comparison"] == key].groupby("category")
        out[label] = g["mean_diff"].mean()
        out[f"{label} sig+"] = g.apply(lambda x: int((x["significant"] & (x["mean_diff"] > 0)).sum()))
        out[f"{label} sig-"] = g.apply(lambda x: int((x["significant"] & (x["mean_diff"] < 0)).sum()))
    return out.reset_index().sort_values(TEMPLATE_COMPARISONS["orig"][2]).reset_index(drop=True)


def template_category_numbers(table: pd.DataFrame) -> Numbers:
    n = Numbers()
    n.add("tmplcat-n", str(len(table)), "A2 template: CUAD categories")
    for key, (_, _, label) in TEMPLATE_COMPARISONS.items():
        n.add(f"tmplcat-{key}-negcats", str(int((table[f"{label} sig-"] > 0).sum())),
              f"A2 template: categories where '{label}' is significantly negative in >=1 of 10 settings (Holm over categories)")
        n.add(f"tmplcat-{key}-poscats", str(int((table[f"{label} sig+"] > 0).sum())),
              f"A2 template: categories where '{label}' is significantly positive in >=1 of 10 settings")
        n.add(f"tmplcat-{key}-negmean", str(int((table[label] < 0).sum())),
              f"A2 template: categories whose mean '{label}' over 10 settings is negative")
        for row in table.to_dict("records"):
            n.add(f"tmplcat-{slug(row['category'])}-{key}", signed(row[label]),
                  f"A2 template: {row['category']}, mean '{label}' over 10 settings (R_unique, B=2500)")
    return n


# --- A3 definitions and references ------------------------------------------

def expansion_rows(effects: dict[str, pd.DataFrame], budget: int = BUDGET) -> pd.DataFrame:
    parts = []
    for dataset, e in effects.items():
        e = e[(e["budget"] == budget) & (e["metric"] == "recall_unique")].copy()
        e["dataset"] = dataset
        parts.append(e)
    out = pd.concat(parts, ignore_index=True)
    out["rerank"] = as_bool(out["rerank"])
    out["significant"] = as_bool(out["significant"])
    return out


def preamble_effects(cat_effects: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    """Per (setting, mode): query-weighted mean effect over all categories and without the preamble ones."""
    e = cat_effects[(cat_effects["budget"] == budget) & (cat_effects["metric"] == "recall_unique")].copy()
    e["rerank"] = as_bool(e["rerank"])
    e["weighted"] = e["mean_diff"] * e["n_queries"]
    e["preamble"] = e["category"].isin(PREAMBLE_CATEGORIES)
    keys = ["chunking", "retriever", "rerank", "mode"]
    total = e.groupby(keys).agg(w=("weighted", "sum"), n=("n_queries", "sum"))
    rest = e[~e["preamble"]].groupby(keys).agg(w=("weighted", "sum"), n=("n_queries", "sum"))
    out = pd.DataFrame({"all": total["w"] / total["n"], "no_preamble": rest["w"] / rest["n"],
                        "n_queries": total["n"], "n_no_preamble": rest["n"]})
    return out.reset_index()


def expansion_table(rows: pd.DataFrame, pre: pd.DataFrame | None) -> pd.DataFrame:
    out = []
    for (dataset, chunking, retriever, rerank), g in rows.groupby(["dataset", "chunking", "retriever", "rerank"], sort=False):
        rec = {"dataset": DATASET_NAMES[dataset], "chunking": CHUNKING_NAMES[chunking],
               "retriever": RETRIEVER_NAMES[retriever], "rerank": "yes" if rerank else "no"}
        for mode in EXPANSION_MODES:
            r = g[g["mode"] == mode]
            rec[mode] = star(float(r["mean_diff"].iloc[0]), bool(r["significant"].iloc[0])) if len(r) else "--"
        if pre is not None:
            p = pre[(pre["chunking"] == chunking) & (pre["retriever"] == retriever) & (pre["rerank"] == rerank)
                    & (pre["mode"] == "defs")]
            rec["defs w/o preamble"] = float(p["no_preamble"].iloc[0]) if dataset == "cuad" and len(p) else np.nan
        out.append(rec)
    df = pd.DataFrame(out)
    order = {v: i for i, v in enumerate(DATASET_NAMES.values())}
    corder = {v: i for i, v in enumerate(CHUNKING_NAMES.values())}
    rorder = {v: i for i, v in enumerate(RETRIEVER_NAMES.values())}
    return df.sort_values(["dataset", "chunking", "retriever", "rerank"],
                          key=lambda c: c.map({**order, **corder, **rorder, "no": 0, "yes": 1})).reset_index(drop=True)


def expansion_numbers(rows: pd.DataFrame, pre: pd.DataFrame | None, budget: int = BUDGET) -> Numbers:
    n = Numbers()
    for row in rows.to_dict("records"):
        key = "-".join(["a3", DS_SLUG[row["dataset"]], CHUNK_SLUG[row["chunking"]], RETR_SLUG[row["retriever"]],
                        "rr" if row["rerank"] else "first", row["mode"]])
        n.add(f"{key}-diff", signed(row["mean_diff"]), f"A3: R_unique B={budget}, {row['mode']} minus no expansion")
        n.add(f"{key}-ci", ci(row["ci_low"], row["ci_high"]), f"A3: 95% doc bootstrap CI of {key}-diff")
    for (dataset, mode), g in rows.groupby(["dataset", "mode"]):
        key = f"a3-{DS_SLUG[dataset]}-{mode}"
        n.add(f"{key}-mean", signed(g["mean_diff"].mean()), f"A3: {mode} effect on {dataset}, mean over settings (B={budget})")
        n.add(f"{key}-min", signed(g["mean_diff"].min()), f"A3: smallest {mode} effect on {dataset} over settings")
        n.add(f"{key}-max", signed(g["mean_diff"].max()), f"A3: largest {mode} effect on {dataset} over settings")
        n.add(f"{key}-npos", str(int((g["significant"] & (g["mean_diff"] > 0)).sum())),
              f"A3: settings where {mode} raises R_unique significantly on {dataset} (Holm)")
        n.add(f"{key}-nneg", str(int((g["significant"] & (g["mean_diff"] < 0)).sum())),
              f"A3: settings where {mode} lowers R_unique significantly on {dataset} (Holm)")
        n.add(f"{key}-n", str(len(g)), f"A3: settings on {dataset} (splitter x retriever x rerank)")
    if pre is not None:
        n.add("a3-precats", ", ".join(PREAMBLE_CATEGORIES), "A3: the four preamble categories")
        n.add("a3-precats-queries", f"{int(pre['n_queries'].iloc[0] - pre['n_no_preamble'].iloc[0]):,}",
              "A3: CUAD queries in the four preamble categories")
        for mode, g in pre.groupby("mode"):
            key = f"a3-cuad-{mode}"
            n.add(f"{key}-mean-nopre", signed(g["no_preamble"].mean()),
                  f"A3: {mode} effect on CUAD without preamble categories, mean over settings")
            n.add(f"{key}-min-nopre", signed(g["no_preamble"].min()), f"A3: smallest {mode} effect without preamble")
            n.add(f"{key}-max-nopre", signed(g["no_preamble"].max()), f"A3: largest {mode} effect without preamble")
            n.add(f"{key}-nneg-nopre", str(int((g["no_preamble"] < 0).sum())),
                  f"A3: settings where the {mode} effect without preamble categories is negative")
            share = 1 - g["no_preamble"].mul(g["n_no_preamble"]).sum() / g["all"].mul(g["n_queries"]).sum()
            n.add(f"{key}-preshare", f"{100 * share:.0f}\\%",
                  f"A3: share of the summed {mode} gain on CUAD from the preamble categories (over 100% when the rest lose)")
    return n


def expansion_category_table(cat_effects: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    e = cat_effects[(cat_effects["budget"] == budget) & (cat_effects["metric"] == "recall_unique")].copy()
    e["significant"] = as_bool(e["significant"])
    out = e.groupby("category")["n_queries"].first().rename("queries").to_frame()
    for mode in EXPANSION_MODES:
        g = e[e["mode"] == mode].groupby("category")
        out[mode] = g["mean_diff"].mean()
        out[f"{mode} sig+"] = g.apply(lambda x: int((x["significant"] & (x["mean_diff"] > 0)).sum()))
        out[f"{mode} sig-"] = g.apply(lambda x: int((x["significant"] & (x["mean_diff"] < 0)).sum()))
    out.insert(1, "preamble", out.index.isin(PREAMBLE_CATEGORIES))
    return out.reset_index().sort_values("defs", ascending=False).reset_index(drop=True)


def expansion_category_numbers(table: pd.DataFrame) -> Numbers:
    n = Numbers()
    for mode in EXPANSION_MODES:
        n.add(f"a3cat-{mode}-posmean", str(int((table[mode] > 0).sum())),
              f"A3: CUAD categories whose mean {mode} effect over 30 settings is positive")
        n.add(f"a3cat-{mode}-poscats", str(int((table[f"{mode} sig+"] > 0).sum())),
              f"A3: categories where {mode} is significantly positive in >=1 setting (Holm over categories)")
        n.add(f"a3cat-{mode}-negcats", str(int((table[f"{mode} sig-"] > 0).sum())),
              f"A3: categories where {mode} is significantly negative in >=1 setting")
        for row in table.to_dict("records"):
            n.add(f"a3cat-{slug(row['category'])}-{mode}", signed(row[mode]),
                  f"A3: {row['category']}, mean {mode} effect over 30 settings (R_unique, B=2500)")
    return n


# --- output ------------------------------------------------------------------

def write_numbers(path: Path, numbers: Numbers) -> None:
    """Same \\res macro as icist_2/tables/numbers.tex: an unknown key prints ??key?? in red."""
    lines = [
        "% Generated by python -m src.eval.journal_tables; do not edit.",
        f"% Scopes: {MAIN_SCOPE}",
        r"\makeatletter",
        r"\providecommand{\res}[1]{\@ifundefined{res@#1}{\textcolor{red}{??#1??}}{\@nameuse{res@#1}}}",
    ]
    lines += [f"\\@namedef{{res@{k}}}{{{v}}}" for k, v in sorted(numbers.values.items())]
    lines.append(r"\makeatother")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_keys(path: Path, numbers: Numbers) -> None:
    lines = ["# Keys of numbers.tex (journal)", "",
             "Generated by `python -m src.eval.journal_tables`; use as `\\res{key}` in the journal text.", "",
             "| key | value | meaning |", "| --- | --- | --- |"]
    for k in sorted(numbers.values):
        v = numbers.values[k].replace("|", "\\|")
        lines.append(f"| `{k}` | {v} | {numbers.meanings[k]} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--lift", type=Path, default=Path("runs/rerank-lift/per_setting.csv"))
    parser.add_argument("--template", type=Path, default=Path("runs/a2-template-ablation"),
                        help="A2 query-template ablation run (tables/stats_comparisons.csv, summary.csv, per_query.csv)")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty --out")
    parser.add_argument("--latex-out", type=Path, help="Also copy the .tex tables and numbers.tex here (journal/tables)")
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731

    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        parser.error(f"{args.out} exists and is not empty; choose a new --out or pass --overwrite")
    runs = {"corpus": args.corpus, "document": args.doc}
    args.out.mkdir(parents=True, exist_ok=True)
    numbers = Numbers()

    tables = {"appendix_ir_metrics": ir_table(runs), "appendix_cuad_categories": category_table(args.doc)}
    numbers.update(category_numbers(tables["appendix_cuad_categories"]))
    lift = lift_table(args.lift)
    if lift is not None:
        tables["appendix_rerank_lift"] = lift
        numbers.update(lift_numbers(args.lift))

    counts = pd.read_csv(args.corpus / "dataset_counts.csv")
    tables["appendix_dataset_counts"] = counts_table(counts)
    numbers.update(counts_numbers(counts))

    tdir = args.template / "tables"
    if tdir.exists():
        comp, summ = pd.read_csv(tdir / "stats_comparisons.csv"), pd.read_csv(tdir / "summary.csv")
        tables["appendix_template_ablation"] = template_table(comp, summ)
        numbers.update(template_numbers(comp, summ))
        log("journal_tables: loading template per_query.csv")
        df = load_template_per_query(tdir / "per_query.csv")
        log(f"journal_tables: template per-query rows at B={BUDGET}: {len(df)}, {df['category'].nunique()} categories")
        effects = template_category_effects(df, args.n_boot, args.n_perm, args.seed, log)
        effects.to_csv(args.out / "template_category_effects.csv", index=False)
        tables["appendix_template_categories"] = template_category_table(effects)
        numbers.update(template_category_numbers(tables["appendix_template_categories"]))
    else:
        log(f"journal_tables: {tdir} missing, A2 template tables skipped")

    exp_effects = {d: pd.read_csv(runs[s] / "expansion" / "effects.csv") for d, s in MAIN_SCOPE.items()
                   if (runs[s] / "expansion" / "effects.csv").exists()}
    if exp_effects:
        rows = expansion_rows(exp_effects)
        cat_path = args.doc / "expansion" / "category_effects.csv"
        pre = None
        if cat_path.exists():
            cat_effects = pd.read_csv(cat_path)
            pre = preamble_effects(cat_effects)
            # The query-weighted category means must give back the overall effect of each setting.
            cuad = rows[rows["dataset"] == "cuad"].merge(pre, on=["chunking", "retriever", "rerank", "mode"])
            gap = float((cuad["mean_diff"] - cuad["all"]).abs().max()) if len(cuad) else 0.0
            log(f"journal_tables: A3 category means vs overall effect, max |diff| = {gap:.2e}")
            if gap > 1e-9:
                raise ValueError("A3 category effects do not add up to the overall effects")
            tables["appendix_expansion_categories"] = expansion_category_table(cat_effects)
            numbers.update(expansion_category_numbers(tables["appendix_expansion_categories"]))
        tables["appendix_expansion"] = expansion_table(rows, pre)
        numbers.update(expansion_numbers(rows, pre))

    for name, df in tables.items():
        write(args.out, name, df)
        log(f"journal_tables: {name}: {len(df)} rows")
    write_numbers(args.out / "numbers.tex", numbers)
    write_keys(args.out / "keys.md", numbers)
    log(f"journal_tables: numbers.tex: {len(numbers.values)} values; keys in {args.out / 'keys.md'}")
    log(f"journal_tables: wrote {args.out}")
    if args.latex_out:
        args.latex_out.mkdir(parents=True, exist_ok=True)
        files = [f"{name}.tex" for name in tables] + ["numbers.tex"]
        for f in files:
            shutil.copy2(args.out / f, args.latex_out / f)
        log(f"journal_tables: copied {len(files)} LaTeX files to {args.latex_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
