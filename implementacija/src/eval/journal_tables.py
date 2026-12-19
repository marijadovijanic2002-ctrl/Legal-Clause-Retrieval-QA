"""Appendix tables and text numbers for the journal article, read only from run outputs.

    python -m src.eval.journal_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \\
        --out runs/journal-tables-v3 --latex-out ../journal/tables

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
- appendix_dataset_counts: queries and documents per source, and with
  ``dataset_counts_lengths.csv`` of the corpus run (else ``dataset_counts.csv``)
  distractors per query in each scope and mean document and span length.
- results_legal_reranker, appendix_legal_reranker(_dev), o10_rows.csv: O10,
  the legal reranker (one run per training seed, ``runs/o10-minilm-seed*``,
  held-out documents of splits/o9_test.json) against no reranking and the
  MS MARCO reranker, R_unique at B = 2500 and k = 10. As for the trained
  encoders of O9 (plan O9.9), the legal level is the mean over seeds with
  the range of single-seed means; a difference is the mean over seeds of
  the per-seed paired difference, with the number of seeds in which it is
  significant after Holm (per-seed intervals and Holm from each run's
  ``tables/stats_comparisons.csv``); dev R_unique@5 per seed from
  ``training_run.json``.
- zero coverage (src.eval.zero_coverage, --zero-coverage): share of queries
  with R_unique = 0 for the recommended configuration of each collection.
- appendix_subsets_budgets: per LegalBench-RAG source at B = 500, 2500 and
  5000, A minus fixed windows and reranking with A per first stage
  (src.eval.subsets --budget, one folder per budget, --subsets-budgets).
- appendix_question_clusters: main comparisons at B = 2500 with intervals
  resampling documents, question clusters and both (src.eval.question_clusters).
- A1 (--a1-qualification, --a1-span-types, --a1-main-kappa): keys a1q-* of
  the pre-registered A1.7 test (results_a1_qualification, appendix_a1_contrasts),
  a1t-* of the coverage per span type (appendix_a1_types, figure_span_types),
  a1-kappa-main-* / a1-main-* of the second annotation of 50 main-sample spans
  (appendix_a1_kappa, with the pilot).
- A4.2, the legal expert's labels on the expert's subset of 100 spans
  (--a1-expert-kappa, --a1-expert, --a1-expert-files, --a1-qualification-expert):
  keys a1-kappa-expert* / a1-expert-* (span_types kappa and qualification_test
  reliability, expert against the main annotation; counts per type and per
  A1.7 group say who marked what) and a1qx-* (the A1.7 test repeated with the
  expert's labels on those spans, qualification_test analyze --override; a
  sensitivity analysis, not the pre-registered one); appendix_a1_kappa gets
  the expert's columns.
- O9, the 2x2 encoders (--o9-tables runs/o9-tables, from src.eval.o9_tables over
  runs/o9-eval-corpus and runs/o9-eval-doc, held-out documents only; collections
  never pooled): keys o9-<lbr|cuad>-<dense|hyb>-<norr|rr>-<cell|contrast>[-k10 ...]
  with -ci, -range (seeds) and -sig; results_o9_2x2 (B = 2500, cells and
  contrasts, * = Holm), appendix_o9_b2500 and appendix_o9_k10 (with intervals),
  appendix_o9_seeds (single-seed ranges) and appendix_o9_depths (dense, no rerank,
  every depth). From the O9 runs' own statistics (--o9-runs): effect of reranking
  per model, of fusion with BM25 and (e) - (d) by seed (o9-*-rreffect, -fusion,
  -e-d, counts o9-rr-trained-*); from src.eval.o9_question_clusters
  (--o9-question-clusters): keys o9qc-* (intervals and Holm resampling question
  clusters, share of held-out queries whose question occurs in training).
- O10.3 on the O9 first stages (--o10-o9-runs runs/o10-o9-minilm-seed*, the legal
  reranker of each seed rescoring the O9 runs' logged top 50, struct_a): keys
  o10o9-<lbr|cuad>-<dense|hyb|bm25>[-<cell>]-<none|msmarco|legal|mn|ln|lm>-<b2500|k10>
  (trained cells pool encoder x reranker seeds), counts per group of first stages
  (o10o9-<ds>-<trdense|trhyb|undense|unhyb|bm25>-*), whether a reranked first stage
  reaches the trained encoders alone (o10o9-<ds>-best-*, -n-*-reach-*), and
  appendix_o10_o9 (B = 2500).
- O10.3 on the O7 first stages (--o10-o7-runs, default every
  runs/o10-o7-minilm-seed*: the legal reranker of each seed rescoring the logged
  top 50 of BGE, E5 and GTE, alone and fused with BM25, on the held-out
  documents, all splitters): keys
  o10o7-<lbr|cuad>-<bge|e5|gte|hybbge|hybe5|hybgte>-<splitter>-... per setting and
  counts over settings per collection and per first stage, splitter or family
  (o10o7-<ds>[-<stage|splitter|dense|hyb>]-<mn|ln|lm>-<b2500|k10>-*), the same for
  P_unique (o10o7pu-*), and appendix_o10_o7 (the three pairwise differences at
  B = 2500). The held-out documents and queries must equal those of the O10 runs.
- O7, the newer embedders and reranker (--o7-corpus runs/o7-corpus --o7-doc
  runs/o7-doc: LegalBench-RAG from the corpus-scope run, CUAD from the
  document-scope run, stats_* from --stats-dir; the five established first
  stages are linked from the main runs and must have identical levels): keys
  o7-<lbr|cuad>-<first stage>-<splitter>-<norr|rr>[-k10] (R_unique, all eleven
  first stages, without and after MiniLM), the best first stage per splitter
  and of all 110 configurations, each new first stage against MPNet and
  BM25+MPNet (o7-<ds>-<stage>-vs<mpnet|hybmpnet>-<splitter>-<norr|rr>-diff/ci/p,
  counts o7-<ds>-<stage|dense|hyb|new>-vs<ref>-<norr|rr>-*), the MiniLM effect
  (-rreffect) and the splitters against fixed windows (-<rcts|a|b|c>fixed) for
  the new first stages; tables results_o7_first_stage, appendix_o7_vs_mpnet and
  appendix_o7_rerank. Times per query logged in the runs (variant A):
  o7-ms-per-query-<ds>-<first stage>, o7-ms-rerank-<ds>-<minilm|bge>-*; with
  --o7-models runs/o7-models (src.eval.model_sizes) o7-params-*, o7-dim-*,
  o7-maxtok-* and methods_models (tab:models). With --o7-rerank-corpus and
  --o7-rerank-doc, once both have tables-rerankers/stats_settings.json
  (src.eval.reranker_compare: none, MiniLM, bge-reranker-v2-m3 on the same
  top 50): keys o7bge-* and appendix_o7_rerankers, and with --o7-ties the share
  of tied bge-reranker-v2-m3 scores (o7-bgererank-tie-share). Before that the
  reranker part is skipped and logged.
- O11, the error analysis (--o11-causes runs/o11-causes, src.eval.error_causes
  over the full error populations): keys o11-<lbr|cuad>[-<splitter>][-<stage>]-...
  for the relevant first-stage top-5 passages the reranker drops and keeps
  (counts from demoted_cases.csv), what replaces a dropped passage (-mech-*),
  the non-relevant entrants (-entrant-*), dropped against kept passages
  (-pas-*), missed against found gold spans (-span-*), what the reranker
  lifts from ranks 6-50 (-lift-*, -liftdoc-*), the generality of the top 5
  (-top5gen-*) and the same per CUAD category or LegalBench-RAG source
  (-cat-<name>-*); tables results_error_mechanisms, results_error_demoted,
  results_error_missed, appendix_error_selection and appendix_error_generality.
  Exploratory: 95% bootstrap intervals over documents, no tests. A share is
  printed in percent and a difference of shares in percentage points.
- O11.3, the same indicators by legal span type on the annotated A1 sample
  (--o11-types runs/o11-types, src.eval.error_types): keys
  o11t[-eq]-<lbr|cuad>-<type|grp<group>|<type>diff|qdiff>-<indicator> and
  o11t[-eq]-<ds>-<splitter>-<row>-demoted (share of the spans' relevant top-5
  passages that the reranker drops); results_error_types (qualifications
  against general rules) and appendix_error_types (per type).
- A3.5, the expansion by span type (--a3-types runs/a3-expansion-types,
  src.eval.expansion_types): keys a3t[-eq]-<lbr|cuad>-<row>-<defs|refs|both>
  (coverage of the annotated span, mode minus no expansion, pooled over the
  settings; -ci, -p, -pholm, per-setting counts -nup, -ndown, -nsigup,
  -nsigdown) and a3tp-* (unique precision of the span's query);
  appendix_expansion_types. The keys are written only if the reproduction
  check of expansion_types passed.
- A4.3-A4.6, the usability ratings by the legal expert (--a4-usability
  runs/a4-usability: src.annotation.usability analyze, fixed before the
  ratings, and src.annotation.usability_comments in comments/): keys
  a4u-<lbr|cuad|all>-<fixed|a|arr>-* (mean rating, shares of 3 and 1, mean
  R_unique of the passages shown), a4u-<ds>-<variant>-<baseline>-* (paired
  differences, sign-flip p over documents, Holm), a4u-<ds>-<rho|rhopu>-<scope>
  (Spearman with R_unique or P_unique), a4u-<ds>-r<k>-* (by rating), comment
  themes a4u-r<k>-<theme> and the quoted comments a4u-quote-<i>-*, translated
  in --a4-translations (the Serbian text must equal the analysed one); tables
  results_a4_usability, results_a4_comments, appendix_a4_correlation,
  appendix_a4_comparisons and appendix_a4_themes.
- O11.2 and O11.4, the manual cause labels of the 80 sampled errors
  (--o11-manual runs/o11-manual, src.eval.error_labels): keys
  o11m-<dem|miss>-<all|lbr|cuad|fixed|a>-<cause>[-share], agreement with the
  rule-based indicators o11m-<dem|miss>-<cause>-*, keyword flags of the
  comments and the examples o11m-ex-<i>-* (comments translated in
  --o11-translations); tables results_error_manual, results_error_examples
  and appendix_error_manual. Descriptive: counts and shares, no tests.
- O8.3, the manual check of the parser's boundaries (--o83 runs/o83-score,
  src.chunking.boundary_review score --csv-dir): keys o83-n-docs,
  o83-<precision|recall>-all[-ci] and o83-<source>-* per sub-collection
  (precision and recall with 95% document-bootstrap intervals, counts of
  detected, deleted and missing boundaries), the kinds of the deleted parser
  boundaries o83-<source>-kind-<kind>-* and of the missed ones
  o83-<source>-missed-<kind|context>-share; table appendix_o83_boundaries.
- A3.4, the manual check of the definition extraction and of the preamble
  boundary on the 20 standalone CUAD contracts of O8.3 (--a3-defcheck
  runs/a3-definitions-check, src.annotation.definitions_check score): keys
  a3dc-* (precision with 'partly' counted as wrong, recall = correct /
  (correct + missed), 95% bootstrap intervals over contracts, per extraction
  group a3dc-<group>-*, the kinds of the missed definitions by a rule on the
  quoted text, and the preamble boundary a3dc-preamble-*); table
  appendix_a3_defcheck.
- text numbers of the A1 pilot (kappa from annotations/a1/odgovori), the
  A3 extraction (runs/a3-extraction/cuad_stats_v2.csv) and the O9 split
  and pairs (splits/o9_test.json, runs/o9-pairs.log), and the O9 encoders'
  development R_unique@5 before and after training per model and seed
  (every completed models/legal_sbert/split/*/training_run.json; runs still
  training are left out, so the command can be rerun as seeds finish).

Main results (journal v3; each dataset from its main-scope run, stats_* from
--stats-dir, i.e. 100,000 permutations):

- results_best: best configuration by R_unique per dataset and depth, with
  P_unique and whether R_k picks the same one.
- results_double_credit, results_splitters, results_subsets,
  appendix_splitter_intervals, appendix_scope: the second conference study's
  tables rebuilt with paper_tables (nothing is written to icist_2/).
- results_rerank: reranking effect on R_unique at B = 2500 per retriever and
  splitter; results_candidate_budget: candidate recall of the first-stage
  top 100 cut to 10,000 characters, splitter minus fixed windows.
- appendix_ir_compact: graded nDCG@10 per splitter and document recall@10.
- figures (PDF, single column of sn-jnl): figure_splitters and
  figure_rerank_effect (differences with 95% intervals; filled = significant
  after Holm), figure_budget (MPNet), figure_candidates,
  figure_rerank_decomposition, figure_fragmentation and
  figure_template_categories (A2, per category with and without the template).

numbers.tex defines \\res{key} like icist_2/tables/numbers.tex; keys.md lists
every key with its value and meaning. An existing, non-empty output folder is
refused unless --overwrite is given (runs/ is never overwritten by default).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval import cuad_categories as cc
from src.eval import paper_tables as pt
from src.eval.paper_tables import CHUNKING_NAMES, DATASET_NAMES, RETRIEVER_NAMES, plain, signed, write

MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
CHUNKINGS = list(CHUNKING_NAMES)
RETRIEVERS = list(RETRIEVER_NAMES)
BUDGET = 2500

DS_SLUG = {"legalbenchrag": "lbr", "cuad": "cuad"}
CHUNK_SLUG = {"naive": "fixed", "rcts": "rcts", "struct_a": "a", "struct_b": "b", "struct_c": "c"}
RETR_SLUG = {"bm25": "bm25", "dense_generic": "mpnet", "dense_legalbert": "legalbert",
             "hybrid_generic": "hybmpnet", "hybrid_legalbert": "hyblegalbert"}
# The six first stages of O7 (configs/o7.yaml): BGE, E5 and GTE, alone and fused with BM25.
O7_RETRIEVER_NAMES = {"dense_bge": "BGE", "dense_e5": "E5", "dense_gte": "GTE",
                      "hybrid_bge": "BM25+BGE", "hybrid_e5": "BM25+E5", "hybrid_gte": "BM25+GTE"}
O7_RETR_SLUG = {"dense_bge": "bge", "dense_e5": "e5", "dense_gte": "gte",
                "hybrid_bge": "hybbge", "hybrid_e5": "hybe5", "hybrid_gte": "hybgte"}
O7_FAMILY = {r: "dense" if r.startswith("dense_") else "hyb" for r in O7_RETRIEVER_NAMES}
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
    n.add("a2-min-category-queries", str(int(table["queries"].min())), "A2: queries in the smallest CUAD category")
    n.add("a2-max-category-queries", str(int(table["queries"].max())), "A2: queries in the largest CUAD category")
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

COUNT_LENGTH_COLUMNS = {  # dataset_counts column -> table header (only if the file has lengths)
    "corpus_distractors": "distractors (corpus)", "document_distractors": "distractors (document)",
    "mean_doc_chars": "doc. chars", "mean_span_chars": "span chars",
}


def counts_table(counts: pd.DataFrame) -> pd.DataFrame:
    """Queries and documents per source; with a lengths file (dataset_counts --out
    ..._lengths.csv) also distractor documents per query in each scope and the mean
    document and gold span length in characters."""
    lengths = "mean_doc_chars" in counts.columns
    rows = []
    for row in counts.to_dict("records"):
        s = SOURCE_SLUG.get((row["dataset"], row["source"]))
        if s is not None:
            out = {"source": SOURCE_NAMES[s], "queries": int(row["n_queries"]),
                   "documents": int(row["n_documents"])}
            if lengths:
                out.update({h: int(round(row[c])) for c, h in COUNT_LENGTH_COLUMNS.items()})
            rows.append(out)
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
        if "mean_doc_chars" in row:
            for scope in ("corpus", "document"):
                n.add(f"n-distractors-{s}-{scope}", f"{int(row[f'{scope}_distractors']):,}",
                      f"distractor documents per query of {SOURCE_NAMES[s]} in {scope} scope")
            n.add(f"doc-chars-{s}", f"{int(round(row['mean_doc_chars'])):,}",
                  f"mean document length (characters) in {SOURCE_NAMES[s]}")
            n.add(f"span-chars-{s}", f"{int(round(row['mean_span_chars'])):,}",
                  f"mean gold span length (characters, each span once per query) in {SOURCE_NAMES[s]}")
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
    x, y = table[TEMPLATE_COMPARISONS["orig"][2]], table[TEMPLATE_COMPARISONS["details"][2]]
    n.add("tmplcat-losstogain", str(int(((x < 0) & (y > 0)).sum())),
          "A2 template: categories whose mean reranking effect is negative with the original question and positive with Details only")
    n.add("tmplcat-gaintoloss", str(int(((x > 0) & (y < 0)).sum())),
          "A2 template: categories whose mean reranking effect is positive with the original question and negative with Details only")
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


def expansion_category_table(cat_effects: pd.DataFrame, budget: int = BUDGET, modes: list[str] | None = None,
                             sort: str = "defs") -> pd.DataFrame:
    e = cat_effects[(cat_effects["budget"] == budget) & (cat_effects["metric"] == "recall_unique")].copy()
    e["significant"] = as_bool(e["significant"])
    out = e.groupby("category")["n_queries"].first().rename("queries").to_frame()
    for mode in modes or EXPANSION_MODES:
        g = e[e["mode"] == mode].groupby("category")
        out[mode] = g["mean_diff"].mean()
        out[f"{mode} sig+"] = g.apply(lambda x: int((x["significant"] & (x["mean_diff"] > 0)).sum()))
        out[f"{mode} sig-"] = g.apply(lambda x: int((x["significant"] & (x["mean_diff"] < 0)).sum()))
    out.insert(1, "preamble", out.index.isin(PREAMBLE_CATEGORIES))
    return out.reset_index().sort_values(sort, ascending=False).reset_index(drop=True)


def expansion_category_numbers(table: pd.DataFrame, modes: dict[str, str] | None = None, prefix: str = "a3cat",
                               who: str = "A3") -> Numbers:
    """Keys <prefix>-<slug>-...; ``modes`` maps the mode of the table to the slug in the key (default: the
    three modes of the first run, slug = mode)."""
    n = Numbers()
    for mode, ms in (modes or {m: m for m in EXPANSION_MODES}).items():
        if prefix != "a3cat":
            _expansion_category_counts(n, table, mode, ms, prefix, who)
            continue
        n.add(f"a3cat-{mode}-posmean", str(int((table[mode] > 0).sum())),
              f"A3: CUAD categories whose mean {mode} effect over 30 settings is positive")
        n.add(f"a3cat-{mode}-poscats", str(int((table[f"{mode} sig+"] > 0).sum())),
              f"A3: categories where {mode} is significantly positive in >=1 setting (Holm over categories)")
        n.add(f"a3cat-{mode}-negcats", str(int((table[f"{mode} sig-"] > 0).sum())),
              f"A3: categories where {mode} is significantly negative in >=1 setting")
        for row in table.to_dict("records"):
            n.add(f"a3cat-{slug(row['category'])}-{mode}", signed(row[mode]),
                  f"A3: {row['category']}, mean {mode} effect over 30 settings (R_unique, B=2500)")
        pre = table[table["category"].isin(PREAMBLE_CATEGORIES)][mode]
        if len(pre):
            n.add(f"a3cat-preamble-{mode}-min", signed(pre.min()), f"A3: smallest mean {mode} effect over the preamble categories")
            n.add(f"a3cat-preamble-{mode}-max", signed(pre.max()), f"A3: largest mean {mode} effect over the preamble categories")
        rest = table[~table["category"].isin(PREAMBLE_CATEGORIES)]
        n.add(f"a3cat-rest-{mode}-poscats", str(int((rest[f"{mode} sig+"] > 0).sum())),
              f"A3: non-preamble categories where {mode} is significantly positive in >=1 setting")
    return n


def _expansion_category_counts(n: Numbers, table: pd.DataFrame, mode: str, ms: str, prefix: str, who: str) -> None:
    """Category keys of a later expansion run (prefix-<category>-<slug>, prefix-<slug>-...)."""
    what = f"{who}: CUAD categories,"
    n.add(f"{prefix}-{ms}-n", str(len(table)), f"{what} {mode}: number of categories")
    n.add(f"{prefix}-{ms}-posmean", str(int((table[mode] > 0).sum())), f"{what} {mode}: mean effect over the settings positive")
    n.add(f"{prefix}-{ms}-negmean", str(int((table[mode] < 0).sum())), f"{what} {mode}: mean effect over the settings negative")
    n.add(f"{prefix}-{ms}-poscats", str(int((table[f"{mode} sig+"] > 0).sum())),
          f"{what} {mode}: significantly positive in >=1 setting (Holm over categories)")
    n.add(f"{prefix}-{ms}-negcats", str(int((table[f"{mode} sig-"] > 0).sum())),
          f"{what} {mode}: significantly negative in >=1 setting (Holm over categories)")
    n.add(f"{prefix}-{ms}-negall", str(int((table[f"{mode} sig-"] == A3V2_N_SETTINGS).sum())),
          f"{what} {mode}: significantly negative in all {A3V2_N_SETTINGS} settings")
    for row in table.to_dict("records"):
        n.add(f"{prefix}-{slug(row['category'])}-{ms}", signed(row[mode]),
              f"{who}: {row['category']}, mean {mode} effect over the settings (R_unique, B=2500)")
        n.add(f"{prefix}-{slug(row['category'])}-{ms}-nsigup", str(int(row[f"{mode} sig+"])),
              f"{who}: {row['category']}, settings where {mode} is significantly positive (Holm over categories)")
        n.add(f"{prefix}-{slug(row['category'])}-{ms}-nsigdown", str(int(row[f"{mode} sig-"])),
              f"{who}: {row['category']}, settings where {mode} is significantly negative (Holm over categories)")
    pre = table[table["category"].isin(PREAMBLE_CATEGORIES)]
    rest = table[~table["category"].isin(PREAMBLE_CATEGORIES)]
    if len(pre):
        n.add(f"{prefix}-preamble-{ms}-min", signed(pre[mode].min()), f"{who}: smallest mean {mode} effect over the preamble categories")
        n.add(f"{prefix}-preamble-{ms}-max", signed(pre[mode].max()), f"{who}: largest mean {mode} effect over the preamble categories")
        n.add(f"{prefix}-preamble-{ms}-poscats", str(int((pre[f"{mode} sig+"] > 0).sum())),
              f"{who}: preamble categories where {mode} is significantly positive in >=1 setting")
    n.add(f"{prefix}-rest-{ms}-n", str(len(rest)), f"{who}: non-preamble CUAD categories")
    n.add(f"{prefix}-rest-{ms}-poscats", str(int((rest[f"{mode} sig+"] > 0).sum())),
          f"{who}: non-preamble categories where {mode} is significantly positive in >=1 setting")
    n.add(f"{prefix}-rest-{ms}-negcats", str(int((rest[f"{mode} sig-"] > 0).sum())),
          f"{who}: non-preamble categories where {mode} is significantly negative in >=1 setting")


# --- A3, second run: definitions with the team's stop-list and preamble rule (expansion-v2) --------
# Modes of src.eval.expansion in runs/<id>/expansion-v2: all definitions (as the first run), the
# stop-list only, the preamble rule only, and both rules (defs_stoplist, the final mode). Keys a3v2-*,
# a3v2cat-* (CUAD categories), a3v2t-* / a3v2tp-* (annotated spans, src.eval.expansion_types).

A3V2_MODES = {"defs": "defs", "defs_stop_only": "stoponly", "defs_preamble_only": "preonly", "defs_stoplist": "stoplist"}
A3V2_NAMES = {"defs": "all", "defs_stop_only": "stop-list", "defs_preamble_only": "preamble", "defs_stoplist": "both rules"}
A3V2_LONG = {"defs": "All definitions", "defs_stop_only": "Stop-list only", "defs_preamble_only": "Preamble rule only",
             "defs_stoplist": "Stop-list and preamble rule"}
A3V2_N_SETTINGS = 30
A3V2T_MODES = {"defs": "all definitions", "defs_stoplist": "both rules"}
A3V2T_PREFIX = {"span_r_unique": "a3v2t", "query_p_unique": "a3v2tp"}


def a3v2_group_effects(cat_effects: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    """Per (setting, mode): query-weighted mean effect over the four preamble categories and over the others."""
    e = cat_effects[(cat_effects["budget"] == budget) & (cat_effects["metric"] == "recall_unique")].copy()
    e["rerank"] = as_bool(e["rerank"])
    e["weighted"] = e["mean_diff"] * e["n_queries"]
    e["group"] = np.where(e["category"].isin(PREAMBLE_CATEGORIES), "pre", "rest")
    g = e.groupby(["chunking", "retriever", "rerank", "mode", "group"]).agg(w=("weighted", "sum"), n=("n_queries", "sum"))
    g["effect"] = g["w"] / g["n"]
    return g["effect"].unstack("group").reset_index()


def a3v2_numbers(rows: pd.DataFrame, groups: pd.DataFrame | None, excluded: dict[str, dict], stoplist: list[str],
                 n_candidates: int | None, max_chars: int | None, budget: int = BUDGET) -> Numbers:
    """Keys a3v2-*: the four definition modes of the second A3 run against no expansion, R_unique at B."""
    n = Numbers()
    who = "A3 second run"
    for row in rows.to_dict("records"):
        ms = A3V2_MODES[row["mode"]]
        key = "-".join(["a3v2", DS_SLUG[row["dataset"]], CHUNK_SLUG[row["chunking"]], RETR_SLUG[row["retriever"]],
                        "rr" if row["rerank"] else "first", ms])
        n.add(f"{key}-diff", signed(row["mean_diff"]), f"{who}: R_unique B={budget}, {row['mode']} minus no expansion")
        n.add(f"{key}-ci", ci(row["ci_low"], row["ci_high"]), f"{who}: 95% doc bootstrap CI of {key}-diff")
    for (dataset, mode), g in rows.groupby(["dataset", "mode"]):
        key = f"a3v2-{DS_SLUG[dataset]}-{A3V2_MODES[mode]}"
        what = f"{who}: {mode} on {dataset} (B={budget})"
        n.add(f"{key}-n", str(len(g)), f"{what}: settings (splitter x retriever x rerank)")
        n.add(f"{key}-mean", signed(g["mean_diff"].mean()), f"{what}: mean effect over the settings")
        n.add(f"{key}-min", signed(g["mean_diff"].min()), f"{what}: smallest effect over the settings")
        n.add(f"{key}-max", signed(g["mean_diff"].max()), f"{what}: largest effect over the settings")
        n.add(f"{key}-npos", str(int((g["significant"] & (g["mean_diff"] > 0)).sum())), f"{what}: settings significantly higher (Holm)")
        n.add(f"{key}-nneg", str(int((g["significant"] & (g["mean_diff"] < 0)).sum())), f"{what}: settings significantly lower (Holm)")
        n.add(f"{key}-nup", str(int((g["mean_diff"] > 0).sum())), f"{what}: settings with a positive mean effect")
        n.add(f"{key}-ndown", str(int((g["mean_diff"] < 0).sum())), f"{what}: settings with a negative mean effect")
    if groups is not None:
        for mode, g in groups.groupby("mode"):
            key = f"a3v2-cuad-{A3V2_MODES[mode]}"
            for col, name in (("pre", "the four preamble categories"), ("rest", "the other categories")):
                what = f"{who}: {mode} on CUAD, query-weighted effect over {name}"
                n.add(f"{key}-{col}-mean", signed(g[col].mean()), f"{what}, mean over the settings")
                n.add(f"{key}-{col}-min", signed(g[col].min()), f"{what}, smallest over the settings")
                n.add(f"{key}-{col}-max", signed(g[col].max()), f"{what}, largest over the settings")
                n.add(f"{key}-{col}-nneg", str(int((g[col] < 0).sum())), f"{what}, settings where it is negative")
                n.add(f"{key}-{col}-npos", str(int((g[col] > 0).sum())), f"{what}, settings where it is positive")
    for dataset, c in excluded.items():
        key = f"a3v2-{DS_SLUG[dataset]}-excl"
        what = f"{who}: {dataset}, extracted definitions"
        n.add(f"{key}-ndefs", f"{c['n_definitions']:,}", f"{what}: all")
        n.add(f"{key}-ndocs", f"{c['n_documents_with_definitions']:,}", f"{what}: documents with at least one")
        n.add(f"{key}-n", f"{c['n_excluded']:,}", f"{what}: never added (stop-list or preamble)")
        n.add(f"{key}-share", pct1(c["n_excluded"] / c["n_definitions"]), f"{what}: share never added")
        n.add(f"{key}-nstop", f"{c['n_stoplist']:,}", f"{what}: of a term on the stop-list")
        n.add(f"{key}-npre", f"{c['n_preamble']:,}", f"{what}: made in the preamble")
        n.add(f"{key}-nboth", f"{c['n_stoplist_and_preamble']:,}", f"{what}: both on the stop-list and in the preamble")
        n.add(f"{key}-npreonly", f"{c['n_preamble_not_stoplist']:,}", f"{what}: in the preamble, term not on the stop-list")
        n.add(f"{key}-nstoponly", f"{c['n_stoplist_not_preamble']:,}", f"{what}: on the stop-list, outside the preamble")
    if stoplist:
        n.add("a3v2-stoplist-n", str(len(stoplist)), f"{who}: terms on the stop-list")
        n.add("a3v2-stoplist-terms", ", ".join(f"``{t}''" for t in stoplist), f"{who}: the stop-list (configs/a3_stoplist.yaml)")
    if n_candidates is not None:
        n.add("a3v2-stoplist-candidates", str(n_candidates), f"{who}: terms shown to the team (defined in the most CUAD contracts)")
    if max_chars is not None:
        n.add("a3v2-maxchars", f"{max_chars:,}", f"{who}: cap on the characters of one added definition")
    return n


def a3v2_table(rows: pd.DataFrame) -> pd.DataFrame:
    """appendix_expansion_v2_<ds>: effect of each definition mode per setting (* = significant after Holm)."""
    out = []
    for (dataset, chunking, retriever, rerank), g in rows.groupby(["dataset", "chunking", "retriever", "rerank"], sort=False):
        rec = {"dataset": DATASET_NAMES[dataset], "chunking": CHUNKING_NAMES[chunking],
               "retriever": RETRIEVER_NAMES[retriever], "rerank": "yes" if rerank else "no"}
        for mode, name in A3V2_NAMES.items():
            r = g[g["mode"] == mode]
            rec[name] = star(float(r["mean_diff"].iloc[0]), bool(r["significant"].iloc[0])) if len(r) else "--"
        out.append(rec)
    df = pd.DataFrame(out)
    order = {v: i for i, v in enumerate(DATASET_NAMES.values())}
    corder = {v: i for i, v in enumerate(CHUNKING_NAMES.values())}
    rorder = {v: i for i, v in enumerate(RETRIEVER_NAMES.values())}
    return df.sort_values(["dataset", "chunking", "retriever", "rerank"],
                          key=lambda c: c.map({**order, **corder, **rorder, "no": 0, "yes": 1})).reset_index(drop=True)


def a3v2_summary_table(rows: pd.DataFrame, groups: pd.DataFrame | None) -> pd.DataFrame:
    """results_expansion: per collection and definition mode, the mean effect over the settings, its range,
    the settings significantly lower / higher, and on CUAD the query-weighted effect on the four preamble
    categories and on the others (mean over the settings)."""
    out = []
    for dataset in ("cuad", "legalbenchrag"):
        part = rows[rows["dataset"] == dataset]
        for mode, name in A3V2_LONG.items():
            g = part[part["mode"] == mode]
            if not len(g):
                continue
            sig = g["significant"]
            rec = {"collection": DATASET_NAMES[dataset], "definitions added": name,
                   "mean": signed(g["mean_diff"].mean()),
                   "range": f"{signed(g['mean_diff'].min())} to {signed(g['mean_diff'].max())}",
                   "lower / higher": f"{int((sig & (g['mean_diff'] < 0)).sum())} / {int((sig & (g['mean_diff'] > 0)).sum())}",
                   "preamble cat.": "--", "other cat.": "--"}
            if dataset == "cuad" and groups is not None:
                gg = groups[groups["mode"] == mode]
                rec["preamble cat."], rec["other cat."] = signed(gg["pre"].mean()), signed(gg["rest"].mean())
            out.append(rec)
    return pd.DataFrame(out)


def read_stoplist(path: Path) -> list[str]:
    import yaml
    path = Path(path)
    if not path.exists():
        return []
    return list(yaml.safe_load(path.read_text(encoding="utf-8"))["terms"])


def stoplist_candidates(xlsx: Path) -> int | None:
    """Number of terms in sheet ``pojmovi`` of the team's stop-list workbook."""
    xlsx = Path(xlsx)
    if not xlsx.exists():
        return None
    df = pd.read_excel(xlsx, sheet_name="pojmovi")
    return int(df["pojam"].notna().sum())


# --- main results (journal v3) -------------------------------------------------
# The tables of icist_2 are rebuilt with paper_tables' functions from the same
# runs (nothing is written to icist_2/); the journal's own tables and figures
# follow. Figures are drawn at the single-column text width of sn-jnl (31pc).

JOURNAL_WIDTH = 5.1  # inches; sn-jnl single column: 31pc = 5.15 in
SPLITTER_VARIANTS = ["rcts", "struct_a", "struct_b", "struct_c"]
DEPTH_LABEL = {"k": "k = {}", "chars": "B = {}", "candidates": "n = {}"}


def main_reader(runs: dict[str, Path], stats_dir: str) -> pt.Reader:
    """Each dataset from its main-scope run; stats_* from ``stats_dir`` (100k permutations)."""
    pt.STATS_DIR = stats_dir
    return pt.reader({d: runs[s] for d, s in MAIN_SCOPE.items()})


def config_name(best: str) -> str:
    chunking, retriever, rerank = best.split("/")
    return f"{CHUNKING_NAMES[chunking]}, {RETRIEVER_NAMES[retriever]}{' + rerank' if rerank == 'rerank' else ''}"


def best_table(best: pd.DataFrame) -> pd.DataFrame:
    """Best configuration by R_unique per dataset and depth (k and budget), and whether R_k picks the same."""
    best = best[best["cut"].isin(["k", "chars"])]
    rows = []
    for ds in pt.DATASETS:
        for row in best[best["dataset"] == ds].to_dict("records"):
            rows.append({"dataset": pt.SHORT_NAMES[ds], "depth": DEPTH_LABEL[row["cut"]].format(row["depth"]),
                         "configuration": config_name(row["best"]), r"$\Runique$": row["recall_unique"],
                         r"$P^{\mathrm{unique}}$": row["precision_unique"],
                         r"$R_k$ same": "yes" if str(row["same_best"]) == "True" else "no"})
    return pd.DataFrame(rows)


def best_numbers(best: pd.DataFrame) -> Numbers:
    n = Numbers()
    best = best[best["cut"].isin(["k", "chars"])]
    for ds, rows in best.groupby("dataset"):
        d = DS_SLUG[ds]
        for row in rows.to_dict("records"):
            n.add(f"bestpu-{d}-{row['cut']}-{row['depth']}", plain(row["precision_unique"]),
                  "best configuration by R_unique: its P_unique")
        n.add(f"bestsame-{d}", str(int(rows["same_best"].astype(str).eq("True").sum())),
              "depths at which R_k picks the same best configuration as R_unique")
        n.add(f"bestfirstmpnet-{d}", str(int(rows["best"].str.contains("/dense_generic/").sum())),
              "depths at which the best configuration uses MPNet alone")
    return n


def effect_rows(stats: pd.DataFrame, family: str, budget: int = BUDGET, metric: str = "recall_unique") -> pd.DataFrame:
    """stats_comparisons rows of one family at B = budget (splitters: against fixed windows, first stage)."""
    s = stats[(stats["family"] == family) & (stats["cut"] == "chars") & (stats["depth"] == budget)
              & (stats["metric"] == metric)].copy()
    if family == "chunking":
        s = s[(s["baseline"] == "naive") & (s["rerank"].astype(str) == "False")]
    s["significant"] = as_bool(s["significant"])
    return s


def rerank_table(stats: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    """Reranking effect on R_unique at B = budget per dataset, retriever and splitter (* = Holm p < .05)."""
    s = effect_rows(stats, "rerank", budget)
    rows = []
    for ds in pt.DATASETS:
        for r in RETRIEVERS:
            row = {"dataset": pt.SHORT_NAMES[ds], "retriever": RETRIEVER_NAMES[r]}
            for c in CHUNKINGS:
                x = s[(s["dataset"] == ds) & (s["retriever"] == r) & (s["chunking"] == c)]
                row[CHUNKING_NAMES[c]] = star(float(x["mean_diff"].iloc[0]), bool(x["significant"].iloc[0])) if len(x) else "--"
            rows.append(row)
    return pd.DataFrame(rows)


def effect_numbers(stats: pd.DataFrame, budget: int = BUDGET) -> Numbers:
    """rrb-{ds}-{ret}-{chunk}-diff/ci (reranking) and spb-{ds}-{ret}-{variant}-diff/ci (splitter minus fixed),
    with counts of significant gains and losses per dataset (and per splitter variant)."""
    n = Numbers()
    for family, prefix, col in (("rerank", "rrb", "chunking"), ("chunking", "spb", "variant")):
        s = effect_rows(stats, family, budget)
        what = "reranking effect" if family == "rerank" else "splitter minus fixed windows (first stage)"
        for row in s.to_dict("records"):
            key = f"{prefix}-{DS_SLUG[row['dataset']]}-{RETR_SLUG[row['retriever']]}-{CHUNK_SLUG[row[col]]}"
            n.add(f"{key}-diff", signed(row["mean_diff"]), f"{what}, R_unique B={budget}, mean paired difference")
            n.add(f"{key}-ci", ci(row["ci_low"], row["ci_high"]), f"{what}: 95% doc bootstrap CI")
            n.add(f"{key}-better", f"{int(row['n_better']):,}", f"{what}: queries that improve")
            n.add(f"{key}-worse", f"{int(row['n_worse']):,}", f"{what}: queries that worsen")
        groups = [("dataset",), ("dataset", "retriever"), ("dataset", col)]
        for g in groups:
            for keys, rows in s.groupby(list(g)):
                keys = keys if isinstance(keys, tuple) else (keys,)
                parts = [DS_SLUG[keys[0]]] + [RETR_SLUG.get(k, CHUNK_SLUG.get(k, k)) for k in keys[1:]]
                key = f"{prefix}-" + "-".join(parts)
                n.add(f"{key}-npos", str(int((rows["significant"] & (rows["mean_diff"] > 0)).sum())),
                      f"{what}: significant gains (Holm), B={budget}, over {'/'.join(g)}")
                n.add(f"{key}-nneg", str(int((rows["significant"] & (rows["mean_diff"] < 0)).sum())),
                      f"{what}: significant losses (Holm), B={budget}")
                n.add(f"{key}-n", str(len(rows)), f"{what}: comparisons")
                n.add(f"{key}-min", signed(rows["mean_diff"].min()), f"{what}: smallest mean difference")
                n.add(f"{key}-max", signed(rows["mean_diff"].max()), f"{what}: largest mean difference")
    return n


def rerank_k_numbers(t2: pd.DataFrame) -> Numbers:
    """Reranking effect at fixed k on the grid of the first conference study (fixed windows and RCTS,
    k = 1, 5, 10), from paper_tables' table2_double_credit: range over retrievers and count of negatives."""
    n = Numbers()
    rr = t2[(t2["family"] == "rerank") & (t2["cut"] == "k")]
    for ds, rows in rr.groupby("dataset"):
        d = pt.SLUG[ds]
        for col, m in (("diff_R_unique", "ru"), ("diff_R", "r")):
            n.add(f"rrk-{d}-{m}-min", signed(rows[col].min()), f"reranking at k (fixed, RCTS; k=1,5,10): smallest mean over retrievers ({col})")
            n.add(f"rrk-{d}-{m}-max", signed(rows[col].max()), f"reranking at k: largest mean over retrievers ({col})")
            n.add(f"rrk-{d}-{m}-nneg", str(int((rows[col] < 0).sum())), f"reranking at k: retrievers with a negative mean ({col})")
    return n


def sample_rerank_numbers(sample_summary: pd.DataFrame) -> Numbers:
    """The 75-query sample of the first conference study (runs/paper1-repro): number of retrievers whose
    mean R_k over fixed windows, RCTS and k = 1, 5, 10 falls after reranking."""
    n = Numbers()
    s = sample_summary[(sample_summary["cut"] == "k") & sample_summary["depth"].isin([1, 5, 10])
                       & sample_summary["chunking"].isin(["naive", "rcts"])]
    s = s.assign(rerank=s["rerank"].astype(str) == "True")
    wide = s.groupby(["dataset", "retriever", "rerank"])["recall"].mean().unstack("rerank")
    diff = wide[True] - wide[False]
    for ds, d in diff.groupby(level="dataset"):
        n.add(f"p1sample-rerank-{DS_SLUG[ds]}-nneg", str(int((d < 0).sum())),
              "75-query sample: retrievers whose mean R_k (fixed, RCTS; k=1,5,10) falls after reranking")
        n.add(f"p1sample-queries-{DS_SLUG[ds]}", str(int(s[s["dataset"] == ds]["n_queries"].iloc[0])),
              "75-query sample: queries of this dataset")
    return n


def candidate_budget_table(runs_of: dict[str, Path], stats_dir: str, budget: int = 10_000) -> pd.DataFrame | None:
    """Candidate recall at a candidate budget: each splitter minus fixed windows, first-stage top 100 cut to
    ``budget`` characters (* = Holm p < .05), from src.eval.candidate_budget."""
    rows = []
    for ds, run in runs_of.items():
        path = run / stats_dir / "candidate_budget_comparisons.csv"
        if not path.exists():
            return None
        c = pd.read_csv(path)
        c = c[(c["dataset"] == ds) & (c["budget"] == budget) & (c["baseline"] == "naive")]
        lv = pd.read_csv(run / stats_dir / "candidate_budget_levels.csv")
        lv = lv[(lv["dataset"] == ds) & (lv["budget"] == budget) & (lv["chunking"] == "naive")].set_index("retriever")
        for r in RETRIEVERS:
            row = {"dataset": pt.SHORT_NAMES[ds], "retriever": RETRIEVER_NAMES[r], "Fixed": float(lv.loc[r, "recall_unique"])}
            for v in SPLITTER_VARIANTS:
                x = c[(c["retriever"] == r) & (c["variant"] == v)]
                row[f"{CHUNKING_NAMES[v]} $-$ F"] = star(float(x["mean_diff"].iloc[0]), str(x["significant"].iloc[0]) == "True") if len(x) else "--"
            rows.append(row)
    return pd.DataFrame(rows)


def lift_range_numbers(path: Path) -> Numbers:
    """Range of the lifted share of reranked R_unique over datasets, splitters (fixed, A) and cuts
    (k = 5, 10 and B = 2500), per retriever: lift-{ret}-share-min/max."""
    n = Numbers()
    if not path.exists():
        return n
    df = pd.read_csv(path)
    df = df[df["chunking"].isin(["naive", "struct_a"])
            & (((df["cut"] == "k") & df["depth"].isin([5, 10])) | ((df["cut"] == "chars") & (df["depth"] == BUDGET)))]
    for r, rows in df.groupby("retriever"):
        share = rows["lifted_share_of_recall"]
        n.add(f"lift-{RETR_SLUG[r]}-share-min", f"{100 * share.min():.0f}\\%", "O4.3: smallest lifted share (datasets x fixed/A x k=5,10,B=2500)")
        n.add(f"lift-{RETR_SLUG[r]}-share-max", f"{100 * share.max():.0f}\\%", "O4.3: largest lifted share")
    return n


LAWYER_LINE = re.compile(r"^(\w+) (\w+) (\w+): .*first stage ([0-9.]+), reranked ([0-9.]+)")


def lawyer_word_numbers(path: Path) -> Numbers:
    """A2: share of top-5 passages with attorney/counsel/lawyer/legal fees/arbitrat/injunct before and after
    reranking (runs/a2-lawyer-word-check.log), range over the logged settings, in percent."""
    n = Numbers()
    if not path.exists():
        return n
    first, rr = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = LAWYER_LINE.match(line)
        if m:
            first.append(float(m.group(4)))
            rr.append(float(m.group(5)))
    if not first:
        return n
    for name, vals in (("first", first), ("rerank", rr)):
        n.add(f"a2-lawyerword-{name}-min", f"{100 * min(vals):.0f}\\%", f"A2: lawyer-word share of top-5 passages ({name}), smallest")
        n.add(f"a2-lawyerword-{name}-max", f"{100 * max(vals):.0f}\\%", f"A2: lawyer-word share of top-5 passages ({name}), largest")
    n.add("a2-lawyerword-n", str(len(first)), "A2: settings in the lawyer-word check (CUAD; fixed, A x BM25, MPNet, LEGAL-BERT)")
    return n


IR_COLUMNS = [("ndcg_graded", "nDCG"), ("doc_recall_10", "doc R@10")]


def ir_compact_table(runs: dict[str, Path]) -> pd.DataFrame:
    """nDCG@10 (graded) per splitter and document recall@10 for fixed windows and A, per dataset,
    retriever and rerank: the appendix version of appendix_ir_metrics."""
    s = main_rows(runs, "ir_metrics/summary.csv")
    s["rerank"] = s["rerank"].astype(str) == "True"
    rows = []
    for ds in pt.DATASETS:
        for r in RETRIEVERS:
            for rr in (False, True):
                part = s[(s["dataset"] == ds) & (s["retriever"] == r) & (s["rerank"] == rr)].set_index("chunking")
                row = {"dataset": pt.SHORT_NAMES[ds], "retriever": RETRIEVER_NAMES[r], "rerank": "yes" if rr else "no"}
                for c in CHUNKINGS:
                    row[CHUNKING_NAMES[c]] = float(part.loc[c, "ndcg_graded"])  # graded nDCG@10, named in the caption
                for c in ("naive", "struct_a"):
                    row[f"docR {CHUNKING_NAMES[c][0]}"] = float(part.loc[c, "doc_recall_10"])
                rows.append(row)
    return pd.DataFrame(rows)


def ir_numbers(runs: dict[str, Path]) -> Numbers:
    n = Numbers()
    s = main_rows(runs, "ir_metrics/summary.csv")
    s["rerank"] = s["rerank"].astype(str) == "True"
    for row in s.to_dict("records"):
        key = "-".join(["ir", DS_SLUG[row["dataset"]], CHUNK_SLUG[row["chunking"]], RETR_SLUG[row["retriever"]],
                        "rr" if row["rerank"] else "first"])
        for col in ("ndcg_graded", "ndcg_binary", "mrr", "doc_recall_10"):
            n.add(f"{key}-{col.replace('_', '')}", plain(row[col]), f"O6: {col}")
    first = s[~s["rerank"]]
    for (ds, r), rows in first.groupby(["dataset", "retriever"]):
        key = f"irdoc-{DS_SLUG[ds]}-{RETR_SLUG[r]}"
        n.add(f"{key}-min", f"{100 * rows['doc_recall_10'].min():.0f}\\%", "O6: document recall@10, first stage, smallest over splitters")
        n.add(f"{key}-max", f"{100 * rows['doc_recall_10'].max():.0f}\\%", "O6: document recall@10, first stage, largest over splitters")
    # Does nDCG pick the same best splitter as R_unique at B? Count per dataset over retriever x rerank.
    for ds, rows in s.groupby("dataset"):
        top = rows.loc[rows.groupby(["retriever", "rerank"])["ndcg_graded"].idxmax(), "chunking"]
        n.add(f"irtop-{DS_SLUG[ds]}-long", str(int(top.isin(["struct_b", "struct_c"]).sum())),
              "O6: settings (retriever x rerank) where B or C has the highest graded nDCG@10")
        n.add(f"irtop-{DS_SLUG[ds]}-n", str(len(top)), "O6: settings (retriever x rerank)")
    return n


# --- compact appendix versions (fit the 31pc text width) ----------------------------

def counts_compact(table: pd.DataFrame, effects: dict[str, str], keep: list[str] | None = None) -> pd.DataFrame:
    """One cell per effect: mean with the number of settings where it is significantly positive and
    negative, e.g. "+0.097 (3/0)". ``effects`` maps the column of the wide table to its short header."""
    out = table[["category", *(keep or []), "queries"]].copy()
    for col, header in effects.items():
        out[header] = [f"{v:+.3f} ({int(p)}/{int(m)})".replace("-", "$-$", 1) if v < 0 else f"{v:+.3f} ({int(p)}/{int(m)})"
                       for v, p, m in zip(table[col], table[f"{col} sig+"], table[f"{col} sig-"])]
    return out


def lift_compact(table: pd.DataFrame) -> pd.DataFrame:
    cols = {"lifted_share_of_recall k=5": "k = 5", "lifted_share_of_recall k=10": "k = 10",
            "lifted_share_of_recall B=2500": "B = 2500"}
    out = table[["dataset", "chunking", "retriever", *cols]].rename(columns=cols)
    out["dataset"] = out["dataset"].map({DATASET_NAMES[d]: pt.SHORT_NAMES[d] for d in pt.DATASETS})
    return out


def intervals_compact(long3: pd.DataFrame) -> pd.DataFrame:
    sig = long3["significant"].astype(str) == "True"
    return pd.DataFrame({
        "dataset": long3["dataset"].map({DATASET_NAMES[d]: pt.SHORT_NAMES[d] for d in pt.DATASETS}),
        "retriever": long3["retriever"], "splitter": long3["variant"],
        "difference": [star(v, s) for v, s in zip(long3["mean_diff"], sig)],
        "95% interval": [ci(lo, hi) for lo, hi in zip(long3["ci_low"], long3["ci_high"])],
        "Holm $p$": [f"{p:.3f}" for p in long3["p_holm"]],
    })


# --- figures -------------------------------------------------------------------

def journal_style(plt) -> None:
    """paper_style with a sans-serif face: the journal's artwork guidelines ask for Helvetica or Arial in
    figures. Liberation Sans has the metrics of Arial and is TrueType, which matplotlib embeds as is
    (pdf.fonttype 42); Arial and Helvetica follow if a machine has them. Math is set in the same face.
    The conference papers keep paper_style (serif)."""
    PAPER_STYLE(plt)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "font.family": "sans-serif",
                         "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "Nimbus Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
                         "mathtext.bf": "sans:bold"})


PAPER_STYLE = pt.paper_style


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    journal_style(plt)
    return plt


def _save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)


def forest_figure(rows: pd.DataFrame, series_col: str, series: list[str], out: Path, name: str, xlabel: str) -> None:
    """Mean paired difference with its 95% interval per retriever (rows) and series (offset markers), one
    panel per dataset; filled marker = significant after Holm, hollow = not."""
    plt = _plt()
    fig, axes = plt.subplots(1, len(pt.DATASETS), figsize=(JOURNAL_WIDTH, 2.7), sharey=True)
    y = np.arange(len(RETRIEVERS))[::-1].astype(float)
    offsets = np.linspace(0.3, -0.3, len(series))
    lo, hi = rows["ci_low"].min(), rows["ci_high"].max()
    pad = 0.05 * (hi - lo)
    for ax, ds in zip(axes, pt.DATASETS):
        for yi in y:
            ax.axhline(yi, color="#eeeeee", linewidth=0.6, zorder=0)
        ax.axvline(0, color="#888888", linewidth=0.8, zorder=1)
        part = rows[rows["dataset"] == ds]
        for s, dy in zip(series, offsets):
            color, marker = pt.SERIES[s]
            sub = part[part[series_col] == s].set_index("retriever").reindex(RETRIEVERS)
            ax.hlines(y + dy, sub["ci_low"], sub["ci_high"], color=color, linewidth=1.2, zorder=2)
            sig = sub["significant"].fillna(False).astype(bool).to_numpy()
            ax.scatter(sub["mean_diff"][sig], (y + dy)[sig], color=color, marker=marker, s=18, zorder=3,
                       edgecolor="white", linewidth=0.4, label=CHUNKING_NAMES[s])
            ax.scatter(sub["mean_diff"][~sig], (y + dy)[~sig], facecolor="white", edgecolor=color, marker=marker,
                       s=18, zorder=3, linewidth=0.9)
        ax.set_title(f"{DATASET_NAMES[ds]} ({MAIN_SCOPE[ds]} scope)", fontsize=8)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel(xlabel)
        ax.tick_params(colors="#555555", length=2)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(y, [RETRIEVER_NAMES[r] for r in RETRIEVERS])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    _save(fig, out, name)
    plt.close(fig)


def budget_figure(read_rows: pt.Reader, out: Path, name: str, retriever: str = "dense_generic") -> None:
    """R_unique against the character budget per splitter for one retriever, first stage and reranked."""
    plt = _plt()
    summary = read_rows("summary")
    chars = summary[(summary["cut"] == "chars") & (summary["retriever"] == retriever)]
    fig, axes = plt.subplots(1, len(pt.DATASETS), figsize=(JOURNAL_WIDTH, 2.5), sharey=True)
    for ax, ds in zip(axes, pt.DATASETS):
        for c in CHUNKINGS:
            color, marker = pt.SERIES[c]
            for rr, style in ((False, "-"), (True, ":")):
                part = chars[(chars["dataset"] == ds) & (chars["chunking"] == c)
                             & (chars["rerank"].astype(str) == str(rr))].sort_values("depth")
                ax.plot(part["depth"], part["recall_unique"], color=color, marker=marker, markersize=4,
                        linewidth=1.5 if not rr else 1.0, linestyle=style,
                        label=CHUNKING_NAMES[c] if not rr else None, markerfacecolor=color if not rr else "white")
        ax.set_title(f"{DATASET_NAMES[ds]} ({MAIN_SCOPE[ds]} scope)", fontsize=8)
        ax.set_xlabel("character budget $B$")
        ax.set_xticks(sorted(chars["depth"].unique()))
        ax.set_ylim(0, 1.08 * chars["recall_unique"].max())
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.tick_params(colors="#555555", length=2)
    axes[0].set_ylabel(r"$R^{\mathrm{unique}}$ at budget $B$")
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles += [Line2D([], [], color="#555555", linewidth=1.5), Line2D([], [], color="#555555", linewidth=1.0, linestyle=":")]
    labels += ["first stage", "reranked"]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0),
               columnspacing=1.0, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    _save(fig, out, name)
    plt.close(fig)


def template_figure(table: pd.DataFrame, out: Path, name: str) -> list[str]:
    """Per CUAD category (rows, sorted by the effect with the original question): mean reranking effect on
    R_unique at B = 2500 over the 10 settings with the original question and with the Details part only,
    joined by a line. Categories where a loss becomes a gain have dark labels. Returns them."""
    plt = _plt()
    x_col, y_col = TEMPLATE_COMPARISONS["orig"][2], TEMPLATE_COMPARISONS["details"][2]
    t = table.sort_values(x_col).reset_index(drop=True)
    flip = ((t[x_col] < 0) & (t[y_col] > 0)).to_numpy()
    y = np.arange(len(t))[::-1].astype(float)
    fig, ax = plt.subplots(figsize=(JOURNAL_WIDTH, 0.105 * len(t) + 0.9))
    for yi in y:
        ax.axhline(yi, color="#f0f0f0", linewidth=0.5, zorder=0)
    ax.axvline(0, color="#888888", linewidth=0.8, zorder=1)
    ax.hlines(y, t[x_col], t[y_col], color="#bbbbbb", linewidth=1.0, zorder=2)
    color_o, marker_o = pt.SERIES["rcts"]
    color_d, marker_d = pt.SERIES["naive"]
    ax.scatter(t[x_col], y, color=color_o, marker=marker_o, s=14, zorder=3, edgecolor="white", linewidth=0.4,
               label="original question")
    ax.scatter(t[y_col], y, color=color_d, marker=marker_d, s=16, zorder=3, edgecolor="white", linewidth=0.4,
               label="Details part only")
    ax.set_yticks(y, t["category"].tolist(), fontsize=6.5)
    for tick, f in zip(ax.get_yticklabels(), flip):
        tick.set_color("#000000" if f else "#777777")
    ax.set_ylim(-0.8, len(t) - 0.2)
    ax.set_xlabel(r"mean reranking effect on $R^{\mathrm{unique}}$ ($B = 2500$)")
    ax.tick_params(colors="#555555", length=2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    _save(fig, out, name)
    plt.close(fig)
    return t.loc[flip, "category"].tolist()


def main_results(runs: dict[str, Path], stats_dir: str, out: Path, sample: Path | None, log=print
                 ) -> tuple[dict[str, pd.DataFrame], Numbers, dict[str, str]]:
    """Main-result tables, numbers and figures. Returns the tables, the numbers and the figures written
    (file in --out -> file name in journal/tables)."""
    read_rows = main_reader(runs, stats_dir)
    runs_of = {d: runs[s] for d, s in MAIN_SCOPE.items()}
    long3, compact3 = pt.table3_chunking(read_rows, BUDGET)
    full = {
        "table1_fragmentation": pt.table1_fragmentation(read_rows),
        "table2_double_credit": pt.table2_double_credit(read_rows),
        "table3_chunking_intervals": long3,
        "table4a_candidates": pt.table4a_candidates(read_rows),
        "table4b_rerank": pt.table4b_rerank(read_rows, BUDGET),
        "table5_scope": pt.table5_scope(runs, BUDGET),
    }
    numbers = Numbers()
    for k, v in pt.numbers(full, read_rows).items():
        numbers.add(k, v, "paper_tables.numbers (same keys as the second conference study's numbers.tex)")
    subsets = pt.read_subsets(runs["corpus"])
    tables = {
        "results_best": best_table(read_rows("best")),
        "results_double_credit": pt.table2_compact(full["table2_double_credit"]).rename(
            columns=lambda c: c.replace("rerank ", "rr ")),
        "results_splitters": pt.table3_compact(compact3),
        "results_rerank": rerank_table(read_rows("stats_comparisons")),
        "appendix_splitter_intervals": intervals_compact(long3),
        "appendix_scope": pt.table5_compact(full["table5_scope"]),
        "appendix_ir_compact": ir_compact_table(runs),
    }
    if subsets is not None:
        tables["results_subsets"] = pt.table6_subsets(subsets[0])
        for k, v in pt.subset_numbers(*subsets).items():
            numbers.add(k, v, "paper_tables.subset_numbers (LegalBench-RAG per source, B=2500)")
    for k, v in pt.candidate_budget_numbers(runs_of).items():
        numbers.add(k, v, "paper_tables.candidate_budget_numbers")
    for k, v in pt.parent_window_numbers(runs_of, read_rows("summary")).items():
        numbers.add(k, v, "paper_tables.parent_window_numbers")
    cb = candidate_budget_table(runs_of, stats_dir)
    if cb is not None:
        tables["results_candidate_budget"] = cb
    numbers.update(best_numbers(read_rows("best")))
    numbers.update(effect_numbers(read_rows("stats_comparisons")))
    numbers.update(rerank_k_numbers(full["table2_double_credit"]))
    numbers.update(ir_numbers(runs))
    if sample is not None and (sample / "tables" / "summary.csv").exists():
        numbers.update(sample_rerank_numbers(pd.read_csv(sample / "tables" / "summary.csv")))

    stats = read_rows("stats_comparisons")
    sp = effect_rows(stats, "chunking")
    forest_figure(sp, "variant", SPLITTER_VARIANTS, out, "figure_splitters",  # two lines: in one, the panels' labels meet
                  r"$\Delta R^{\mathrm{unique}}$ against fixed windows" "\n" r"($B = 2500$)")
    rr = effect_rows(stats, "rerank")
    forest_figure(rr, "chunking", CHUNKINGS, out, "figure_rerank_effect",
                  r"$\Delta R^{\mathrm{unique}}$ after reranking ($B = 2500$)")
    budget_figure(read_rows, out, "figure_budget")
    pt.paper_style = journal_style  # the conference figures, drawn with the journal's font
    try:
        pt.figure3_candidates(read_rows, out, MAIN_SCOPE)
        pt.figure4_rerank(read_rows, out, MAIN_SCOPE, BUDGET)
        pt.figure1_fragmentation(read_rows, out)
    finally:
        pt.paper_style = PAPER_STYLE
    figures = {"figure_splitters.pdf": "figure_splitters.pdf", "figure_rerank_effect.pdf": "figure_rerank_effect.pdf",
               "figure_budget.pdf": "figure_budget.pdf", "figure3_candidates.pdf": "figure_candidates.pdf",
               "figure4_rerank.pdf": "figure_rerank_decomposition.pdf",
               "figure1_fragmentation.pdf": "figure_fragmentation.pdf"}
    log(f"journal_tables: main results: {len(tables)} tables, {len(numbers.values)} numbers, {len(figures)} figures")
    return tables, numbers, figures


# --- O10: legal reranker over seeds --------------------------------------------

O10_LEVELS = {"none": "no rerank", "msmarco": "MS MARCO", "legal": "legal"}
O10_COMPARISONS = {  # slug -> (baseline, variant, label)
    "mn": ("none", "msmarco", "MS MARCO $-$ none"),
    "ln": ("none", "legal", "legal $-$ none"),
    "lm": ("msmarco", "legal", "legal $-$ MS MARCO"),
}
O10_DEPTHS = {"b2500": ("chars", BUDGET), "k10": ("k", 10)}
O10_DEV = ("dev_rerank_recall_unique@5", "dev_rerank_recall_unique@5_corpus", "dev_rerank_recall_unique@5_document")


def o10_runs(run_dirs: list[Path]) -> dict[int, dict]:
    """seed -> {summary, comparisons, training_run, run} of each O10 run (one run per training seed).
    A run without its stats is refused, so that a seed still running is never silently left out."""
    out: dict[int, dict] = {}
    for run in run_dirs:
        cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        seed = int(cfg["training_run"]["seed"])
        tdir = run / "tables"
        for f in ("summary.csv", "stats_comparisons.csv"):
            if not (tdir / f).exists():
                raise FileNotFoundError(f"{tdir / f} missing; is the O10 run of seed {seed} finished?")
        if seed in out:
            raise ValueError(f"two O10 runs for seed {seed}")
        model = Path(cfg["model"])
        training = json.loads((model / "training_run.json").read_text(encoding="utf-8"))
        if int(training["seed"]) != seed or cfg["training_run"]["dev_best"] != training["dev_best"]:
            raise ValueError(f"{run}: training_run.json of {model} does not match the run config")
        out[seed] = {"summary": pd.read_csv(tdir / "summary.csv"), "comparisons": pd.read_csv(tdir / "stats_comparisons.csv"),
                     "training_run": training, "run": run}
    return dict(sorted(out.items()))


def o10_rows(by_seed: dict[int, dict], metric: str = "recall_unique") -> pd.DataFrame:
    """One row per dataset, splitter, retriever and depth (B = 2500, k = 10), R_unique
    (or another metric of summary.csv and stats_comparisons.csv, e.g. precision_unique).

    Levels: none and MS MARCO are the same in every seed (checked); legal is the mean over seeds of the
    per-seed means, with the lowest and highest seed mean (as O9 reports trained cells). Comparisons:
    mean over seeds of the per-seed mean paired difference, its seed range, each seed's 95% document
    bootstrap interval, and the number of seeds where it is significant after Holm, by sign."""
    seeds = list(by_seed)
    rows = []
    first = by_seed[seeds[0]]
    for dname, (cut, depth) in O10_DEPTHS.items():
        def at(df, cut=cut, depth=depth):
            return df[(df["cut"] == cut) & (df["depth"] == depth)]

        level = {s: at(by_seed[s]["summary"]).set_index(["dataset", "chunking", "retriever", "rerank"])[metric]
                 for s in seeds}
        comp = {}
        for s in seeds:
            c = at(by_seed[s]["comparisons"])
            c = c[(c["family"] == "rerank") & (c["metric"] == metric)].copy()
            c["significant"] = as_bool(c["significant"])
            comp[s] = c.set_index(["dataset", "chunking", "retriever", "baseline", "variant"])
        keys = at(first["summary"])[["dataset", "chunking", "retriever"]].drop_duplicates()
        for ds, chunk, ret in keys.itertuples(index=False):
            row = {"dataset": ds, "chunking": chunk, "retriever": ret, "depth": dname, "n_seeds": len(seeds)}
            for lv in ("none", "msmarco"):
                vals = [float(level[s].loc[(ds, chunk, ret, lv)]) for s in seeds]
                if max(vals) - min(vals) > 1e-12:
                    raise ValueError(f"O10: {lv} differs between seeds for {ds}/{chunk}/{ret}/{dname}")
                row[lv] = vals[0]
            legal = [float(level[s].loc[(ds, chunk, ret, "legal")]) for s in seeds]
            row.update({"legal": float(np.mean(legal)), "legal_min": min(legal), "legal_max": max(legal)})
            for slug_, (base, var, _) in O10_COMPARISONS.items():
                rs = [comp[s].loc[(ds, chunk, ret, base, var)] for s in seeds]
                diffs = [float(r["mean_diff"]) for r in rs]
                row.update({
                    f"{slug_}_diff": float(np.mean(diffs)), f"{slug_}_min": min(diffs), f"{slug_}_max": max(diffs),
                    f"{slug_}_nsig_pos": sum(bool(r["significant"]) and r["mean_diff"] > 0 for r in rs),
                    f"{slug_}_nsig_neg": sum(bool(r["significant"]) and r["mean_diff"] < 0 for r in rs),
                    f"{slug_}_n_docs": int(rs[0]["n_docs"]), f"{slug_}_n_queries": int(rs[0]["n_queries"]),
                })
                for s, r in zip(seeds, rs):
                    row[f"{slug_}_ci_low_s{s}"] = float(r["ci_low"])
                    row[f"{slug_}_ci_high_s{s}"] = float(r["ci_high"])
                    row[f"{slug_}_p_holm_s{s}"] = float(r["p_holm"])
            rows.append(row)
    return pd.DataFrame(rows)


def seed_cell(diff: float, n_pos: int, n_neg: int) -> str:
    """Signed mean over seeds; superscript = seeds in which the difference is significant (Holm) with that sign."""
    n = n_pos if diff >= 0 else n_neg
    return signed(diff) + (f"$^{{{n}}}$" if n else "")


def seed_range(mean: float, lo: float, hi: float, sign: bool = False) -> str:
    f = signed if sign else plain
    return f"{f(mean)} ({f(lo)}--{f(hi)})"


def o10_table(rows: pd.DataFrame, depth: str = "b2500", retrievers: dict[str, str] | None = None,
              comparisons: tuple[str, ...] = ("lm", "ln")) -> pd.DataFrame:
    """Compact: legal minus MS MARCO and legal minus none per dataset and retriever (rows) and splitter.
    ``retrievers`` maps the first stages of the rows to their names (default: the five established ones)."""
    names = RETRIEVER_NAMES if retrievers is None else retrievers
    r = rows[rows["depth"] == depth]
    out = []
    for cmp_ in comparisons:
        for ds in pt.DATASETS:
            for ret in names:
                row = {"comparison": O10_COMPARISONS[cmp_][2], "dataset": pt.SHORT_NAMES[ds], "retriever": names[ret]}
                for c in CHUNKINGS:
                    x = r[(r["dataset"] == ds) & (r["retriever"] == ret) & (r["chunking"] == c)]
                    row[CHUNKING_NAMES[c]] = (seed_cell(x[f"{cmp_}_diff"].iloc[0], x[f"{cmp_}_nsig_pos"].iloc[0],
                                                        x[f"{cmp_}_nsig_neg"].iloc[0]) if len(x) else "--")
                out.append(row)
    return pd.DataFrame(out)


def o10_appendix(rows: pd.DataFrame) -> pd.DataFrame:
    """Levels at B = 2500 (legal: mean and seed range) and legal minus MS MARCO at B = 2500 and k = 10."""
    b, k = rows[rows["depth"] == "b2500"], rows[rows["depth"] == "k10"]
    out = []
    for ds in pt.DATASETS:
        for ret in RETRIEVERS:
            for c in CHUNKINGS:
                x = b[(b["dataset"] == ds) & (b["retriever"] == ret) & (b["chunking"] == c)]
                y = k[(k["dataset"] == ds) & (k["retriever"] == ret) & (k["chunking"] == c)]
                if not len(x):
                    continue
                x, y = x.iloc[0], y.iloc[0]
                out.append({
                    "dataset": pt.SHORT_NAMES[ds], "retriever": RETRIEVER_NAMES[ret], "splitter": CHUNKING_NAMES[c],
                    "none": x["none"], "MS MARCO": x["msmarco"],
                    "legal (range)": seed_range(x["legal"], x["legal_min"], x["legal_max"]),
                    "legal $-$ MS MARCO": seed_cell(x["lm_diff"], x["lm_nsig_pos"], x["lm_nsig_neg"]),
                    "same, $k = 10$": seed_cell(y["lm_diff"], y["lm_nsig_pos"], y["lm_nsig_neg"]),
                })
    return pd.DataFrame(out)


def o10_dev_table(by_seed: dict[int, dict]) -> pd.DataFrame:
    rows = []
    for s, d in by_seed.items():
        t = d["training_run"]
        step = re.search(r"checkpoint-(\d+)$", str(t.get("best_checkpoint", "")))
        rows.append({"seed": s, "BM25": t["dev_bm25"][O10_DEV[0]], "MS MARCO": t["dev_before"][O10_DEV[0]],
                     "legal (best)": t["dev_best"], "best step": int(step.group(1)) if step else None,
                     "steps": int(t["steps"])})
    return pd.DataFrame(rows)


def o10_numbers(rows: pd.DataFrame, by_seed: dict[int, dict]) -> Numbers:
    n = Numbers()
    seeds = list(by_seed)
    n.add("o10-n-seeds", str(len(seeds)), "O10: training seeds of the legal reranker")
    n.add("o10-seeds", ", ".join(map(str, seeds)), "O10: the seeds")
    runs = [d["training_run"] for d in by_seed.values()]
    for field, key, what in (("train_pairs", "o10-train-pairs", "query-passage training pairs after removing repeats"),
                             ("train_triplets", "o10-train-triplets", "O9 training triplets the pairs come from"),
                             ("train_positives", "o10-train-positives", "positive pairs"),
                             ("dev_queries", "o10-dev-queries", "development queries"),
                             ("steps", "o10-steps", "training steps")):
        vals = {int(t[field]) for t in runs}
        if len(vals) != 1:
            raise ValueError(f"O10: {field} differs between seeds: {vals}")
        n.add(key, f"{vals.pop():,}", f"O10: {what} (training_run.json, same for every seed)")
    for field, key in (("dev_bm25", "bm25"), ("dev_before", "msmarco")):
        for metric, suffix in zip(O10_DEV, ("", "-corpus", "-document")):
            vals = {round(float(t[field][metric]), 12) for t in runs}
            if len(vals) != 1:
                raise ValueError(f"O10: {field} differs between seeds")
            n.add(f"o10-dev-{key}{suffix}", plain(vals.pop()),
                  f"O10: dev R_unique@5 ({'BM25 top 5' if key == 'bm25' else 'BM25 top 50 reranked by MS MARCO'})"
                  f"{', ' + suffix[1:] + ' scope part' if suffix else ''}")
    best = [float(t["dev_best"]) for t in runs]
    n.add("o10-dev-legal", plain(float(np.mean(best))), "O10: dev R_unique@5 of the best legal checkpoint, mean over seeds")
    n.add("o10-dev-legal-range", f"{plain(min(best))}--{plain(max(best))}", "O10: dev R_unique@5 of the best checkpoint, seed range")
    for s, v in zip(seeds, best):
        n.add(f"o10-dev-legal-s{s}", plain(v), f"O10: dev R_unique@5 of the best checkpoint, seed {s}")

    for ds in rows["dataset"].unique():
        r = rows[(rows["dataset"] == ds) & (rows["depth"] == "b2500")]
        n.add(f"o10-{DS_SLUG[ds]}-docs", f"{int(r['lm_n_docs'].iloc[0]):,}", "O10: held-out documents of this collection")
        n.add(f"o10-{DS_SLUG[ds]}-queries", f"{int(r['lm_n_queries'].iloc[0]):,}", "O10: queries on the held-out documents")

    n.update(o10_setting_numbers(rows, seeds))
    return n


def o10_setting_numbers(rows: pd.DataFrame, seeds: list[int], prefix: str = "o10", metric: str = "R_unique",
                        intervals: bool = True, retr_slug: dict[str, str] | None = None, label: str = "O10",
                        families: dict[str, str] | None = None) -> Numbers:
    """Keys per setting and counts over settings of one metric's o10_rows (prefix o10 = R_unique).
    ``retr_slug`` names the first stages of the rows in the keys (default: the five established ones);
    ``families`` (retriever -> slug) adds the counts per collection and family of first stages."""
    slugs = RETR_SLUG if retr_slug is None else retr_slug
    n = Numbers()
    for row in rows.to_dict("records"):
        key = f"{prefix}-{DS_SLUG[row['dataset']]}-{slugs[row['retriever']]}-{CHUNK_SLUG[row['chunking']]}"
        d = row["depth"]
        for lv in ("none", "msmarco", "legal"):
            n.add(f"{key}-{lv}-{d}", plain(row[lv]), f"{label}: {metric} ({d}) with reranker '{lv}'" + (", mean over seeds" if lv == "legal" else ""))
        n.add(f"{key}-legal-{d}-range", f"{plain(row['legal_min'])}--{plain(row['legal_max'])}", f"{label}: legal reranker, seed range")
        for c in O10_COMPARISONS:
            what = f"{label}: {O10_COMPARISONS[c][2]}, {metric} ({d})"
            n.add(f"{key}-{c}-{d}-diff", signed(row[f"{c}_diff"]), f"{what}, mean over seeds")
            n.add(f"{key}-{c}-{d}-range", f"{signed(row[f'{c}_min'])} to {signed(row[f'{c}_max'])}", f"{what}, seed range")
            n.add(f"{key}-{c}-{d}-nsig", str(int(row[f"{c}_nsig_pos"] if row[f"{c}_diff"] >= 0 else row[f"{c}_nsig_neg"])),
                  f"{what}: seeds where significant (Holm) with the sign of the mean")
            for s in (seeds if intervals else ()):
                n.add(f"{key}-{c}-{d}-ci-s{s}", ci(row[f"{c}_ci_low_s{s}"], row[f"{c}_ci_high_s{s}"]),
                      f"{what}: 95% document bootstrap interval, seed {s}")

    # Counts over settings: per collection, per collection and retriever, per collection and splitter
    # (and per collection and family of first stages, when families are given).
    k_all = len(seeds)
    groups = [["dataset"], ["dataset", "retriever"], ["dataset", "chunking"]]
    if families:
        rows = rows.assign(family=rows["retriever"].map(families))
        if rows["family"].isna().any():
            raise ValueError(f"{label}: first stages without a family: {sorted(set(rows.loc[rows['family'].isna(), 'retriever']))}")
        groups.append(["dataset", "family"])
    for d in O10_DEPTHS:
        r = rows[rows["depth"] == d]
        for group in groups:
            for keys, part in r.groupby(group):
                keys = keys if isinstance(keys, tuple) else (keys,)
                parts = [DS_SLUG[keys[0]]] + [slugs.get(k, CHUNK_SLUG.get(k, k)) for k in keys[1:]]
                base = f"{prefix}-" + "-".join(parts)
                for c in O10_COMPARISONS:
                    what = f"{label}: {O10_COMPARISONS[c][2]}, {metric} ({d}), over {'/'.join(group)}"
                    n.add(f"{base}-{c}-{d}-n", str(len(part)), f"{what}: settings")
                    n.add(f"{base}-{c}-{d}-npos", str(int((part[f"{c}_diff"] > 0).sum())), f"{what}: settings with a positive mean over seeds")
                    n.add(f"{base}-{c}-{d}-nneg", str(int((part[f"{c}_diff"] < 0).sum())), f"{what}: settings with a negative mean over seeds")
                    n.add(f"{base}-{c}-{d}-nsigpos-all", str(int((part[f"{c}_nsig_pos"] == k_all).sum())),
                          f"{what}: settings significantly positive in every seed")
                    n.add(f"{base}-{c}-{d}-nsigneg-all", str(int((part[f"{c}_nsig_neg"] == k_all).sum())),
                          f"{what}: settings significantly negative in every seed")
                    n.add(f"{base}-{c}-{d}-nsigpos-any", str(int((part[f"{c}_nsig_pos"] > 0).sum())),
                          f"{what}: settings significantly positive in at least one seed")
                    n.add(f"{base}-{c}-{d}-nsigneg-any", str(int((part[f"{c}_nsig_neg"] > 0).sum())),
                          f"{what}: settings significantly negative in at least one seed")
                    n.add(f"{base}-{c}-{d}-min", signed(part[f"{c}_diff"].min()), f"{what}: smallest mean over seeds")
                    n.add(f"{base}-{c}-{d}-max", signed(part[f"{c}_diff"].max()), f"{what}: largest mean over seeds")
    return n


# --- other text numbers: A1 pilot, A3 extraction, O9 split and pairs ------------

def a1_numbers(a1_dir: Path) -> Numbers:
    """Pilot agreement (A1): Cohen's kappa per type between the two pilot annotators' returned files."""
    from src.annotation import span_types as st

    n = Numbers()
    files = [a1_dir / "odgovori" / f"pilot_anotator_{i}.xlsx" for i in (1, 2)]
    if not all(f.exists() for f in files):
        return n
    rows, info = st.agreement(*(st.read_annotations(f) for f in files))
    kappas = {r["type"]: r["kappa"] for r in rows if not np.isnan(r["kappa"])}
    lo, hi = min(kappas, key=kappas.get), max(kappas, key=kappas.get)
    n.add("a1-pilot-n", str(info["compared"]), "A1 pilot: spans annotated by both annotators")
    n.add("a1-kappa-pilot", f"{info['mean_kappa']:.2f}", "A1 pilot: mean Cohen's kappa over the span types")
    n.add("a1-kappa-pilot-min", f"{kappas[lo]:.2f}", "A1 pilot: lowest per-type kappa")
    n.add("a1-kappa-pilot-min-type", lo.replace("_", " "), "A1 pilot: type with the lowest kappa")
    n.add("a1-kappa-pilot-max", f"{kappas[hi]:.2f}", "A1 pilot: highest per-type kappa")
    n.add("a1-kappa-pilot-n-perfect", str(sum(v >= 1 - 1e-12 for v in kappas.values())), "A1 pilot: types with kappa 1")
    n.add("a1-kappa-pilot-n-types", str(len(kappas)), "A1 pilot: span types")
    for t, v in kappas.items():
        n.add(f"a1-kappa-pilot-{slug(t)}", f"{v:.2f}", f"A1 pilot: kappa for {t}")
    n.add("a1-pilot-exact-match", f"{100 * info['exact_match']:.0f}\\%", "A1 pilot: spans with the same set of types")
    n.add("a1-pilot-n-disagree", str(len(info["disagreements"])), "A1 pilot: spans whose type sets differ")
    final = a1_dir / "pilot_konacno.csv"
    if final.exists():
        n.add("a1-pilot-final-n", str(len(st.read_annotations(final))), "A1 pilot: spans with final (agreed) labels")
    return n


def a3_numbers(stats_csv: Path) -> Numbers:
    n = Numbers()
    if not stats_csv.exists():
        return n
    s = pd.read_csv(stats_csv)
    n.add("a3-n-contracts-cuad", f"{len(s):,}", "A3 extraction: standalone CUAD contracts")
    n.add("a3-n-terms-cuad", f"{int(s['n_terms'].sum()):,}", "A3 extraction: defined terms on standalone CUAD")
    n.add("a3-median-terms-per-contract", f"{s['n_terms'].median():g}", "A3 extraction: median defined terms per contract")
    n.add("a3-n-refs-cuad", f"{int(s['n_references'].sum()):,}", "A3 extraction: cross-references on standalone CUAD")
    n.add("a3-ref-resolved-share", f"{100 * s['n_resolved'].sum() / s['n_references'].sum():.0f}\\%",
          "A3 extraction: share of cross-references resolved to a parser unit")
    return n


def o9_numbers(split_json: Path, pairs_log: Path) -> Numbers:
    n = Numbers()
    if split_json.exists():
        docs = json.loads(split_json.read_text(encoding="utf-8"))["documents"]
        n.add("o9-heldout-docs", f"{sum(len(v) for v in docs.values()):,}", "O9 split: held-out test documents (both collections)")
        for ds, v in docs.items():
            n.add(f"o9-heldout-docs-{DS_SLUG.get(ds, ds)}", f"{len(v):,}", f"O9 split: held-out test documents of {ds}")
    if pairs_log.exists():
        stats, _ = json.JSONDecoder().raw_decode(pairs_log.read_text(encoding="utf-8").lstrip())
        n.add("o9-excluded-docs", f"{int(stats['held_out']):,}",
              "O9 split: documents kept out of training (held-out test documents and their copies in full ContractNLI)")
        for part in ("train", "dev"):
            p = stats[part]
            n.add(f"o9-{part}-pairs", f"{int(p['pairs']):,}", f"O9 pairs: {part} triplets")
            n.add(f"o9-{part}-docs", f"{int(p['documents']):,}", f"O9 pairs: {part} documents")
            n.add(f"o9-{part}-distinct-questions", f"{int(p['distinct_questions']):,}", f"O9 pairs: distinct {part} questions")
            q = sum(v["queries"] for v in p["by_source"].values())
            ok = sum(v["ok"] for v in p["by_source"].values())
            n.add(f"o9-{part}-queries", f"{q:,}", f"O9 pairs: {part} queries")
            if part == "train":
                n.add("o9-share-queries-with-positive", f"{100 * ok / q:.0f}\\%",
                      "O9 pairs: share of training queries with a positive passage (span-coverage rule)")
    return n


O9_MODELS = ("b", "d", "e")


def o9_dev_numbers(models_dir: Path, log=print) -> Numbers:
    """Development R_unique@5 of the O9 encoders before and after training, from every completed
    ``<models_dir>/<model>-seed<s>/training_run.json``.

    training_run.json is written only when a training run ends, so a run still in progress has none
    and is left out (and logged); a file that cannot be parsed or lacks dev_best is skipped the same
    way, and trial runs are ignored. Runs of different splits are refused. Keys per model m:
    o9-dev-m-before (untrained encoder), -after (mean over completed seeds of the selected
    checkpoint), -range, -gain, -nseeds, -seeds and -sSEED; plus o9-dev-nseeds-done and
    o9-dev-models-done. Safe to rerun as more seeds finish."""
    n = Numbers()
    runs: dict[str, dict[int, dict]] = {}
    for f in sorted(Path(models_dir).glob("*/training_run.json")):
        try:
            t = json.loads(f.read_text(encoding="utf-8"))
            model, seed = str(t["model"]), int(t["seed"])
            before, best = float(t["dev_before"]), float(t["dev_best"])
        except (ValueError, KeyError, TypeError) as e:
            log(f"journal_tables: O9 dev: skipping {f} ({type(e).__name__}: {e})")
            continue
        if t.get("trial"):
            continue
        if model not in O9_MODELS:
            log(f"journal_tables: O9 dev: skipping {f}, model {model!r} not in {O9_MODELS}")
            continue
        if seed in runs.setdefault(model, {}):
            raise ValueError(f"O9 dev: two completed runs of model {model}, seed {seed}")
        runs[model][seed] = {"before": before, "best": best, "split": t.get("split_sha256"),
                             "queries": t.get("dev_queries")}
    splits = {r["split"] for m in runs.values() for r in m.values()}
    if len(splits) > 1:
        raise ValueError(f"O9 dev: training runs from different splits: {splits}")
    for d in Path(models_dir).glob("*-seed*"):
        if d.is_dir() and not (d / "training_run.json").exists():
            log(f"journal_tables: O9 dev: {d.name} has no training_run.json (still training?), left out")
    total = 0
    for model in O9_MODELS:
        if model not in runs:
            continue
        by_seed = dict(sorted(runs[model].items()))
        befores = {round(r["before"], 12) for r in by_seed.values()}
        if len(befores) != 1:
            raise ValueError(f"O9 dev: untrained dev score of model {model} differs between seeds: {befores}")
        before = befores.pop()
        best = [r["best"] for r in by_seed.values()]
        mean = float(np.mean(best))
        what = f"O9 dev R_unique@5, model ({model})"
        n.add(f"o9-dev-{model}-before", plain(before), f"{what}: before training (training_run.json dev_before)")
        n.add(f"o9-dev-{model}-after", plain(mean), f"{what}: selected checkpoint, mean over completed seeds")
        n.add(f"o9-dev-{model}-range", f"{plain(min(best))}--{plain(max(best))}", f"{what}: selected checkpoint, seed range")
        n.add(f"o9-dev-{model}-gain", signed(mean - before), f"{what}: mean after minus before")
        n.add(f"o9-dev-{model}-nseeds", str(len(best)), f"{what}: completed seeds")
        n.add(f"o9-dev-{model}-seeds", ", ".join(map(str, by_seed)), f"{what}: completed seeds")
        for s, r in by_seed.items():
            n.add(f"o9-dev-{model}-s{s}", plain(r["best"]), f"{what}: selected checkpoint, seed {s}")
        total += len(best)
    n.add("o9-dev-nseeds-done", str(total), "O9 dev: completed training runs (models x seeds)")
    n.add("o9-dev-models-done", ", ".join(f"({m})" for m in O9_MODELS if m in runs), "O9 dev: models with a completed run")
    log(f"journal_tables: O9 dev: {total} completed runs: " +
        ", ".join(f"{m} seeds {sorted(runs[m])}" for m in O9_MODELS if m in runs))
    return n


def write_aligned(out: Path, name: str, df: pd.DataFrame, align: str) -> None:
    """paper_tables.write, then the column alignment of the LaTeX table set explicitly
    (cells with a superscript are strings that latex() would left-align)."""
    write(out, name, df)
    tex = (out / f"{name}.tex").read_text(encoding="utf-8")
    tex = re.sub(r"\\begin\{tabular\}\{[a-z]+\}", lambda m: f"\\begin{{tabular}}{{{align}}}", tex, count=1)
    (out / f"{name}.tex").write_text(tex, encoding="utf-8")


# --- zero coverage, sources across budgets, question clusters ---------------------

# Recommended configuration per collection (discussion, tab:disc-guide): chunking, retriever, rerank.
RECOMMENDED = {"legalbenchrag": ("struct_a", "dense_generic", False), "cuad": ("struct_a", "hybrid_generic", True)}
ZERO_FILES = {"legalbenchrag": "legalbenchrag-corpus.csv", "cuad": "cuad-document.csv"}
SUBSET_BUDGETS = (500, 2500, 5000)
SUBSET_SLUG = {"legalbenchrag_contractnli": "contractnli", "legalbenchrag_cuad": "lbrcuad",
               "legalbenchrag_maud": "maud", "legalbenchrag_privacy_qa": "privacyqa"}
WEAK_FIRST_STAGES = ("bm25", "dense_legalbert", "hybrid_legalbert")


def pct(v: float) -> str:
    return f"{100 * v:.0f}\\%"


def zero_numbers(zero_dir: Path) -> Numbers:
    """Share of queries with R_unique = 0 for the recommended configuration of each
    collection (src.eval.zero_coverage), at each budget and per LBR source at B = 2500."""
    n = Numbers()
    for dataset, (chunking, retriever, rerank) in RECOMMENDED.items():
        df = pd.read_csv(zero_dir / ZERO_FILES[dataset])
        df["rerank"] = df["rerank"].astype(str) == "True"
        ds = DS_SLUG[dataset]
        name = f"{CHUNKING_NAMES[chunking]}, {RETRIEVER_NAMES[retriever]}{' + rerank' if rerank else ''}"
        rec = df[(df["chunking"] == chunking) & (df["retriever"] == retriever) & (df["rerank"] == rerank)]
        for row in rec.to_dict("records"):
            budget = int(row["depth"])
            if row["source"] == "all":
                suffix = "" if budget == BUDGET else f"-b{budget}"
                n.add(f"zero-{ds}-rec{suffix}", pct(row["share_zero"]),
                      f"{DATASET_NAMES[dataset]}: share of queries with R_unique = 0, recommended ({name}), B = {budget}")
                n.add(f"zero-{ds}-rec-n{suffix}", f"{int(row['n_zero']):,}",
                      f"{DATASET_NAMES[dataset]}: queries with R_unique = 0, recommended ({name}), B = {budget}")
            elif budget == BUDGET and row["source"] in SUBSET_SLUG:
                n.add(f"zero-{ds}-rec-{SUBSET_SLUG[row['source']]}", pct(row["share_zero"]),
                      f"{row['source']}: share of queries with R_unique = 0, recommended ({name}), B = {BUDGET}")
        best = df[(df["source"] == "all") & (df["depth"] == BUDGET)]
        n.add(f"zero-{ds}-min", pct(best["share_zero"].min()),
              f"{DATASET_NAMES[dataset]}: smallest share of queries with R_unique = 0 over all configurations, B = {BUDGET}")
    return n


def read_subset_budgets(folder: Path) -> pd.DataFrame | None:
    parts = []
    for budget in SUBSET_BUDGETS:
        path = folder / f"b{budget}" / "subsets_comparisons.csv"
        if not path.exists():
            return None
        parts.append(pd.read_csv(path).assign(budget=budget))
    df = pd.concat(parts, ignore_index=True)
    df["significant"] = as_bool(df["significant"])
    df["chunking"] = df["chunking"].fillna("")
    return df


def subset_budget_rows(df: pd.DataFrame) -> pd.DataFrame:
    """A - Fixed (first stage) and reranking with fixed windows and with A, per source and budget."""
    split = df[(df["family"] == "chunking") & (df["variant"] == "struct_a")].assign(effect="a")
    rr = df[df["family"] == "rerank"].copy()
    rr["effect"] = "rr-" + rr["chunking"].map(CHUNK_SLUG)
    return pd.concat([split, rr], ignore_index=True)


def subset_budget_table(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (source, budget), g in rows.groupby(["source", "budget"]):
        row = {"source": SOURCE_NAMES[SUBSET_SLUG[source]], "B": int(budget)}
        for effect, label in (("a", "A$-$F"), ("rr-a", "RR")):
            for r in g[g["effect"] == effect].to_dict("records"):
                row[f"{label} {RETRIEVER_NAMES[r['retriever']]}"] = star(r["mean_diff"], r["significant"]).replace("-", "$-$")
        out.append(row)
    order = [SOURCE_NAMES[s] for s in SUBSET_SLUG.values()]
    t = pd.DataFrame(out)
    t["_o"] = t["source"].map(order.index)
    return t.sort_values(["_o", "B"]).drop(columns="_o").reset_index(drop=True)


def subset_budget_numbers(rows: pd.DataFrame) -> Numbers:
    n = Numbers()
    for r in rows.to_dict("records"):
        key = f"sbud-{SUBSET_SLUG[r['source']]}-{RETR_SLUG[r['retriever']]}-{r['effect']}-b{int(r['budget'])}"
        n.add(f"{key}-diff", signed(r["mean_diff"]), f"O5 per source, {r['effect']}, R_unique at B = {r['budget']}")
        n.add(f"{key}-sig", "yes" if r["significant"] else "no", "significant after Holm (within budget and kind)")

    def summary(prefix: str, sel: pd.DataFrame, meaning: str) -> None:
        n.add(f"{prefix}-min", signed(sel["mean_diff"].min()), f"{meaning}: smallest")
        n.add(f"{prefix}-max", signed(sel["mean_diff"].max()), f"{meaning}: largest")
        n.add(f"{prefix}-n", str(len(sel)), f"{meaning}: settings (sources x budgets [x splitters])")
        n.add(f"{prefix}-npos", str(int((sel["mean_diff"] > 0).sum())), f"{meaning}: positive")
        n.add(f"{prefix}-nneg", str(int((sel["mean_diff"] < 0).sum())), f"{meaning}: negative")
        n.add(f"{prefix}-nsigpos", str(int((sel["significant"] & (sel["mean_diff"] > 0)).sum())),
              f"{meaning}: significantly positive")
        n.add(f"{prefix}-nsigneg", str(int((sel["significant"] & (sel["mean_diff"] < 0)).sum())),
              f"{meaning}: significantly negative")

    for retriever in RETRIEVERS:
        r = rows[rows["retriever"] == retriever]
        summary(f"sbud-{RETR_SLUG[retriever]}-a", r[r["effect"] == "a"],
                f"A - Fixed, {retriever}, over LBR sources and B in 500/2500/5000")
        summary(f"sbud-{RETR_SLUG[retriever]}-rr", r[r["effect"] != "a"],
                f"rerank, {retriever}, Fixed and A, over LBR sources and B in 500/2500/5000")
        summary(f"sbud-{RETR_SLUG[retriever]}-rra", r[r["effect"] == "rr-a"],
                f"rerank with A, {retriever}, over LBR sources and B in 500/2500/5000")
    weak = rows[rows["retriever"].isin(WEAK_FIRST_STAGES) & (rows["effect"] != "a")]
    summary("sbud-weak-rr-lbrcuad", weak[weak["source"] == "legalbenchrag_cuad"],
            "rerank after BM25, LEGAL-BERT, BM25+LEGAL-BERT on the CUAD part of LBR")
    summary("sbud-weak-rr-other", weak[weak["source"] != "legalbenchrag_cuad"],
            "rerank after BM25, LEGAL-BERT, BM25+LEGAL-BERT on ContractNLI, MAUD and PrivacyQA")
    return n


# --- O5 step 3: macro average over the LegalBench-RAG sources (src.eval.macro_sources) ---

MACRO_AVG = {"w": "weighted", "m": "macro"}


def read_macro(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if not all((folder / f).exists() for f in ("levels.csv", "comparisons.csv")):
        return None
    lv, comp = pd.read_csv(folder / "levels.csv"), pd.read_csv(folder / "comparisons.csv")
    lv["rerank"] = as_bool(lv["rerank"])
    comp["chunking"] = comp["chunking"].fillna("")
    for a in MACRO_AVG.values():
        comp[f"{a}_significant"] = as_bool(comp[f"{a}_significant"])
    comp["effect"] = [CHUNK_SLUG[v] if f == "chunking" else "rr-" + CHUNK_SLUG[c]
                      for f, v, c in zip(comp["family"], comp["variant"], comp["chunking"])]
    return lv, comp


def macro_config_name(chunking: str, retriever: str, rerank: bool) -> str:
    return f"{CHUNKING_NAMES[chunking]} + {RETRIEVER_NAMES[retriever]}" + (" + rerank" if rerank else "")


def macro_table(lv: pd.DataFrame, comp: pd.DataFrame, budget: int = BUDGET) -> pd.DataFrame:
    """Per retriever and splitter at one budget: R_unique without and with reranking, the reranking effect
    and the splitter minus fixed windows, each query-weighted (w) and as the macro mean over sources (m)."""
    lv, comp = lv[lv["budget"] == budget], comp[comp["budget"] == budget]
    out = []
    for ret in RETRIEVERS:
        for c in CHUNKINGS:
            x = lv[(lv["retriever"] == ret) & (lv["chunking"] == c)].set_index("rerank")
            if not len(x):
                continue
            row = {"retriever": RETRIEVER_NAMES[ret], "splitter": CHUNKING_NAMES[c]}
            for rr, label in ((False, "first stage"), (True, "reranked")):
                for a, name in MACRO_AVG.items():
                    row[f"{label} ({a})"] = float(x.loc[rr, name])
            sel = comp[comp["retriever"] == ret]
            for effect, label in (("rr-" + CHUNK_SLUG[c], "rerank"), (CHUNK_SLUG[c], "$-$Fixed")):
                y = sel[sel["effect"] == effect]
                for a, name in MACRO_AVG.items():
                    row[f"{label} ({a})"] = (star(y[f"{name}_diff"].iloc[0], y[f"{name}_significant"].iloc[0])
                                             if len(y) else "--")
            out.append(row)
    return pd.DataFrame(out)


def macro_numbers(lv: pd.DataFrame, comp: pd.DataFrame) -> Numbers:
    from scipy.stats import kendalltau

    n = Numbers()
    what0 = "O5 macro: R_unique on LegalBench-RAG"
    for r in lv.to_dict("records"):
        key = f"macro-b{int(r['budget'])}-{RETR_SLUG[r['retriever']]}-{CHUNK_SLUG[r['chunking']]}-{'rr' if r['rerank'] else 'norr'}"
        for a, name in MACRO_AVG.items():
            n.add(f"{key}-{a}", plain(r[name]), f"{what0} at B = {r['budget']}, {name} mean over the four sources")
    for budget, g in lv.groupby("budget"):
        b = f"macro-b{int(budget)}"
        best = {}
        for a, name in MACRO_AVG.items():
            top = g.sort_values(name, ascending=False).iloc[0]
            best[a] = (top["chunking"], top["retriever"], bool(top["rerank"]))
            n.add(f"{b}-best-{a}", macro_config_name(*best[a]), f"{what0} at B = {budget}: best configuration, {name} mean")
            n.add(f"{b}-best-{a}-value", plain(top[name]), f"{what0} at B = {budget}: R_unique of the best configuration, {name} mean")
        n.add(f"{b}-best-same", "yes" if best["w"] == best["m"] else "no", f"{what0} at B = {budget}: same best configuration")
        tau = kendalltau(g["weighted"], g["macro"]).statistic
        n.add(f"{b}-kendall", f"{tau:.2f}", f"{what0} at B = {budget}: Kendall tau between the two orders of the {len(g)} configurations")
        n.add(f"{b}-nconfigs", str(len(g)), f"{what0} at B = {budget}: configurations ranked")
        for k in (5, 10):
            tw = set(g.nsmallest(k, "rank_weighted").index)
            tm = set(g.nsmallest(k, "rank_macro").index)
            n.add(f"{b}-top{k}-overlap", str(len(tw & tm)), f"{what0} at B = {budget}: configurations in the top {k} under both means")
        order = g.sort_values("rank_weighted")
        same = (order["rank_weighted"] == order["rank_macro"]).astype(int).cumprod()
        n.add(f"{b}-same-rank-prefix", str(int(same.sum())),
              f"{what0} at B = {budget}: leading configurations (by the weighted mean) with the same rank under both means")

    what1 = "O5 macro: difference in R_unique on LegalBench-RAG"
    for r in comp.to_dict("records"):
        key = f"macro-b{int(r['budget'])}-{RETR_SLUG[r['retriever']]}-{r['effect']}"
        for a, name in MACRO_AVG.items():
            w = f"{what1}, {r['effect']} ({r['retriever']}) at B = {r['budget']}, {name} mean"
            n.add(f"{key}-{a}-diff", signed(r[f"{name}_diff"]), w)
            n.add(f"{key}-{a}-ci", ci(r[f"{name}_ci_low"], r[f"{name}_ci_high"]),
                  f"{w}: 95% bootstrap interval, documents resampled within each source")
            n.add(f"{key}-{a}-sig", "yes" if r[f"{name}_significant"] else "no",
                  f"{w}: significant after Holm (sign flips by document; within budget and kind of comparison)")

    def counts(prefix: str, sel: pd.DataFrame, meaning: str) -> None:
        n.add(f"{prefix}-n", str(len(sel)), f"{meaning}: comparisons")
        for a, name in MACRO_AVG.items():
            d, sig = sel[f"{name}_diff"], sel[f"{name}_significant"]
            n.add(f"{prefix}-npos-{a}", str(int((d > 0).sum())), f"{meaning}: positive, {name} mean")
            n.add(f"{prefix}-nneg-{a}", str(int((d < 0).sum())), f"{meaning}: negative, {name} mean")
            n.add(f"{prefix}-nsigpos-{a}", str(int((sig & (d > 0)).sum())), f"{meaning}: significantly positive, {name} mean")
            n.add(f"{prefix}-nsigneg-{a}", str(int((sig & (d < 0)).sum())), f"{meaning}: significantly negative, {name} mean")
            n.add(f"{prefix}-min-{a}", signed(d.min()), f"{meaning}: smallest, {name} mean")
            n.add(f"{prefix}-max-{a}", signed(d.max()), f"{meaning}: largest, {name} mean")
        flip = np.sign(sel["weighted_diff"]) != np.sign(sel["macro_diff"])
        n.add(f"{prefix}-nflip", str(int(flip.sum())), f"{meaning}: opposite sign under the two means")
        n.add(f"{prefix}-nflip-sig", str(int((flip & (sel["weighted_significant"] | sel["macro_significant"])).sum())),
              f"{meaning}: opposite sign and significant under at least one mean")
        n.add(f"{prefix}-nsig-lost", str(int((sel["weighted_significant"] & ~sel["macro_significant"]).sum())),
              f"{meaning}: significant with the weighted mean only")
        n.add(f"{prefix}-nsig-gained", str(int((~sel["weighted_significant"] & sel["macro_significant"]).sum())),
              f"{meaning}: significant with the macro mean only")

    counts("macro-all", comp, f"{what1}, all budgets, splitters and rerank")
    for budget, g in comp.groupby("budget"):
        b = f"macro-b{int(budget)}"
        counts(f"{b}-all", g, f"{what1} at B = {budget}")
        counts(f"{b}-split", g[g["family"] == "chunking"], f"{what1} at B = {budget}, splitter minus fixed windows")
        counts(f"{b}-rr", g[g["family"] == "rerank"], f"{what1} at B = {budget}, rerank")
        for ret in RETRIEVERS:
            r = g[g["retriever"] == ret]
            counts(f"{b}-{RETR_SLUG[ret]}-rr", r[r["family"] == "rerank"],
                   f"{what1} at B = {budget}, rerank after {ret} over the five splitters")
        a = g[g["effect"] == "a"]
        counts(f"{b}-a", a, f"{what1} at B = {budget}, A minus fixed windows over the five retrievers")
    for ret in RETRIEVERS:
        r = comp[(comp["retriever"] == ret) & (comp["family"] == "rerank")]
        counts(f"macro-{RETR_SLUG[ret]}-rr", r, f"{what1}, rerank after {ret} over splitters and B in 500/2500/5000")
    counts("macro-a", comp[comp["effect"] == "a"], f"{what1}, A minus fixed windows over retrievers and B in 500/2500/5000")
    return n


QC_SCHEMES = {"main": "documents", "question": "questions", "twoway": "crossed"}


def qc_effect(r: dict) -> str:
    if r["family"] == "chunking":
        return "a-" + ("rerank" if str(r["rerank"]) == "True" else "first")
    return "rr-" + CHUNK_SLUG[r["chunking"]]


def qc_rows(folder: Path) -> pd.DataFrame:
    df = pd.read_csv(folder / "comparisons.csv")
    df["chunking"] = df["chunking"].fillna("")
    for c in [c for c in df.columns if c.endswith("_significant") or c.endswith("_excludes_zero")]:
        df[c] = as_bool(df[c])
    df["effect"] = [qc_effect(r) for r in df.to_dict("records")]
    return df


def qc_table(df: pd.DataFrame) -> pd.DataFrame:
    labels = {"a-first": "A $-$ Fixed", "a-rerank": "A $-$ Fixed, reranked", "rr-fixed": "rerank, Fixed",
              "rr-a": "rerank, A"}
    out = []
    for r in df.to_dict("records"):
        row = {"collection": DATASET_NAMES[r["dataset"]], "comparison": labels[r["effect"]],
               "first stage": RETRIEVER_NAMES[r["retriever"]], "diff": signed(r["mean_diff"])}
        for scheme, label in QC_SCHEMES.items():
            mark = "*" if r[f"{scheme}_significant"] else ""
            row[label] = ci(r[f"{scheme}_ci_low"], r[f"{scheme}_ci_high"]) + mark
        out.append(row)
    t = pd.DataFrame(out)
    t["_d"] = t["collection"].map([DATASET_NAMES[d] for d in MAIN_SCOPE].index)
    t["_c"] = t["comparison"].map(list(labels.values()).index)
    t["_r"] = t["first stage"].map([RETRIEVER_NAMES[r] for r in RETRIEVERS].index)
    return t.sort_values(["_d", "_c", "_r"]).drop(columns=["_d", "_c", "_r"]).reset_index(drop=True)


def qc_numbers(df: pd.DataFrame, clusters: pd.DataFrame) -> Numbers:
    n = Numbers()
    for dataset in MAIN_SCOPE:
        n.add(f"qc-nclusters-{DS_SLUG[dataset]}", str(int((clusters["dataset"] == dataset).sum())),
              f"question clusters (distinct question texts without the document reference) in {DATASET_NAMES[dataset]}")
    for source, s in SUBSET_SLUG.items():
        n.add(f"qc-nclusters-{s}", str(int((clusters["source"] == source).sum())), f"question clusters in {source}")
    n.add("qc-n", str(len(df)), "question-cluster sensitivity: comparisons (2 collections x 5 first stages x 4)")
    main_sig = df[df["main_significant"]]
    n.add("qc-n-main-sig", str(len(main_sig)), "comparisons significant in the main document-level analysis")
    for scheme in ("question", "twoway"):
        kept = main_sig[main_sig[f"{scheme}_significant"]]
        n.add(f"qc-n-{scheme}-sig", str(len(kept)), f"of these, still significant after Holm resampling by {scheme}")
        n.add(f"qc-n-{scheme}-lost", str(len(main_sig) - len(kept)), f"of these, not significant resampling by {scheme}")
        n.add(f"qc-n-{scheme}-ci-zero", str(int((~main_sig[f"{scheme}_excludes_zero"]).sum())),
              f"of these, {scheme} 95% interval contains zero (no correction)")
        opposite = ((df[f"{scheme}_ci_high"] < 0) & (df["mean_diff"] > 0)) | ((df[f"{scheme}_ci_low"] > 0) & (df["mean_diff"] < 0))
        n.add(f"qc-n-{scheme}-opposite", str(int(opposite.sum())), f"{scheme} interval on the other side of zero than the mean")
        n.add(f"qc-n-{scheme}-gained", str(int((~df["main_significant"] & df[f"{scheme}_significant"]).sum())),
              f"not significant in the main analysis but significant resampling by {scheme}")
        for dataset in MAIN_SCOPE:
            for effect in ("a", "rr"):
                sel = main_sig[(main_sig["dataset"] == dataset) & main_sig["effect"].str.startswith(effect + "-")]
                key = f"qc-{DS_SLUG[dataset]}-{effect}"
                n.add(f"{key}-n-main-sig", str(len(sel)), f"{dataset} {effect}: significant in the main analysis")
                n.add(f"{key}-n-{scheme}-sig", str(int(sel[f"{scheme}_significant"].sum())),
                      f"{dataset} {effect}: of these, significant resampling by {scheme}")
    for r in df.to_dict("records"):
        key = f"qc-{DS_SLUG[r['dataset']]}-{RETR_SLUG[r['retriever']]}-{r['effect']}"
        n.add(f"{key}-diff", signed(r["mean_diff"]), "question-cluster sensitivity: mean difference, R_unique, B = 2500")
        for scheme in ("main", "doc", "question", "twoway"):
            n.add(f"{key}-{scheme}-ci", ci(r[f"{scheme}_ci_low"], r[f"{scheme}_ci_high"]), f"95% interval, {scheme}")
        for scheme in ("question", "twoway"):
            n.add(f"{key}-{scheme}-p", plain(r[f"{scheme}_p_holm"]), f"Holm-adjusted p, {scheme}")
    return n


# --- A1: span types, the pre-registered qualification test, reliability ------------

A1_TYPES = {"obligation": "Obligation", "prohibition_rule": "Prohibition or rule", "exception": "Exception",
            "condition": "Condition", "definition": "Definition", "deadline_duration": "Term or duration",
            "cross_reference": "Cross-reference", "other": "Other", "all": "All spans"}
A1_GROUPS = {"qualification": "q", "general_rule": "gr", "definition_reference": "defref", "excluded": "excl"}
A1_CONFIGS = {("naive", False): "fixed", ("naive", True): "fixedrr", ("struct_a", False): "a", ("struct_a", True): "arr"}
A1_CONFIG_NAMES = {"fixed": "Fixed", "fixedrr": "Fixed + rerank", "a": "A", "arr": "A + rerank"}
A1_EFFECTS = {"rerank_fixed": "rrfixed", "rerank_a": "rra", "a_minus_fixed": "afixed"}
A1_WEIGHTING = {"weighted": "", "equal": "-eq"}
LENGTH_NAMES = {"short": "shortest", "medium": "middle", "long": "longest"}


def a1_config(chunking: str, rerank) -> str:
    return A1_CONFIGS[(chunking, str(rerank) == "True")]


def read_a1q(folder: Path, sensitivity: bool = False, resolved: bool = False) -> dict[str, pd.DataFrame] | None:
    """Outputs of qualification_test analyze: the main analysis (status MAIN), or with
    ``sensitivity`` a run with replaced labels (status SENSITIVITY ..., analyze --override)."""
    names = ("group_counts", "levels", "deltas", "contrasts", "length_cuts")
    if not all((folder / f"{n}.csv").exists() for n in names):
        return None
    out = {n: pd.read_csv(folder / f"{n}.csv") for n in names}
    status = out["contrasts"]["status"].astype(str)
    if resolved and not status.str.startswith("RESOLVED").all():
        raise ValueError(f"{folder}: not a run with the settled labels (status {status.iloc[0]})")
    if sensitivity and not status.str.startswith("SENSITIVITY").all():
        raise ValueError(f"{folder}: not a sensitivity run of the A1.7 analysis (status {status.iloc[0]})")
    if not sensitivity and not resolved and (status != "MAIN").any():
        raise ValueError(f"{folder}: not the main A1.7 analysis (status {out['contrasts']['status'].iloc[0]})")
    for n in ("levels", "deltas", "contrasts"):
        out[n]["cfg"] = [a1_config(c, r) for c, r in zip(out[n]["chunking"], out[n]["rerank"])]
    out["contrasts"]["significant"] = as_bool(out["contrasts"]["significant"])
    return out


def a1q_numbers(q: dict[str, pd.DataFrame]) -> Numbers:
    """Keys a1q-*: groups, Delta and contrasts of the pre-registered A1.7 test (runs/a1-qualification)."""
    n = Numbers()
    for r in q["group_counts"].to_dict("records"):
        ds = DS_SLUG[r["dataset"]]
        n.add(f"a1q-n-{A1_GROUPS[r['group']]}-{ds}", str(int(r["n_spans"])), f"A1.7 {r['dataset']}: spans in group {r['group']}")
        if r["group"] == "qualification":
            n.add(f"a1q-n-mixed-{ds}", str(int(r["n_mixed"])), f"A1.7 {r['dataset']}: qualifications that also state a rule (mixed)")
            n.add(f"a1q-n-pure-{ds}", str(int(r["n_spans"] - r["n_mixed"])), f"A1.7 {r['dataset']}: qualifications without a rule label (pure)")
    for d, g in q["group_counts"].groupby("dataset"):
        n.add(f"a1q-n-spans-{DS_SLUG[d]}", str(int(g["n_spans"].sum())), f"A1.7 {d}: annotated spans")
    for d, g in q["length_cuts"].groupby("dataset"):
        r = g.iloc[0]
        n.add(f"a1q-cut1-{DS_SLUG[d]}", f"{r['cut_1']:.0f}", f"A1.7 {d}: first length tercile cut point (characters)")
        n.add(f"a1q-cut2-{DS_SLUG[d]}", f"{r['cut_2']:.0f}", f"A1.7 {d}: second length tercile cut point (characters)")
    c, dl, lv = q["contrasts"], q["deltas"], q["levels"]
    main = c[(c["comparison"] == "main")]
    for w, suf in A1_WEIGHTING.items():
        allc = main[(main["weighting"] == w) & (main["length_group"] == "all")]
        n.add(f"a1q-con{suf}-n", str(len(allc)), f"A1.7 ({w}): contrasts Delta(config) - Delta(A) over both collections")
        n.add(f"a1q-con{suf}-nsig", str(int(allc["significant"].sum())), f"A1.7 ({w}): of these, significant after Holm")
        n.add(f"a1q-con{suf}-nneg", str(int((allc["contrast"] < 0).sum())), f"A1.7 ({w}): contrasts below zero")
        n.add(f"a1q-con{suf}-nciexcl", str(int(((allc["ci_high"] < 0) | (allc["ci_low"] > 0)).sum())),
              f"A1.7 ({w}): contrasts whose uncorrected 95% interval excludes zero")
        for d, g in allc.groupby("dataset"):
            ds = DS_SLUG[d]
            n.add(f"a1q-con{suf}-{ds}-n", str(len(g)), f"A1.7 {d} ({w}): contrasts")
            n.add(f"a1q-con{suf}-{ds}-nneg", str(int((g["contrast"] < 0).sum())), f"A1.7 {d} ({w}): contrasts below zero")
            n.add(f"a1q-con{suf}-{ds}-min", signed(g["contrast"].min()), f"A1.7 {d} ({w}): smallest contrast")
            n.add(f"a1q-con{suf}-{ds}-max", signed(g["contrast"].max()), f"A1.7 {d} ({w}): largest contrast")
            n.add(f"a1q-con{suf}-{ds}-pmin", plain(g["p_holm"].min()), f"A1.7 {d} ({w}): smallest Holm-adjusted p")
        terc = main[(main["weighting"] == w) & (main["length_group"] != "all") & main["p_value"].notna()]
        n.add(f"a1q-terc{suf}-n", str(len(terc)), f"A1.7 ({w}): estimable contrasts within length terciles")
        n.add(f"a1q-terc{suf}-nsig", str(int(terc["significant"].sum())), f"A1.7 ({w}): of these, significant after Holm")
        for r in allc.to_dict("records"):
            key = f"a1q-con{suf}-{DS_SLUG[r['dataset']]}-{RETR_SLUG[r['retriever']]}-{r['cfg']}"
            n.add(key, signed(r["contrast"]), f"A1.7 ({w}): Delta({r['cfg']}) - Delta(A), {r['dataset']}, {r['retriever']}")
            n.add(f"{key}-ci", ci(r["ci_low"], r["ci_high"]), "95% bootstrap interval over documents")
            n.add(f"{key}-p", plain(r["p_holm"]), "Holm-adjusted p over the five first stages")
        dall = dl[(dl["comparison"] == "main") & (dl["weighting"] == w) & (dl["length_group"] == "all")]
        for d, g in dall.groupby("dataset"):
            ds = DS_SLUG[d]
            n.add(f"a1q-delta{suf}-{ds}-n", str(len(g)), f"A1.7 {d} ({w}): Delta values (5 first stages x 4 configurations)")
            n.add(f"a1q-delta{suf}-{ds}-npos", str(int((g["delta"] > 0).sum())), f"A1.7 {d} ({w}): Delta > 0 (qualifications covered better)")
            n.add(f"a1q-delta{suf}-{ds}-min", signed(g["delta"].min()), f"A1.7 {d} ({w}): smallest Delta")
            n.add(f"a1q-delta{suf}-{ds}-max", signed(g["delta"].max()), f"A1.7 {d} ({w}): largest Delta")
            unc = g[g["p_value"] < 0.05]
            n.add(f"a1q-delta{suf}-{ds}-nunc", str(len(unc)), f"A1.7 {d} ({w}): Delta with uncorrected p < 0.05")
            n.add(f"a1q-delta{suf}-{ds}-nunc-pos", str(int((unc["delta"] > 0).sum())), f"A1.7 {d} ({w}): of these, positive")
            n.add(f"a1q-delta{suf}-{ds}-cihw", f"{((g['ci_high'] - g['ci_low']) / 2).median():.2f}",
                  f"A1.7 {d} ({w}): median half-width of the 95% interval of Delta")
        for r in dall.to_dict("records"):
            key = f"a1q-delta{suf}-{DS_SLUG[r['dataset']]}-{RETR_SLUG[r['retriever']]}-{r['cfg']}"
            n.add(key, signed(r["delta"]), f"A1.7 ({w}): Delta = qualification - general rule, {r['dataset']}, {r['retriever']}, {r['cfg']}")
            n.add(f"{key}-ci", ci(r["ci_low"], r["ci_high"]), "95% bootstrap interval over documents")
        lall = lv[(lv["weighting"] == w) & (lv["length_group"] == "all") & lv["group"].isin(["qualification", "general_rule"])]
        for r in lall.to_dict("records"):
            key = f"a1q-level{suf}-{DS_SLUG[r['dataset']]}-{A1_GROUPS[r['group']]}-{RETR_SLUG[r['retriever']]}-{r['cfg']}"
            n.add(key, plain(r["mean_r_unique"]), f"A1.7 ({w}): mean R_unique at B = 2500 of {r['group']}")
    terc_all = main[(main["length_group"] != "all") & main["p_value"].notna()]
    n.add("a1q-terc-n-all", str(len(terc_all)), "A1.7: estimable contrasts within terciles, both weightings")
    n.add("a1q-terc-nsig-all", str(int(terc_all["significant"].sum())), "A1.7: of these, significant after Holm")
    sig = terc_all[terc_all["significant"]]
    n.add("a1q-terc-sig-desc", "; ".join(
        f"{DATASET_NAMES[r['dataset']]}, {LENGTH_NAMES[r['length_group']]} third, {RETRIEVER_NAMES[r['retriever']]}, "
        f"{A1_CONFIG_NAMES[r['cfg']]}, {'weighted' if r['weighting'] == 'weighted' else 'equal weights'}: "
        f"{signed(r['contrast'])} {ci(r['ci_low'], r['ci_high'])}" for r in sig.to_dict("records")) or "none",
          "A1.7: the significant contrasts within terciles")
    if len(sig) == 1:
        r = sig.iloc[0]
        g = q["length_cuts"]
        g = g[(g["dataset"] == r["dataset"]) & (g["length_group"] == r["length_group"])].set_index("group")["n_spans"]
        n.add("a1q-terc-sig-nq", str(int(g["qualification"])), "A1.7: qualifications in the tercile of the significant contrast")
        n.add("a1q-terc-sig-ngr", str(int(g["general_rule"])), "A1.7: general rules in the tercile of the significant contrast")
    sub = c[(c["comparison"] != "main") & c["p_value"].notna()]
    n.add("a1q-sub-n", str(len(sub)), "A1.7: estimable contrasts for the mixed and pure subgroups (all lengths and terciles)")
    n.add("a1q-sub-nsig", str(int(sub["significant"].sum())), "A1.7: of these, significant after Holm")
    for comp in ("mixed", "pure"):
        sc = sub[(sub["comparison"] == comp) & sub["significant"]]
        n.add(f"a1q-sub-nsig-{comp}", str(len(sc)), f"A1.7: significant contrasts for the {comp} subgroup")
        if len(sc):
            n.add(f"a1q-sub-{comp}-sig-maxnq", str(int(sc["n_qualification"].max())),
                  f"A1.7: largest number of {comp} qualifications in a cell with a significant contrast")
    pure = c[(c["comparison"] == "pure") & (c["length_group"] == "all") & (c["weighting"] == "weighted")]
    for d, g in pure.groupby("dataset"):
        n.add(f"a1q-pure-nsig-{DS_SLUG[d]}", str(int(g["significant"].sum())), f"A1.7 {d}: pure-subgroup contrasts significant (weighted, all lengths)")
    return n


def a1q_tables(q: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """results_a1_qualification (compact: Delta for A and the three contrasts, weighted) and
    appendix_a1_contrasts (every contrast with interval and Holm p, weighted and equal weights)."""
    c = q["contrasts"]
    c = c[(c["comparison"] == "main") & (c["length_group"] == "all")]
    d = q["deltas"]
    d = d[(d["comparison"] == "main") & (d["length_group"] == "all")]
    compact, full = [], []
    for ds in pt.DATASETS:
        for r in RETRIEVERS:
            dd = d[(d["dataset"] == ds) & (d["retriever"] == r) & (d["weighting"] == "weighted")].set_index("cfg")
            row = {"collection": DATASET_NAMES[ds], "first stage": RETRIEVER_NAMES[r],
                   "$\\Delta$, A": signed(dd.loc["a", "delta"])}
            for cfg in ("arr", "fixed", "fixedrr"):
                cw = c[(c["dataset"] == ds) & (c["retriever"] == r) & (c["cfg"] == cfg) & (c["weighting"] == "weighted")].iloc[0]
                row[A1_CONFIG_NAMES[cfg]] = signed(cw["contrast"]) + ("*" if cw["significant"] else "")
                ce = c[(c["dataset"] == ds) & (c["retriever"] == r) & (c["cfg"] == cfg) & (c["weighting"] == "equal")].iloc[0]
                full.append({"collection": DATASET_NAMES[ds], "first stage": RETRIEVER_NAMES[r],
                             "configuration": A1_CONFIG_NAMES[cfg],
                             "$\\Delta$": signed(dd.loc[cfg, "delta"]), "$\\Delta$, A": signed(dd.loc["a", "delta"]),
                             "contrast": signed(cw["contrast"]), "95% interval": ci(cw["ci_low"], cw["ci_high"]),
                             "Holm $p$": plain(cw["p_holm"]),
                             "contrast, equal w.": signed(ce["contrast"]), "Holm $p$, equal w.": plain(ce["p_holm"])})
            compact.append(row)
    return pd.DataFrame(compact), pd.DataFrame(full)


def read_a1t(folder: Path) -> dict[str, pd.DataFrame] | None:
    names = ("type_counts", "type_summary", "type_effects")
    if not all((folder / f"{n}.csv").exists() for n in names):
        return None
    out = {n: pd.read_csv(folder / f"{n}.csv") for n in names}
    s = out["type_summary"]
    out["type_summary"] = s[(s["cut"] == "chars") & (s["depth"] == BUDGET) & s["chunking"].isin(["naive", "struct_a"])].copy()
    out["type_summary"]["cfg"] = [a1_config(c, r) for c, r in zip(out["type_summary"]["chunking"], out["type_summary"]["rerank"])]
    out["type_effects"]["significant"] = as_bool(out["type_effects"]["significant"])
    return out


def a1_type_slug(t: str) -> str:
    return slug(t.replace("group:", "grp"))


def a1t_numbers(t: dict[str, pd.DataFrame]) -> Numbers:
    """Keys a1t-*: coverage per span type at B = 2500 (runs/a1-span-types)."""
    n = Numbers()
    for r in t["type_counts"].to_dict("records"):
        key = f"a1t-{DS_SLUG[r['dataset']]}-{a1_type_slug(r['type'])}"
        n.add(f"{key}-n", str(int(r["n_spans"])), f"A1.6 {r['dataset']}: annotated spans with type {r['type']}")
        n.add(f"{key}-share", pct(r["weighted_share"]), f"A1.6 {r['dataset']}: weighted share of spans with type {r['type']}")
    for r in t["type_summary"].to_dict("records"):
        suf = A1_WEIGHTING[r["weighting"]]
        key = f"a1t{suf}-{DS_SLUG[r['dataset']]}-{a1_type_slug(r['type'])}-{RETR_SLUG[r['retriever']]}-{r['cfg']}"
        n.add(f"{key}-r", plain(r["r_unique"]), f"A1.6 ({r['weighting']}): mean R_unique of the span, B = 2500")
        n.add(f"{key}-rci", ci(r["r_unique_low"], r["r_unique_high"]), "95% bootstrap interval over documents")
        n.add(f"{key}-p", plain(r["p_unique"]), f"A1.6 ({r['weighting']}): mean P_unique of the span's query, B = 2500")
        n.add(f"{key}-pci", ci(r["p_unique_low"], r["p_unique_high"]), "95% bootstrap interval over documents")
    e = t["type_effects"]
    typed = e[e["type"].isin(list(A1_TYPES)[:-1])]
    for (w, eff), g in typed.groupby(["weighting", "effect"]):
        suf, es = A1_WEIGHTING[w], A1_EFFECTS[eff]
        n.add(f"a1t-eff{suf}-{es}-n", str(len(g)), f"A1.6 ({w}): {eff} tests per type x first stage, both collections")
        n.add(f"a1t-eff{suf}-{es}-nsig", str(int(g["significant"].sum())), f"A1.6 ({w}): {eff}, significant after Holm")
        for d, gd in g.groupby("dataset"):
            sig = gd[gd["significant"]]
            n.add(f"a1t-eff{suf}-{es}-{DS_SLUG[d]}-nsig", str(len(sig)), f"A1.6 {d} ({w}): {eff}, significant after Holm")
            n.add(f"a1t-eff{suf}-{es}-{DS_SLUG[d]}-nsigneg", str(int((sig["mean_diff"] < 0).sum())), f"A1.6 {d} ({w}): {eff}, significant and negative")
            n.add(f"a1t-eff{suf}-{es}-{DS_SLUG[d]}-ntypesneg", str(sig.loc[sig["mean_diff"] < 0, "type"].nunique()),
                  f"A1.6 {d} ({w}): {eff}, types with a significant loss for at least one first stage")
    for r in e.to_dict("records"):
        suf = A1_WEIGHTING[r["weighting"]]
        key = f"a1t-eff{suf}-{DS_SLUG[r['dataset']]}-{a1_type_slug(r['type'])}-{RETR_SLUG[r['retriever']]}-{A1_EFFECTS[r['effect']]}"
        n.add(key, signed(r["mean_diff"]), f"A1.6 ({r['weighting']}): {r['effect']} on the span's R_unique, B = 2500")
        n.add(f"{key}-ci", ci(r["ci_low"], r["ci_high"]), "95% bootstrap interval over documents")
        if not np.isnan(r["p_holm"]):
            n.add(f"{key}-p", plain(r["p_holm"]), "Holm-adjusted p over 8 types x 5 first stages")
    return n


def a1t_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """appendix_a1_types: per collection and type, spans, weighted share and R_unique at B = 2500 of the
    recommended first stage in the four configurations, with P_unique for A."""
    counts = t["type_counts"].set_index(["dataset", "type"])
    s = t["type_summary"]
    s = s[s["weighting"] == "weighted"]
    rows = []
    for ds in pt.DATASETS:
        retriever = RECOMMENDED[ds][1]
        part = s[(s["dataset"] == ds) & (s["retriever"] == retriever)]
        for ty, name in A1_TYPES.items():
            sel = part[part["type"] == ty].set_index("cfg")
            if sel.empty:
                continue
            row = {"collection": f"{DATASET_NAMES[ds]} ({RETRIEVER_NAMES[retriever]})", "type": name,
                   "n": str(int(counts.loc[(ds, ty), "n_spans"])), "share": f"{100 * counts.loc[(ds, ty), 'weighted_share']:.0f}%"}
            for cfg in ("fixed", "fixedrr", "a", "arr"):
                row[A1_CONFIG_NAMES[cfg]] = plain(sel.loc[cfg, "r_unique"])
            row["$P^{\\mathrm{u}}$, A"] = plain(sel.loc["a", "p_unique"])
            rows.append(row)
    return pd.DataFrame(rows)


def span_type_figure(t: dict[str, pd.DataFrame], out: Path, name: str) -> None:
    """R_unique (top) and P_unique (bottom) per span type at B = 2500, weighted, with 95% intervals, for the
    recommended first stage of each collection: Fixed and A, first stage (filled) and reranked (hollow)."""
    plt = _plt()
    s = t["type_summary"]
    s = s[s["weighting"] == "weighted"]
    types = list(A1_TYPES)
    y = np.arange(len(types))[::-1].astype(float)
    series = [("naive", False), ("naive", True), ("struct_a", False), ("struct_a", True)]
    offsets = np.linspace(0.3, -0.3, len(series))
    fig, axes = plt.subplots(2, len(pt.DATASETS), figsize=(JOURNAL_WIDTH, 5.0), sharey=True)
    shown = pd.concat([s[(s["dataset"] == ds) & (s["retriever"] == RECOMMENDED[ds][1])] for ds in pt.DATASETS])
    p_max = max(0.3, 1.05 * float(shown["p_unique_high"].max()))
    for col, ds in enumerate(pt.DATASETS):
        retriever = RECOMMENDED[ds][1]
        part = s[(s["dataset"] == ds) & (s["retriever"] == retriever)]
        for row, (metric, label) in enumerate((("r_unique", r"$R^{\mathrm{unique}}$ of the span"),
                                               ("p_unique", r"$P^{\mathrm{unique}}$ of its query"))):
            ax = axes[row, col]
            for yi in y:
                ax.axhline(yi, color="#eeeeee", linewidth=0.6, zorder=0)
            for (chunking, rerank), dy in zip(series, offsets):
                color, marker = pt.SERIES[chunking]
                sub = part[(part["chunking"] == chunking) & (part["rerank"].astype(str) == str(rerank))]
                sub = sub.set_index("type").reindex(types)
                ax.hlines(y + dy, sub[f"{metric}_low"], sub[f"{metric}_high"], color=color, linewidth=1.0, zorder=2)
                label_s = f"{CHUNKING_NAMES[chunking]}{', reranked' if rerank else ''}"
                ax.scatter(sub[metric], y + dy, marker=marker, s=16, zorder=3, linewidth=0.9,
                           facecolor="white" if rerank else color, edgecolor=color, label=label_s)
            if row == 0:
                ax.set_title(f"{DATASET_NAMES[ds]} ({MAIN_SCOPE[ds]} scope), {RETRIEVER_NAMES[retriever]}", fontsize=8)
            ax.set_xlim(0, 1.0 if metric == "r_unique" else p_max)
            ax.set_xlabel(label + r", $B = 2500$")
            ax.tick_params(colors="#555555", length=2)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
        axes[0, col].set_yticks(y, [A1_TYPES[ty] for ty in types])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.5, h_pad=1.2)
    _save(fig, out, name)
    plt.close(fig)


def a1_main_kappa_numbers(kappa_csv: Path, reliability_csv: Path, files: list[Path]) -> Numbers:
    """Reliability of the main annotation: per-type kappa (span_types kappa on 50 spans), kappa and
    agreement on the four A1.7 groups (qualification_test reliability), exact match from the two files."""
    from src.annotation import span_types as st

    n = Numbers()
    if kappa_csv.exists():
        k = pd.read_csv(kappa_csv)
        k = k[k["kappa"].notna()]
        lo, hi = k.loc[k["kappa"].idxmin()], k.loc[k["kappa"].idxmax()]
        n.add("a1-kappa-main-mean", f"{k['kappa'].mean():.2f}", "A1 main sample, second annotation: mean per-type Cohen's kappa")
        n.add("a1-kappa-main-min", f"{lo['kappa']:.2f}", "A1 main sample: lowest per-type kappa")
        n.add("a1-kappa-main-min-type", lo["type"].replace("_", " "), "A1 main sample: type with the lowest kappa")
        n.add("a1-kappa-main-max", f"{hi['kappa']:.2f}", "A1 main sample: highest per-type kappa")
        n.add("a1-kappa-main-n-perfect", str(int((k["kappa"] >= 1 - 1e-12).sum())), "A1 main sample: types with kappa 1")
        n.add("a1-kappa-main-n-types", str(len(k)), "A1 main sample: span types with a kappa")
        for r in k.to_dict("records"):
            n.add(f"a1-kappa-main-{slug(r['type'])}", f"{r['kappa']:.2f}", f"A1 main sample: kappa for {r['type']}")
    if reliability_csv.exists():
        r = pd.read_csv(reliability_csv).iloc[0]
        n.add("a1-main-n", str(int(r["n"])), "A1 main sample: spans annotated independently by a second annotator")
        n.add("a1-kappa-main-groups", f"{r['kappa']:.2f}", "A1 main sample: Cohen's kappa on the four A1.7 groups")
        n.add("a1-agree-main-groups", f"{r['percent_agreement']:.0f}\\%", "A1 main sample: percentage agreement on the A1.7 groups")
        conf = pd.read_csv(reliability_csv.parent / "reliability_confusion.csv").set_index("annotator_a")
        groups = list(conf.index)
        off = {}
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                off[(a, b)] = int(conf.loc[a, f"b_{b}"] + conf.loc[b, f"b_{a}"])
        n.add("a1-main-groups-ndis", str(sum(off.values())), "A1 main sample: spans in different A1.7 groups")
        for (a, b), v in off.items():
            n.add(f"a1-main-groups-dis-{A1_GROUPS[a]}-{A1_GROUPS[b]}", str(v), f"A1 main sample: spans put in {a} by one annotator and {b} by the other")
    if all(f.exists() for f in files):
        rows, info = st.agreement(*(st.read_annotations(f) for f in files))
        if info["compared"]:
            n.add("a1-main-exact", f"{100 * info['exact_match']:.0f}\\%", "A1 main sample: spans with the same set of types")
            n.add("a1-main-n-disagree", str(len(info["disagreements"])), "A1 main sample: spans whose type sets differ")
            n.add("a1-main-jaccard", f"{info['mean_jaccard']:.2f}", "A1 main sample: mean Jaccard similarity of the type sets")
    return n


def a1_kappa_table(pilot_csv: Path, main_csv: Path, expert_csv: Path | None = None) -> pd.DataFrame | None:
    """appendix_a1_kappa: per-type kappa in the pilot and in the second annotation of the main sample,
    and, when the expert's file is there, between the legal expert and the main annotation (E/T)."""
    if not (pilot_csv.exists() and main_csv.exists()):
        return None
    p, m = pd.read_csv(pilot_csv).set_index("type"), pd.read_csv(main_csv).set_index("type")
    e = pd.read_csv(expert_csv).set_index("type") if expert_csv is not None and expert_csv.exists() else None
    rows = []
    for ty in list(A1_TYPES)[:-1]:
        rows.append({"type": A1_TYPES[ty], "pilot: positive (A/B)": f"{int(p.loc[ty, 'positive_a'])}/{int(p.loc[ty, 'positive_b'])}",
                     "pilot $\\kappa$": f"{p.loc[ty, 'kappa']:.2f}",
                     "main: positive (A/B)": f"{int(m.loc[ty, 'positive_a'])}/{int(m.loc[ty, 'positive_b'])}",
                     "main $\\kappa$": f"{m.loc[ty, 'kappa']:.2f}"})
        if e is not None:
            rows[-1]["expert: positive (E/T)"] = f"{int(e.loc[ty, 'positive_a'])}/{int(e.loc[ty, 'positive_b'])}"
            rows[-1]["expert $\\kappa$"] = f"{e.loc[ty, 'kappa']:.2f}"
    return pd.DataFrame(rows)


def a1_expert_numbers(kappa_csv: Path, reliability_dir: Path, files: list[Path], sample_csv: Path) -> Numbers:
    """Agreement between the legal expert and the main annotation on the expert's subset (A4.2).
    kappa_csv: span_types kappa <expert> <main>; reliability_dir: qualification_test reliability
    <expert> <main>; files: the two annotator files, expert first (annotator A = expert, B = team)."""
    from src.annotation import span_types as st

    n = Numbers()
    needed = [kappa_csv, reliability_dir / "reliability.csv", reliability_dir / "reliability_confusion.csv",
              reliability_dir / "reliability_spans.csv", *files]
    if not all(Path(f).exists() for f in needed):
        return n
    who = "A1 expert subset"
    k = pd.read_csv(kappa_csv)
    rows, info = st.agreement(*(st.read_annotations(f) for f in files))
    rel = pd.read_csv(reliability_dir / "reliability.csv").iloc[0]
    fresh = {r["type"]: (r["positive_a"], r["positive_b"], r["both"]) for r in rows}
    stored = {r["type"]: (int(r["positive_a"]), int(r["positive_b"]), int(r["both"])) for r in k.to_dict("records")}
    if fresh != stored or int(rel["n"]) != info["compared"] or set(k["n"]) != {info["compared"]}:
        raise ValueError(f"{who}: {kappa_csv} or {reliability_dir} was not computed from {[str(f) for f in files]}")
    kk = k[k["kappa"].notna()]
    lo, hi = kk.loc[kk["kappa"].idxmin()], kk.loc[kk["kappa"].idxmax()]
    rest = kk[kk["type"] != lo["type"]]
    n.add("a1-expert-n", str(info["compared"]), f"{who}: spans labelled by the legal expert and in the main annotation")
    n.add("a1-kappa-expert", f"{kk['kappa'].mean():.2f}", f"{who}: mean per-type Cohen's kappa, expert against the main annotation")
    n.add("a1-kappa-expert-min", f"{lo['kappa']:.2f}", f"{who}: lowest per-type kappa")
    n.add("a1-kappa-expert-min-type", lo["type"].replace("_", " "), f"{who}: type with the lowest kappa")
    n.add("a1-kappa-expert-max", f"{hi['kappa']:.2f}", f"{who}: highest per-type kappa")
    n.add("a1-kappa-expert-max-type", hi["type"].replace("_", " "), f"{who}: type with the highest kappa")
    n.add("a1-kappa-expert-rest-min", f"{rest['kappa'].min():.2f}", f"{who}: lowest kappa among the other types")
    n.add("a1-kappa-expert-rest-max", f"{rest['kappa'].max():.2f}", f"{who}: highest kappa among the other types")
    n.add("a1-kappa-expert-n-types", str(len(kk)), f"{who}: span types with a kappa")
    for r in k.to_dict("records"):
        t = slug(r["type"])
        if not np.isnan(r["kappa"]):
            n.add(f"a1-kappa-expert-{t}", f"{r['kappa']:.2f}", f"{who}: kappa for {r['type']}")
        a, b, both = int(r["positive_a"]), int(r["positive_b"]), int(r["both"])
        n.add(f"a1-expert-pos-{t}-expert", str(a), f"{who}: spans the expert labelled {r['type']}")
        n.add(f"a1-expert-pos-{t}-team", str(b), f"{who}: spans the main annotation labelled {r['type']}")
        n.add(f"a1-expert-both-{t}", str(both), f"{who}: spans both labelled {r['type']}")
        n.add(f"a1-expert-only-{t}-expert", str(a - both), f"{who}: {r['type']} for the expert only")
        n.add(f"a1-expert-only-{t}-team", str(b - both), f"{who}: {r['type']} in the main annotation only")
    n.add("a1-expert-exact", f"{100 * info['exact_match']:.0f}\\%", f"{who}: spans with the same set of types")
    n.add("a1-expert-n-disagree", str(len(info["disagreements"])), f"{who}: spans whose type sets differ")
    n.add("a1-expert-jaccard", f"{info['mean_jaccard']:.2f}", f"{who}: mean Jaccard similarity of the type sets")
    n.add("a1-kappa-expert-groups", f"{rel['kappa']:.2f}", f"{who}: Cohen's kappa on the four A1.7 groups")
    n.add("a1-agree-expert-groups", f"{rel['percent_agreement']:.0f}\\%", f"{who}: percentage agreement on the A1.7 groups")
    conf = pd.read_csv(reliability_dir / "reliability_confusion.csv").set_index("annotator_a")
    groups = list(conf.index)
    n.add("a1-expert-groups-ndis", str(int(sum(conf.loc[a, f"b_{b}"] for a in groups for b in groups if a != b))),
          f"{who}: spans in different A1.7 groups")
    for a in groups:
        n.add(f"a1-expert-n-{A1_GROUPS[a]}-expert", str(int(conf.loc[a].sum())), f"{who}: spans in group {a} by the expert's labels")
        n.add(f"a1-expert-n-{A1_GROUPS[a]}-team", str(int(conf[f"b_{a}"].sum())), f"{who}: spans in group {a} by the main annotation")
        n.add(f"a1-expert-n-{A1_GROUPS[a]}-both", str(int(conf.loc[a, f"b_{a}"])), f"{who}: spans in group {a} for both")
        for b in groups:
            if a != b:
                n.add(f"a1-expert-groups-expert-{A1_GROUPS[a]}-team-{A1_GROUPS[b]}", str(int(conf.loc[a, f"b_{b}"])),
                      f"{who}: spans in {a} for the expert and in {b} in the main annotation")
    spans = pd.read_csv(reliability_dir / "reliability_spans.csv")
    source = {s.span_id: (s.dataset, s.source) for s in st.read_sample(sample_csv)}
    spans["dataset"] = [source[s][0] for s in spans["span_id"]]
    spans["slug"] = [SOURCE_SLUG.get(source[s], DS_SLUG[source[s][0]]) for s in spans["span_id"]]
    parts = [(DS_SLUG[d], g) for d, g in spans.groupby("dataset")] + [(sl, g) for sl, g in spans.groupby("slug") if sl not in DS_SLUG.values()]
    for sl, g in parts:
        n.add(f"a1-expert-{sl}-n", str(len(g)), f"{who}: spans from {SOURCE_NAMES[sl]}")
        n.add(f"a1-expert-{sl}-groups-ndis", str(int((g["agree"] == 0).sum())), f"{who}: spans from {SOURCE_NAMES[sl]} in different A1.7 groups")
    return n


def a1qx_numbers(q_main: dict[str, pd.DataFrame], q_sens: dict[str, pd.DataFrame], main_dir: Path, sens_dir: Path,
                 expert_file: Path) -> Numbers:
    """Keys a1qx-*: the A1.7 test repeated with the expert's labels on the expert's subset
    (qualification_test analyze --override). Every a1q-* key of the main analysis has its a1qx-* twin;
    further keys say what was replaced and how far the contrasts moved. The run must replace labels
    from ``expert_file`` only and start from the label files of the main analysis."""
    from src.annotation import span_types as st

    main_set = json.loads((main_dir / "settings.json").read_text(encoding="utf-8"))
    sens_set = json.loads((sens_dir / "settings.json").read_text(encoding="utf-8"))
    over = sens_set.get("override") or {}
    if list(over.get("sha256", {}).values()) != [st.sha256(expert_file)]:
        raise ValueError(f"{sens_dir}: the labels were not replaced from {expert_file} (or the file changed since)")
    if sens_set["label_sha256"] != main_set["label_sha256"]:
        raise ValueError(f"{sens_dir}: starts from other label files than the main analysis in {main_dir}")
    same = ("runs", "budget", "chunkings", "retrievers", "reference", "n_boot", "seed", "alpha")
    if any(sens_set[k] != main_set[k] for k in same):
        raise ValueError(f"{sens_dir}: settings differ from the main analysis in {main_dir}")
    n = Numbers()
    base = a1q_numbers(q_sens)
    for key, value in base.values.items():
        n.add("a1qx-" + key.removeprefix("a1q-"), value, "expert's labels on the expert's subset; " + base.meanings[key])
    what = "A1.7 with the expert's labels"
    n.add("a1qx-n-replaced", str(over["spans"]), f"{what}: spans whose labels were replaced")
    n.add("a1qx-n-types-changed", str(over["type_sets_changed"]), f"{what}: of these, spans whose set of types changed")
    n.add("a1qx-n-groups-changed", str(over["groups_changed"]), f"{what}: of these, spans whose A1.7 group changed")
    for a, sa in A1_GROUPS.items():
        for b, sb in A1_GROUPS.items():
            if a != b:
                n.add(f"a1qx-n-{sa}-to-{sb}", str(over["group_moves"].get(f"{a}->{b}", 0)),
                      f"{what}: spans moved from {a} (main annotation) to {b} (expert)")
    keys = ["dataset", "weighting", "retriever", "cfg"]
    pick = lambda q: q["contrasts"][(q["contrasts"]["comparison"] == "main") & (q["contrasts"]["length_group"] == "all")]  # noqa: E731
    both = pick(q_main)[[*keys, "contrast"]].merge(pick(q_sens)[[*keys, "contrast"]], on=keys, suffixes=("", "_x"))
    if len(both) != len(pick(q_main)) or len(both) != len(pick(q_sens)):
        raise ValueError(f"{sens_dir}: contrasts do not match those of {main_dir}")
    for w, suf in A1_WEIGHTING.items():
        g = both[both["weighting"] == w]
        n.add(f"a1qx-con{suf}-nflip", str(int(((g["contrast"] < 0) != (g["contrast_x"] < 0)).sum())),
              f"{what} ({w}): contrasts whose sign differs from the main analysis")
        n.add(f"a1qx-con{suf}-maxmove", f"{(g['contrast_x'] - g['contrast']).abs().max():.3f}",
              f"{what} ({w}): largest absolute change of a contrast against the main analysis")
        for d, gd in g.groupby("dataset"):
            n.add(f"a1qx-con{suf}-{DS_SLUG[d]}-nflip", str(int(((gd["contrast"] < 0) != (gd["contrast_x"] < 0)).sum())),
                  f"{what}, {d} ({w}): contrasts whose sign differs from the main analysis")
            n.add(f"a1qx-con{suf}-{DS_SLUG[d]}-maxmove", f"{(gd['contrast_x'] - gd['contrast']).abs().max():.3f}",
                  f"{what}, {d} ({w}): largest absolute change of a contrast against the main analysis")
    return n


def reprefix(n: Numbers, old: str, new: str, note: str) -> Numbers:
    """The keys of ``n`` with prefix ``old`` renamed to ``new`` (twins of the keys of a check run)."""
    out = Numbers()
    for key, value in n.values.items():
        if not key.startswith(old + "-"):
            raise ValueError(f"key {key} does not start with {old}-")
        out.add(new + key[len(old):], value, f"{note}; {n.meanings[key]}")
    return out


def a1qr_numbers(q_main: dict[str, pd.DataFrame], q_res: dict[str, pd.DataFrame], main_dir: Path, res_dir: Path,
                 decisions_file: Path) -> Numbers:
    """Keys a1qr-*: the A1.7 test repeated with the settled labels (A4.2: the team's final labels with the
    decisions on the spans where team and expert disagreed; qualification_test analyze --decisions). A check,
    not the pre-registered analysis. Every a1q-* key has its a1qr-* twin; further keys count the decisions."""
    from src.annotation import span_types as st

    main_set = json.loads((main_dir / "settings.json").read_text(encoding="utf-8"))
    res_set = json.loads((res_dir / "settings.json").read_text(encoding="utf-8"))
    dec = res_set.get("decisions") or {}
    if dec.get("sha256") != st.sha256(decisions_file):
        raise ValueError(f"{res_dir}: the decisions were not read from {decisions_file} (or the file changed since)")
    if res_set["label_sha256"] != main_set["label_sha256"]:
        raise ValueError(f"{res_dir}: starts from other label files than the main analysis in {main_dir}")
    same = ("runs", "budget", "chunkings", "retrievers", "reference", "n_boot", "seed", "alpha")
    if any(res_set[k] != main_set[k] for k in same):
        raise ValueError(f"{res_dir}: settings differ from the main analysis in {main_dir}")
    n = reprefix(a1q_numbers(q_res), "a1q", "a1qr", "settled labels")
    what = "A1.7 with the settled labels"
    n.add("a1qr-n-decided", str(dec["spans"]), f"{what}: disagreements settled")
    for who, slug_ in (("pravnik", "expert"), ("tim", "team"), ("other", "other"), ("both", "both")):
        n.add(f"a1qr-n-as-{slug_}", str(dec["decision_equal_to"].get(who, 0)),
              f"{what}: decisions equal to the {slug_}'s set of types")
    n.add("a1qr-n-types-changed", str(dec["type_sets_changed"]), f"{what}: spans whose set of types changed")
    n.add("a1qr-n-groups-changed", str(dec["groups_changed"]), f"{what}: spans whose A1.7 group changed")
    for a, sa in A1_GROUPS.items():
        for b, sb in A1_GROUPS.items():
            if a != b:
                n.add(f"a1qr-n-{sa}-to-{sb}", str(dec["group_moves"].get(f"{a}->{b}", 0)),
                      f"{what}: spans moved from {a} (main annotation) to {b} (settled)")
    keys = ["dataset", "weighting", "retriever", "cfg"]
    pick = lambda q: q["contrasts"][(q["contrasts"]["comparison"] == "main") & (q["contrasts"]["length_group"] == "all")]  # noqa: E731
    both = pick(q_main)[[*keys, "contrast"]].merge(pick(q_res)[[*keys, "contrast"]], on=keys, suffixes=("", "_x"))
    if len(both) != len(pick(q_main)) or len(both) != len(pick(q_res)):
        raise ValueError(f"{res_dir}: contrasts do not match those of {main_dir}")
    for w, suf in A1_WEIGHTING.items():
        g = both[both["weighting"] == w]
        n.add(f"a1qr-con{suf}-nflip", str(int(((g["contrast"] < 0) != (g["contrast_x"] < 0)).sum())),
              f"{what} ({w}): contrasts whose sign differs from the main analysis")
        n.add(f"a1qr-con{suf}-maxmove", f"{(g['contrast_x'] - g['contrast']).abs().max():.3f}",
              f"{what} ({w}): largest absolute change of a contrast against the main analysis")
        for d, gd in g.groupby("dataset"):
            n.add(f"a1qr-con{suf}-{DS_SLUG[d]}-nflip", str(int(((gd["contrast"] < 0) != (gd["contrast_x"] < 0)).sum())),
                  f"{what}, {d} ({w}): contrasts whose sign differs from the main analysis")
            n.add(f"a1qr-con{suf}-{DS_SLUG[d]}-maxmove", f"{(gd['contrast_x'] - gd['contrast']).abs().max():.3f}",
                  f"{what}, {d} ({w}): largest absolute change of a contrast against the main analysis")
    return n


def a3_resolved_change_numbers(main: dict[str, pd.DataFrame], res: dict[str, pd.DataFrame], prefix: str,
                               who: str) -> Numbers:
    """{prefix}-nchange*: pooled effects of the A3.5 run with the settled labels whose Holm outcome differs from
    the run with the pre-registered labels (B = 2500, weighted, the eight types)."""
    keys = ["dataset", "metric", "weighting", "type", "scope", "chunking", "retriever", "rerank", "budget", "mode"]
    pick = lambda t: t["effects"][(t["effects"]["scope"] == "pooled") & (t["effects"]["budget"] == BUDGET)  # noqa: E731
                                  & (t["effects"]["weighting"] == "weighted")
                                  & (t["effects"]["metric"] == "span_r_unique")
                                  & t["effects"]["type"].isin(list(A1_TYPES))]
    m = pick(main)[[*keys, "significant", "mean_diff"]].merge(pick(res)[[*keys, "significant", "mean_diff"]], on=keys)
    n = Numbers()
    sig = lambda x: x.astype(str).str.lower().eq("true")  # noqa: E731
    n.add(f"{prefix}-nchange-n", str(len(m)), f"{who}: pooled effects compared (types x modes x collections)")
    n.add(f"{prefix}-nchange", str(int((sig(m["significant_x"]) != sig(m["significant_y"])).sum())),
          f"{who}: of them, effects whose Holm outcome differs with the settled labels")
    n.add(f"{prefix}-nchange-sign", str(int(((m["mean_diff_x"] < 0) != (m["mean_diff_y"] < 0)).sum())),
          f"{who}: of them, effects whose sign differs with the settled labels")
    return n


def a2d_numbers(folder: Path) -> Numbers:
    """Keys a2d-*: descriptive checks asked for by the legal expert (scripts/a2_expert_checks.py)."""
    s = json.loads((Path(folder) / "summary.json").read_text(encoding="utf-8"))
    d = s["dates"]
    n = Numbers()
    who = "A2.3, Agreement Date and Effective Date"
    n.add("a2d-n-agreement", str(d["agreement_date"]), f"{who}: CUAD contracts with Agreement Date gold")
    n.add("a2d-n-effective", str(d["effective_date"]), f"{who}: CUAD contracts with Effective Date gold")
    n.add("a2d-n-both", str(d["both"]), f"{who}: contracts with gold in both")
    for k in ("identical", "overlap", "disjoint"):
        n.add(f"a2d-n-{k}", str(d[k]), f"{who}: of them, merged gold {k}")
    n.add("a2d-share-identical", pct(d["identical"] / d["both"]), f"{who}: share of contracts with identical gold")
    n.add("a2d-share-shared", pct((d["identical"] + d["overlap"]) / d["both"]),
          f"{who}: share of contracts whose gold shares at least one character")
    return n


# --- output ------------------------------------------------------------------

# --- O9: the 2x2 encoders (src.eval.o9_tables, o9_question_clusters) -------------

O9_CELLS = {"a": "(a) BERT", "b": "(b) BERT, trained", "c": "(c) LEGAL-BERT", "d": "(d) Legal SBERT",
            "mpnet": "MPNet", "e": "(e) MPNet, trained"}
O9_TRAINED = ("b", "d", "e")
# contrast of o9_tables -> (key slug, row label); in the order of the tables.
O9_CONTRASTS = {
    "training_bert": ("tr-bert", "training, BERT: (b) $-$ (a)"),
    "training_legalbert": ("tr-lb", "training, LEGAL-BERT: (d) $-$ (c)"),
    "pretraining_untrained": ("pre-u", "pretraining, untrained: (c) $-$ (a)"),
    "pretraining_trained": ("pre-t", "pretraining, trained: (d) $-$ (b)"),
    "interaction": ("inter", "interaction: (d) $-$ (b) $-$ (c) + (a)"),
    "mpnet_minus_legalbert": ("mpnet-c", "MPNet $-$ (c)"),
    "legal_sbert_minus_mpnet": ("d-mpnet", "(d) $-$ MPNet"),
    "training_mpnet": ("tr-mpnet", "training, MPNet: (e) $-$ MPNet"),
}
O9_FAMILIES = {"dense": "dense", "hybrid": "hyb"}
O9_FAMILY_NAMES = {"dense": "dense", "hybrid": "+ BM25"}
O9_RR = {False: "norr", True: "rr"}
O9_SETTINGS = [(f, r) for f in O9_FAMILIES for r in (False, True)]
O9_DEPTH_SUFFIX = {("chars", 2500): "", ("k", 10): "-k10", ("chars", 500): "-b500", ("chars", 5000): "-b5000",
                   ("k", 1): "-k1", ("k", 5): "-k5"}
O9_DEPTH_NAMES = {("k", 1): "$k = 1$", ("k", 5): "$k = 5$", ("k", 10): "$k = 10$", ("chars", 500): "$B = 500$",
                  ("chars", 2500): "$B = 2500$", ("chars", 5000): "$B = 5000$"}


def o9_setting_name(family: str, rerank: bool) -> str:
    return O9_FAMILY_NAMES[family] + (", rerank" if rerank else "")


def read_o9(folder: Path, metric: str = "recall_unique") -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """o9_tables output without the pooled rows (collections are never pooled), one metric."""
    if not (folder / "o9_cells.csv").exists():
        return None
    out = []
    for name in ("o9_cells", "o9_contrasts"):
        df = pd.read_csv(folder / f"{name}.csv")
        df = df[(df["metric"] == metric) & (df["dataset"] != "pooled")].copy()
        df["rerank"] = as_bool(df["rerank"])
        if "significant" in df:
            df["significant"] = as_bool(df["significant"])
        out.append(df)
    return out[0], out[1]


def _o9_pick(df: pd.DataFrame, field: str, name: str, ds: str, family: str, rerank: bool, cut: str, depth: int):
    x = df[(df[field] == name) & (df["dataset"] == ds) & (df["family"] == family) & (df["rerank"] == rerank)
           & (df["cut"] == cut) & (df["depth"] == depth)]
    if len(x) != 1:
        raise ValueError(f"O9: {len(x)} rows for {name} {ds} {family} {rerank} {cut} {depth}")
    return x.iloc[0]


def o9_2x2_numbers(cells: pd.DataFrame, contrasts: pd.DataFrame) -> Numbers:
    """Keys o9-<lbr|cuad>-<dense|hyb>-<norr|rr>-<cell or contrast>[-k10 ...]: levels (cell; trained:
    -range of single-seed means), contrasts (signed; -ci, -sig, -range); and counts per contrast over the
    eight settings at B = 2500 (-nsigpos, -nsigneg, -n)."""
    n = Numbers()
    for (cut, depth), suffix in O9_DEPTH_SUFFIX.items():
        where = f"R_unique, {O9_DEPTH_NAMES[(cut, depth)]}"
        for ds in pt.DATASETS:
            for family, rerank in O9_SETTINGS:
                base = f"o9-{DS_SLUG[ds]}-{O9_FAMILIES[family]}-{O9_RR[rerank]}"
                what = f"O9 held-out {ds}, {family}, rerank {rerank}, {where}"
                for cell in O9_CELLS:
                    r = _o9_pick(cells, "cell", cell, ds, family, rerank, cut, depth)
                    n.add(f"{base}-{cell}{suffix}", plain(r["mean"]), f"{what}: cell ({cell}), mean over seeds")
                    n.add(f"{base}-{cell}{suffix}-ci", ci(r["ci_low"], r["ci_high"]), f"{what}: cell ({cell}), 95% interval")
                    if cell in O9_TRAINED:
                        n.add(f"{base}-{cell}{suffix}-range", f"{plain(r['seed_min'])}--{plain(r['seed_max'])}",
                              f"{what}: cell ({cell}), range of single-seed means")
                for name, (s, label) in O9_CONTRASTS.items():
                    r = _o9_pick(contrasts, "contrast", name, ds, family, rerank, cut, depth)
                    n.add(f"{base}-{s}{suffix}", signed(r["mean"]), f"{what}: {r['formula']}")
                    n.add(f"{base}-{s}{suffix}-ci", ci(r["ci_low"], r["ci_high"]), f"{what}: {r['formula']}, 95% interval")
                    n.add(f"{base}-{s}{suffix}-sig", "significant" if r["significant"] else "not significant",
                          f"{what}: {r['formula']}, Holm")
                    if r["n_seeds"] > 1:
                        n.add(f"{base}-{s}{suffix}-range", f"{signed(r['seed_min'])} to {signed(r['seed_max'])}",
                              f"{what}: {r['formula']}, range over seed positions")
    b = contrasts[(contrasts["cut"] == "chars") & (contrasts["depth"] == BUDGET)]
    for name, (s, _) in O9_CONTRASTS.items():
        x = b[b["contrast"] == name]
        for label, sel in (("", x), ("-norr", x[~x["rerank"]]), ("-rr", x[x["rerank"]])):
            n.add(f"o9-{s}{label}-n", str(len(sel)), f"O9 {name}: settings at B = 2500{label}")
            n.add(f"o9-{s}{label}-nsigpos", str(int((sel["significant"] & (sel["mean"] > 0)).sum())),
                  f"O9 {name}: significantly positive settings at B = 2500{label}")
            n.add(f"o9-{s}{label}-nsigneg", str(int((sel["significant"] & (sel["mean"] < 0)).sum())),
                  f"O9 {name}: significantly negative settings at B = 2500{label}")
    for ds in pt.DATASETS:
        r = cells[cells["dataset"] == ds].iloc[0]
        n.add(f"o9-{DS_SLUG[ds]}-queries", f"{int(r['n_queries']):,}", f"O9 held-out {ds}: queries")
        n.add(f"o9-{DS_SLUG[ds]}-docs", f"{int(r['n_docs']):,}", f"O9 held-out {ds}: documents")
    n.add("o9-n-seeds", str(int(cells["n_seeds"].max())), "O9: training seeds per trained cell")
    return n


def o9_results_table(cells: pd.DataFrame, contrasts: pd.DataFrame, cut: str = "chars", depth: int = BUDGET,
                     intervals: bool = False) -> pd.DataFrame:
    """Rows: the six cells and the eight contrasts (per collection); columns: first stage x rerank.
    Contrasts carry * when significant after Holm; with intervals, every value has its 95% interval."""
    rows = []
    for ds in pt.DATASETS:
        for kind, names in (("cell", O9_CELLS), ("contrast", O9_CONTRASTS)):
            for name in names:
                label = O9_CELLS[name] if kind == "cell" else O9_CONTRASTS[name][1]
                row = {"collection": pt.SHORT_NAMES[ds], "": label}
                for family, rerank in O9_SETTINGS:
                    if kind == "cell":
                        r = _o9_pick(cells, "cell", name, ds, family, rerank, cut, depth)
                        v = plain(r["mean"])
                    else:
                        r = _o9_pick(contrasts, "contrast", name, ds, family, rerank, cut, depth)
                        v = signed(r["mean"]) + ("*" if r["significant"] else "")
                    if intervals:
                        v += " " + ci(r["ci_low"], r["ci_high"])
                    row[o9_setting_name(family, rerank)] = v
                rows.append(row)
    return pd.DataFrame(rows)


def o9_seed_table(cells: pd.DataFrame, contrasts: pd.DataFrame) -> pd.DataFrame:
    """Range of single-seed means at B = 2500 for the trained cells and the contrasts that involve them."""
    rows = []
    for ds in pt.DATASETS:
        for kind, names in (("cell", O9_TRAINED), ("contrast", O9_CONTRASTS)):
            for name in names:
                row = {"collection": pt.SHORT_NAMES[ds], "": O9_CELLS[name] if kind == "cell" else O9_CONTRASTS[name][1]}
                for family, rerank in O9_SETTINGS:
                    df = cells if kind == "cell" else contrasts
                    r = _o9_pick(df, kind, name, ds, family, rerank, "chars", BUDGET)
                    if r["n_seeds"] < 2:
                        break
                    f = plain if kind == "cell" else signed
                    row[o9_setting_name(family, rerank)] = f"{f(r['seed_min'])} to {f(r['seed_max'])}"
                else:
                    rows.append(row)
    return pd.DataFrame(rows)


def o9_depth_table(contrasts: pd.DataFrame, family: str = "dense", rerank: bool = False) -> pd.DataFrame:
    """Main contrasts of one setting at every depth: rows depth, columns collection x contrast."""
    names = {"training_legalbert": "(d)$-$(c)", "pretraining_trained": "(d)$-$(b)", "interaction": "interaction",
             "legal_sbert_minus_mpnet": "(d)$-$MPNet", "training_mpnet": "(e)$-$MPNet"}
    rows = []
    for cut, depth in O9_DEPTH_NAMES:
        row = {"depth": O9_DEPTH_NAMES[(cut, depth)]}
        for ds in pt.DATASETS:
            for name, head in names.items():
                r = _o9_pick(contrasts, "contrast", name, ds, family, rerank, cut, depth)
                row[f"{pt.SHORT_NAMES[ds]}: {head}"] = signed(r["mean"]) + ("*" if r["significant"] else "")
        rows.append(row)
    return pd.DataFrame(rows)


def o9_run_datasets(run_dirs: list[Path]) -> dict[str, Path]:
    """Collection -> O9 run (each run holds one collection)."""
    out = {}
    for run in run_dirs:
        ds = pd.read_csv(run / "tables" / "summary.csv", usecols=["dataset"])["dataset"].unique()
        if len(ds) != 1 or ds[0] in out:
            raise ValueError(f"O9 run {run}: collections {list(ds)}; give one run per collection")
        out[str(ds[0])] = run
    return out


def o9_run_numbers(run_dirs: dict[str, Path], stats_dir: str = "tables-perm100k", budget: int = BUDGET) -> Numbers:
    """From the O9 runs' own document-level statistics (stats.py, Holm over each run's family), per
    collection: the effect of reranking per model (trained: mean over seeds, -range, seeds significant
    with each sign), of fusion with BM25 (hybrid - dense, no rerank) and (d) - (e) paired by seed;
    BM25 levels; and counts over trained and untrained models."""
    n = Numbers()
    seeds = {m: [] for m in O9_CELLS}
    counts: dict[str, list[tuple[float, bool]]] = {}
    for ds, run in run_dirs.items():
        s = pd.read_csv(run / stats_dir / "stats_comparisons.csv")
        s = s[(s["metric"] == "recall_unique") & (s["cut"] == "chars") & (s["depth"] == budget) & (s["dataset"] == ds)]
        s = s.assign(significant=as_bool(s["significant"]), rerank=s["rerank"].astype(str))
        cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))["config"]["o9_cells"]
        seeds.update(cfg)
        summ = pd.read_csv(run / "tables" / "summary.csv")
        for rr in (False, True):
            x = summ[(summ["retriever"] == "bm25") & (summ["rerank"].astype(str) == str(rr)) & (summ["cut"] == "chars")
                     & (summ["depth"] == budget) & (summ["dataset"] == ds)]
            n.add(f"o9-{DS_SLUG[ds]}-bm25-{O9_RR[rr]}", plain(float(x["recall_unique"].iloc[0])),
                  f"O9 held-out {ds}: BM25, rerank {rr}, R_unique at B = {budget}")

        def record(key: str, rows: pd.DataFrame, what: str, group: str) -> None:
            d = rows["mean_diff"].to_numpy()
            n.add(key, signed(float(d.mean())), f"O9 held-out {ds}: {what}, mean over seeds")
            if len(rows) > 1:
                n.add(f"{key}-range", f"{signed(float(d.min()))} to {signed(float(d.max()))}", f"{what}: seed range")
            else:
                n.add(f"{key}-ci", ci(float(rows["ci_low"].iloc[0]), float(rows["ci_high"].iloc[0])), f"{what}: 95% interval")
            n.add(f"{key}-nsigneg", str(int((rows["significant"] & (rows["mean_diff"] < 0)).sum())), f"{what}: seeds significantly negative")
            n.add(f"{key}-nsigpos", str(int((rows["significant"] & (rows["mean_diff"] > 0)).sum())), f"{what}: seeds significantly positive")
            counts.setdefault(group, []).extend(zip(rows["mean_diff"], rows["significant"]))

        rr = s[s["family"] == "rerank"]
        ret = s[(s["family"] == "retriever") & (s["rerank"] == "False")]
        for cell, models in seeds.items():
            group = "trained" if cell in O9_TRAINED else "untrained"
            for family in O9_FAMILIES:
                rows = rr[rr["retriever"].isin([f"{family}_{m}" for m in models])]
                if len(rows) != len(models):
                    raise ValueError(f"O9 rerank effect of {family} ({cell}) in {run}: {len(rows)} rows")
                record(f"o9-{DS_SLUG[ds]}-{O9_FAMILIES[family]}-{cell}-rreffect", rows,
                       f"reranking after {family} ({cell}), R_unique at B = {budget}", f"rr-{group}")
            rows = pd.concat([ret[(ret["baseline"] == f"dense_{m}") & (ret["variant"] == f"hybrid_{m}")] for m in models])
            if len(rows) != len(models):
                raise ValueError(f"O9 fusion effect ({cell}) in {run}: {len(rows)} rows")
            record(f"o9-{DS_SLUG[ds]}-{cell}-fusion", rows, f"hybrid minus dense ({cell}), no rerank, B = {budget}",
                   f"fusion-{group}")
        for family in O9_FAMILIES:
            for rerank in ("False", "True"):
                x = s[(s["family"] == "retriever") & (s["rerank"] == rerank)]
                rows = pd.concat([x[(x["baseline"] == f"{family}_{d}") & (x["variant"] == f"{family}_{e}")]
                                  for d, e in zip(seeds["d"], seeds["e"])])
                if len(rows) != len(seeds["d"]):
                    raise ValueError(f"O9 (e) - (d) in {run}: {len(rows)} rows")
                record(f"o9-{DS_SLUG[ds]}-{O9_FAMILIES[family]}-{O9_RR[rerank == 'True']}-e-d", rows,
                       f"(e) minus (d), {family}, rerank {rerank}, paired by seed", "e-d")
    for group, vals in counts.items():
        d = np.array([v for v, _ in vals])
        sig = np.array([g for _, g in vals], dtype=bool)
        n.add(f"o9-{group}-n", str(len(d)), f"O9 {group}: model x seed x family x collection comparisons")
        n.add(f"o9-{group}-nneg", str(int((d < 0).sum())), f"O9 {group}: negative")
        n.add(f"o9-{group}-nsigneg", str(int((sig & (d < 0)).sum())), f"O9 {group}: significantly negative")
        n.add(f"o9-{group}-nsigpos", str(int((sig & (d > 0)).sum())), f"O9 {group}: significantly positive")
        n.add(f"o9-{group}-min", signed(float(d.min())), f"O9 {group}: smallest difference")
        n.add(f"o9-{group}-max", signed(float(d.max())), f"O9 {group}: largest difference")
    return n


def o9qc_numbers(folder: Path) -> Numbers:
    """Keys o9qc-*: the O9 contrasts at B = 2500 resampling question clusters (o9_question_clusters)."""
    n = Numbers()
    df = pd.read_csv(folder / "comparisons.csv")
    for c in [c for c in df.columns if c.endswith("_significant") or c.endswith("_excludes_zero")]:
        df[c] = as_bool(df[c])
    df["rerank"] = as_bool(df["rerank"])
    for r in df.to_dict("records"):
        key = f"o9qc-{DS_SLUG[r['dataset']]}-{O9_FAMILIES[r['family']]}-{O9_RR[r['rerank']]}-{O9_CONTRASTS[r['contrast']][0]}"
        for scheme in ("doc", "question", "twoway"):
            n.add(f"{key}-{scheme}-ci", ci(r[f"{scheme}_ci_low"], r[f"{scheme}_ci_high"]),
                  f"O9 question clusters: 95% interval, {scheme}")
            n.add(f"{key}-{scheme}-sig", "significant" if r[f"{scheme}_significant"] else "not significant",
                  f"O9 question clusters: Holm, {scheme}")
    n.add("o9qc-n", str(len(df)), "O9 question clusters: contrasts (2 collections x 2 families x 2 rerank x 8)")
    main_sig = df[df["main_significant"]]
    n.add("o9qc-n-main-sig", str(len(main_sig)), "O9: contrasts significant in the document-level analysis (o9_tables)")
    for scheme in ("question", "twoway"):
        kept = main_sig[main_sig[f"{scheme}_significant"]]
        n.add(f"o9qc-n-{scheme}-sig", str(len(kept)), f"O9: of these, significant resampling by {scheme}")
        n.add(f"o9qc-n-{scheme}-lost", str(len(main_sig) - len(kept)), f"O9: of these, not significant resampling by {scheme}")
        n.add(f"o9qc-n-{scheme}-gained", str(int((~df["main_significant"] & df[f"{scheme}_significant"]).sum())),
              f"O9: not significant by documents but significant by {scheme}")
        for name, (s, _) in O9_CONTRASTS.items():
            sel = main_sig[main_sig["contrast"] == name]
            n.add(f"o9qc-{s}-n-main-sig", str(len(sel)), f"O9 {name}: significant settings by documents")
            n.add(f"o9qc-{s}-n-{scheme}-sig", str(int(sel[f"{scheme}_significant"].sum())),
                  f"O9 {name}: of these, significant by {scheme}")
    clusters = pd.read_csv(folder / "clusters.csv")
    for ds, g in clusters.groupby("dataset"):
        k = f"o9qc-{DS_SLUG[ds]}"
        n.add(f"{k}-nclusters", str(len(g)), f"O9 held-out {ds}: question clusters")
        if "in_train" in g:
            seen = as_bool(g["in_train"])
            n.add(f"{k}-nclusters-seen", str(int(seen.sum())), f"O9 held-out {ds}: question clusters seen in training")
            n.add(f"{k}-share-seen", pct(g.loc[seen, "n_queries"].sum() / g["n_queries"].sum()),
                  f"O9 held-out {ds}: share of queries whose question occurs in training")
    su = folder / "seen_unseen.csv"
    if su.exists():
        g = pd.read_csv(su)
        g["rerank"], g["seen_in_training"] = as_bool(g["rerank"]), as_bool(g["seen_in_training"])
        for r in g.to_dict("records"):
            grp = "seen" if r["seen_in_training"] else "unseen"
            k = f"o9qc-{DS_SLUG[r['dataset']]}-{grp}"
            n.add(f"{k}-queries", f"{int(r['n_queries']):,}", f"O9 held-out {r['dataset']}: queries, {grp} questions")
            n.add(f"{k}-docs", str(int(r["n_docs"])), f"O9 held-out {r['dataset']}: documents, {grp} questions")
            n.add(f"{k}-{O9_FAMILIES[r['family']]}-{O9_RR[r['rerank']]}-{O9_CONTRASTS[r['contrast']][0]}",
                  signed(r["mean_diff"]), f"O9 {r['contrast']}, {r['family']}, rerank {r['rerank']}: mean over queries with {grp} questions (no test)")
    return n


# --- O10.3 on the O9 first stages: the legal reranker after the 2x2 encoders --------

O10O9_STAGE = re.compile(r"^(dense|hybrid)_([a-z]+?)(\d*)$")
# Groups for the counts: trained / untrained encoders, dense / fused with BM25, and BM25 alone.
O10O9_GROUPS = {"trdense": "trained encoders", "trhyb": "trained encoders + BM25",
                "undense": "untrained encoders", "unhyb": "untrained encoders + BM25", "bm25": "BM25"}


def o10o9_stage(retriever: str) -> tuple[str, str, str]:
    """O9 run retriever -> (family, cell, encoder seed): bm25 -> ('bm25', 'bm25', ''), dense_d42 -> ('dense', 'd', '42')."""
    if retriever == "bm25":
        return "bm25", "bm25", ""
    m = O10O9_STAGE.match(retriever)
    if not m or m.group(2) not in O9_CELLS or (m.group(2) in O9_TRAINED) != bool(m.group(3)):
        raise ValueError(f"O10.3/O9: unknown first stage {retriever}")
    return m.group(1), m.group(2), m.group(3)


def o10o9_group(family: str, cell: str) -> str:
    if family == "bm25":
        return "bm25"
    return ("tr" if cell in O9_TRAINED else "un") + ("dense" if family == "dense" else "hyb")


def o10o9_rows(by_seed: dict[int, dict], metric: str = "recall_unique") -> pd.DataFrame:
    """One row per collection, first-stage family (dense, hybrid, bm25), O9 cell and depth (B = 2500, k = 10).

    A trained cell has three encoder seeds and every reranker seed rescored each, so its legal level and
    the legal comparisons pool encoder x reranker seeds (9 combinations); none and MS MARCO do not depend
    on the reranker seed (checked) and pool encoder seeds only. Per comparison: mean over combinations,
    their range, the number significant after Holm (each run's own family) by sign, and the envelope of
    the per-combination 95% document bootstrap intervals."""
    rseeds = list(by_seed)
    rows = []
    for dname, (cut, depth) in O10_DEPTHS.items():
        def at(df, cut=cut, depth=depth):
            return df[(df["cut"] == cut) & (df["depth"] == depth)]

        summ = pd.concat([at(by_seed[s]["summary"]).assign(rseed=s) for s in rseeds])
        summ = summ[summ["chunking"] == "struct_a"]
        comp = pd.concat([at(by_seed[s]["comparisons"]).assign(rseed=s) for s in rseeds])
        comp = comp[(comp["family"] == "rerank") & (comp["metric"] == metric) & (comp["chunking"] == "struct_a")].copy()
        comp["significant"] = as_bool(comp["significant"])
        stages = summ[["dataset", "retriever"]].drop_duplicates()
        stages[["family", "cell", "eseed"]] = [o10o9_stage(r) for r in stages["retriever"]]
        for (ds, family, cell), g in stages.groupby(["dataset", "family", "cell"], sort=False):
            rets = list(g["retriever"])
            s = summ[(summ["dataset"] == ds) & summ["retriever"].isin(rets)]
            row = {"dataset": ds, "family": family, "cell": cell, "group": o10o9_group(family, cell), "depth": dname,
                   "n_encoders": len(rets), "n_rseeds": len(rseeds)}
            for lv in ("none", "msmarco", "legal"):
                x = s[s["rerank"] == lv]
                if lv != "legal":
                    spread = x.groupby("retriever")[metric].agg(lambda v: v.max() - v.min())
                    if len(spread) != len(rets) or (spread > 1e-12).any():
                        raise ValueError(f"O10.3/O9: {lv} differs between reranker seeds for {ds}/{rets}/{dname}")
                    x = x[x["rseed"] == rseeds[0]]
                if len(x) != len(rets) * (len(rseeds) if lv == "legal" else 1):
                    raise ValueError(f"O10.3/O9: {len(x)} rows of {lv} for {ds}/{rets}/{dname}")
                row.update({lv: float(x[metric].mean()), f"{lv}_min": float(x[metric].min()), f"{lv}_max": float(x[metric].max())})
            for slug_, (base, var, _) in O10_COMPARISONS.items():
                c = comp[(comp["dataset"] == ds) & comp["retriever"].isin(rets) & (comp["baseline"] == base)
                         & (comp["variant"] == var)]
                if slug_ == "mn":  # MS MARCO - none: the same in every reranker run
                    c = c[c["rseed"] == rseeds[0]]
                expected = len(rets) * (1 if slug_ == "mn" else len(rseeds))
                if len(c) != expected:
                    raise ValueError(f"O10.3/O9: {len(c)} {slug_} comparisons for {ds}/{rets}/{dname}, expected {expected}")
                d = c["mean_diff"].astype(float)
                row.update({
                    f"{slug_}_diff": float(d.mean()), f"{slug_}_min": float(d.min()), f"{slug_}_max": float(d.max()),
                    f"{slug_}_n": len(c), f"{slug_}_nsig_pos": int((c["significant"] & (d > 0)).sum()),
                    f"{slug_}_nsig_neg": int((c["significant"] & (d < 0)).sum()),
                    f"{slug_}_ci_low": float(c["ci_low"].min()), f"{slug_}_ci_high": float(c["ci_high"].max()),
                    f"{slug_}_n_docs": int(c["n_docs"].iloc[0]), f"{slug_}_n_queries": int(c["n_queries"].iloc[0]),
                })
            rows.append(row)
    return pd.DataFrame(rows)


def o10o9_cell(diff: float, n_pos: int, n_neg: int, n: int) -> str:
    """Signed mean; superscript = significant combinations (Holm) with that sign, out of all."""
    k = n_pos if diff >= 0 else n_neg
    return signed(diff) + (f"$^{{{k}/{n}}}$" if k else "")


def o10o9_stage_name(family: str, cell: str) -> str:
    if family == "bm25":
        return "BM25"
    return O9_CELLS[cell] + (" + BM25" if family == "hybrid" else "")


def o10o9_table(rows: pd.DataFrame, depth: str = "b2500") -> pd.DataFrame:
    """Per collection and first stage: levels without rerank, after MS MARCO and after the legal reranker,
    and legal minus none and legal minus MS MARCO."""
    r = rows[rows["depth"] == depth]
    order = [("bm25", "bm25")] + [(f, c) for f in O9_FAMILIES for c in O9_CELLS]
    out = []
    for ds in pt.DATASETS:
        for family, cell in order:
            x = r[(r["dataset"] == ds) & (r["family"] == family) & (r["cell"] == cell)]
            if not len(x):
                continue
            x = x.iloc[0]
            out.append({"collection": pt.SHORT_NAMES[ds], "first stage": o10o9_stage_name(family, cell),
                        "none": plain(x["none"]), "MS MARCO": plain(x["msmarco"]), "legal": plain(x["legal"]),
                        "legal $-$ none": o10o9_cell(x["ln_diff"], x["ln_nsig_pos"], x["ln_nsig_neg"], x["ln_n"]),
                        "legal $-$ MS MARCO": o10o9_cell(x["lm_diff"], x["lm_nsig_pos"], x["lm_nsig_neg"], x["lm_n"])})
    return pd.DataFrame(out)


def o10o9_numbers(rows: pd.DataFrame) -> Numbers:
    """Keys o10o9-<lbr|cuad>-<dense|hyb|bm25>-<cell>-...: levels and comparisons per first stage; counts per
    group of first stages (o10o9-<ds>-<group>-...); and whether any reranked first stage reaches the trained
    encoders alone (levels only: no paired test across first stages)."""
    n = Numbers()
    fam_slug = {**O9_FAMILIES, "bm25": "bm25"}
    for row in rows.to_dict("records"):
        ds, d = row["dataset"], row["depth"]
        key = f"o10o9-{DS_SLUG[ds]}-{fam_slug[row['family']]}" + ("" if row["family"] == "bm25" else f"-{row['cell']}")
        what = f"O10.3 held-out {ds}, {o10o9_stage_name(row['family'], row['cell'])}, R_unique ({d})"
        for lv in ("none", "msmarco", "legal"):
            n.add(f"{key}-{lv}-{d}", plain(row[lv]), f"{what}: reranker '{lv}', mean over encoder (x reranker) seeds")
            if row[f"{lv}_max"] > row[f"{lv}_min"]:
                n.add(f"{key}-{lv}-{d}-range", f"{plain(row[f'{lv}_min'])}--{plain(row[f'{lv}_max'])}", f"{what}: '{lv}', range over seeds")
        for c in O10_COMPARISONS:
            w = f"{what}: {O10_COMPARISONS[c][2]}"
            n.add(f"{key}-{c}-{d}-diff", signed(row[f"{c}_diff"]), f"{w}, mean over combinations")
            n.add(f"{key}-{c}-{d}-range", f"{signed(row[f'{c}_min'])} to {signed(row[f'{c}_max'])}", f"{w}, range over combinations")
            n.add(f"{key}-{c}-{d}-ci", ci(row[f"{c}_ci_low"], row[f"{c}_ci_high"]),
                  f"{w}, envelope of the per-combination 95% document intervals")
            n.add(f"{key}-{c}-{d}-n", str(int(row[f"{c}_n"])), f"{w}: combinations (encoder x reranker seeds)")
            n.add(f"{key}-{c}-{d}-nsigpos", str(int(row[f"{c}_nsig_pos"])), f"{w}: combinations significantly positive (Holm)")
            n.add(f"{key}-{c}-{d}-nsigneg", str(int(row[f"{c}_nsig_neg"])), f"{w}: combinations significantly negative (Holm)")
    for (ds, grp, d), g in rows.groupby(["dataset", "group", "depth"]):
        base = f"o10o9-{DS_SLUG[ds]}-{grp}"
        what = f"O10.3 held-out {ds}, {O10O9_GROUPS[grp]}, R_unique ({d})"
        for c in O10_COMPARISONS:
            w = f"{what}: {O10_COMPARISONS[c][2]}"
            n.add(f"{base}-{c}-{d}-n", str(int(g[f"{c}_n"].sum())), f"{w}: combinations")
            n.add(f"{base}-{c}-{d}-nsigpos", str(int(g[f"{c}_nsig_pos"].sum())), f"{w}: significantly positive")
            n.add(f"{base}-{c}-{d}-nsigneg", str(int(g[f"{c}_nsig_neg"].sum())), f"{w}: significantly negative")
            n.add(f"{base}-{c}-{d}-min", signed(g[f"{c}_min"].min()), f"{w}: smallest combination")
            n.add(f"{base}-{c}-{d}-max", signed(g[f"{c}_max"].max()), f"{w}: largest combination")
    for (ds, d), g in rows.groupby(["dataset", "depth"]):
        base = f"o10o9-{DS_SLUG[ds]}"
        what = f"O10.3 held-out {ds}, R_unique ({d})"
        alone = g[g["group"] == "trdense"]
        n.add(f"{base}-trdense-none-{d}-min", plain(alone["none_min"].min()), f"{what}: lowest trained encoder alone (single seed)")
        n.add(f"{base}-trdense-none-{d}-max", plain(alone["none_max"].max()), f"{what}: highest trained encoder alone (single seed)")
        for lv in ("msmarco", "legal"):
            top = g.loc[g[f"{lv}_max"].idxmax()]
            n.add(f"{base}-best-{lv}-{d}", plain(top[f"{lv}_max"]),
                  f"{what}: highest single-run level after reranker '{lv}', any first stage")
            n.add(f"{base}-best-{lv}-{d}-stage", o10o9_stage_name(top["family"], top["cell"]), f"{what}: its first stage")
            n.add(f"{base}-n-{lv}-reach-{d}", str(int((g[f"{lv}_max"] >= alone["none_min"].min()).sum())),
                  f"{what}: first stages whose best run after '{lv}' reaches the lowest trained encoder alone")
            n.add(f"{base}-gap-{lv}-{d}", signed(top[f"{lv}_max"] - alone["none_min"].min()),
                  f"{what}: best run after '{lv}' minus lowest trained encoder alone (levels, no test)")
        r = g.iloc[0]
        n.add(f"{base}-docs", f"{int(r['ln_n_docs']):,}", f"O10.3 held-out {ds}: documents")
        n.add(f"{base}-queries", f"{int(r['ln_n_queries']):,}", f"O10.3 held-out {ds}: queries")
    n.add("o10o9-n-rseeds", str(int(rows["n_rseeds"].max())), "O10.3: reranker seeds")
    return n


# --- O10.3 on the O7 first stages: the same three states for BGE, E5 and GTE, alone and fused with BM25 ----

O10O7_LABEL = "O10.3 on the O7 first stages"


def o10_split_fingerprints(by_seed: dict[int, dict]) -> set[tuple]:
    """(sha256 of the held-out split file, sha256 of the gold file) over the runs of all seeds (o10_runs)."""
    out = set()
    for entry in by_seed.values():
        cfg = json.loads((entry["run"] / "run_config.json").read_text(encoding="utf-8"))
        out.add((cfg.get("test_file_sha256"), cfg.get("gold_sha256")))
    return out


def o10o7_check(rows: pd.DataFrame, main_rows: pd.DataFrame | None = None, by_seed: dict[int, dict] | None = None,
                main_by_seed: dict[int, dict] | None = None) -> None:
    """``rows`` (o10_rows of the runs over the O7 first stages) must hold exactly the six O7 first stages
    and, when the runs over the established first stages are given, the same held-out documents and
    queries: the same split and gold file (``by_seed`` and ``main_by_seed``, as o10_runs returns them)
    and the same number of documents and queries per collection (``main_rows``), so that the text can
    call them the same documents."""
    odd = set(rows["retriever"]) ^ set(O7_RETRIEVER_NAMES)
    if odd:
        raise ValueError(f"{O10O7_LABEL}: unexpected or missing first stages {sorted(odd)}")
    if by_seed is not None and main_by_seed is not None:
        ours, theirs = o10_split_fingerprints(by_seed), o10_split_fingerprints(main_by_seed)
        if ours != theirs:
            raise ValueError(f"{O10O7_LABEL}: held-out split or gold file differs from the O10 runs: "
                             f"{sorted(map(str, ours))} against {sorted(map(str, theirs))}")
    if main_rows is None:
        return
    for ds in rows["dataset"].unique():
        ours, theirs = rows[rows["dataset"] == ds].iloc[0], main_rows[main_rows["dataset"] == ds]
        if not len(theirs):
            continue
        size = lambda r: (int(r["lm_n_docs"]), int(r["lm_n_queries"]))  # noqa: E731
        if size(ours) != size(theirs.iloc[0]):
            raise ValueError(f"{O10O7_LABEL}: {ds} has {size(ours)} held-out documents and queries, "
                             f"the O10 runs {size(theirs.iloc[0])}")


def o10o7_table(rows: pd.DataFrame, depth: str = "b2500") -> pd.DataFrame:
    """All three pairwise differences per collection and O7 first stage (rows) and splitter."""
    return o10_table(rows, depth, O7_RETRIEVER_NAMES, comparisons=("mn", "lm", "ln"))


def o10o7_numbers(rows: pd.DataFrame, seeds: list[int], metric: str = "R_unique", prefix: str = "o10o7",
                  intervals: bool = True) -> Numbers:
    """Keys <prefix>-<lbr|cuad>-<bge|e5|gte|hybbge|hybe5|hybgte>-<splitter>-... per setting, and counts over
    settings per collection and per collection and first stage, splitter or family (dense, hyb), as
    o10_setting_numbers gives them for the established first stages."""
    n = o10_setting_numbers(rows, seeds, prefix, metric, intervals=intervals, retr_slug=O7_RETR_SLUG,
                            label=O10O7_LABEL, families=O7_FAMILY)
    for ds in rows["dataset"].unique():
        r = rows[(rows["dataset"] == ds) & (rows["depth"] == "b2500")]
        n.add(f"{prefix}-{DS_SLUG[ds]}-docs", f"{int(r['lm_n_docs'].iloc[0]):,}", f"{O10O7_LABEL}: held-out documents of this collection")
        n.add(f"{prefix}-{DS_SLUG[ds]}-queries", f"{int(r['lm_n_queries'].iloc[0]):,}", f"{O10O7_LABEL}: queries on the held-out documents")
    n.add(f"{prefix}-n-seeds", str(len(seeds)), f"{O10O7_LABEL}: reranker seeds")
    n.add(f"{prefix}-n-stages", str(rows["retriever"].nunique()), f"{O10O7_LABEL}: first stages (BGE, E5 and GTE, alone and fused with BM25)")
    return n


# --- O7: newer embedders and reranker (runs/o7-corpus, runs/o7-doc and their -rerank runs) ------------

O7_ALL_NAMES = {**RETRIEVER_NAMES, **O7_RETRIEVER_NAMES}  # established first, then BGE, E5, GTE
O7_ALL_SLUG = {**RETR_SLUG, **O7_RETR_SLUG}
O7_REFS = {"dense_generic": "mpnet", "hybrid_generic": "hybmpnet"}  # the first stages new ones are compared with
O7_RR = {False: "norr", True: "rr"}
O7_SPLITTER_VARIANTS = ["rcts", "struct_a", "struct_b", "struct_c"]  # each against fixed windows
O7_TIME_CHUNKING = "struct_a"  # times per query are means over the logs of variant A
O7_RERANKER_PAIRS = {"mn": ("False", "minilm"), "bn": ("False", "bge"), "bm": ("minilm", "bge")}
O7_RERANKER_LABEL = {"mn": "MiniLM $-$ none", "bn": "BGE $-$ none", "bm": "BGE $-$ MiniLM"}
# Model rows of tab:models: slug in runs/o7-models/models.csv -> (name in the paper, licence on the
# model card, first stage whose logged time is the model's, reranker whose logged time is the model's).
O7_MODELS = {
    "mpnet": ("MPNet", "Apache-2.0", "dense_generic", None),
    "legalbert": ("LEGAL-BERT", "CC BY-SA 4.0", "dense_legalbert", None),
    "bge": ("BGE", "MIT", "dense_bge", None),
    "e5": ("E5", "MIT", "dense_e5", None),
    "gte": ("GTE", "MIT", "dense_gte", None),
    "o9b": ("(b) BERT, trained", "Apache-2.0", None, None),
    "o9d": ("(d) Legal SBERT", "CC BY-SA 4.0", None, None),
    "o9e": ("(e) MPNet, trained", "Apache-2.0", None, None),
    "minilm": ("MiniLM", "Apache-2.0", None, "minilm"),
    "bgererank": ("bge-reranker-v2-m3", "Apache-2.0", None, "bge"),
    "legalrerank": ("legal reranker", "Apache-2.0", None, None),
}
_MS_RE = re.compile(r'"first_stage_ms": ([0-9.eE+-]+|null), "rerank_ms": ([0-9.eE+-]+|null)\}\s*$')


def o7_runs_complete(run: Path) -> bool:
    """A rerank run of O7 counts only when reranker_compare has finished (stats_settings.json is written last)."""
    return (run / "tables-rerankers" / "stats_settings.json").exists()


def read_o7(runs: dict[str, Path], stats_dir: str = "tables-perm100k") -> dict:
    """Levels (tables/summary.csv) and statistics (stats_dir) of the O7 first-stage runs, each dataset from
    its main-scope run (runs: dataset -> run)."""
    summary, stats = [], []
    for ds, run in runs.items():
        s = pd.read_csv(run / "tables" / "summary.csv")
        summary.append(s[s["dataset"] == ds])
        c = pd.read_csv(run / stats_dir / "stats_comparisons.csv", low_memory=False)
        stats.append(c[c["dataset"] == ds])
    summary, stats = pd.concat(summary, ignore_index=True), pd.concat(stats, ignore_index=True)
    summary["rerank"] = as_bool(summary["rerank"])
    stats["significant"] = as_bool(stats["significant"])
    stats["rerank"] = stats["rerank"].astype(str)
    return {"summary": summary, "stats": stats, "runs": runs}


def o7_check(o7: dict, main_runs: dict[str, Path]) -> float:
    """The five established first stages are linked from the main runs: their levels must be identical."""
    gap = 0.0
    for ds, run in main_runs.items():
        main = pd.read_csv(run / "tables" / "summary.csv")
        main = main[main["dataset"] == ds].assign(rerank=lambda d: as_bool(d["rerank"]))
        keys = ["dataset", "chunking", "retriever", "rerank", "cut", "depth"]
        new = o7["summary"][o7["summary"]["dataset"] == ds]
        m = main.merge(new, on=keys, suffixes=("", "_o7"))
        if len(m) != len(main):
            raise ValueError(f"O7: {len(main) - len(m)} settings of {run} are missing from the O7 run of {ds}")
        for col in ("recall_unique", "precision_unique", "recall", "precision"):
            gap = max(gap, float((m[col] - m[f"{col}_o7"]).abs().max()))
    if gap > 1e-12:
        raise ValueError(f"O7: the established first stages differ from the main runs (max |diff| = {gap:.2e})")
    return gap


def o7_level(summary: pd.DataFrame, ds: str, retriever: str, chunking: str, rerank: bool,
             cut: str = "chars", depth: int = BUDGET, metric: str = "recall_unique") -> float:
    x = summary[(summary["dataset"] == ds) & (summary["retriever"] == retriever) & (summary["chunking"] == chunking)
                & (summary["rerank"] == rerank) & (summary["cut"] == cut) & (summary["depth"] == depth)]
    if len(x) != 1:
        raise ValueError(f"O7: {len(x)} summary rows for {ds}/{chunking}/{retriever}/{rerank}/{cut}={depth}")
    return float(x[metric].iloc[0])


def o7_pair(stats: pd.DataFrame, ds: str, chunking: str, rerank: bool, ref: str, new: str,
            cut: str = "chars", depth: int = BUDGET, metric: str = "recall_unique") -> dict:
    """Retriever comparison new - ref in one setting, oriented whichever way stats.py stored the pair."""
    s = stats[(stats["family"] == "retriever") & (stats["dataset"] == ds) & (stats["chunking"] == chunking)
              & (stats["rerank"] == str(rerank)) & (stats["cut"] == cut) & (stats["depth"] == depth)
              & (stats["metric"] == metric)]
    fwd = s[(s["baseline"] == ref) & (s["variant"] == new)]
    rev = s[(s["baseline"] == new) & (s["variant"] == ref)]
    if len(fwd) + len(rev) != 1:
        raise ValueError(f"O7: no single comparison {ref} vs {new} in {ds}/{chunking}/{rerank}")
    if len(fwd):
        r = fwd.iloc[0]
        return {"diff": r["mean_diff"], "lo": r["ci_low"], "hi": r["ci_high"], "p_holm": r["p_holm"],
                "significant": bool(r["significant"]), "holm_m": int(r["holm_m"])}
    r = rev.iloc[0]
    return {"diff": -r["mean_diff"], "lo": -r["ci_high"], "hi": -r["ci_low"], "p_holm": r["p_holm"],
            "significant": bool(r["significant"]), "holm_m": int(r["holm_m"])}


def o7_effect(stats: pd.DataFrame, family: str, ds: str, chunking: str, retriever: str, baseline: str,
              variant: str, rerank: str = "", budget: int = BUDGET, metric: str = "recall_unique") -> dict:
    """One row of stats_comparisons (rerank or chunking family) at B = budget."""
    s = stats[(stats["family"] == family) & (stats["dataset"] == ds) & (stats["retriever"] == retriever)
              & (stats["cut"] == "chars") & (stats["depth"] == budget) & (stats["metric"] == metric)
              & (stats["baseline"].astype(str) == baseline) & (stats["variant"].astype(str) == variant)]
    if family == "chunking":
        s = s[s["rerank"] == rerank]
    else:
        s = s[s["chunking"] == chunking]
    if len(s) != 1:
        raise ValueError(f"O7: {len(s)} {family} rows for {ds}/{chunking}/{retriever} {baseline}->{variant}")
    r = s.iloc[0]
    return {"diff": r["mean_diff"], "lo": r["ci_low"], "hi": r["ci_high"], "p_holm": r["p_holm"],
            "significant": bool(r["significant"]), "holm_m": int(r["holm_m"])}


def _o7_counts(n: Numbers, key: str, rows: list[dict], what: str) -> None:
    d = np.array([r["diff"] for r in rows], dtype=float)
    sig = np.array([r["significant"] for r in rows], dtype=bool)
    n.add(f"{key}-n", str(len(rows)), f"{what}: settings")
    n.add(f"{key}-npos", str(int((d > 0).sum())), f"{what}: settings with a positive mean difference")
    n.add(f"{key}-nneg", str(int((d < 0).sum())), f"{what}: settings with a negative mean difference")
    n.add(f"{key}-nsigpos", str(int((sig & (d > 0)).sum())), f"{what}: significant gains (Holm)")
    n.add(f"{key}-nsigneg", str(int((sig & (d < 0)).sum())), f"{what}: significant losses (Holm)")
    n.add(f"{key}-min", signed(d.min()), f"{what}: smallest mean difference")
    n.add(f"{key}-max", signed(d.max()), f"{what}: largest mean difference")


def _o7_setting(n: Numbers, key: str, r: dict, what: str) -> None:
    n.add(f"{key}-diff", signed(r["diff"]), f"{what}: mean paired difference")
    n.add(f"{key}-ci", ci(r["lo"], r["hi"]), f"{what}: 95% document bootstrap CI")
    n.add(f"{key}-p", pvalue(r["p_holm"]), f"{what}: Holm-adjusted p")


def o7_groups(retrievers: list[str]) -> dict[str, list[str]]:
    """Each new first stage alone, the dense ones, the fusions and all six."""
    groups = {O7_RETR_SLUG[r]: [r] for r in retrievers}
    groups.update({"dense": [r for r in retrievers if O7_FAMILY[r] == "dense"],
                   "hyb": [r for r in retrievers if O7_FAMILY[r] == "hyb"], "new": list(retrievers)})
    return groups


def o7_numbers(o7: dict) -> Numbers:
    """Keys o7-<lbr|cuad>-...: levels of all eleven first stages, the best first stage, every new first stage
    against MPNet and BM25+MPNet, the MiniLM reranking effect and the splitters against fixed windows for the
    new first stages (R_unique at B = 2500; Holm from the O7 runs' own statistics)."""
    n = Numbers()
    summary, stats = o7["summary"], o7["stats"]
    new = list(O7_RETRIEVER_NAMES)
    groups = o7_groups(new)
    for ds in pt.DATASETS:
        d = DS_SLUG[ds]
        n.add(f"o7-{d}-queries", f"{int(summary[summary['dataset'] == ds]['n_queries'].max()):,}", "O7: queries of the collection")
        for rr, rs in O7_RR.items():
            for c in CHUNKINGS:
                levels = {r: o7_level(summary, ds, r, c, rr) for r in O7_ALL_NAMES}
                for r, v in levels.items():
                    n.add(f"o7-{d}-{O7_ALL_SLUG[r]}-{CHUNK_SLUG[c]}-{rs}", plain(v),
                          f"O7: R_unique at B={BUDGET}, {'MiniLM reranked' if rr else 'first stage'}")
                    n.add(f"o7-{d}-{O7_ALL_SLUG[r]}-{CHUNK_SLUG[c]}-{rs}-k10", plain(o7_level(summary, ds, r, c, rr, "k", 10)),
                          f"O7: R_unique at k=10, {'MiniLM reranked' if rr else 'first stage'}")
                best = max(levels, key=levels.get)
                n.add(f"o7-{d}-{CHUNK_SLUG[c]}-{rs}-best", O7_ALL_NAMES[best], f"O7: first stage with the highest R_unique at B={BUDGET}")
                n.add(f"o7-{d}-{CHUNK_SLUG[c]}-{rs}-best-val", plain(levels[best]), "O7: its R_unique")
            best_of = {c: max(O7_ALL_NAMES, key=lambda r, c=c: o7_level(summary, ds, r, c, rr)) for c in CHUNKINGS}
            for ref, slug_ref in O7_REFS.items():
                n.add(f"o7-{d}-{slug_ref}-nbest-{rs}", str(sum(b == ref for b in best_of.values())),
                      f"O7: splitters in which {O7_ALL_NAMES[ref]} is the best of the eleven first stages")
            n.add(f"o7-{d}-new-nbest-{rs}", str(sum(b in new for b in best_of.values())),
                  "O7: splitters in which one of the six new first stages is the best")
        grid = [(c, r, rr) for c in CHUNKINGS for r in O7_ALL_NAMES for rr in (False, True)]
        top = max(grid, key=lambda g: o7_level(summary, ds, g[1], g[0], g[2]))
        n.add(f"o7-{d}-best-config", f"{CHUNKING_NAMES[top[0]]}, {O7_ALL_NAMES[top[1]]}{' + MiniLM' if top[2] else ''}",
              f"O7: configuration with the highest R_unique at B={BUDGET} of all 110")
        n.add(f"o7-{d}-best-config-val", plain(o7_level(summary, ds, top[1], top[0], top[2])), "O7: its R_unique")
        # every new first stage against MPNet and BM25+MPNet
        for ref, slug_ref in O7_REFS.items():
            for rr, rs in O7_RR.items():
                rows_of = {}
                for r in new:
                    for c in CHUNKINGS:
                        p = o7_pair(stats, ds, c, rr, ref, r)
                        rows_of[(r, c)] = p
                        _o7_setting(n, f"o7-{d}-{O7_RETR_SLUG[r]}-vs{slug_ref}-{CHUNK_SLUG[c]}-{rs}", p,
                                    f"O7: {O7_RETRIEVER_NAMES[r]} minus {O7_ALL_NAMES[ref]}, R_unique B={BUDGET}")
                for g, members in groups.items():
                    _o7_counts(n, f"o7-{d}-{g}-vs{slug_ref}-{rs}", [rows_of[(r, c)] for r in members for c in CHUNKINGS],
                               f"O7: {g} minus {O7_ALL_NAMES[ref]}, {'MiniLM reranked' if rr else 'first stage'}, R_unique B={BUDGET}")
        holm = {int(m) for m in stats[(stats["family"] == "retriever") & (stats["cut"] == "chars")]["holm_m"]}
        n.add(f"o7-{d}-holm-m-retriever", ", ".join(f"{m:,}" for m in sorted(holm)),
              "O7: size of the Holm family of the retriever comparisons (all pairs of the eleven, budgets)")
        # MiniLM reranking effect for the new first stages
        rows_of = {}
        for r in new:
            for c in CHUNKINGS:
                e = o7_effect(stats, "rerank", ds, c, r, "False", "True")
                rows_of[(r, c)] = e
                _o7_setting(n, f"o7-{d}-{O7_RETR_SLUG[r]}-{CHUNK_SLUG[c]}-rreffect", e,
                            f"O7: MiniLM reranking effect for {O7_RETRIEVER_NAMES[r]}, R_unique B={BUDGET}")
        for g, members in groups.items():
            _o7_counts(n, f"o7-{d}-{g}-rreffect", [rows_of[(r, c)] for r in members for c in CHUNKINGS],
                       f"O7: MiniLM reranking effect, {g}, R_unique B={BUDGET}")
        # splitters against fixed windows (first stage) for the new first stages
        for v in O7_SPLITTER_VARIANTS:
            rows_of = {}
            for r in new:
                e = o7_effect(stats, "chunking", ds, "", r, "naive", v, rerank="False")
                rows_of[r] = e
                _o7_setting(n, f"o7-{d}-{O7_RETR_SLUG[r]}-{CHUNK_SLUG[v]}fixed", e,
                            f"O7: {CHUNKING_NAMES[v]} minus fixed windows for {O7_RETRIEVER_NAMES[r]}, first stage, R_unique B={BUDGET}")
            for g in ("dense", "hyb", "new"):
                _o7_counts(n, f"o7-{d}-{g}-{CHUNK_SLUG[v]}fixed", [rows_of[r] for r in groups[g]],
                           f"O7: {CHUNKING_NAMES[v]} minus fixed windows, {g}, first stage, R_unique B={BUDGET}")
    return n


def _bold_best(values: dict, fmt=plain) -> dict:
    """Bold every value that prints the same as the largest (ties at the printed precision)."""
    best = fmt(max(values.values()))
    return {k: (f"\\textbf{{{fmt(v)}}}" if fmt(v) == best else fmt(v)) for k, v in values.items()}


def o7_levels_table(o7: dict) -> pd.DataFrame:
    """R_unique at B = 2500 of all eleven first stages per splitter, and A after MiniLM; best in bold."""
    summary = o7["summary"]
    cols = [(c, False, CHUNKING_NAMES[c]) for c in CHUNKINGS] + [("struct_a", True, "A + MiniLM")]
    rows = []
    for ds in pt.DATASETS:
        cells = {}
        for c, rr, label in cols:
            cells[label] = _bold_best({r: o7_level(summary, ds, r, c, rr) for r in O7_ALL_NAMES})
        for r, name in O7_ALL_NAMES.items():
            rows.append({"dataset": pt.SHORT_NAMES[ds], "first stage": name, **{lab: cells[lab][r] for _, _, lab in cols}})
    return pd.DataFrame(rows)


def o7_vs_table(o7: dict, ref: str = "dense_generic") -> pd.DataFrame:
    """Each new first stage minus ref per splitter, without and with MiniLM (* = Holm p < .05)."""
    rows = []
    for ds in pt.DATASETS:
        for r, name in O7_RETRIEVER_NAMES.items():
            for rr in (False, True):
                row = {"dataset": pt.SHORT_NAMES[ds], "first stage": name, "reranker": "MiniLM" if rr else "none"}
                for c in CHUNKINGS:
                    p = o7_pair(o7["stats"], ds, c, rr, ref, r)
                    row[CHUNKING_NAMES[c]] = star(p["diff"], p["significant"])
                rows.append(row)
    return pd.DataFrame(rows)


def o7_rerank_table(o7: dict) -> pd.DataFrame:
    """MiniLM reranking effect on R_unique at B = 2500 for the new first stages (* = Holm p < .05)."""
    rows = []
    for ds in pt.DATASETS:
        for r, name in O7_RETRIEVER_NAMES.items():
            row = {"dataset": pt.SHORT_NAMES[ds], "first stage": name}
            for c in CHUNKINGS:
                e = o7_effect(o7["stats"], "rerank", ds, c, r, "False", "True")
                row[CHUNKING_NAMES[c]] = star(e["diff"], e["significant"])
            rows.append(row)
    return pd.DataFrame(rows)


def o7_log_times(run: Path, ds: str, chunking: str, retriever: str) -> tuple[float, float, int]:
    """Mean first-stage and rerank milliseconds per query logged in one candidates file."""
    first, rerank = [], []
    with open(run / "candidates" / f"{ds}__{chunking}__{retriever}.jsonl", encoding="utf-8") as f:
        for line in f:
            m = _MS_RE.search(line[-200:])
            if m is None:
                raise ValueError(f"O7: no logged times in {run}/{ds}__{chunking}__{retriever}")
            if m.group(1) != "null":
                first.append(float(m.group(1)))
            if m.group(2) != "null":
                rerank.append(float(m.group(2)))
    return (float(np.mean(first)) if first else float("nan"), float(np.mean(rerank)) if rerank else float("nan"),
            len(first))


def o7_times(runs: dict[str, Path], rerank_runs: dict[str, Path] | None, log=print) -> pd.DataFrame:
    """Logged mean times per query with variant A in each main-scope run: first stage per retriever, MiniLM
    reranking per retriever and, once the rerank runs are complete, bge-reranker-v2-m3 per retriever."""
    rows = []
    for ds, run in runs.items():
        for r in O7_ALL_NAMES:
            first, minilm, nq = o7_log_times(run, ds, O7_TIME_CHUNKING, r)
            row = {"dataset": ds, "retriever": r, "n_queries": nq, "first_stage_ms": first, "minilm_ms": minilm,
                   "linked": r in RETRIEVER_NAMES, "bge_ms": float("nan")}
            if rerank_runs and ds in rerank_runs:
                row["bge_ms"] = o7_log_times(rerank_runs[ds], ds, O7_TIME_CHUNKING, r)[1]
            rows.append(row)
        log(f"journal_tables: O7 times per query from {run} ({ds}, {O7_TIME_CHUNKING})")
    return pd.DataFrame(rows)


def o7_time_numbers(times: pd.DataFrame) -> Numbers:
    """o7-ms-per-query-<ds>-<retriever> (first stage) and o7-ms-rerank-<ds>-<minilm|bge>[-<group>]."""
    n = Numbers()
    for row in times.to_dict("records"):
        d, s = DS_SLUG[row["dataset"]], O7_ALL_SLUG[row["retriever"]]
        n.add(f"o7-ms-per-query-{d}-{s}", f"{row['first_stage_ms']:.1f}",
              f"O7: mean first-stage ms per query logged in the run (A; {'linked from the main run' if row['linked'] else 'O7 run'})")
    for ds, t in times.groupby("dataset"):
        d = DS_SLUG[ds]
        est, new = t[t["linked"]], t[~t["linked"]]
        n.add(f"o7-ms-rerank-{d}-minilm-est", f"{est['minilm_ms'].mean():.1f}",
              "O7: MiniLM ms per query (top 50, A), mean over the five established first stages (main runs)")
        n.add(f"o7-ms-rerank-{d}-minilm-new", f"{new['minilm_ms'].mean():.1f}",
              "O7: MiniLM ms per query (top 50, A), mean over the six new first stages (O7 runs, GPU shared by two runs)")
        if new["bge_ms"].notna().all():
            n.add(f"o7-ms-rerank-{d}-bge-new", f"{new['bge_ms'].mean():.1f}",
                  "O7: bge-reranker-v2-m3 ms per query (top 50, A), mean over the six new first stages")
            n.add(f"o7-ms-rerank-{d}-bge-all", f"{t['bge_ms'].mean():.1f}",
                  "O7: bge-reranker-v2-m3 ms per query (top 50, A), mean over all eleven first stages")
    return n


def o7_size_numbers(models: pd.DataFrame) -> Numbers:
    n = Numbers()
    for row in models.to_dict("records"):
        n.add(f"o7-params-{row['slug']}", f"{row['params'] / 1e6:.0f}", f"O7.4: parameters of {row['name']} (millions)")
        if pd.notna(row["dim"]) and str(row["dim"]) != "":
            n.add(f"o7-dim-{row['slug']}", str(int(row["dim"])), f"O7.4: vector dimension of {row['name']}")
        n.add(f"o7-maxtok-{row['slug']}", str(int(row["max_tokens"])), f"O7.4: maximum input tokens of {row['name']} as run")
    return n


def o7_models_table(models: pd.DataFrame, times: pd.DataFrame | None) -> pd.DataFrame:
    """tab:models: one row per model; ms per query from the logged runs (variant A): first stage of the dense
    retriever, or reranking of the top 50 over the six new first stages."""
    def ms(ds: str, retriever: str | None, reranker: str | None) -> str:
        if times is None:
            return "--"
        t = times[times["dataset"] == ds]
        if retriever:
            v = float(t[t["retriever"] == retriever]["first_stage_ms"].iloc[0])
        elif reranker:
            v = float(t[~t["linked"]][f"{reranker}_ms"].mean())
        else:
            return "--"
        return "--" if np.isnan(v) else f"{v:.1f}"

    rows = []
    for row in models.to_dict("records"):
        name, licence, retriever, reranker = O7_MODELS[row["slug"]]
        rows.append({"model": name, "role": row["role"], "param. (M)": f"{row['params'] / 1e6:.0f}",
                     "dim.": str(int(row["dim"])) if pd.notna(row["dim"]) and str(row["dim"]) != "" else "--",
                     "tokens": str(int(row["max_tokens"])), "licence": licence,
                     "ms LBR": ms("legalbenchrag", retriever, reranker), "ms CUAD": ms("cuad", retriever, reranker)})
    return pd.DataFrame(rows)


def read_o7_rerankers(rerank_runs: dict[str, Path]) -> dict | None:
    """reranker_compare output (none, MiniLM, bge-reranker-v2-m3) of each dataset's main-scope rerank run;
    None until every run is complete."""
    if not rerank_runs or not all(o7_runs_complete(r) for r in rerank_runs.values()):
        return None
    summary, stats = [], []
    for ds, run in rerank_runs.items():
        s = pd.read_csv(run / "tables-rerankers" / "summary.csv")
        summary.append(s[s["dataset"] == ds])
        c = pd.read_csv(run / "tables-rerankers" / "stats_comparisons.csv", low_memory=False)
        stats.append(c[c["dataset"] == ds])
    summary, stats = pd.concat(summary, ignore_index=True), pd.concat(stats, ignore_index=True)
    summary["rerank"] = summary["rerank"].astype(str)
    stats["significant"] = as_bool(stats["significant"])
    return {"summary": summary, "stats": stats}


def o7_reranker_rows(rr: dict, budget: int = BUDGET, metric: str = "recall_unique") -> pd.DataFrame:
    """One row per dataset, first stage, splitter and pair of rerank states (mn, bn, bm) at B = budget."""
    s = rr["stats"]
    s = s[(s["family"] == "rerank") & (s["cut"] == "chars") & (s["depth"] == budget) & (s["metric"] == metric)]
    rows = []
    for pair, (base, var) in O7_RERANKER_PAIRS.items():
        part = s[(s["baseline"].astype(str) == base) & (s["variant"].astype(str) == var)]
        for r in part.to_dict("records"):
            rows.append({"dataset": r["dataset"], "retriever": r["retriever"], "chunking": r["chunking"], "pair": pair,
                         "diff": r["mean_diff"], "lo": r["ci_low"], "hi": r["ci_high"], "p_holm": r["p_holm"],
                         "significant": bool(r["significant"])})
    return pd.DataFrame(rows)


def o7_reranker_numbers(rows: pd.DataFrame, summary: pd.DataFrame) -> Numbers:
    """o7bge-<ds>-<retriever>-<splitter>-<mn|bn|bm>-diff/ci/p, levels o7bge-<ds>-<retriever>-<splitter>-bge,
    and counts per group (each retriever, est, dense, hyb, new, all) o7bge-<ds>-<group>-<pair>-*."""
    n = Numbers()
    groups = {O7_ALL_SLUG[r]: [r] for r in O7_ALL_NAMES}
    groups.update({"est": list(RETRIEVER_NAMES), "all": list(O7_ALL_NAMES), **{
        g: m for g, m in o7_groups(list(O7_RETRIEVER_NAMES)).items() if g in ("dense", "hyb", "new")}})
    for ds, part in rows.groupby("dataset"):
        d = DS_SLUG[ds]
        for row in part.to_dict("records"):
            _o7_setting(n, f"o7bge-{d}-{O7_ALL_SLUG[row['retriever']]}-{CHUNK_SLUG[row['chunking']]}-{row['pair']}", row,
                        f"O7: {O7_RERANKER_LABEL[row['pair']]} (R_unique B={BUDGET}; MiniLM and BGE rerank the same top 50)")
        s = summary[(summary["dataset"] == ds) & (summary["rerank"] == "bge") & (summary["cut"] == "chars")
                    & (summary["depth"] == BUDGET)]
        for r in s.to_dict("records"):
            n.add(f"o7bge-{d}-{O7_ALL_SLUG[r['retriever']]}-{CHUNK_SLUG[r['chunking']]}-bge", plain(r["recall_unique"]),
                  f"O7: R_unique at B={BUDGET} after bge-reranker-v2-m3")
        # best configuration over first stage, MiniLM and bge-reranker-v2-m3 (all levels from the summary)
        lv = summary[(summary["dataset"] == ds) & (summary["cut"] == "chars") & (summary["depth"] == BUDGET)]
        state_name = {"False": "", "minilm": " + MiniLM", "bge": " + bge-reranker-v2-m3"}
        for scope, sub in (("best", lv), ("bestbge", lv[lv["rerank"] == "bge"])):
            top = sub.sort_values("recall_unique", ascending=False, kind="stable").iloc[0]
            n.add(f"o7bge-{d}-{scope}-config", f"{CHUNKING_NAMES[top['chunking']]}, {O7_ALL_NAMES[top['retriever']]}"
                  f"{state_name[str(top['rerank'])]}", f"O7: configuration with the highest R_unique at B={BUDGET}"
                  f"{'' if scope == 'best' else ' after bge-reranker-v2-m3'} (first stage, MiniLM or BGE)")
            n.add(f"o7bge-{d}-{scope}-config-val", plain(top["recall_unique"]), "O7: its R_unique")
            n.add(f"o7bge-{d}-{scope}-n", str(len(sub)), "O7: configurations compared")
        for g, members in groups.items():
            for pair in O7_RERANKER_PAIRS:
                sel = part[(part["pair"] == pair) & part["retriever"].isin(members)]
                if len(sel):
                    _o7_counts(n, f"o7bge-{d}-{g}-{pair}", sel.to_dict("records"),
                               f"O7: {O7_RERANKER_LABEL[pair]}, {g}, R_unique B={BUDGET}")
    return n


def o7_reranker_table(rows: pd.DataFrame) -> pd.DataFrame:
    """BGE minus none and BGE minus MiniLM per collection, first stage (all eleven) and splitter."""
    out = []
    for ds in pt.DATASETS:
        for r, name in O7_ALL_NAMES.items():
            for pair in ("bn", "bm"):
                row = {"dataset": pt.SHORT_NAMES[ds], "first stage": name, "difference": O7_RERANKER_LABEL[pair]}
                for c in CHUNKINGS:
                    x = rows[(rows["dataset"] == ds) & (rows["retriever"] == r) & (rows["chunking"] == c) & (rows["pair"] == pair)]
                    row[CHUNKING_NAMES[c]] = star(float(x["diff"].iloc[0]), bool(x["significant"].iloc[0])) if len(x) else "--"
                out.append(row)
    return pd.DataFrame(out)


def o7_tie_share(rerank_runs: dict[str, Path], log=print) -> tuple[int, int]:
    """Rerank scores of bge-reranker-v2-m3 that repeat another score of the same query (ties keep the
    first-stage order), over every candidates file of each dataset's main-scope rerank run."""
    tied = total = 0
    for ds, run in rerank_runs.items():
        files = sorted((run / "candidates").glob(f"{ds}__*.jsonl"))
        for i, path in enumerate(files, 1):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    scores = [c["rerank_score"] for c in json.loads(line)["candidates"] if c.get("rerank_score") is not None]
                    total += len(scores)
                    tied += len(scores) - len(set(scores))
            log(f"journal_tables: O7 ties {ds} {i}/{len(files)} files, {tied:,} of {total:,} scores tied so far")
    return tied, total


# --- O11: error analysis (src.eval.error_causes, src.eval.error_types) ----------------------------

O11_FILES = ("mechanisms", "indicators", "selection", "generality", "by_category")
O11_CHUNKINGS = ("naive", "struct_a")  # the splitters of the demoted passages (error_sample.DEMOTED_CHUNKINGS)
# mechanism -> (key slug, column of results_error_mechanisms), in the order of the table
O11_MECHANISMS = {"same_span": ("samespan", "same span"), "other_span": ("otherspan", "other span"),
                  "same_doc": ("samedoc", "same doc."), "other_doc": ("otherdoc", "other doc."),
                  "no_loss": ("noloss", "nothing lost")}
# Indicator -> (key slug, kind, table row). Kinds: rate (a share: percent in the text and the tables,
# its difference in percentage points), mean (three decimals), chars (characters), count (one decimal).
O11_PASSAGE = {
    "fragment": ("cut", "rate", "boundary cuts the evidence (%)"),
    "ext_definition": ("def", "rate", "uses a term defined outside the passage (%)"),
    "ext_reference": ("ref", "rate", "refers to a provision outside the passage (%)"),
    "lexical_zero": ("noword", "rate", "no content word of the question (%)"),
    "query_coverage": ("qcov", "mean", "question words covered (share)"),
    "gold_share": ("goldshare", "mean", "gold text in the passage (share)"),
    "length": ("len", "chars", "length (characters)"),
}
O11_SPAN = {
    "fragment_naive": ("cutfixed", "rate", "cut by fixed windows (%)"),
    "fragment_struct_a": ("cuta", "rate", "cut by A (%)"),
    "ext_definition": ("def", "rate", "uses a term defined outside the span (%)"),
    "ext_reference": ("ref", "rate", "refers to a provision outside the span (%)"),
    "lexical_zero": ("noword", "rate", "no content word of the question (%)"),
    "query_coverage": ("qcov", "mean", "question words covered (share)"),
    "sibling_found": ("sibling", "rate", "another span of the query is found (%)"),
    "duplicate_found": ("dup", "rate", "wording repeated in a found span (%)"),
    "doc_never": ("docnever", "rate", "document in no top 10 (%)"),
    "doc_hit_share": ("dochit", "mean", "rankings with the document in the top 10 (share)"),
    "generality_top5": ("gen", "mean", "generality of the query's top 5"),
    "query_spans": ("nspans", "count", "gold spans of the query"),
    "span_len": ("len", "chars", "length (characters)"),
}
O11_POOL = {
    "generality": ("gen", "mean", "generality"),
    "lawyer": ("lawyer", "rate", "mentions lawyers, arbitration or injunctions (%)"),
    "other_doc": ("otherdoc", "rate", "from another document (%)"),
    "query_coverage": ("qcov", "mean", "question words covered (share)"),
    "template_coverage": ("tcov", "mean", "template words covered (share)"),
    "position": ("pos", "mean", "relative position in the document"),
    "length": ("len", "chars", "length (characters)"),
}
O11_ENTRANT = {
    "entrant_generality": ("gen", "mean", "mean generality"),
    "entrant_lawyer": ("lawyer", "rate", "at least one mentions lawyers, arbitration or injunctions"),
    "entrant_query_coverage": ("qcov", "mean", "question words covered"),
    "entrant_template_coverage": ("tcov", "mean", "template words covered"),
    "entrant_position": ("pos", "mean", "relative position in the document"),
}
O11_INTERVAL = "95% bootstrap interval over documents"
# Row labels of the tables where the label above is too long for the page; the captions explain them.
O11_ROW = {
    "uses a term defined outside the passage (%)": "term defined outside (%)",
    "refers to a provision outside the passage (%)": "reference outside (%)",
    "uses a term defined outside the span (%)": "term defined outside (%)",
    "refers to a provision outside the span (%)": "reference outside (%)",
    "no content word of the question (%)": "no question word (%)",
    "another span of the query is found (%)": "another span found (%)",
    "wording repeated in a found span (%)": "repeats a found span (%)",
    "rankings with the document in the top 10 (share)": "rankings with the document (share)",
    "generality of the query's top 5": "generality of the top 5",
    "mentions lawyers, arbitration or injunctions (%)": "lawyers, arbitration, injunctions (%)",
    "relative position in the document": "relative position",
    "missed by every configuration (%)": "missed (%)",
}


def pct1(v: float) -> str:
    return f"{100 * v:.1f}\\%"


def _o11_abs(kind: str, v: float) -> str:
    v = abs(v)
    return {"rate": f"{100 * v:.1f}", "mean": f"{v:.3f}", "chars": f"{v:,.0f}", "count": f"{v:.1f}"}[kind]


def o11_value(kind: str, v: float, unit: bool = True) -> str:
    """A level of an indicator. A rate is printed in percent, with the sign only if ``unit``
    (table cells carry none: the row label names the unit, and paper_tables.latex escapes %)."""
    text = _o11_abs(kind, v) if v >= 0 else f"$-${_o11_abs(kind, v)}"
    return f"{text}\\%" if kind == "rate" and unit else text


def o11_diff(kind: str, v: float) -> str:
    """A difference of two levels; of two rates in percentage points."""
    return f"+{_o11_abs(kind, v)}" if v >= 0 else f"$-${_o11_abs(kind, v)}"


def o11_interval(kind: str, lo: float, hi: float) -> str:
    """Interval in the unit of o11_value and o11_diff (a rate in percent or percentage points)."""
    return "[" + ", ".join(o11_value(kind, v, unit=False) for v in (lo, hi)) + "]"


def o11_infix(chunking: str = "all", retriever: str = "all") -> str:
    """Key part for a splitter and a first stage; empty for the pool over all of them."""
    return ("" if chunking == "all" else f"-{CHUNK_SLUG[chunking]}") + ("" if retriever == "all" else f"-{RETR_SLUG[retriever]}")


def o11_setting(chunking: str = "all", retriever: str = "all") -> str:
    return (f"{'fixed windows and A' if chunking == 'all' else CHUNKING_NAMES[chunking]}, "
            f"{'all first stages' if retriever == 'all' else RETRIEVER_NAMES[retriever]}")


def read_o11(folder: Path) -> dict[str, dict[str, pd.DataFrame]] | None:
    """Outputs of src.eval.error_causes for both collections; None if a file is missing."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for dataset in pt.DATASETS:
        d = Path(folder) / dataset
        if not all((d / f"{name}.csv").exists() for name in (*O11_FILES, "demoted_cases")):
            return None
        out[dataset] = {name: pd.read_csv(d / f"{name}.csv") for name in O11_FILES}
        out[dataset]["cases"] = pd.read_csv(d / "demoted_cases.csv", usecols=["chunking", "retriever", "demoted"])
    return out


def _o11_compare(n: Numbers, key: str, kind: str, r: dict, names: tuple[str, str], what: str) -> None:
    """Keys of one case-control row: both levels with intervals, their difference and its interval."""
    for suffix, field in zip(names, ("case", "control")):
        if pd.notna(r[field]):
            n.add(f"{key}-{suffix}", o11_value(kind, r[field]), f"{what}, {suffix}")
            if pd.notna(r.get(f"{field}_lo")):
                n.add(f"{key}-{suffix}-ci", o11_interval(kind, r[f"{field}_lo"], r[f"{field}_hi"]), O11_INTERVAL)
    if pd.notna(r["diff"]):
        n.add(f"{key}-diff", o11_diff(kind, r["diff"]),
              f"{what}, {names[0]} minus {names[1]}" + (" (percentage points)" if kind == "rate" else ""))
        n.add(f"{key}-ci", o11_interval(kind, r["diff_lo"], r["diff_hi"]), f"{O11_INTERVAL}, of the difference")


def o11_numbers(o11: dict[str, dict[str, pd.DataFrame]]) -> Numbers:
    """Keys o11-*: rule-based cause indicators over the full error populations (plan O11.2,
    src.eval.error_causes). Exploratory: levels and differences with 95% bootstrap intervals over
    documents, without tests. Counts of passages per splitter and first stage come from demoted_cases.csv."""
    n = Numbers()
    for dataset, t in o11.items():
        ds, who = DS_SLUG[dataset], f"O11 {DATASET_NAMES[dataset]}"
        cases = t["cases"]
        for chunking in ("all", *O11_CHUNKINGS):
            for retriever in ("all", *RETRIEVERS):
                sel = cases[((cases["chunking"] == chunking) | (chunking == "all"))
                            & ((cases["retriever"] == retriever) | (retriever == "all"))]
                dem, total = int(sel["demoted"].sum()), len(sel)
                key, what = f"o11-{ds}{o11_infix(chunking, retriever)}", f"{who}, {o11_setting(chunking, retriever)}"
                n.add(f"{key}-n-relevant", f"{total:,}", f"{what}: relevant passages in the first-stage top 5")
                n.add(f"{key}-n-demoted", f"{dem:,}", f"{what}: relevant top-5 passages the reranker drops from the top 5")
                n.add(f"{key}-n-kept", f"{total - dem:,}", f"{what}: relevant top-5 passages the reranker keeps in the top 5")
                if total:
                    n.add(f"{key}-demoted-share", pct1(dem / total), f"{what}: share of relevant top-5 passages the reranker drops")
        total_dem = int(cases["demoted"].sum())
        for retriever in RETRIEVERS:
            dem = int(cases.loc[cases["retriever"] == retriever, "demoted"].sum())
            n.add(f"o11-{ds}-{RETR_SLUG[retriever]}-of-demoted", pct1(dem / total_dem if total_dem else 0.0),
                  f"{who}: share of all demoted passages that come from {RETRIEVER_NAMES[retriever]} (both splitters)")
        shares = cases.groupby(["chunking", "retriever"])["demoted"].mean()
        n.add(f"o11-{ds}-demoted-share-min", pct1(shares.min()), f"{who}: smallest share dropped over splitter x first stage")
        n.add(f"o11-{ds}-demoted-share-max", pct1(shares.max()), f"{who}: largest share dropped over splitter x first stage")

        for (chunking, retriever), g in t["mechanisms"].groupby(["chunking", "retriever"]):
            key, what = f"o11-{ds}{o11_infix(chunking, retriever)}", f"{who}, {o11_setting(chunking, retriever)}"
            dm = g[g["base"] == "demoted"].set_index("measure")
            if f"{int(dm['n'].iloc[0]):,}" != n.values[f"{key}-n-demoted"]:
                raise ValueError(f"{who}: mechanisms.csv and demoted_cases.csv count different demoted passages for "
                                 f"{chunking}/{retriever}")
            for m, (sl, _) in O11_MECHANISMS.items():
                n.add(f"{key}-mech-{sl}", pct1(dm.loc[m, "share"]), f"{what}: demoted passages with mechanism {m}")
                n.add(f"{key}-mech-{sl}-ci", o11_interval("rate", dm.loc[m, "lo"], dm.loc[m, "hi"]), f"{O11_INTERVAL} (percent)")
            n.add(f"{key}-mech-nonrelevant", pct1(dm.loc["same_doc", "share"] + dm.loc["other_doc", "share"]),
                  f"{what}: demoted passages replaced by non-relevant passages only (same_doc + other_doc)")
            ng = g[g["base"] == "nongold"].set_index("measure")
            for m, (sl, kind, label) in O11_ENTRANT.items():
                if m in ng.index and pd.notna(ng.loc[m, "share"]):
                    n.add(f"{key}-entrant-{sl}", o11_value(kind, ng.loc[m, "share"]),
                          f"{what}: non-relevant entrants of a demotion, {label}")
                    n.add(f"{key}-entrant-{sl}-ci", o11_interval(kind, ng.loc[m, "lo"], ng.loc[m, "hi"]), O11_INTERVAL)

        for r in t["indicators"].to_dict("records"):
            demoted = r["analysis"] == "demoted"
            sl, kind, label = (O11_PASSAGE if demoted else O11_SPAN)[r["indicator"]]
            key = f"o11-{ds}{o11_infix(r['chunking'])}-{'pas' if demoted else 'span'}-{sl}"
            names = ("demoted", "kept") if demoted else ("missed", "found")
            unit = "relevant top-5 passages" if demoted else "gold spans"
            _o11_compare(n, key, kind, r, names, f"{who}, {o11_setting(r['chunking']) if demoted else 'all configurations'}, {unit}: {label}")
            if not demoted and r["indicator"] == "span_len":
                missed, found = int(r["n_cases"]), int(r["n_controls"])
                n.add(f"o11-{ds}-n-missed", f"{missed:,}", f"{who}: gold spans (merged per query) with no character in any top 10")
                n.add(f"o11-{ds}-n-found", f"{found:,}", f"{who}: gold spans with a character in the top 10 of some configuration")
                n.add(f"o11-{ds}-n-spans", f"{missed + found:,}", f"{who}: gold spans, merged per query")
                n.add(f"o11-{ds}-missed-share", pct1(missed / (missed + found)), f"{who}: share of gold spans missed by every configuration")

        for r in t["selection"].to_dict("records"):
            sl, kind, label = O11_POOL[r["attribute"]]
            base = f"o11-{ds}{o11_infix(r['chunking'])}-{'lift' if r['pool'] == 'all' else 'liftdoc'}"
            what = (f"{who}, {o11_setting(r['chunking'])}, non-relevant passages at first-stage ranks 6-50 of queries with a "
                    f"demotion{'' if r['pool'] == 'all' else ' (gold document only)'}: {label}")
            _o11_compare(n, f"{base}-{sl}", kind, r, ("in", "out"), what)
            if r["attribute"] == "length":
                n.add(f"{base}-n-in", f"{int(r['n_cases']):,}", f"{what.rsplit(':', 1)[0]}: passages the reranker lifts into the top 5")
                n.add(f"{base}-n-out", f"{int(r['n_controls']):,}", f"{what.rsplit(':', 1)[0]}: passages it leaves below the top 5")

        gen = t["generality"]
        for r in gen.to_dict("records"):
            key = f"o11-{ds}-top5gen-{CHUNK_SLUG[r['chunking']]}-{RETR_SLUG[r['retriever']]}"
            what = f"{who}, {o11_setting(r['chunking'], r['retriever'])}: mean generality of the top 5"
            n.add(f"{key}-first", plain(r["first_stage"]), f"{what}, first stage")
            n.add(f"{key}-rr", plain(r["reranked"]), f"{what}, reranked")
            n.add(f"{key}-diff", signed(r["diff"]), f"{what}, reranked minus first stage (paired by query)")
            n.add(f"{key}-ci", ci(r["diff_lo"], r["diff_hi"]), f"{O11_INTERVAL}, of the difference")
        n.add(f"o11-{ds}-top5gen-n", str(len(gen)), f"{who}: splitter x first stage settings with a generality comparison")
        n.add(f"o11-{ds}-top5gen-nup", str(int((gen["diff_lo"] > 0).sum())), f"{who}: settings where reranking raises the generality of the top 5 (interval above zero)")
        n.add(f"o11-{ds}-top5gen-ndown", str(int((gen["diff_hi"] < 0).sum())), f"{who}: settings where reranking lowers it (interval below zero)")
        for retriever, g in gen.groupby("retriever"):
            for stat in ("min", "max"):
                n.add(f"o11-{ds}-top5gen-{RETR_SLUG[retriever]}-diff-{stat}", signed(getattr(g["diff"], stat)()),
                      f"{who}, {RETRIEVER_NAMES[retriever]}: {stat} over the splitters of the change in top-5 generality")

        cat = t["by_category"]
        rate = cat[cat["measure"] == "miss_rate"].set_index("category")
        n_missed = int(n.values[f"o11-{ds}-n-missed"].replace(",", ""))
        missed_of = {}
        for r in cat.to_dict("records"):
            cs = SUBSET_SLUG.get(r["category"], slug(r["category"]))
            key, what = f"o11-{ds}-cat-{cs}", f"{who}, {r['category']}"
            if r["analysis"] == "mechanism":
                if r["measure"] in O11_MECHANISMS and pd.notna(r["case"]):
                    sl = O11_MECHANISMS[r["measure"]][0]
                    n.add(f"{key}-n-demoted", f"{int(r['n_cases']):,}", f"{what}: demoted passages")
                    n.add(f"{key}-mech-{sl}", pct1(r["case"]), f"{what}: demoted passages with mechanism {r['measure']}")
                    n.add(f"{key}-mech-{sl}-ci", o11_interval("rate", r["case_lo"], r["case_hi"]), f"{O11_INTERVAL} (percent)")
                elif r["measure"] in O11_ENTRANT and pd.notna(r["case"]):
                    sl, kind, label = O11_ENTRANT[r["measure"]]
                    n.add(f"{key}-entrant-{sl}", o11_value(kind, r["case"]), f"{what}: non-relevant entrants of a demotion, {label}")
                    n.add(f"{key}-entrant-{sl}-ci", o11_interval(kind, r["case_lo"], r["case_hi"]), O11_INTERVAL)
            elif r["analysis"] == "demoted":
                sl, kind, label = O11_PASSAGE[r["measure"]]
                _o11_compare(n, f"{key}-pas-{sl}", kind, r, ("demoted", "kept"), f"{what}, relevant top-5 passages: {label}")
            elif r["measure"] != "miss_rate":
                sl, kind, label = O11_SPAN[r["measure"]]
                _o11_compare(n, f"{key}-span-{sl}", kind, r, ("missed", "found"), f"{what}, gold spans: {label}")
                if r["measure"] == "span_len":
                    missed_of[r["category"]] = int(r["n_cases"])
        if sum(missed_of.get(c, 0) for c in rate.index) != n_missed:
            raise ValueError(f"{who}: by_category.csv and indicators.csv count different missed spans")
        for c, r in rate.iterrows():
            key, what = f"o11-{ds}-cat-{SUBSET_SLUG.get(c, slug(c))}", f"{who}, {c}"
            n.add(f"{key}-n-spans", f"{int(r['n_cases']):,}", f"{what}: gold spans, merged per query")
            n.add(f"{key}-n-missed", f"{missed_of.get(c, 0):,}", f"{what}: gold spans missed by every configuration")
            n.add(f"{key}-miss-rate", pct1(r["case"]), f"{what}: share of gold spans missed by every configuration")
            n.add(f"{key}-miss-rate-ci", o11_interval("rate", r["case_lo"], r["case_hi"]), f"{O11_INTERVAL} (percent)")
            n.add(f"{key}-of-missed", pct1(missed_of.get(c, 0) / n_missed if n_missed else 0.0),
                  f"{what}: its share of all missed spans of the collection")
        ranked = sorted(rate.index, key=lambda c: (-missed_of.get(c, 0), c))
        for i, c in enumerate(ranked[:3], 1):
            key, r = f"o11-{ds}-missed-cat-{i}", rate.loc[c]
            name = SOURCE_NAMES[SUBSET_SLUG[c]] if c in SUBSET_SLUG else c
            n.add(key, name, f"{who}: category or source with the {('most', 'second most', 'third most')[i - 1]} missed spans")
            n.add(f"{key}-n", f"{missed_of.get(c, 0):,}", f"{who}, {c}: gold spans missed by every configuration")
            n.add(f"{key}-n-spans", f"{int(r['n_cases']):,}", f"{who}, {c}: gold spans, merged per query")
            n.add(f"{key}-rate", pct1(r["case"]), f"{who}, {c}: share of its gold spans missed by every configuration")
            n.add(f"{key}-of-missed", pct1(missed_of.get(c, 0) / n_missed if n_missed else 0.0),
                  f"{who}, {c}: its share of all missed spans of the collection")
        n.add(f"o11-{ds}-ncats", str(len(rate)), f"{who}: categories (CUAD) or sources (LegalBench-RAG) of by_category.csv")
        n.add(f"o11-{ds}-ncats-nomiss", str(sum(missed_of.get(c, 0) == 0 for c in rate.index)), f"{who}: of them, without a missed span")
    return n


def o11_mechanism_table(o11: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """results_error_mechanisms: what replaces a relevant passage that the reranker drops from the top 5,
    per collection and splitter, all first stages pooled (percent of the demoted passages)."""
    rows = []
    for dataset in pt.DATASETS:
        m = o11[dataset]["mechanisms"]
        m = m[(m["retriever"] == "all") & (m["base"] == "demoted")]
        for chunking in (*O11_CHUNKINGS, "all"):
            part = m[m["chunking"] == chunking].set_index("measure")
            row = {"collection": DATASET_NAMES[dataset], "splitter": CHUNKING_NAMES.get(chunking, "both"),
                   "demoted": f"{int(part['n'].iloc[0]):,}"}
            for mech, (_, column) in O11_MECHANISMS.items():
                possible = mech != "other_doc" or MAIN_SCOPE[dataset] == "corpus"
                row[column] = o11_value("rate", part.loc[mech, "share"], unit=False) if possible else "--"
            rows.append(row)
    return pd.DataFrame(rows)


def o11_indicator_table(o11: dict[str, dict[str, pd.DataFrame]], analysis: str) -> pd.DataFrame:
    """results_error_demoted (analysis "demoted": relevant top-5 passages the reranker drops against those it
    keeps) and results_error_missed ("missed": gold spans no configuration finds against found ones):
    the level in both groups, the difference and its interval, splitters pooled."""
    labels, names = (O11_PASSAGE, ("demoted", "kept")) if analysis == "demoted" else (O11_SPAN, ("missed", "found"))
    rows = []
    for dataset in pt.DATASETS:
        ind = o11[dataset]["indicators"]
        ind = ind[(ind["analysis"] == analysis) & (ind["chunking"] == "all")].set_index("indicator")
        for indicator, (_, kind, label) in labels.items():
            if indicator not in ind.index:
                continue
            r = ind.loc[indicator]
            rows.append({"collection": DATASET_NAMES[dataset], "indicator": O11_ROW.get(label, label),
                         names[0]: o11_value(kind, r["case"], unit=False), names[1]: o11_value(kind, r["control"], unit=False),
                         "difference": o11_diff(kind, r["diff"]), "95% interval": o11_interval(kind, r["diff_lo"], r["diff_hi"])})
    return pd.DataFrame(rows)


def o11_selection_table(o11: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """appendix_error_selection: non-relevant passages at first-stage ranks 6-50 that the reranker lifts into
    the top 5 against those it leaves, in queries with a demotion, splitters pooled."""
    pools = {"all": "all candidates", "same_doc": "gold document"}
    rows = []
    for dataset in pt.DATASETS:
        s = o11[dataset]["selection"]
        s = s[s["chunking"] == "all"]
        for pool, pool_name in pools.items():
            part = s[s["pool"] == pool].set_index("attribute")
            if MAIN_SCOPE[dataset] == "document":
                pool_name = pools["same_doc"]  # in document scope every candidate is from the gold document
            for attribute, (_, kind, label) in O11_POOL.items():
                if attribute not in part.index:
                    continue
                r = part.loc[attribute]
                rows.append({"collection": DATASET_NAMES[dataset], "pool": pool_name, "attribute": O11_ROW.get(label, label),
                             "lifted": o11_value(kind, r["case"], unit=False), "left": o11_value(kind, r["control"], unit=False),
                             "difference": o11_diff(kind, r["diff"]), "95% interval": o11_interval(kind, r["diff_lo"], r["diff_hi"])})
    return pd.DataFrame(rows)


def o11_generality_table(o11: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """appendix_error_generality: mean generality of the top 5 before and after reranking, paired by query."""
    rows = []
    for dataset in pt.DATASETS:
        g = pt.order(o11[dataset]["generality"], chunking=list(O11_CHUNKINGS), retriever=RETRIEVERS)
        for r in g.to_dict("records"):
            rows.append({"collection": DATASET_NAMES[dataset], "splitter": CHUNKING_NAMES[r["chunking"]],
                         "first stage": RETRIEVER_NAMES[r["retriever"]], "before": plain(r["first_stage"]),
                         "reranked": plain(r["reranked"]), "difference": signed(r["diff"]),
                         "95% interval": ci(r["diff_lo"], r["diff_hi"])})
    return pd.DataFrame(rows)


# O11.3: the same indicators by legal span type on the annotated A1 sample (src.eval.error_types).
O11T_FILES = ("by_type", "passages_by_type", "span_links", "sample_overlap")
O11T_SPAN = {"missed": ("missed", "rate", "missed by every configuration (%)"),
             **{k: O11_SPAN[k] for k in ("fragment_naive", "fragment_struct_a", "ext_definition", "ext_reference",
                                         "lexical_zero", "query_coverage", "span_len")}}
O11T_QUALIFICATION, O11T_GENERAL = "group:qualification", "group:general_rule"
O11T_DIFF = "diff:qualification-general_rule"
O11T_MECHANISM_ROWS = ("all", O11T_QUALIFICATION, O11T_GENERAL, O11T_DIFF)
O11T_LINKED = ("same_span", "overlaps_span")  # error_types.LINK_SPAN, LINK_PASSAGE


def read_o11_types(folder: Path) -> dict[str, pd.DataFrame] | None:
    """Outputs of src.eval.error_types; None if a file is missing."""
    folder = Path(folder)
    if not all((folder / f"{name}.csv").exists() for name in O11T_FILES):
        return None
    return {name: pd.read_csv(folder / f"{name}.csv") for name in O11T_FILES}


def o11t_row(row: str) -> str | None:
    """Key part of a row of by_type.csv; None for the rows without keys (the spans that lack a type)."""
    if row.startswith("rest:"):
        return None
    if row == O11T_DIFF:
        return "qdiff"
    if row.startswith("diff:"):
        return f"{slug(row.removeprefix('diff:').removesuffix('-rest'))}diff"
    return a1_type_slug(row)


def o11t_numbers(t: dict[str, pd.DataFrame]) -> Numbers:
    """Keys o11t-*: the O11 cause indicators by span type and A1.7 group on the annotated sample (plan
    O11.3, src.eval.error_types). Exploratory: weighted estimates (o11t-eq-*: equal weights) with 95%
    bootstrap intervals over documents, without tests. A row <type>diff is the type minus the spans
    without it, qdiff is qualifications minus general rules."""
    n = Numbers()
    who = "O11.3"
    links = t["span_links"]
    n.add("o11t-n-spans", str(len(links)), f"{who}: annotated spans")
    n.add("o11t-n-joined", str(int((links["join"] == "exact").sum())), f"{who}: annotated spans joined exactly to their indicator row")
    rule, typed = links["ext_reference"] == 1, links["cross_reference"] == 1
    for ds, sel in [("", links.index == links.index)] + [(f"-{DS_SLUG[d]}", links["dataset"] == d) for d in pt.DATASETS]:
        where = "both collections" if not ds else ds[1:]
        n.add(f"o11t{ds}-refrule-n", str(int((rule & sel).sum())), f"{who}, {where}: spans where the rule finds a reference to a provision outside the span")
        n.add(f"o11t{ds}-refrule-typed", str(int((rule & typed & sel).sum())), f"{who}, {where}: of them, labelled cross-reference by the annotators")
        n.add(f"o11t{ds}-xref-n", str(int((typed & sel).sum())), f"{who}, {where}: spans labelled cross-reference")
        n.add(f"o11t{ds}-xref-refrule", str(int((rule & typed & sel).sum())), f"{who}, {where}: of them, with an outside reference by the rule")
    for dataset, g in links.groupby("dataset"):
        ds = DS_SLUG[dataset]
        n.add(f"o11t-{ds}-n-spans", str(len(g)), f"{who} {dataset}: annotated spans")
        n.add(f"o11t-{ds}-n-docs", str(g["doc_id"].nunique()), f"{who} {dataset}: documents of the annotated spans")
        n.add(f"o11t-{ds}-n-missed", str(int(g["missed"].sum())), f"{who} {dataset}: annotated spans missed by every configuration")
        with_passage = (g[[c for c in g.columns if c.startswith("passages_")]].sum(axis=1) > 0).sum()
        n.add(f"o11t-{ds}-n-with-passage", str(int(with_passage)), f"{who} {dataset}: annotated spans with a relevant first-stage top-5 passage under fixed windows or A")

    for r in t["by_type"].to_dict("records"):
        row = o11t_row(r["type"])
        if row is None or pd.isna(r["value"]):
            continue
        sl, kind, label = O11T_SPAN[r["measure"]]
        ds, suf, diff = DS_SLUG[r["dataset"]], A1_WEIGHTING[r["weighting"]], r["type"].startswith("diff:")
        key, what = f"o11t{suf}-{ds}-{row}-{sl}", f"{who} {r['dataset']} ({r['weighting']}), {r['type']}: {label}"
        n.add(key, (o11_diff if diff else o11_value)(kind, r["value"]), what + (" (percentage points)" if diff and kind == "rate" else ""))
        n.add(f"{key}-ci", o11_interval(kind, r["ci_low"], r["ci_high"]), O11_INTERVAL)
        if r["weighting"] == "weighted":
            if r["measure"] == "span_len":
                n.add(f"o11t-{ds}-{row}-n", str(int(r["n_spans"])), f"{who} {r['dataset']}, {r['type']}: annotated spans")
                if diff:
                    n.add(f"o11t-{ds}-{row}-nref", str(int(r["n_spans_ref"])), f"{who} {r['dataset']}, {r['type']}: spans of the reference row")
            if not diff and pd.notna(r["n_positive"]):
                n.add(f"{key}-npos", str(int(r["n_positive"])), f"{who} {r['dataset']}, {r['type']}: spans with the indicator")

    for r in t["passages_by_type"].to_dict("records"):
        row = o11t_row(r["type"])
        mechanism = r["measure"] != "demoted"
        if row is None or (mechanism and r["type"] not in O11T_MECHANISM_ROWS):
            continue
        ds, suf, diff = DS_SLUG[r["dataset"]], A1_WEIGHTING[r["weighting"]], r["type"].startswith("diff:")
        chunk = CHUNK_SLUG[r["chunking"]]
        what = f"{who} {r['dataset']} ({r['weighting']}), {CHUNKING_NAMES[r['chunking']]}, {r['type']}"
        if mechanism:
            key = f"o11t{suf}-{ds}-{chunk}-{row}-mech-{O11_MECHANISMS[r['measure']][0]}"
            what += f": demoted passages with mechanism {r['measure']}"
        else:
            key = f"o11t{suf}-{ds}-{chunk}-{row}-demoted"
            what += ": share of the relevant top-5 passages of these spans that the reranker drops"
            if r["weighting"] == "weighted":
                counts = f"o11t-{ds}-{chunk}-{row}"
                n.add(f"{counts}-n-passages", str(int(r["n_passages"])), f"{what.split(':')[0]}: relevant first-stage top-5 passages that overlap the span (five first stages pooled)")
                n.add(f"{counts}-n-pspans", str(int(r["n_spans"])), f"{what.split(':')[0]}: annotated spans with such a passage")
                if not diff and pd.notna(r["n_positive"]):
                    n.add(f"{counts}-n-demoted", str(int(r["n_positive"])), f"{what.split(':')[0]}: of the passages, dropped by the reranker")
        if pd.isna(r["value"]):
            continue
        n.add(key, (o11_diff if diff else o11_value)("rate", r["value"]), what + (" (percentage points)" if diff else ""))
        n.add(f"{key}-ci", o11_interval("rate", r["ci_low"], r["ci_high"]), O11_INTERVAL)

    sample = t["sample_overlap"]
    linked = sample["link"].isin(O11T_LINKED)
    n.add("o11t-sample-n", str(len(sample)), f"{who}: hand-labelled O11 cases")
    n.add("o11t-sample-n-linked", str(int(linked.sum())), f"{who}: hand-labelled cases that are, or overlap, an annotated span")
    for kind, g in sample.groupby("kind"):
        n.add(f"o11t-sample-{kind}-n", str(len(g)), f"{who}: hand-labelled {kind} cases")
        n.add(f"o11t-sample-{kind}-n-linked", str(int(g["link"].isin(O11T_LINKED).sum())), f"{who}: hand-labelled {kind} cases linked to an annotated span")
    return n


def _o11t_compare_row(collection: str, label: str, kind: str, a, b, d) -> dict:
    return {"collection": collection, "measure": label, "qualifications": o11_value(kind, a["value"], unit=False),
            "general rules": o11_value(kind, b["value"], unit=False), "difference": o11_diff(kind, d["value"]),
            "95% interval": o11_interval(kind, d["ci_low"], d["ci_high"])}


def o11t_group_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """results_error_types: qualifications against general rules (weighted) on the span indicators and on the
    share of their relevant first-stage top-5 passages that the reranker drops."""
    spans = t["by_type"][t["by_type"]["weighting"] == "weighted"]
    passages = t["passages_by_type"]
    passages = passages[(passages["weighting"] == "weighted") & (passages["measure"] == "demoted")]
    rows = []
    for dataset in pt.DATASETS:
        part = spans[spans["dataset"] == dataset].set_index(["measure", "type"])
        for measure, (_, kind, label) in O11T_SPAN.items():
            rows.append(_o11t_compare_row(DATASET_NAMES[dataset], O11_ROW.get(label, label), kind, part.loc[(measure, O11T_QUALIFICATION)],
                                          part.loc[(measure, O11T_GENERAL)], part.loc[(measure, O11T_DIFF)]))
        part = passages[passages["dataset"] == dataset].set_index(["chunking", "type"])
        for chunking in O11_CHUNKINGS:
            rows.append(_o11t_compare_row(DATASET_NAMES[dataset], f"passages dropped, {CHUNKING_NAMES[chunking]} (%)",
                                          "rate", part.loc[(chunking, O11T_QUALIFICATION)], part.loc[(chunking, O11T_GENERAL)],
                                          part.loc[(chunking, O11T_DIFF)]))
    return pd.DataFrame(rows)


def o11t_type_table(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """appendix_error_types: the span indicators per span type (weighted), with the number of annotated spans."""
    columns = {"missed": "missed", "fragment_naive": "cut, Fixed", "fragment_struct_a": "cut, A", "ext_definition": "def. outside",
               "ext_reference": "ref. outside", "lexical_zero": "no q. word", "query_coverage": "q. words", "span_len": "length"}
    spans = t["by_type"][t["by_type"]["weighting"] == "weighted"]
    rows = []
    for dataset in pt.DATASETS:
        part = spans[spans["dataset"] == dataset].set_index(["type", "measure"])
        for ty, name in A1_TYPES.items():
            if (ty, "span_len") not in part.index:
                continue
            row = {"collection": DATASET_NAMES[dataset], "type": name, "n": str(int(part.loc[(ty, "span_len"), "n_spans"]))}
            for measure, column in columns.items():
                row[column] = o11_value(O11T_SPAN[measure][1], part.loc[(ty, measure), "value"], unit=False)
            rows.append(row)
    return pd.DataFrame(rows)


# --- A3.5: the expansion by span type (src.eval.expansion_types) --------------------------------

A3T_FILES = ("effects", "precision_effects", "added", "reproduction")
A3T_PREFIX = {"span_r_unique": "a3t", "query_p_unique": "a3tp"}
A3T_MODES = {"defs": "definitions", "refs": "references", "both": "both"}
A3T_GROUP_NAMES = {"group:qualification": "Qualifications (group)", "group:general_rule": "General rules (group)",
                   "group:definition_reference": "Def. or ref. only (group)"}
# rows of appendix_expansion_types: all spans, the two planned types, the other types, the A1.7 groups
A3T_TABLE_ROWS = ["all", "definition", "cross_reference", "obligation", "prohibition_rule", "exception", "condition",
                  "deadline_duration", "other", *A3T_GROUP_NAMES]


def pvalue(p: float) -> str:
    """A p-value with its relation, for use inside a sentence."""
    return "$p < 0.001$" if p < 0.001 else f"$p = {p:.3f}$"


def read_a3t(folder: Path) -> dict[str, pd.DataFrame] | None:
    """Outputs of src.eval.expansion_types; None if a file is missing."""
    folder = Path(folder)
    if not all((folder / f"{name}.csv").exists() for name in A3T_FILES):
        return None
    return {name: pd.read_csv(folder / f"{name}.csv") for name in A3T_FILES}


def a3t_numbers(t: dict[str, pd.DataFrame], prefixes: dict[str, str] | None = None,
                mode_slugs: dict[str, str] | None = None, who: str = "A3.5") -> Numbers:
    """Keys a3t-* (coverage of the annotated span) and a3tp-* (unique precision of its query): the A3
    expansion by span type (plan A3.5, src.eval.expansion_types). Mode minus no expansion, per span pooled
    over the splitter x first stage x rerank settings; weighted (a3t-eq-*: equal weights); B = 2500 unless
    the key ends in -b<budget>. -pholm: Holm over the eight span types (not for all spans and the groups).
    ``prefixes`` (metric -> key prefix) and ``mode_slugs`` (mode -> slug in the key) serve later runs
    (a3v2t-*, a3v2tp-*); the defaults give the keys of the first run."""
    n = Numbers()
    pre_of = prefixes or A3T_PREFIX
    ms = (lambda m: (mode_slugs or {}).get(m, m))
    span = pre_of["span_r_unique"]
    rep = t["reproduction"]
    if (rep["status"] != "OK").any():
        raise ValueError("A3.5: the reproduction check of expansion_types failed; its effects are not used")
    required = rep[as_bool(rep["required"])]
    n.add(f"{span}-repro-n", f"{int(rep.loc[rep['field'] == 'recall_unique', 'n_compared'].sum()):,}",
          f"{who}: query x setting values of R_unique rebuilt and compared with the stored expansion runs")
    n.add(f"{span}-repro-ndiff", str(int(required["n_different"].sum() + required["n_missing_in_stored"].sum())),
          f"{who}: of them (and of P_unique), different from or missing in the stored runs")
    for name in ("effects", "precision_effects"):
        e = t[name]
        measure = "coverage of the annotated span" if name == "effects" else "unique precision of the span's query"
        for r in e[e["scope"] == "pooled"].to_dict("records"):
            prefix, ds, suf = pre_of[r["metric"]], DS_SLUG[r["dataset"]], A1_WEIGHTING[r["weighting"]]
            row, budget = a1_type_slug(r["type"]), int(r["budget"])
            b = "" if budget == BUDGET else f"-b{budget}"
            key = f"{prefix}{suf}-{ds}-{row}-{ms(r['mode'])}{b}"
            what = f"{who} {r['dataset']} ({r['weighting']}), {r['type']}, B = {budget}: {measure}"
            n.add(key, signed(r["mean_diff"]), f"{what}, {r['mode']} minus no expansion, pooled over the settings")
            n.add(f"{key}-ci", ci(r["ci_low"], r["ci_high"]), O11_INTERVAL)
            n.add(f"{key}-p", pvalue(r["p_value"]), "sign-flip test over documents, uncorrected")
            if pd.notna(r["p_holm"]):
                n.add(f"{key}-pholm", pvalue(r["p_holm"]), "sign-flip test over documents, Holm over the eight span types")
            n.add(f"{prefix}{suf}-{ds}-{row}-none{b}", plain(r["level_none"]), f"{what}, without expansion")
            if name == "effects" and r["weighting"] == "weighted" and budget == BUDGET:
                n.add(f"{span}-{ds}-{row}-n", str(int(r["n_spans"])), f"{who} {r['dataset']}, {r['type']}: annotated spans")
                n.add(f"{span}-{ds}-{row}-n-docs", str(int(r["n_docs"])), f"{who} {r['dataset']}, {r['type']}: their documents")
        typed = e[(e["scope"] == "pooled") & e["p_holm"].notna()]
        for (dataset, weighting, mode, budget), g in typed.groupby(["dataset", "weighting", "mode", "budget"]):
            b = "" if int(budget) == BUDGET else f"-b{int(budget)}"
            key = f"{pre_of[g['metric'].iloc[0]]}{A1_WEIGHTING[weighting]}-{DS_SLUG[dataset]}-types-{ms(mode)}{b}"
            what = f"{who} {dataset} ({weighting}), {mode}, B = {int(budget)}: {measure}, span types"
            sig = as_bool(g["significant"])
            n.add(f"{key}-n", str(len(g)), f"{what} with a pooled test")
            n.add(f"{key}-nsigdown", str(int((sig & (g["mean_diff"] < 0)).sum())), f"{what} significantly lower after Holm (pooled over the settings)")
            n.add(f"{key}-nsigup", str(int((sig & (g["mean_diff"] > 0)).sum())), f"{what} significantly higher after Holm (pooled over the settings)")
        s = e[e["scope"] == "setting"]
        for (dataset, weighting, ty, mode, budget), g in s.groupby(["dataset", "weighting", "type", "mode", "budget"]):
            prefix = pre_of[g["metric"].iloc[0]]
            b = "" if int(budget) == BUDGET else f"-b{int(budget)}"
            key = f"{prefix}{A1_WEIGHTING[weighting]}-{DS_SLUG[dataset]}-{a1_type_slug(ty)}-{ms(mode)}{b}"
            what = f"{who} {dataset} ({weighting}), {ty}, {mode}, B = {int(budget)}: {measure}, settings"
            n.add(f"{key}-nset", str(len(g)), f"{what} (splitter x first stage x rerank)")
            n.add(f"{key}-nup", str(int((g["mean_diff"] > 0).sum())), f"{what} with a positive mean change")
            n.add(f"{key}-ndown", str(int((g["mean_diff"] < 0).sum())), f"{what} with a negative mean change")
            n.add(f"{key}-min", signed(g["mean_diff"].min()), f"{what}: smallest mean change")
            n.add(f"{key}-max", signed(g["mean_diff"].max()), f"{what}: largest mean change")
            if g["p_holm"].notna().any():
                sig = as_bool(g["significant"])
                n.add(f"{key}-nsig", str(int(sig.sum())), f"{what} significant after Holm (8 types x 5 first stages), either direction")
                n.add(f"{key}-nsigup", str(int((sig & (g["mean_diff"] > 0)).sum())), f"{what} significantly positive after Holm (8 types x 5 first stages)")
                n.add(f"{key}-nsigdown", str(int((sig & (g["mean_diff"] < 0)).sum())), f"{what} significantly negative after Holm (8 types x 5 first stages)")
    for r in t["added"].to_dict("records"):
        if r["weighting"] != "weighted":
            continue
        key = f"{span}-{DS_SLUG[r['dataset']]}-{a1_type_slug(r['type'])}-{ms(r['mode'])}-added"
        what = f"{who} {r['dataset']} (weighted), {r['type']}, {r['mode']}, B = {int(r['budget'])}"
        n.add(f"{key}-chars", f"{r['mean_added_chars']:,.0f}", f"{what}: mean characters of added text kept after the cut")
        n.add(f"{key}-share", pct1(r["share_added"]), f"{what}: share of query x settings with at least one addition")
    return n


def a3t_table(t: dict[str, pd.DataFrame], modes: dict[str, str] | None = None) -> pd.DataFrame:
    """appendix_expansion_types: change in the coverage of the annotated span (mode minus no expansion,
    weighted, pooled over the settings, B = 2500) per span type and A1.7 group, with the 95% interval;
    * = significant after Holm over the eight span types (types only)."""
    e = t["effects"]
    e = e[(e["scope"] == "pooled") & (e["weighting"] == "weighted") & (e["budget"] == BUDGET)]
    modes = modes or A3T_MODES
    rows = []
    for dataset in pt.DATASETS:
        part = e[e["dataset"] == dataset].set_index(["type", "mode"])
        for ty in A3T_TABLE_ROWS:
            if (ty, "defs") not in part.index:
                continue
            first = part.loc[(ty, "defs")]
            row = {"collection": DATASET_NAMES[dataset], "spans": A3T_GROUP_NAMES.get(ty) or A1_TYPES[ty],
                   "n": str(int(first["n_spans"])), "no expansion": plain(first["level_none"])}
            for mode, column in modes.items():
                r = part.loc[(ty, mode)]
                star = "*" if str(r["significant"]) == "True" else ""
                row[column] = f"{signed(r['mean_diff'])}{star} {ci(r['ci_low'], r['ci_high'])}"
            rows.append(row)
    return pd.DataFrame(rows)


# --- A4: usability ratings by the legal expert; O11: manual cause labels ---------------------

A4_DS = {"legalbenchrag": "lbr", "cuad": "cuad", "all": "all"}
A4_DS_NAMES = {"legalbenchrag": "LegalBench-RAG", "cuad": "CUAD", "all": "both"}
A4_SYS = {"fixed": "fixed", "a": "a", "a_rerank": "arr"}
A4_SYS_NAMES = {"fixed": "Fixed", "a": "A", "a_rerank": "A + rerank"}
A4_SCOPE = {"all pairs": "all", "system fixed": "fixed", "system a": "a", "system a_rerank": "arr",
            "differences within a query": "diff"}
A4_SCOPE_NAMES = {"all": "all (query, system) pairs", "fixed": "Fixed only", "a": "A only", "arr": "A + rerank only",
                  "diff": "differences within a query"}
A4_THEMES = {"other_document": "passages from other documents", "cut_off": "provision cut off",
             "outside_text": "definition or provision not shown", "absent": "provision asked for not shown",
             "not_answering": "related provision that does not answer", "incomplete": "an element missing"}
A4_FILES = ("by_system", "comparisons", "correlation", "by_rating", "ratings")
A4_COMMENT_FILES = ("theme_counts", "full_coverage", "selection")
O11M_CAUSES = {"general_answer": ("general", "general answer"), "boundary_cut": ("cut", "boundary cut"),
               "needs_definition": ("def", "definition or provision elsewhere"),
               "lexical_mismatch": ("lex", "lexical mismatch"), "other": ("other", "other")}
O11M_KINDS = {"demoted": ("dem", "dropped"), "missed": ("miss", "missed")}
O11M_FILES = ("labels", "causes", "agreement", "flags", "examples")
O11M_INDICATOR_NAMES = {
    ("demoted", "boundary_cut"): "passage cuts its span", ("missed", "boundary_cut"): "no fixed or A passage holds the span",
    ("demoted", "needs_definition"): "outside definition or reference", ("missed", "needs_definition"): "outside definition or reference",
    ("demoted", "lexical_mismatch"): "no content word of the question", ("missed", "lexical_mismatch"): "no content word of the question",
}


def f2(v: float) -> str:
    return f"{v:.2f}".replace("-", "$-$")


def ci2(lo: float, hi: float) -> str:
    return f"[{f2(lo)}, {f2(hi)}]"


def d2(v: float) -> str:
    return f"+{v:.2f}" if v >= 0 else f"$-${-v:.2f}"


def tex_quotes(s: str) -> str:
    """Typographic quotes for pdflatex: “x” and „x“ and "x" become ``x''."""
    s = re.sub(r"[„“]", "``", s).replace("”", "''")
    s = re.sub(r'"([^"]*)"', r"``\1''", s)
    return s.replace("’", "'")


def tex_text(s: str) -> str:
    """Free text for a \\res value: LaTeX special characters escaped, typographic quotes."""
    s = s.replace("\\", r"\textbackslash{}")
    for ch in "&%$#_{}":
        s = s.replace(ch, "\\" + ch)
    return tex_quotes(s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}"))


def table_text(s: str) -> str:
    """Free text for a cell written by paper_tables.latex, which escapes _, & and % itself."""
    return tex_quotes(s.replace("$", r"\$").replace("#", r"\#"))


def question_core(q: str) -> str:
    """The question without its template: the Details part of a CUAD question, the part after the
    document reference of a LegalBench-RAG question."""
    if "Details:" in q:
        return q.split("Details:", 1)[1].strip()
    return q.split(";", 1)[1].strip() if ";" in q else q.strip()


def read_translations(path: Path | None, id_field: str) -> dict[str, dict]:
    if path is None or not Path(path).exists():
        return {}
    return {r[id_field]: r for r in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")}


def translated(translations: dict[str, dict], rid: str, original: str) -> str:
    """The English translation of a selected comment; the Serbian text must match the analysed one."""
    if rid not in translations:
        raise ValueError(f"no translation for the selected comment {rid}")
    if translations[rid]["comment_sr"].strip() != original.strip():
        raise ValueError(f"the translation of {rid} is for another text")
    return translations[rid]["comment_en"].strip()


def read_a4(folder: Path) -> dict | None:
    """Outputs of src.annotation.usability analyze and usability_comments; None if a file is missing."""
    folder = Path(folder)
    paths = {n: folder / f"{n}.csv" for n in A4_FILES} | {n: folder / "comments" / f"{n}.csv" for n in A4_COMMENT_FILES}
    if not all(p.exists() for p in paths.values()) or not (folder / "settings.json").exists():
        return None
    out = {n: pd.read_csv(p) for n, p in paths.items()}
    out["settings"] = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    return out


def a4u_numbers(a4: dict, translations: dict[str, dict]) -> Numbers:
    """Keys a4u-*: the expert's usability ratings (plan A4.3-A4.6), analysis fixed before the ratings."""
    n = Numbers()
    s, ratings = a4["settings"], a4["ratings"]
    if s.get("partial"):
        raise ValueError("the A4 analysis was run on a partial file")
    n.add("a4u-n-sets", str(s["n_sets"]), "A4: sets of passages rated by the expert")
    n.add("a4u-n-queries", str(ratings["query_id"].nunique()), "A4: queries rated")
    n.add("a4u-n-docs", str(ratings[["dataset", "doc_id"]].drop_duplicates().shape[0]), "A4: documents of the rated queries")
    for ds in ("legalbenchrag", "cuad"):
        r = ratings[ratings["dataset"] == ds]
        n.add(f"a4u-{A4_DS[ds]}-n-queries", str(r["query_id"].nunique()), f"A4: queries rated, {ds}")
        n.add(f"a4u-{A4_DS[ds]}-n-docs", str(r["doc_id"].nunique()), f"A4: documents of the rated queries, {ds}")
    n.add("a4u-n-boot", f"{s['n_boot']:,}", "A4: bootstrap draws over documents")
    sample_settings = Path(s.get("key", "")).parent / "settings.json"
    if s.get("key") and sample_settings.exists():  # the drawing of the sets (usability sample)
        drawn = json.loads(sample_settings.read_text(encoding="utf-8"))
        n.add("a4u-n-shared", str(drawn["n_sets_shared_by_systems"]), "A4: sets shown once for several systems (same passages)")
        n.add("a4u-n-otherdoc", str(drawn["n_passages_other_document"]), "A4: passages shown that come from another document")
        n.add("a4u-k", str(drawn.get("design", {}).get("k", 5)), "A4: passages per system and query")
        n.add("a4u-n-passages", str(int(pd.read_csv(s["key"])["n_passages"].sum())), "A4: passages shown over all sets")
    n.add("a4u-n-perm", f"{s['n_perm']:,}", "A4: sign-flip permutations over documents")
    for r in a4["by_system"].to_dict("records"):
        key, what = f"a4u-{A4_DS[r['dataset']]}-{A4_SYS[r['system']]}", f"A4, {r['dataset']}, {r['system']}"
        n.add(f"{key}-mean", f2(r["mean_rating"]), f"{what}: mean rating (1-3)")
        n.add(f"{key}-mean-ci", ci2(r["rating_ci_low"], r["rating_ci_high"]), f"{what}: 95% bootstrap interval over documents")
        for share in ("share_3", "share_1"):
            n.add(f"{key}-{share.replace('_', '')}", pct1(r[share]), f"{what}: share of sets rated {share[-1]}")
            n.add(f"{key}-{share.replace('_', '')}-ci", "[" + ", ".join(f"{100 * v:.1f}" for v in (r[f"{share}_ci_low"], r[f"{share}_ci_high"])) + "]",
                  f"{what}: 95% bootstrap interval (percent)")
        n.add(f"{key}-runique", plain(r["mean_r_unique"]), f"{what}: mean R_unique of the passages shown")
        n.add(f"{key}-punique", plain(r["mean_p_unique"]), f"{what}: mean P_unique of the passages shown")
    comp = a4["comparisons"]
    for r in comp.to_dict("records"):
        key = f"a4u-{A4_DS[r['dataset']]}-{A4_SYS[r['variant']]}-{A4_SYS[r['baseline']]}"
        what = f"A4, {r['dataset']}: {r['variant']} minus {r['baseline']}"
        n.add(f"{key}-diff", d2(r["diff_rating"]), f"{what}, mean rating")
        n.add(f"{key}-ci", ci2(r["ci_low"], r["ci_high"]), f"{what}, 95% bootstrap interval")
        n.add(f"{key}-p", pvalue(r["p_value"]), f"{what}, sign-flip p over documents")
        n.add(f"{key}-pholm", pvalue(r["p_holm"]), f"{what}, Holm over the {r['holm_m']} pairs")
        n.add(f"{key}-nhigher", str(r["n_higher"]), f"{what}: queries rated higher with the variant")
        n.add(f"{key}-nlower", str(r["n_lower"]), f"{what}: queries rated lower with the variant")
        n.add(f"{key}-runique-diff", signed(r["diff_r_unique"]), f"{what}, R_unique of the passages shown")
        n.add(f"{key}-runique-ci", ci(r["r_unique_ci_low"], r["r_unique_ci_high"]), f"{what}, R_unique, 95% bootstrap interval")
    n.add("a4u-n-comparisons", str(len(comp)), "A4: paired comparisons of systems (3 per collection and over both)")
    n.add("a4u-n-sig", str(int(comp["significant"].astype(str).eq("True").sum())), "A4: comparisons significant after Holm")
    n.add("a4u-pholm-min", pvalue(comp["p_holm"].min()), "A4: smallest Holm-adjusted p over the comparisons")
    cor = a4["correlation"]
    for r in cor.to_dict("records"):
        key = f"a4u-{A4_DS[r['dataset']]}-{'rho' if r['metric'] == 'r_unique' else 'rhopu'}-{A4_SCOPE[r['scope']]}"
        what = f"A4, {r['dataset']}: Spearman rho of the rating and {r['metric']}, {r['scope']}"
        n.add(key, f2(r["rho"]), what)
        n.add(f"{key}-ci", ci2(r["ci_low"], r["ci_high"]), f"{what}, 95% bootstrap interval over documents")
        n.add(f"{key}-n", str(r["n"]), f"{what}: pairs")
    per_sys = cor[(cor["metric"] == "r_unique") & cor["scope"].str.startswith("system")]
    n.add("a4u-rho-sys-min", f2(per_sys["rho"].min()), "A4: smallest within-system Spearman rho with R_unique (per collection)")
    n.add("a4u-rho-sys-max", f2(per_sys["rho"].max()), "A4: largest within-system Spearman rho with R_unique (per collection)")
    n.add("a4u-rho-cilow-min", f2(cor[cor["metric"] == "r_unique"]["ci_low"].min()),
          "A4: lowest lower interval bound of any Spearman rho with R_unique")
    for r in a4["by_rating"].to_dict("records"):
        key, what = f"a4u-{A4_DS[r['dataset']]}-r{r['rating']}", f"A4, {r['dataset']}, rating {r['rating']}"
        n.add(f"{key}-n", str(r["n"]), f"{what}: (query, system) pairs")
        n.add(f"{key}-runique", plain(r["mean_r_unique"]), f"{what}: mean R_unique")
        n.add(f"{key}-zero", pct1(r["share_r_unique_zero"]), f"{what}: share with R_unique = 0")
    total = int(a4["by_rating"].query("dataset == 'all'")["n"].sum())
    for r in a4["by_rating"].query("dataset == 'all'").to_dict("records"):
        n.add(f"a4u-all-r{r['rating']}-share", pct1(r["n"] / total), f"A4: share of all ratings that are {r['rating']}")
    tc = a4["theme_counts"]
    tc_all = tc[tc["dataset"] == "all"]
    n.add("a4u-n-comments", str(int(tc_all.groupby("rating")["n_comments"].first().sum())), "A4: rated sets with a comment")
    for rating, g in tc_all.groupby("rating"):
        n.add(f"a4u-r{rating}-ncomments", str(int(g["n_comments"].iloc[0])), f"A4: sets rated {rating} with a comment")
        n.add(f"a4u-r{rating}-nsets", str(int(g["n_sets"].iloc[0])), f"A4: sets rated {rating}")
        for t in g.to_dict("records"):
            if t["n_comments"]:
                n.add(f"a4u-r{rating}-{slug(t['theme'])}", str(t["count"]), f"A4: comments of sets rated {rating} with theme {t['theme']}")
                n.add(f"a4u-r{rating}-{slug(t['theme'])}-share", pct1(t["count"] / t["n_comments"]),
                      f"A4: share of the comments of sets rated {rating} with theme {t['theme']}")
    for r in a4["full_coverage"].to_dict("records"):
        key = f"a4u-{A4_DS[r['dataset']]}-full"
        n.add(f"{key}-n", str(r["n_full"]), f"A4, {r['dataset']}: sets whose passages hold every gold character (R_unique = 1)")
        for k in (1, 2, 3):
            n.add(f"{key}-r{k}", str(r[f"rating_{k}"]), f"A4, {r['dataset']}: of these, rated {k}")
    for i, r in enumerate(a4["selection"].to_dict("records"), 1):
        key, what = f"a4u-quote-{i}", f"A4.6 quoted comment {i} (rule: {r['rule']})"
        n.add(key, tex_text(translated(translations, r["rating_id"], r["comment"])), f"{what}, translated from Serbian")
        n.add(f"{key}-rating", str(r["rating"]), f"{what}: rating")
        n.add(f"{key}-runique", plain(r["r_unique"]), f"{what}: R_unique of the set")
        n.add(f"{key}-ds", A4_DS_NAMES[r["dataset"]], f"{what}: collection")
        n.add(f"{key}-system", A4_SYS_NAMES[r["systems"].split(";")[0]], f"{what}: system")
        n.add(f"{key}-theme", A4_THEMES[r["theme"]], f"{what}: theme")
        n.add(f"{key}-nsame", str(r["n_sets_same_text"]), f"{what}: sets of the same rating with the same comment")
        n.add(f"{key}-question", tex_text(question_core(str(r.get("question", "")))), f"{what}: the question without its template")
    return n


def a4u_table(a4: dict) -> pd.DataFrame:
    """results_a4_usability: per collection and system the mean rating, the shares of 3 and 1, the mean
    R_unique of the passages shown and Spearman's rho of rating and R_unique within the system."""
    cor = a4["correlation"].set_index(["dataset", "scope", "metric"])
    rows = []
    for r in a4["by_system"].to_dict("records"):
        c = cor.loc[(r["dataset"], f"system {r['system']}", "r_unique")]
        rows.append({"collection": A4_DS_NAMES[r["dataset"]].replace("both", "Both"), "system": A4_SYS_NAMES[r["system"]],
                     "n": int(r["n_queries"]), "mean rating": f2(r["mean_rating"]),
                     "95% interval": ci2(r["rating_ci_low"], r["rating_ci_high"]),
                     "rated 3 (%)": f"{100 * r['share_3']:.1f}", "rated 1 (%)": f"{100 * r['share_1']:.1f}",
                     "$\\Runique$": plain(r["mean_r_unique"]), "$\\rho$": f2(c["rho"]), "$\\rho$ interval": ci2(c["ci_low"], c["ci_high"])})
    return pd.DataFrame(rows)


def a4u_correlation_table(a4: dict) -> pd.DataFrame:
    """appendix_a4_correlation: Spearman's rho of the rating with R_unique and P_unique per scope."""
    cor = a4["correlation"]
    rows = []
    for (dataset, scope), g in cor.groupby(["dataset", "scope"], sort=False):
        g = g.set_index("metric")
        row = {"collection": A4_DS_NAMES[dataset].replace("both", "Both"), "pairs": A4_SCOPE_NAMES[A4_SCOPE[scope]],
               "n": int(g.loc["r_unique", "n"])}
        for metric, label in (("r_unique", "$\\Runique$"), ("p_unique", "$P^{\\mathrm{unique}}$")):
            row[f"$\\rho$, {label}"] = f2(g.loc[metric, "rho"])
            row[f"{label} interval"] = ci2(g.loc[metric, "ci_low"], g.loc[metric, "ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


def a4u_comparison_table(a4: dict) -> pd.DataFrame:
    """appendix_a4_comparisons: paired differences of the mean rating and of R_unique between systems."""
    rows = []
    for r in a4["comparisons"].to_dict("records"):
        rows.append({"collection": A4_DS_NAMES[r["dataset"]].replace("both", "Both"),
                     "comparison": f"{A4_SYS_NAMES[r['variant']]} $-$ {A4_SYS_NAMES[r['baseline']]}",
                     "higher": int(r["n_higher"]), "lower": int(r["n_lower"]), "rating": d2(r["diff_rating"]),
                     "95% interval": ci2(r["ci_low"], r["ci_high"]), "p (Holm)": f"{r['p_holm']:.3f}",
                     "$\\Runique$": signed(r["diff_r_unique"]), "$\\Runique$ interval": ci(r["r_unique_ci_low"], r["r_unique_ci_high"])})
    return pd.DataFrame(rows)


def a4u_theme_table(a4: dict) -> pd.DataFrame:
    """appendix_a4_themes: themes of the comments by rating (both collections)."""
    tc = a4["theme_counts"]
    tc = tc[(tc["dataset"] == "all") & (tc["n_comments"] > 0)]
    rows = []
    for theme, label in A4_THEMES.items():
        row = {"theme": label}
        for rating, g in tc.groupby("rating"):
            row[f"rating {rating}"] = int(g.set_index("theme").loc[theme, "count"])
        rows.append(row)
    total = {"theme": "comments"}
    for rating, g in tc.groupby("rating"):
        total[f"rating {rating}"] = int(g["n_comments"].iloc[0])
    return pd.DataFrame(rows + [total])


def a4u_comment_table(a4: dict, translations: dict[str, dict]) -> pd.DataFrame:
    """results_a4_comments: the comments chosen by the fixed rule, translated."""
    rows = []
    for r in a4["selection"].to_dict("records"):
        rows.append({"rule": r["rule"].replace("R_unique", "$\\Runique$"),
                     "question (collection)": f"{table_text(question_core(str(r['question'])))} ({A4_DS_NAMES[r['dataset']]})",
                     "set": f"{A4_SYS_NAMES[r['systems'].split(';')[0]]}, $\\Runique$ = {r['r_unique']:.2f}, rating {r['rating']}",
                     "comment (translated)": table_text(translated(translations, r["rating_id"], r["comment"]))})
    return pd.DataFrame(rows)


def read_o11m(folder: Path) -> dict[str, pd.DataFrame] | None:
    """Outputs of src.eval.error_labels; None if a file is missing."""
    folder = Path(folder)
    if not all((folder / f"{n}.csv").exists() for n in O11M_FILES):
        return None
    return {n: pd.read_csv(folder / f"{n}.csv", keep_default_na=False) for n in O11M_FILES}


def o11m_numbers(m: dict[str, pd.DataFrame], translations: dict[str, dict]) -> Numbers:
    """Keys o11m-*: manual cause labels of the 80 sampled errors (O11.2, O11.4) and their agreement with
    the rule-based indicators. Descriptive: counts and shares, no intervals or tests."""
    n = Numbers()
    causes = m["causes"]
    for kind, (ks, kname) in O11M_KINDS.items():
        for r in causes[causes["kind"] == kind].to_dict("records"):
            cs = O11M_CAUSES[r["cause"]][0]
            if r["group"] == "all":
                part = "all"
            elif r["group"] == "dataset":
                part = DS_SLUG[r["value"]]
            elif r["group"] == "chunking":
                part = CHUNK_SLUG[r["value"]]
            else:
                continue
            key, what = f"o11m-{ks}-{part}", f"O11 manual labels, {kname} sample, {r['group']} {r['value']}"
            n.add(f"{key}-n", str(r["n"]), f"{what}: cases")
            n.add(f"{key}-{cs}", str(r["count"]), f"{what}: cases labelled {r['cause']}")
            n.add(f"{key}-{cs}-share", pct1(float(r["share"])), f"{what}: share labelled {r['cause']}")
    labels = m["labels"]
    n.add("o11m-n", str(len(labels)), "O11 manual labels: cases labelled")
    both = labels[labels["cause"] != "other"]["cause"].value_counts()
    for cause, count in both.items():
        n.add(f"o11m-both-{O11M_CAUSES[cause][0]}", str(count), f"O11 manual labels: cases labelled {cause} in both samples")
    for r in m["agreement"].to_dict("records"):
        if r["dataset"] != "all":
            continue
        key = f"o11m-{O11M_KINDS[r['kind']][0]}-{O11M_CAUSES[r['cause']][0]}"
        what = f"O11, {O11M_KINDS[r['kind']][1]} sample, {r['cause']}"
        if r["measure"] == "binary indicator":
            n_label, n_other = int(r["n_label"]), int(r["n"]) - int(r["n_label"])
            n.add(f"{key}-ind-label", str(r["fires_label"]), f"{what}: labelled cases where the indicator fires")
            n.add(f"{key}-ind-nlabel", str(n_label), f"{what}: labelled cases")
            n.add(f"{key}-ind-other", str(r["fires_other"]), f"{what}: other cases where the indicator fires")
            n.add(f"{key}-ind-nother", str(n_other), f"{what}: other cases")
            if n_label:
                n.add(f"{key}-ind-label-share", pct1(float(r["share_fires_label"])), f"{what}: share of labelled cases where it fires")
            if n_other:
                n.add(f"{key}-ind-other-share", pct1(float(r["share_fires_other"])), f"{what}: share of other cases where it fires")
            n.add(f"{key}-agree", pct1(float(r["agreement"])), f"{what}: agreement of indicator and label (binary)")
            if r["kappa"] != "" and n_label:
                n.add(f"{key}-kappa", f2(float(r["kappa"])), f"{what}: Cohen's kappa of indicator and label")
        else:
            field = "gen" if r["cause"] == "general_answer" else "qcov"
            if r["mean_label"] != "":
                n.add(f"{key}-{field}-label", plain(float(r["mean_label"])), f"{what}: mean {r['measure']} of labelled cases")
            if r["mean_other"] != "":
                n.add(f"{key}-{field}-other", plain(float(r["mean_other"])), f"{what}: mean {r['measure']} of other cases")
    for r in m["flags"].to_dict("records"):
        key = f"o11m-{O11M_KINDS[r['kind']][0]}" + ("" if r["cause"] == "all" else f"-{O11M_CAUSES[r['cause']][0]}")
        what = f"O11, {O11M_KINDS[r['kind']][1]} sample, {r['cause']}: comments (keyword rule)"
        n.add(f"{key}-goldq", str(r["gold_questioned"]), f"{what} that mention or question the gold annotation")
        n.add(f"{key}-novis", str(r["no_visible_cause"]), f"{what} that see no cause in the text")
        n.add(f"{key}-either", str(r["either"]), f"{what} with either remark")
    for r in m["examples"].to_dict("records"):
        key, what = f"o11m-ex-{r['rank']}", f"O11.4 example {r['rank']} (rule: shortest text of the cause, indicator agrees)"
        n.add(f"{key}-cause", O11M_CAUSES[r["cause"]][1], f"{what}: cause")
        n.add(f"{key}-kind", O11M_KINDS[r["kind"]][1], f"{what}: sample")
        n.add(f"{key}-ds", DATASET_NAMES[r["dataset"]], f"{what}: collection")
        n.add(f"{key}-pos", f"{100 * float(r['position']):.0f}\\%", f"{what}: relative position in the document")
        n.add(f"{key}-len", str(r["length"]), f"{what}: characters")
        n.add(f"{key}-comment", tex_text(translated(translations, r["sample_id"], r["comment"])), f"{what}: comment, translated")
        if r["kind"] == "demoted":
            n.add(f"{key}-ranks", f"{r['first_rank']} $\\rightarrow$ {r['rerank_rank']}", f"{what}: rank before and after reranking")
    return n


def o11m_table(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """results_error_manual: causes per sample and collection, count (percent)."""
    c = m["causes"]
    rows = []
    for cause, (_, name) in O11M_CAUSES.items():
        row = {"cause": name}
        for kind, (_, kname) in O11M_KINDS.items():
            for group, value, label in (("dataset", "legalbenchrag", "LBR"), ("dataset", "cuad", "CUAD"), ("all", "all", "all")):
                r = c[(c["kind"] == kind) & (c["group"] == group) & (c["value"] == value) & (c["cause"] == cause)].iloc[0]
                row[f"{kname}, {label}"] = f"{r['count']} ({int(100 * float(r['share']) + 0.5)})"  # half up
        rows.append(row)
    total = {"cause": "cases"}
    for kind, (_, kname) in O11M_KINDS.items():
        for group, value, label in (("dataset", "legalbenchrag", "LBR"), ("dataset", "cuad", "CUAD"), ("all", "all", "all")):
            total[f"{kname}, {label}"] = str(c[(c["kind"] == kind) & (c["group"] == group) & (c["value"] == value)].iloc[0]["n"])
    return pd.DataFrame(rows + [total])


def o11m_agreement_table(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """appendix_error_manual: how often each indicator fires for the cases labelled with its cause and for
    the others, with Cohen's kappa; the mean of the continuous indicators per group."""
    rows = []
    for r in m["agreement"].to_dict("records"):
        if r["dataset"] != "all":
            continue
        n_label, n_other = int(r["n_label"]), int(r["n"]) - int(r["n_label"])
        base = {"sample": O11M_KINDS[r["kind"]][1], "label": O11M_CAUSES[r["cause"]][1]}
        if r["measure"] == "binary indicator":
            rows.append({**base, "indicator": O11M_INDICATOR_NAMES[(r["kind"], r["cause"])],
                         "labelled cases": f"{r['fires_label']}/{n_label}", "other cases": f"{r['fires_other']}/{n_other}",
                         "kappa": f2(float(r["kappa"])) if r["kappa"] != "" and n_label else "--"})
        else:
            name = {"entrant_generality": "generality of the entrants (mean)", "generality_top5": "generality of the top 5 (mean)",
                    "query_coverage": "question words in the text (mean)"}[r["measure"]]
            rows.append({**base, "indicator": name,
                         "labelled cases": plain(float(r["mean_label"])) if r["mean_label"] != "" else "--",
                         "other cases": plain(float(r["mean_other"])) if r["mean_other"] != "" else "--", "kappa": "--"})
    return pd.DataFrame(rows)


def inner_quotes(text: str) -> str:
    """Contract text for a cell that is itself in double quotes: whitespace collapsed, inner "x" as `x'."""
    return table_text(re.sub(r'"([^"]*)"', r"`\1'", " ".join(str(text).split())))


def o11m_examples_table(m: dict[str, pd.DataFrame], translations: dict[str, dict]) -> pd.DataFrame:
    """results_error_examples: the examples chosen by the fixed rule (O11.4)."""
    rows = []
    for r in m["examples"].to_dict("records"):
        where = f"{DATASET_NAMES[r['dataset']]}, {100 * float(r['position']):.0f}% into the document"
        if r["kind"] == "demoted":
            where += f"; {CHUNKING_NAMES[r['chunking']]}, {RETRIEVER_NAMES[r['retriever']]}, rank {r['first_rank']} $\\rightarrow$ {r['rerank_rank']}"
        rows.append({"cause (sample)": f"{O11M_CAUSES[r['cause']][1]} ({O11M_KINDS[r['kind']][1]})",
                     "question": table_text(question_core(str(r["question"]))),
                     "text (where)": f"``{inner_quotes(r['text'])}'' ({where})",
                     "annotator's comment (translated)": table_text(translated(translations, r["sample_id"], r["comment"]))})
    return pd.DataFrame(rows)



# --- O8.3: manual check of the parser's boundaries (src.chunking.boundary_review) ------------------

O83_FILES = ("summary", "parser_kinds", "missed_kinds")
O83_SLUG = {"cuad": "cuad", "legalbenchrag_contractnli": "contractnli", "legalbenchrag_cuad": "lbrcuad",
            "legalbenchrag_maud": "maud", "legalbenchrag_privacy_qa": "privacyqa", "all": "all"}
O83_ORDER = ("legalbenchrag_contractnli", "legalbenchrag_cuad", "legalbenchrag_maud", "legalbenchrag_privacy_qa",
             "cuad", "all")
O83_NAMES = {**{k: SOURCE_NAMES[v] for k, v in O83_SLUG.items() if v in SOURCE_NAMES}, "all": "All"}
O83_MISSED_KINDS = {"enumerated": "enum", "definition": "def", "numbered": "num", "recital": "recital",
                    "heading": "heading", "article_exhibit": "article", "other": "other"}
O83_CONTEXTS = {"inside_sentence": "inside", "after_colon_semicolon": "colon", "after_sentence": "sentence",
                "line_start": "line", "document_start": "docstart"}


def read_o83(folder: Path) -> dict[str, pd.DataFrame] | None:
    """Outputs of src.chunking.boundary_review score --csv-dir; None if a file is missing."""
    folder = Path(folder)
    if not all((folder / f"{n}.csv").exists() for n in O83_FILES):
        return None
    return {n: pd.read_csv(folder / f"{n}.csv") for n in O83_FILES}


def o83_numbers(m: dict[str, pd.DataFrame]) -> Numbers:
    """Keys o83-*: precision (kept / detected) and recall (kept / (kept + missing)) of the parser's
    boundaries against one reviewer, 95% bootstrap intervals over documents (within sub-collection)."""
    n = Numbers()
    for r in m["summary"].to_dict("records"):
        s, what = O83_SLUG[r["source"]], f"O8.3 boundary check, {O83_NAMES[r['source']]}"
        if s == "all":
            n.add("o83-n-docs", str(int(r["n_docs"])), "O8.3 boundary check: documents reviewed")
        for field in ("precision", "recall"):
            n.add(f"o83-{field}-{s}" if s == "all" else f"o83-{s}-{field}", f"{r[field]:.3f}",
                  f"{what}: boundary {field}")
            n.add(f"o83-{field}-{s}-ci" if s == "all" else f"o83-{s}-{field}-ci",
                  f"[{r[field + '_lo']:.3f}, {r[field + '_hi']:.3f}]",
                  f"{what}: 95% bootstrap interval of the boundary {field} over documents")
        for field in ("n_docs", "n_detected", "n_kept", "n_deleted", "n_missing", "n_missing_at_document_start"):
            n.add(f"o83-{s}-{field[2:].replace('_', '-')}-n", f"{int(r[field]):,}", f"{what}: {field[2:].replace('_', ' ')}")
        if r["n_detected"]:
            n.add(f"o83-{s}-deleted-share", pct1(r["n_deleted"] / r["n_detected"]),
                  f"{what}: share of the parser's boundaries deleted by the reviewer")
    for r in m["parser_kinds"].to_dict("records"):
        s, what = O83_SLUG[r["source"]], f"O8.3, {O83_NAMES[r['source']]}, parser boundaries of kind {r['kind']}"
        n.add(f"o83-{s}-kind-{r['kind']}-n", f"{int(r['n_detected']):,}", f"{what}: detected")
        n.add(f"o83-{s}-kind-{r['kind']}-deleted", f"{int(r['n_deleted']):,}", f"{what}: deleted")
        n.add(f"o83-{s}-kind-{r['kind']}-precision", f"{r['precision']:.3f}", f"{what}: precision")
    deleted = m["parser_kinds"].groupby("source")["n_deleted"].sum()
    for (src, kind), d in m["parser_kinds"].groupby(["source", "kind"])["n_deleted"].sum().items():
        if deleted[src]:
            n.add(f"o83-{O83_SLUG[src]}-kind-{kind}-deleted-share", pct1(d / deleted[src]),
                  f"O8.3, {O83_NAMES[src]}: share of the deleted boundaries that are of kind {kind}")
    missed = m["missed_kinds"]
    for col, names in (("kind", O83_MISSED_KINDS), ("context", O83_CONTEXTS)):
        for (src, value), share in missed.groupby(["source", col])["share_of_missing"].sum().items():
            n.add(f"o83-{O83_SLUG[src]}-missed-{names[value]}-share", pct1(share),
                  f"O8.3, {O83_NAMES[src]}: share of the missed boundaries with {col} {value} (rule on the text)")
    enum = missed[missed["kind"] == "enumerated"]
    within = enum[enum["context"].isin(["inside_sentence", "after_colon_semicolon"])]
    for src, share in within.groupby("source")["share_of_missing"].sum().items():
        n.add(f"o83-{O83_SLUG[src]}-missed-enum-inline-share", pct1(share),
              f"O8.3, {O83_NAMES[src]}: share of the missed boundaries that are enumeration items inside a sentence "
              "or after a colon or semicolon")
    return n


def o83_table(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """appendix_o83_boundaries: per sub-collection documents, boundaries, precision and recall with intervals,
    and the share of missed boundaries that are enumeration items."""
    summary = m["summary"].set_index("source")
    missed = m["missed_kinds"]
    enum = missed[missed["kind"] == "enumerated"].groupby("source")["share_of_missing"].sum()
    rows = []
    for src in O83_ORDER:
        r = summary.loc[src]
        rows.append({
            "source": O83_NAMES[src],
            "docs": f"{int(r['n_docs'])}",
            "parser": f"{int(r['n_detected']):,}",
            "deleted": f"{int(r['n_deleted']):,}",
            "missed": f"{int(r['n_missing']):,}",
            "precision": f"{r['precision']:.3f}",
            "precision CI": f"[{r['precision_lo']:.3f}, {r['precision_hi']:.3f}]",
            "recall": f"{r['recall']:.3f}",
            "recall CI": f"[{r['recall_lo']:.3f}, {r['recall_hi']:.3f}]",
            "missed enum.": f"{100 * enum.get(src, 0.0):.0f}",
        })
    return pd.DataFrame(rows)



# --- A3.4: manual check of the definition extraction (src.annotation.definitions_check score) -------

A3DC_FILES = ("overall", "per_contract", "missed")
A3DC_GROUPS = {"all": ("all", "All extracted"), "means": ("means", "\\emph{``X'' means} and similar"),
               "paren": ("paren", "parenthetical \\emph{(the ``X'')}"),
               "added_by_expansion": ("added", "added by the final run"),
               "in_preamble": ("inpreamble", "in the preamble (excluded)"),
               "stoplist": ("stoplist", "on the stop-list (excluded)")}
A3DC_MISSED_KINDS = ("unquoted", "lowercase", "quoted")


def read_a3dc(folder: Path) -> dict[str, pd.DataFrame] | None:
    """Outputs of src.annotation.definitions_check score; None if a file is missing."""
    folder = Path(folder)
    if not all((folder / f"{n}.csv").exists() for n in A3DC_FILES):
        return None
    return {n: pd.read_csv(folder / f"{n}.csv", dtype={"ugovor": str, "number": str}) for n in A3DC_FILES}


def a3dc_missed_kind(term: str, text: str) -> str:
    """Rule on the reviewer's quoted start of a missed definition: 'unquoted' if the term is not in quotation
    marks there, 'lowercase' if it is quoted but starts with a lower-case letter (the extraction requires a
    capital), 'quoted' otherwise (a capitalised quoted term in a wording the patterns do not cover)."""
    q = "[\"'\u201c\u201d\u2018\u2019]"
    if not re.search(q + re.escape(str(term)) + q, str(text)):
        return "unquoted"
    return "lowercase" if str(term)[:1].islower() else "quoted"


def a3dc_numbers(m: dict[str, pd.DataFrame]) -> Numbers:
    """Keys a3dc-*: precision of the extracted definitions ('partly' counts as wrong), recall
    (correct / (correct + missed)) and the preamble boundary, judged by one reviewer on 20 contracts."""
    n = Numbers()
    o = m["overall"].set_index(["measure", "subset"])
    what = "A3.4 definition check"
    for g, (slug, name) in A3DC_GROUPS.items():
        if ("precision", g) not in o.index:
            continue
        r = o.loc[("precision", g)]
        n.add(f"a3dc-{slug}-n", f"{int(r['denominator']):,}", f"{what}, {name}: extracted definitions judged")
        n.add(f"a3dc-{slug}-correct-n", f"{int(r['numerator']):,}", f"{what}, {name}: judged correct")
        n.add(f"a3dc-{slug}-precision", f"{r['value']:.3f}", f"{what}, {name}: precision (partly = wrong)")
        n.add(f"a3dc-{slug}-precision-ci", f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
              f"{what}, {name}: 95% bootstrap interval of the precision over contracts")
        if ("share_delimicno", g) in o.index:
            n.add(f"a3dc-{slug}-partly-n", f"{int(o.loc[('share_delimicno', g)]['numerator']):,}",
                  f"{what}, {name}: judged partly correct")
    pc = m["per_contract"]
    n.add("a3dc-n-contracts", str(len(pc)), f"{what}: contracts reviewed")
    n.add("a3dc-wrong-n", f"{int(pc['n_ne'].sum()):,}", f"{what}: extracted definitions judged wrong")
    n.add("a3dc-n-contracts-nodefs", str(int((pc["n_extracted"] == 0).sum())),
          f"{what}: contracts with no extracted definition")
    n.add("a3dc-perdoc-min", str(int(pc["n_extracted"].min())), f"{what}: fewest extracted definitions per contract")
    n.add("a3dc-perdoc-max", str(int(pc["n_extracted"].max())), f"{what}: most extracted definitions per contract")
    r = o.loc[("recall", "all")]
    n.add("a3dc-recall", f"{r['value']:.3f}", f"{what}: recall, correct / (correct + missed)")
    n.add("a3dc-recall-ci", f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
          f"{what}: 95% bootstrap interval of the recall over contracts")
    missed = m["missed"]
    n.add("a3dc-missed-n", f"{len(missed):,}", f"{what}: definitions the reviewer added as missed")
    n.add("a3dc-missed-contracts-n", str(missed["number"].nunique()), f"{what}: contracts with a missed definition")
    top = missed["number"].value_counts()
    n.add("a3dc-missed-top-n", str(int(top.iloc[0])), f"{what}: missed definitions in the contract with the most")
    n.add("a3dc-missed-top-share", pct1(top.iloc[0] / len(missed)),
          f"{what}: share of the missed definitions in the contract with the most")
    kinds = pd.Series([a3dc_missed_kind(t, x) for t, x in zip(missed["term"], missed["start_text"])])
    for k in A3DC_MISSED_KINDS:
        c = int((kinds == k).sum())
        n.add(f"a3dc-missed-{k}-n", str(c), f"{what}: missed definitions of kind {k} (rule on the quoted start)")
        n.add(f"a3dc-missed-{k}-share", pct1(c / len(missed)) if len(missed) else "--",
              f"{what}: share of the missed definitions of kind {k}")
    r = o.loc[("preamble_correct", "all")]
    n.add("a3dc-preamble-correct-n", str(int(r["numerator"])), f"{what}: contracts whose preamble boundary is correct")
    n.add("a3dc-preamble-wrong-n", str(int(r["denominator"] - r["numerator"])),
          f"{what}: contracts whose preamble boundary is wrong")
    wrong = pc[pc["preamble_correct"] == 0]
    shift = pd.to_numeric(wrong["preamble_shift"], errors="coerce")
    n.add("a3dc-preamble-toolong-n", str(int((shift < 0).sum())),
          f"{what}: wrong preamble boundaries that lie after the true one (preamble too long)")
    if shift.notna().any():
        n.add("a3dc-preamble-shift-min", f"{int(-shift.max()):,}", f"{what}: smallest excess of a too-long preamble (characters)")
        n.add("a3dc-preamble-shift-max", f"{int(-shift.min()):,}", f"{what}: largest excess of a too-long preamble (characters)")
    n.add("a3dc-preamble-status-changes", str(int(pd.to_numeric(wrong["preamble_status_changes"], errors="coerce").fillna(0).sum())),
          f"{what}: extracted definitions that would change side of the preamble boundary at the true boundary")
    return n


def a3dc_table(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """appendix_a3_defcheck: per extraction group definitions judged, correct, partly, wrong and precision
    with its 95% interval over contracts (the recall is in the text, keys a3dc-recall*)."""
    o = m["overall"].set_index(["measure", "subset"])
    rows = []
    for g, (_, name) in A3DC_GROUPS.items():
        if ("precision", g) not in o.index:
            continue
        p = o.loc[("precision", g)]
        partly = int(o.loc[("share_delimicno", g)]["numerator"]) if ("share_delimicno", g) in o.index else 0
        rows.append({"definitions": name, "judged": f"{int(p['denominator']):,}", "correct": f"{int(p['numerator']):,}",
                     "partly": str(partly), "wrong": str(int(p["denominator"] - p["numerator"] - partly)),
                     "precision": f"{p['value']:.3f}", "CI": f"[{p['ci_low']:.3f}, {p['ci_high']:.3f}]"})
    return pd.DataFrame(rows)

# --- O11: query-template ablation on LegalBench-RAG -------------------------------

# Rerank states of runs/o11-lbr-template-ablation-* and the three comparisons (slug -> baseline, variant, label).
O11TMPL_STATES = {"none": "none", "msmarco": "orig", "msmarco_core": "core"}
O11TMPL_COMPARISONS = {
    "orig": ("none", "msmarco", "rerank with the original question - first stage"),
    "core": ("none", "msmarco_core", "rerank without the document reference - first stage"),
    "gain": ("msmarco", "msmarco_core", "rerank without the document reference - rerank with it"),
}
# template_ablation.py families (per source) -> comparison slugs above
O11TMPL_FAMILIES = {"orig-none": "orig", "rewrite-none": "core", "rewrite-orig": "gain"}
O11TMPL_SCOPES = {"doc": "document scope", "corpus": "corpus scope"}
O11TMPL_SOURCES = {"all": "All", **{s: SOURCE_NAMES[s] for s in SUBSET_SLUG.values()}}
O11TMPL_COLUMNS = {"orig": "orig.", "core": "w/o ref.", "gain": "diff."}


def read_o11tmpl(folder: Path, budget: int = BUDGET) -> pd.DataFrame | None:
    """One row per (source, chunking, retriever, comparison) at B = budget, R_unique: the
    whole collection ('all') from rerank_compare's stats_comparisons.csv, the sources from
    template_ablation's template_comparisons.csv; with the levels of both states compared."""
    t = folder / "tables"
    files = [t / f for f in ("stats_comparisons.csv", "summary.csv", "template_comparisons.csv", "template_levels.csv")]
    if not all(f.exists() for f in files):
        return None
    comp, summ, src, lev = (pd.read_csv(f) for f in files)
    comp = comp[(comp["cut"] == "chars") & (comp["depth"] == budget) & (comp["metric"] == "recall_unique")]
    summ = summ[(summ["cut"] == "chars") & (summ["depth"] == budget)]
    parts = []
    for key, (base, var, _) in O11TMPL_COMPARISONS.items():
        rows = comp[(comp["baseline"] == base) & (comp["variant"] == var)].copy()
        rows["comparison"], rows["source"] = key, "all"
        parts.append(rows)
    src = src.copy()
    src["comparison"] = src["family"].map(O11TMPL_FAMILIES)
    src["source"] = src["source"].map(SUBSET_SLUG)
    parts.append(src)
    cols = ["source", "chunking", "retriever", "comparison", "baseline", "variant", "n_queries", "n_docs",
            "mean_diff", "ci_low", "ci_high", "p_holm", "holm_m", "significant"]
    out = pd.concat([p[cols] for p in parts], ignore_index=True)
    if out["comparison"].isna().any() or out["source"].isna().any():
        raise ValueError(f"{folder}: unknown family or source in template_comparisons.csv")
    out["significant"] = as_bool(out["significant"])
    levels = pd.concat([summ.assign(source="all")[["source", "chunking", "retriever", "rerank", "recall_unique"]],
                        lev.assign(source=lev["source"].map(SUBSET_SLUG))[["source", "chunking", "retriever", "rerank",
                                                                            "recall_unique"]]])
    lv = levels.set_index(["source", "chunking", "retriever", "rerank"])["recall_unique"]
    for side in ("baseline", "variant"):
        out[f"{side}_ru"] = [float(lv.loc[(s, c, r, b)]) for s, c, r, b in
                             zip(out["source"], out["chunking"], out["retriever"], out[side])]
    gap = float((out["variant_ru"] - out["baseline_ru"] - out["mean_diff"]).abs().max())
    if gap > 1e-9:
        raise ValueError(f"{folder}: mean differences do not match the levels (max |diff| {gap:.2e})")
    return out


def o11tmpl_numbers(by_scope: dict[str, pd.DataFrame], budget: int = BUDGET) -> Numbers:
    n = Numbers()
    for scope, rows in by_scope.items():
        sc = O11TMPL_SCOPES[scope]
        p = f"o11tmpl-{scope}"
        allq = rows[rows["source"] == "all"]
        n.add(f"{p}-nqueries", f"{int(allq['n_queries'].iloc[0]):,}", f"O11 template ablation ({sc}): LegalBench-RAG queries")
        n.add(f"{p}-ndocs", str(int(allq["n_docs"].iloc[0])), f"O11 template ablation ({sc}): documents")
        for row in rows.to_dict("records"):
            key = f"{p}-{row['source']}-{CHUNK_SLUG[row['chunking']]}-{RETR_SLUG[row['retriever']]}-{row['comparison']}"
            what = O11TMPL_COMPARISONS[row["comparison"]][2]
            n.add(f"{key}-diff", signed(row["mean_diff"]), f"O11 template ({sc}, {row['source']}): {what}, R_unique B={budget}")
            n.add(f"{key}-ci", ci(row["ci_low"], row["ci_high"]), f"O11 template ({sc}, {row['source']}): {what}, 95% doc bootstrap CI")
            if row["source"] == "all":
                for side in ("baseline", "variant"):
                    state = O11TMPL_STATES[row[side]]
                    lkey = f"{p}-{CHUNK_SLUG[row['chunking']]}-{RETR_SLUG[row['retriever']]}-{state}-ru"
                    n.add(lkey, plain(row[f"{side}_ru"]), f"O11 template ({sc}): R_unique at B={budget}, rerank state {row[side]}")
        groups = {"all": rows[rows["source"] == "all"], "src": rows[rows["source"] != "all"],
                  **{s: rows[rows["source"] == s] for s in O11TMPL_SOURCES if s != "all"}}
        for gname, g in groups.items():
            for cmp_, rs in g.groupby("comparison"):
                what = O11TMPL_COMPARISONS[cmp_][2]
                where = "whole collection" if gname == "all" else ("4 sources x 10 settings" if gname == "src" else gname)
                k = f"{p}-{gname}-{cmp_}"
                sig = rs["significant"]
                n.add(f"{k}-min", signed(rs["mean_diff"].min()), f"O11 template ({sc}, {where}): smallest '{what}'")
                n.add(f"{k}-max", signed(rs["mean_diff"].max()), f"O11 template ({sc}, {where}): largest '{what}'")
                n.add(f"{k}-n", str(len(rs)), f"O11 template ({sc}, {where}): settings")
                n.add(f"{k}-npos", str(int((rs["mean_diff"] > 0).sum())), f"O11 template ({sc}, {where}): settings with '{what}' > 0")
                n.add(f"{k}-nneg", str(int((rs["mean_diff"] < 0).sum())), f"O11 template ({sc}, {where}): settings with '{what}' < 0")
                n.add(f"{k}-nsigpos", str(int((sig & (rs["mean_diff"] > 0)).sum())),
                      f"O11 template ({sc}, {where}): '{what}' significantly positive (Holm)")
                n.add(f"{k}-nsigneg", str(int((sig & (rs["mean_diff"] < 0)).sum())),
                      f"O11 template ({sc}, {where}): '{what}' significantly negative (Holm)")
                if gname not in ("all", "src"):
                    continue
                for r, rr in rs.groupby("retriever"):  # per first stage over splitters (and sources)
                    kr = f"{p}-{gname}-{RETR_SLUG[r]}-{cmp_}"
                    n.add(f"{kr}-min", signed(rr["mean_diff"].min()), f"O11 template ({sc}, {where}, {r}): smallest '{what}'")
                    n.add(f"{kr}-max", signed(rr["mean_diff"].max()), f"O11 template ({sc}, {where}, {r}): largest '{what}'")
                    n.add(f"{kr}-nsigpos", str(int((rr["significant"] & (rr["mean_diff"] > 0)).sum())),
                          f"O11 template ({sc}, {where}, {r}): '{what}' significantly positive")
                    n.add(f"{kr}-nsigneg", str(int((rr["significant"] & (rr["mean_diff"] < 0)).sum())),
                          f"O11 template ({sc}, {where}, {r}): '{what}' significantly negative")
                    n.add(f"{kr}-n", str(len(rr)), f"O11 template ({sc}, {where}, {r}): settings")
        # best configuration per rerank state, whole collection
        lv = pd.concat([allq[["chunking", "retriever", "baseline", "baseline_ru"]].set_axis(["chunking", "retriever", "state", "ru"], axis=1),
                        allq[["chunking", "retriever", "variant", "variant_ru"]].set_axis(["chunking", "retriever", "state", "ru"], axis=1)]
                       ).drop_duplicates(["chunking", "retriever", "state"])
        for state, g in lv.groupby("state"):
            best = g.sort_values("ru", ascending=False).iloc[0]
            k = f"{p}-best-{O11TMPL_STATES[state]}"
            n.add(f"{k}-config", f"{CHUNKING_NAMES[best['chunking']]}, {RETRIEVER_NAMES[best['retriever']]}",
                  f"O11 template ({sc}): configuration with the highest R_unique at B={budget}, state {state}")
            n.add(f"{k}-val", plain(best["ru"]), f"O11 template ({sc}): its R_unique")
    return n


def o11tmpl_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Source x first stage; per splitter (fixed windows, A) the three comparisons, * = significant (Holm)."""
    out = []
    for s, sname in O11TMPL_SOURCES.items():
        for r in RETRIEVERS:
            rec = {"source": sname if r == RETRIEVERS[0] else "", "first stage": RETRIEVER_NAMES[r]}
            for c in TEMPLATE_CHUNKINGS:
                for cmp_, label in O11TMPL_COLUMNS.items():
                    x = rows[(rows["source"] == s) & (rows["chunking"] == c) & (rows["retriever"] == r) & (rows["comparison"] == cmp_)]
                    rec[f"{CHUNKING_NAMES[c]}, {label}"] = (
                        signed(float(x["mean_diff"].iloc[0])) + ("*" if bool(x["significant"].iloc[0]) else "")
                        if len(x) else "--")
            out.append(rec)
    return pd.DataFrame(out)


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
    parser.add_argument("--sample", type=Path, default=Path("runs/paper1-repro"),
                        help="75-query sample run of the first conference study (only for the sample-vs-full comparison)")
    parser.add_argument("--lawyer-log", type=Path, default=Path("runs/a2-lawyer-word-check.log"))
    parser.add_argument("--dataset-counts", type=Path, default=None,
                        help="Default: <corpus>/dataset_counts_lengths.csv if present, else <corpus>/dataset_counts.csv")
    parser.add_argument("--stats-dir", default="tables-perm100k", help="Folder of each main run with stats_* (100k permutations)")
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty --out")
    parser.add_argument("--latex-out", type=Path, help="Also copy the .tex tables and numbers.tex here (journal/tables)")
    parser.add_argument("--o10", type=Path, nargs="*", default=None,
                        help="O10 runs, one per training seed (default: runs/o10-minilm-seed*)")
    parser.add_argument("--zero-coverage", type=Path, default=Path("runs/zero-coverage"),
                        help="src.eval.zero_coverage outputs (legalbenchrag-corpus.csv, cuad-document.csv)")
    parser.add_argument("--subsets-budgets", type=Path, default=None,
                        help="src.eval.subsets per budget in b500/, b2500/, b5000/ "
                             "(default: <corpus>/tables-perm100k-subsets-budgets)")
    parser.add_argument("--question-clusters", type=Path, default=Path("runs/question-clusters"),
                        help="src.eval.question_clusters output")
    parser.add_argument("--macro-sources", type=Path, default=Path("runs/macro-sources"),
                        help="src.eval.macro_sources output (levels.csv, comparisons.csv)")
    parser.add_argument("--a1-dir", type=Path, default=Path("annotations/a1"))
    parser.add_argument("--a1-qualification", type=Path, default=Path("runs/a1-qualification"),
                        help="A1.7 test (src.annotation.qualification_test analyze, + reliability*.csv)")
    parser.add_argument("--a1-span-types", type=Path, default=Path("runs/a1-span-types"),
                        help="A1.6 coverage per span type (src.annotation.type_coverage)")
    parser.add_argument("--a1-main-kappa", type=Path, default=Path("annotations/a1/kappa_glavna_50.csv"),
                        help="per-type kappa of the second annotation of 50 main-sample spans (span_types kappa)")
    parser.add_argument("--a1-main-files", type=Path, nargs=2,
                        default=[Path("annotations/a1/odgovori/drugo_oznacavanje_50.xlsx"),
                                 Path("annotations/a1/odgovori/glavna_anotacija.xlsx")],
                        help="second annotator's and main annotator's files (exact match of type sets)")
    parser.add_argument("--a1-expert-kappa", type=Path, default=Path("annotations/a1/kappa_pravnik.csv"),
                        help="per-type kappa, legal expert against the main annotation (span_types kappa)")
    parser.add_argument("--a1-expert", type=Path, default=Path("runs/a1-expert"),
                        help="A1.7 groups, legal expert against the main annotation (qualification_test reliability)")
    parser.add_argument("--a1-expert-files", type=Path, nargs=2,
                        default=[Path("annotations/a1/odgovori/pravnik.xlsx"),
                                 Path("annotations/a1/odgovori/glavna_anotacija.xlsx")],
                        help="the expert's and the main annotator's files, expert first")
    parser.add_argument("--a1-qualification-expert", type=Path, default=Path("runs/a1-qualification-expert"),
                        help="A1.7 test with the expert's labels on the expert's subset (analyze --override)")
    parser.add_argument("--a1-qualification-resolved", type=Path, default=None,
                        help="A1.7 test with the settled labels (analyze --decisions): keys a1qr-*")
    parser.add_argument("--a1-decisions", type=Path, default=Path("annotations/a1/odgovori/neslaganja_odluke.xlsx"),
                        help="the settled disagreements read by --a1-qualification-resolved")
    parser.add_argument("--a1-span-types-resolved", type=Path, default=None,
                        help="A1.6 with the settled labels (type_coverage --decisions): keys a1tr-*")
    parser.add_argument("--o11-types-resolved", type=Path, default=None,
                        help="O11.3 with the settled labels (error_types --types span_types_resolved.csv): keys o11tr-*")
    parser.add_argument("--a3-types-resolved", type=Path, default=None,
                        help="A3.5 (first run) with the settled labels: keys a3tr-*, a3trp-*")
    parser.add_argument("--a3-types-v2-resolved", type=Path, default=None,
                        help="A3.5 (second run) with the settled labels: keys a3v2tr-*, a3v2trp-*")
    parser.add_argument("--a2-checks", type=Path, default=None,
                        help="scripts/a2_expert_checks.py output: keys a2d-*")
    parser.add_argument("--a3-stats", type=Path, default=Path("runs/a3-extraction/cuad_stats_v2.csv"))
    parser.add_argument("--o9-split", type=Path, default=Path("splits/o9_test.json"))
    parser.add_argument("--o9-pairs-log", type=Path, default=Path("runs/o9-pairs.log"))
    parser.add_argument("--o9-models", type=Path, default=Path("models/legal_sbert/split"),
                        help="O9 encoders; dev R_unique@5 from every completed <model>-seed<s>/training_run.json")
    parser.add_argument("--o9-tables", type=Path, default=None,
                        help="src.eval.o9_tables output (o9_cells.csv, o9_contrasts.csv): keys o9-*, results_o9_2x2 "
                             "and appendix_o9_* tables")
    parser.add_argument("--o9-runs", type=Path, nargs="+",
                        default=[Path("runs/o9-eval-corpus"), Path("runs/o9-eval-doc")],
                        help="with --o9-tables: the O9 runs (rerank, fusion and (e) - (d) keys from their statistics)")
    parser.add_argument("--o9-question-clusters", type=Path, default=Path("runs/o9-question-clusters-v2"),
                        help="with --o9-tables: src.eval.o9_question_clusters output (keys o9qc-*)")
    parser.add_argument("--o10-o9-runs", type=Path, nargs="+", default=None,
                        help="O10.3 on the O9 first stages, one run per reranker seed (runs/o10-o9-minilm-seed*): "
                             "keys o10o9-* and appendix_o10_o9")
    parser.add_argument("--o10-o7-runs", type=Path, nargs="*", default=None,
                        help="O10.3 on the O7 first stages, one run per reranker seed: keys o10o7-*, o10o7pu-* and "
                             "appendix_o10_o7 (default: every runs/o10-o7-minilm-seed*; pass no value to skip)")
    parser.add_argument("--o7-corpus", type=Path, default=None,
                        help="O7 first-stage run in corpus scope (runs/o7-corpus); LegalBench-RAG is read from it")
    parser.add_argument("--o7-doc", type=Path, default=None,
                        help="O7 first-stage run in document scope (runs/o7-doc); CUAD is read from it")
    parser.add_argument("--o7-rerank-corpus", type=Path, default=None,
                        help="bge-reranker-v2-m3 run over --o7-corpus (runs/o7-corpus-rerank); used only once "
                             "tables-rerankers/stats_settings.json exists")
    parser.add_argument("--o7-rerank-doc", type=Path, default=None, help="Same over --o7-doc (runs/o7-doc-rerank)")
    parser.add_argument("--o7-models", type=Path, default=None,
                        help="src.eval.model_sizes output (runs/o7-models) for tab:models and o7-params-*/o7-dim-*")
    parser.add_argument("--o7-ties", action="store_true",
                        help="Count tied bge-reranker-v2-m3 scores over every candidates file of the rerank runs (slow)")
    parser.add_argument("--o11-causes", type=Path, default=Path("runs/o11-causes"),
                        help="src.eval.error_causes output (O11.2): keys o11-*, results_error_* and appendix_error_* tables")
    parser.add_argument("--o11-types", type=Path, default=Path("runs/o11-types"),
                        help="src.eval.error_types output (O11.3): keys o11t-*, results_error_types, appendix_error_types")
    parser.add_argument("--a3-types", type=Path, default=Path("runs/a3-expansion-types"),
                        help="src.eval.expansion_types output (A3.5): keys a3t-*, a3tp-* and appendix_expansion_types")
    parser.add_argument("--expansion-v2", default="expansion-v2",
                        help="Folder in each main run with the second A3 run (stop-list and preamble rule): keys a3v2-*, a3v2cat-*")
    parser.add_argument("--a3-types-v2", type=Path, default=Path("runs/a3-expansion-types-v2"),
                        help="src.eval.expansion_types output on the second A3 run: keys a3v2t-*, a3v2tp-*")
    parser.add_argument("--a3-stoplist", type=Path, default=Path("configs/a3_stoplist.yaml"))
    parser.add_argument("--a3-stoplist-xlsx", type=Path, default=Path("annotations/a3/stop_lista_odluka.xlsx"),
                        help="The team's workbook; only the number of candidate terms is read")
    parser.add_argument("--a4-usability", type=Path, default=None,
                        help="src.annotation.usability analyze output with usability_comments in comments/ (A4.3-A4.6): "
                             "keys a4u-*, results_a4_usability, results_a4_comments, appendix_a4_correlation, "
                             "appendix_a4_comparisons, appendix_a4_themes")
    parser.add_argument("--a4-translations", type=Path, default=Path("annotations/a4/komentari_en.csv"),
                        help="English translations of the quoted A4 comments (rating_id, comment_sr, comment_en)")
    parser.add_argument("--o11-manual", type=Path, default=None,
                        help="src.eval.error_labels output (O11.2, O11.4): keys o11m-*, results_error_manual, "
                             "results_error_examples, appendix_error_manual")
    parser.add_argument("--o83", type=Path, default=None,
                        help="src.chunking.boundary_review score --csv-dir output (O8.3): keys o83-*, "
                             "table appendix_o83_boundaries")
    parser.add_argument("--a3-defcheck", type=Path, default=None,
                        help="src.annotation.definitions_check score output (A3.4): keys a3dc-*, "
                             "table appendix_a3_defcheck")
    parser.add_argument("--o11-template", type=Path, nargs=2, default=None, metavar=("DOC", "CORPUS"),
                        help="O11 template ablation runs on LegalBench-RAG: document scope (main), corpus scope "
                             "(runs/o11-lbr-template-ablation-doc runs/o11-lbr-template-ablation-corpus); o11tmpl-* keys")
    parser.add_argument("--o11-translations", type=Path, default=Path("annotations/o11/komentari_en.csv"),
                        help="English translations of the O11 example comments (sample_id, comment_sr, comment_en)")
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731

    if bool(args.o7_corpus) != bool(args.o7_doc):
        parser.error("--o7-corpus and --o7-doc go together")
    if args.out.exists() and any(args.out.iterdir()) and not args.overwrite:
        parser.error(f"{args.out} exists and is not empty; choose a new --out or pass --overwrite")
    runs = {"corpus": args.corpus, "document": args.doc}
    args.out.mkdir(parents=True, exist_ok=True)
    numbers = Numbers()

    tables, main_numbers, figures = main_results(runs, args.stats_dir, args.out, args.sample, log)
    numbers.update(main_numbers)
    numbers.update(lawyer_word_numbers(args.lawyer_log))
    numbers.update(lift_range_numbers(args.lift))
    tables.update({"appendix_ir_metrics": ir_table(runs), "appendix_cuad_categories": category_table(args.doc)})
    numbers.update(category_numbers(tables["appendix_cuad_categories"]))
    lift = lift_table(args.lift)
    if lift is not None:
        tables["appendix_rerank_lift"] = lift
        numbers.update(lift_numbers(args.lift))

    counts_path = args.dataset_counts or next(
        p for p in (args.corpus / "dataset_counts_lengths.csv", args.corpus / "dataset_counts.csv") if p.exists())
    log(f"journal_tables: dataset counts from {counts_path}")
    counts = pd.read_csv(counts_path)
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
        flipped = template_figure(tables["appendix_template_categories"], args.out, "figure_template_categories")
        figures["figure_template_categories.pdf"] = "figure_template_categories.pdf"
        log(f"journal_tables: template figure, loss -> gain: {flipped}")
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

    # A3, second run (expansion-v2): definitions with the team's stop-list and preamble rule.
    v2_effects = {d: pd.read_csv(runs[s] / args.expansion_v2 / "effects.csv") for d, s in MAIN_SCOPE.items()
                  if (runs[s] / args.expansion_v2 / "effects.csv").exists()}
    if v2_effects:
        v2_rows = expansion_rows(v2_effects)
        if exp_effects:  # mode defs of the second run must repeat the first run
            old = expansion_rows(exp_effects)
            both = old[old["mode"] == "defs"].merge(v2_rows[v2_rows["mode"] == "defs"],
                                                    on=["dataset", "chunking", "retriever", "rerank"])
            gap = float((both["mean_diff_x"] - both["mean_diff_y"]).abs().max())
            log(f"journal_tables: A3 second run, defs against the first run: {len(both)} settings, max |diff| = {gap:.2e}")
            if gap > 1e-12:
                raise ValueError("A3: mode defs of the second run differs from the first run")
        v2_groups = None
        v2_cat_path = args.doc / args.expansion_v2 / "category_effects.csv"
        if v2_cat_path.exists():
            v2_cats = pd.read_csv(v2_cat_path)
            v2_groups = a3v2_group_effects(v2_cats)
            check = v2_rows[v2_rows["dataset"] == "cuad"].merge(preamble_effects(v2_cats),
                                                               on=["chunking", "retriever", "rerank", "mode"])
            gap = float((check["mean_diff"] - check["all"]).abs().max())
            log(f"journal_tables: A3 second run, category means vs overall effect, max |diff| = {gap:.2e}")
            if gap > 1e-9:
                raise ValueError("A3 second run: category effects do not add up to the overall effects")
            v2_cat = expansion_category_table(v2_cats, modes=list(A3V2_MODES), sort="defs_stoplist")
            tables["appendix_expansion_v2_categories"] = v2_cat
            numbers.update(expansion_category_numbers(v2_cat, modes=A3V2_MODES, prefix="a3v2cat", who="A3 second run"))
            compact_v2 = counts_compact(v2_cat, {m: A3V2_NAMES[m] for m in A3V2_MODES})
            compact_v2["category"] = [c + r"$^\dagger$" if c in PREAMBLE_CATEGORIES else c for c in compact_v2["category"]]
            tables["appendix_expansion_v2_categories_compact"] = compact_v2
        excluded, max_chars = {}, None
        for d, s in MAIN_SCOPE.items():
            sp = runs[s] / args.expansion_v2 / "settings.json"
            if sp.exists():
                st = json.loads(sp.read_text(encoding="utf-8"))
                excluded[d] = st["excluded_counts"]
                max_chars = st.get("max_def_chars", max_chars)
        numbers.update(a3v2_numbers(v2_rows, v2_groups, excluded, read_stoplist(args.a3_stoplist),
                                    stoplist_candidates(args.a3_stoplist_xlsx), max_chars))
        v2_table = a3v2_table(v2_rows)
        tables["appendix_expansion_v2_cuad"] = v2_table[v2_table["dataset"] == DATASET_NAMES["cuad"]].drop(columns="dataset")
        tables["appendix_expansion_v2_lbr"] = v2_table[v2_table["dataset"] == DATASET_NAMES["legalbenchrag"]].drop(columns="dataset")
        tables["results_expansion"] = a3v2_summary_table(v2_rows, v2_groups)
        log(f"journal_tables: A3 second run from {args.expansion_v2}: {len(v2_rows)} rows")
    else:
        log(f"journal_tables: no {args.expansion_v2}/effects.csv in the main runs, a3v2-* keys skipped")

    aligned: dict[str, str] = {}
    if "results_expansion" in tables:
        aligned["results_expansion"] = "llrrrrr"
    o10_main_rows = o10_main_by_seed = None
    o10_dirs = args.o10 if args.o10 is not None else sorted(Path("runs").glob("o10-minilm-seed*"))
    if o10_dirs:
        by_seed = o10_runs(o10_dirs)
        rows = o10_rows(by_seed)
        o10_main_rows, o10_main_by_seed = rows, by_seed
        rows.to_csv(args.out / "o10_rows.csv", index=False)
        tables["results_legal_reranker"] = o10_table(rows)
        tables["appendix_legal_reranker"] = o10_appendix(rows)
        tables["appendix_legal_reranker_dev"] = o10_dev_table(by_seed)
        aligned.update({"results_legal_reranker": "lll" + "r" * len(CHUNKINGS),
                        "appendix_legal_reranker": "lllrrrrr"})
        numbers.update(o10_numbers(rows, by_seed))
        rows_pu = o10_rows(by_seed, "precision_unique")
        rows_pu.to_csv(args.out / "o10_rows_precision_unique.csv", index=False)
        tables["appendix_legal_reranker_punique"] = o10_table(rows_pu)
        aligned["appendix_legal_reranker_punique"] = "lll" + "r" * len(CHUNKINGS)
        numbers.update(o10_setting_numbers(rows_pu, list(by_seed), "o10pu", "P_unique", intervals=False))
        log(f"journal_tables: O10 seeds {list(by_seed)}: {len(rows)} rows")
    zero_dir = args.zero_coverage
    if all((zero_dir / f).exists() for f in ZERO_FILES.values()):
        numbers.update(zero_numbers(zero_dir))
        log(f"journal_tables: zero coverage from {zero_dir}")
    else:
        log(f"journal_tables: {zero_dir} incomplete, zero-coverage keys skipped")
    sb_dir = args.subsets_budgets or args.corpus / "tables-perm100k-subsets-budgets"
    sb = read_subset_budgets(sb_dir)
    if sb is not None:
        sb_rows = subset_budget_rows(sb)
        tables["appendix_subsets_budgets"] = subset_budget_table(sb_rows)
        aligned["appendix_subsets_budgets"] = "lr" + "r" * (tables["appendix_subsets_budgets"].shape[1] - 2)
        numbers.update(subset_budget_numbers(sb_rows))
        log(f"journal_tables: sources x budgets from {sb_dir}: {len(sb_rows)} comparisons")
    else:
        log(f"journal_tables: {sb_dir} incomplete, sources x budgets skipped")
    macro = read_macro(args.macro_sources)
    if macro is not None:
        tables["appendix_macro_sources"] = macro_table(*macro)
        aligned["appendix_macro_sources"] = "ll" + "r" * (tables["appendix_macro_sources"].shape[1] - 2)
        numbers.update(macro_numbers(*macro))
        log(f"journal_tables: macro average over sources from {args.macro_sources}: {len(macro[1])} comparisons")
    else:
        log(f"journal_tables: {args.macro_sources} missing, macro-average keys skipped")
    qc_dir = args.question_clusters
    if (qc_dir / "comparisons.csv").exists():
        qc = qc_rows(qc_dir)
        tables["appendix_question_clusters"] = qc_table(qc)
        aligned["appendix_question_clusters"] = "lllrlll"
        numbers.update(qc_numbers(qc, pd.read_csv(qc_dir / "clusters.csv")))
        log(f"journal_tables: question clusters from {qc_dir}: {len(qc)} comparisons")
    else:
        log(f"journal_tables: {qc_dir} missing, question-cluster keys skipped")
    numbers.update(a1_numbers(args.a1_dir))
    numbers.update(a3_numbers(args.a3_stats))
    numbers.update(a1_main_kappa_numbers(args.a1_main_kappa, args.a1_qualification / "reliability.csv", args.a1_main_files))
    expert = a1_expert_numbers(args.a1_expert_kappa, args.a1_expert, args.a1_expert_files, args.a1_dir / "sample.csv")
    numbers.update(expert)
    log(f"journal_tables: expert agreement from {args.a1_expert_kappa} and {args.a1_expert}: {len(expert.values)} keys"
        if expert.values else f"journal_tables: {args.a1_expert_kappa} or {args.a1_expert} missing, expert keys skipped")
    kt = a1_kappa_table(args.a1_dir / "kappa_pilot.csv", args.a1_main_kappa, args.a1_expert_kappa if expert.values else None)
    if kt is not None:
        tables["appendix_a1_kappa"] = kt
        aligned["appendix_a1_kappa"] = "l" + "r" * (kt.shape[1] - 1)
    a1q = read_a1q(args.a1_qualification)
    if a1q is not None:
        numbers.update(a1q_numbers(a1q))
        tables["results_a1_qualification"], tables["appendix_a1_contrasts"] = a1q_tables(a1q)
        aligned["results_a1_qualification"] = "llrrrr"
        aligned["appendix_a1_contrasts"] = "lllrrrlrrr"
        log(f"journal_tables: A1.7 test from {args.a1_qualification}")
        a1qx = read_a1q(args.a1_qualification_expert, sensitivity=True)
        if a1qx is not None:
            numbers.update(a1qx_numbers(a1q, a1qx, args.a1_qualification, args.a1_qualification_expert,
                                        args.a1_expert_files[0]))
            log(f"journal_tables: A1.7 with the expert's labels from {args.a1_qualification_expert}")
        else:
            log(f"journal_tables: {args.a1_qualification_expert} missing, a1qx keys skipped")
        if args.a1_qualification_resolved:
            a1qr = read_a1q(args.a1_qualification_resolved, resolved=True)
            numbers.update(a1qr_numbers(a1q, a1qr, args.a1_qualification, args.a1_qualification_resolved,
                                        args.a1_decisions))
            log(f"journal_tables: A1.7 with the settled labels from {args.a1_qualification_resolved}")
    else:
        log(f"journal_tables: {args.a1_qualification} missing, A1.7 keys skipped")
    a1t = read_a1t(args.a1_span_types)
    if a1t is not None:
        numbers.update(a1t_numbers(a1t))
        tables["appendix_a1_types"] = a1t_table(a1t)
        aligned["appendix_a1_types"] = "llrrrrrrr"
        span_type_figure(a1t, args.out, "figure_span_types")
        figures["figure_span_types.pdf"] = "figure_span_types.pdf"
        log(f"journal_tables: A1.6 span types from {args.a1_span_types}")
    else:
        log(f"journal_tables: {args.a1_span_types} missing, A1.6 keys skipped")
    if args.a1_span_types_resolved:
        a1tr = read_a1t(args.a1_span_types_resolved)
        numbers.update(reprefix(a1t_numbers(a1tr), "a1t", "a1tr", "settled labels"))
        log(f"journal_tables: A1.6 with the settled labels from {args.a1_span_types_resolved}")
    numbers.update(o9_numbers(args.o9_split, args.o9_pairs_log))
    numbers.update(o9_dev_numbers(args.o9_models, log))
    o9 = read_o9(args.o9_tables) if args.o9_tables else None
    if o9 is not None:
        o9_cells, o9_contrasts = o9
        numbers.update(o9_2x2_numbers(o9_cells, o9_contrasts))
        numbers.update(o9_run_numbers(o9_run_datasets(args.o9_runs), args.stats_dir))
        tables["results_o9_2x2"] = o9_results_table(o9_cells, o9_contrasts)
        tables["appendix_o9_b2500"] = o9_results_table(o9_cells, o9_contrasts, "chars", BUDGET, intervals=True)
        tables["appendix_o9_k10"] = o9_results_table(o9_cells, o9_contrasts, "k", 10, intervals=True)
        tables["appendix_o9_seeds"] = o9_seed_table(o9_cells, o9_contrasts)
        tables["appendix_o9_depths"] = o9_depth_table(o9_contrasts)
        for name in ("results_o9_2x2", "appendix_o9_b2500", "appendix_o9_k10", "appendix_o9_seeds"):
            aligned[name] = "ll" + "r" * len(O9_SETTINGS)
        aligned["appendix_o9_depths"] = "l" + "r" * (tables["appendix_o9_depths"].shape[1] - 1)
        log(f"journal_tables: O9 2x2 from {args.o9_tables} and {[str(r) for r in args.o9_runs]}")
        if (args.o9_question_clusters / "comparisons.csv").exists():
            numbers.update(o9qc_numbers(args.o9_question_clusters))
            log(f"journal_tables: O9 question clusters from {args.o9_question_clusters}")
        else:
            log(f"journal_tables: {args.o9_question_clusters} missing, o9qc-* keys skipped")
    if args.o10_o9_runs:
        o10o9 = o10o9_rows(o10_runs(args.o10_o9_runs))
        o10o9.to_csv(args.out / "o10_o9_rows.csv", index=False)
        numbers.update(o10o9_numbers(o10o9))
        tables["appendix_o10_o9"] = o10o9_table(o10o9)
        aligned["appendix_o10_o9"] = "llrrrrr"
        log(f"journal_tables: O10.3 on the O9 first stages from {[str(r) for r in args.o10_o9_runs]}: {len(o10o9)} rows")
    o10o7_dirs = args.o10_o7_runs if args.o10_o7_runs is not None else sorted(Path("runs").glob("o10-o7-minilm-seed*"))
    if o10o7_dirs:
        by_seed7 = o10_runs(o10o7_dirs)
        o10o7 = o10_rows(by_seed7)
        o10o7_check(o10o7, o10_main_rows, by_seed7, o10_main_by_seed)
        o10o7.to_csv(args.out / "o10_o7_rows.csv", index=False)
        numbers.update(o10o7_numbers(o10o7, list(by_seed7)))
        tables["appendix_o10_o7"] = o10o7_table(o10o7)
        aligned["appendix_o10_o7"] = "lll" + "r" * len(CHUNKINGS)
        o10o7_pu = o10_rows(by_seed7, "precision_unique")
        o10o7_pu.to_csv(args.out / "o10_o7_rows_precision_unique.csv", index=False)
        numbers.update(o10o7_numbers(o10o7_pu, list(by_seed7), "P_unique", "o10o7pu", intervals=False))
        log(f"journal_tables: O10.3 on the O7 first stages from {[str(r) for r in o10o7_dirs]}: {len(o10o7)} rows")
    else:
        log("journal_tables: no runs/o10-o7-minilm-seed*, o10o7-* keys skipped")

    if args.o7_corpus and args.o7_doc:
        o7_runs = {"legalbenchrag": args.o7_corpus, "cuad": args.o7_doc}
        o7 = read_o7(o7_runs, args.stats_dir)
        gap = o7_check(o7, {d: runs[s] for d, s in MAIN_SCOPE.items()})
        log(f"journal_tables: O7 first stage from {args.o7_corpus} and {args.o7_doc}; established first stages "
            f"equal the main runs (max |diff| {gap:.1e})")
        numbers.update(o7_numbers(o7))
        tables["results_o7_first_stage"] = o7_levels_table(o7)
        tables["appendix_o7_vs_mpnet"] = o7_vs_table(o7)
        tables["appendix_o7_rerank"] = o7_rerank_table(o7)
        aligned.update({"results_o7_first_stage": "ll" + "r" * (len(CHUNKINGS) + 1),
                        "appendix_o7_vs_mpnet": "lll" + "r" * len(CHUNKINGS),
                        "appendix_o7_rerank": "ll" + "r" * len(CHUNKINGS)})
        o7_rr_runs = {d: r for d, r in (("legalbenchrag", args.o7_rerank_corpus), ("cuad", args.o7_rerank_doc)) if r}
        o7_rr = read_o7_rerankers(o7_rr_runs) if len(o7_rr_runs) == 2 else None
        if o7_rr is None:
            log("journal_tables: O7 rerank runs not given or not complete (tables-rerankers/stats_settings.json); "
                "o7bge-* keys, appendix_o7_rerankers, bge times and ties skipped")
        else:
            o7_rr_rows = o7_reranker_rows(o7_rr)
            o7_rr_rows.to_csv(args.out / "o7_reranker_rows.csv", index=False)
            numbers.update(o7_reranker_numbers(o7_rr_rows, o7_rr["summary"]))
            tables["appendix_o7_rerankers"] = o7_reranker_table(o7_rr_rows)
            aligned["appendix_o7_rerankers"] = "lll" + "r" * len(CHUNKINGS)
            log(f"journal_tables: O7 rerankers from {[str(r) for r in o7_rr_runs.values()]}: {len(o7_rr_rows)} rows")
            if args.o7_ties:
                tied, total = o7_tie_share(o7_rr_runs, log)
                numbers.add("o7-bgererank-tie-share", f"{100 * tied / total:.1f}\\%",
                            "O7: bge-reranker-v2-m3 scores (top 50, fp16 logits) that repeat a score of the same query")
                numbers.add("o7-bgererank-tie-n", f"{tied:,}", "O7: tied bge-reranker-v2-m3 scores")
                numbers.add("o7-bgererank-score-n", f"{total:,}", "O7: bge-reranker-v2-m3 scores counted for ties")
        times = o7_times(o7_runs, o7_rr_runs if o7_rr is not None else None, log)
        times.to_csv(args.out / "o7_times.csv", index=False)
        numbers.update(o7_time_numbers(times))
        if args.o7_models:
            sizes = pd.read_csv(args.o7_models / "models.csv")
            numbers.update(o7_size_numbers(sizes))
            tables["methods_models"] = o7_models_table(sizes, times)
            aligned["methods_models"] = "llrrrlrr"
            log(f"journal_tables: O7.4 model sizes from {args.o7_models}")

    o11 = read_o11(args.o11_causes)
    if o11 is not None:
        numbers.update(o11_numbers(o11))
        tables["results_error_mechanisms"] = o11_mechanism_table(o11)
        tables["results_error_demoted"] = o11_indicator_table(o11, "demoted")
        tables["results_error_missed"] = o11_indicator_table(o11, "missed")
        tables["appendix_error_selection"] = o11_selection_table(o11)
        tables["appendix_error_generality"] = o11_generality_table(o11)
        aligned.update({"results_error_mechanisms": "ll" + "r" * (1 + len(O11_MECHANISMS)), "results_error_demoted": "llrrrr",
                        "results_error_missed": "llrrrr", "appendix_error_selection": "lllrrrr",
                        "appendix_error_generality": "lllrrrr"})
    else:
        log(f"journal_tables: no error_causes output in {args.o11_causes}, o11-* keys skipped")
    o11t = read_o11_types(args.o11_types)
    if o11t is not None:
        numbers.update(o11t_numbers(o11t))
        tables["results_error_types"] = o11t_group_table(o11t)
        tables["appendix_error_types"] = o11t_type_table(o11t)
        aligned.update({"results_error_types": "llrrrr",
                        "appendix_error_types": "ll" + "r" * (tables["appendix_error_types"].shape[1] - 2)})
    else:
        log(f"journal_tables: no error_types output in {args.o11_types}, o11t-* keys skipped")
    if args.o11_types_resolved:
        o11tr = read_o11_types(args.o11_types_resolved)
        numbers.update(reprefix(o11t_numbers(o11tr), "o11t", "o11tr", "settled labels"))
        log(f"journal_tables: O11.3 with the settled labels from {args.o11_types_resolved}")
    a3t2 = read_a3t(args.a3_types_v2) if args.a3_types_v2 else None
    if a3t2 is not None:
        numbers.update(a3t_numbers(a3t2, prefixes=A3V2T_PREFIX, mode_slugs=A3V2_MODES, who="A3.5 second run"))
        tables["appendix_expansion_v2_types"] = a3t_table(a3t2, modes=A3V2T_MODES)
        aligned["appendix_expansion_v2_types"] = "llrr" + "r" * len(A3V2T_MODES)
    elif args.a3_types_v2:
        log(f"journal_tables: no expansion_types output in {args.a3_types_v2}, a3v2t-* keys skipped")
    a3t = read_a3t(args.a3_types)
    if a3t is not None:
        numbers.update(a3t_numbers(a3t))
        tables["appendix_expansion_types"] = a3t_table(a3t)
        aligned["appendix_expansion_types"] = "llrr" + "r" * len(A3T_MODES)
    else:
        log(f"journal_tables: no expansion_types output in {args.a3_types}, a3t-* keys skipped")
    if args.a3_types_resolved:
        a3tr = read_a3t(args.a3_types_resolved)
        numbers.update(a3t_numbers(a3tr, prefixes={"span_r_unique": "a3tr", "query_p_unique": "a3trp"},
                                   who="A3.5 with the settled labels"))
        numbers.update(a3_resolved_change_numbers(a3t, a3tr, "a3tr", "A3.5 with the settled labels"))
        log(f"journal_tables: A3.5 with the settled labels from {args.a3_types_resolved}")
    if args.a3_types_v2_resolved:
        a3t2r = read_a3t(args.a3_types_v2_resolved)
        numbers.update(a3t_numbers(a3t2r, prefixes={"span_r_unique": "a3v2tr", "query_p_unique": "a3v2trp"},
                                   mode_slugs=A3V2_MODES, who="A3.5 second run with the settled labels"))
        numbers.update(a3_resolved_change_numbers(a3t2, a3t2r, "a3v2tr", "A3.5 second run with the settled labels"))
        log(f"journal_tables: A3.5 second run with the settled labels from {args.a3_types_v2_resolved}")
    if args.a2_checks:
        numbers.update(a2d_numbers(args.a2_checks))
        log(f"journal_tables: A2.3 checks from {args.a2_checks}")

    a4 = read_a4(args.a4_usability) if args.a4_usability else None
    if a4 is not None:
        tr = read_translations(args.a4_translations, "rating_id")
        numbers.update(a4u_numbers(a4, tr))
        tables["results_a4_usability"] = a4u_table(a4)
        tables["results_a4_comments"] = a4u_comment_table(a4, tr)
        tables["appendix_a4_correlation"] = a4u_correlation_table(a4)
        tables["appendix_a4_comparisons"] = a4u_comparison_table(a4)
        tables["appendix_a4_themes"] = a4u_theme_table(a4)
        aligned.update({"results_a4_usability": "llrrlrrrrl",
                        "results_a4_comments": r"@{}p{0.15\textwidth}p{0.33\textwidth}p{0.15\textwidth}p{0.29\textwidth}@{}",
                        "appendix_a4_correlation": "llrrlrl", "appendix_a4_comparisons": "llrrrlrrl",
                        "appendix_a4_themes": "lrr"})
        log(f"journal_tables: A4 usability ratings from {args.a4_usability}")
    elif args.a4_usability:
        log(f"journal_tables: {args.a4_usability} incomplete, a4u-* keys skipped")
    o11m = read_o11m(args.o11_manual) if args.o11_manual else None
    if o11m is not None:
        tr = read_translations(args.o11_translations, "sample_id")
        numbers.update(o11m_numbers(o11m, tr))
        tables["results_error_manual"] = o11m_table(o11m)
        tables["results_error_examples"] = o11m_examples_table(o11m, tr)
        tables["appendix_error_manual"] = o11m_agreement_table(o11m)
        aligned.update({"results_error_manual": "lrrrrrr",
                        "results_error_examples": r"@{}p{0.13\textwidth}p{0.2\textwidth}p{0.38\textwidth}p{0.23\textwidth}@{}",
                        "appendix_error_manual": "lllrrr"})
        log(f"journal_tables: O11 manual labels from {args.o11_manual}")
    elif args.o11_manual:
        log(f"journal_tables: {args.o11_manual} incomplete, o11m-* keys skipped")
    if args.o11_template:
        o11tmpl = {scope: read_o11tmpl(f) for scope, f in zip(O11TMPL_SCOPES, args.o11_template)}
        missing = [str(f) for f, v in zip(args.o11_template, o11tmpl.values()) if v is None]
        if missing:
            parser.error(f"--o11-template: incomplete tables in {missing}")
        numbers.update(o11tmpl_numbers(o11tmpl))
        tables["results_lbr_template"] = o11tmpl_table(o11tmpl["doc"])
        tables["appendix_lbr_template_corpus"] = o11tmpl_table(o11tmpl["corpus"])
        for name in ("results_lbr_template", "appendix_lbr_template_corpus"):
            aligned[name] = "ll" + "r" * (2 * len(O11TMPL_COLUMNS))
        log(f"journal_tables: O11 template ablation from {[str(f) for f in args.o11_template]}")
    o83 = read_o83(args.o83) if args.o83 else None
    if o83 is not None:
        numbers.update(o83_numbers(o83))
        tables["appendix_o83_boundaries"] = o83_table(o83)
        aligned["appendix_o83_boundaries"] = "lrrrrrlrlr"
        log(f"journal_tables: O8.3 boundary check from {args.o83}")
    elif args.o83:
        log(f"journal_tables: {args.o83} incomplete, o83-* keys skipped")
    a3dc = read_a3dc(args.a3_defcheck) if args.a3_defcheck else None
    if a3dc is not None:
        numbers.update(a3dc_numbers(a3dc))
        tables["appendix_a3_defcheck"] = a3dc_table(a3dc)
        aligned["appendix_a3_defcheck"] = "lrrrrrl"
        log(f"journal_tables: A3.4 definition check from {args.a3_defcheck}")
    elif args.a3_defcheck:
        log(f"journal_tables: {args.a3_defcheck} incomplete, a3dc-* keys skipped")

    compact = {
        "appendix_cuad_categories": ("appendix_cuad_categories_compact",
                                     {"rerank Fixed": "rerank, Fixed", "rerank A": "rerank, A", "A - Fixed": "A $-$ Fixed"}, None),
        "appendix_template_categories": ("appendix_template_categories_compact",
                                         {v[2]: h for v, h in zip(TEMPLATE_COMPARISONS.values(),
                                                                  ("rerank, original", "rerank, Details", "Details $-$ original"))}, None),
        "appendix_expansion_categories": ("appendix_expansion_categories_compact",
                                          {"defs": "definitions", "refs": "references", "both": "both"}, None),
    }
    for src, (name, effects, keep) in compact.items():
        if src in tables:
            tables[name] = counts_compact(tables[src], effects, keep)
    if "appendix_expansion_categories_compact" in tables:  # preamble categories marked with a dagger
        t = tables["appendix_expansion_categories_compact"]
        t["category"] = [c + r"$^\dagger$" if c in PREAMBLE_CATEGORIES else c for c in t["category"]]
    if "appendix_expansion" in tables:  # one table per collection, so that each fits a page
        e = tables["appendix_expansion"]
        tables["appendix_expansion_cuad"] = e[e["dataset"] == DATASET_NAMES["cuad"]].drop(columns="dataset")
        tables["appendix_expansion_lbr"] = e[e["dataset"] == DATASET_NAMES["legalbenchrag"]].drop(
            columns=["dataset", "defs w/o preamble"], errors="ignore")
    if "appendix_rerank_lift" in tables:
        tables["appendix_rerank_lift_compact"] = lift_compact(tables["appendix_rerank_lift"])
    for name, df in tables.items():
        if name in aligned:
            write_aligned(args.out, name, df, aligned[name])
        else:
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
        for f, target in figures.items():
            shutil.copy2(args.out / f, args.latex_out / target)
        files += list(figures)
        log(f"journal_tables: copied {len(files)} LaTeX files to {args.latex_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
