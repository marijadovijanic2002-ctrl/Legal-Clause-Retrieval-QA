"""Evidence-coverage tables of a run (plan step O2).

Every configuration is evaluated at two kinds of depth:

- ``cut = "k"``: the top k passages, k from ``k_values`` (as in paper 1);
- ``cut = "chars"``: passages in rank order up to a character budget B,
  the last one cut to fit (``metrics.cut_to_budget``), B from ``budgets``;
- ``cut = "candidates"``: the first-stage top n before any reranking, n from
  ``candidate_depths`` (plan step O4: candidate recall in the top 20, 50
  and 100). Only for rerank = False, since reranking only reorders them.

and with two versions of each metric: paper 1's P_k / R_k, where text
shared by overlapping passages counts once per passage, and the
distinct-character precision / R_unique, where every character counts once.

    python -m src.eval.tables runs/<run_id> [--budgets 500 2500 5000]

writes to ``runs/<run_id>/tables/``:

per_query.csv    one row per query, configuration and depth: the input for
                 paired statistics (O3) and error analysis
summary.csv      means per configuration and depth
comparisons.csv  each one-factor comparison (rerank, chunking, retriever) as
                 a difference of means under both metric versions, with a
                 flag where the two versions disagree on the direction
contrasts.csv    paper 1's Table 3 in both metric versions: for reranking and
                 chunking, per retriever and kind of depth, the mean difference
                 and how many of the matched differences are positive
best.csv         best configuration per dataset and depth by R_unique, and
                 whether R_k would pick the same one
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

from src.data.schema import Query
from src.eval import runlog
from src.eval.metrics import cut_to_budget, precision_recall, unique_length, unique_precision_recall

DEFAULT_BUDGETS = [500, 2500, 5000]
DEFAULT_CANDIDATE_DEPTHS = [20, 50, 100]
TABLES_DIR = "tables"

CONFIG_FIELDS = ["dataset", "chunking", "retriever", "rerank", "cut", "depth"]
METRIC_FIELDS = ["precision", "recall", "precision_unique", "recall_unique"]
SIZE_FIELDS = ["n_passages", "retrieved_chars", "unique_retrieved_chars"]
PER_QUERY_FIELDS = CONFIG_FIELDS + ["query_id", "source", "doc_id"] + SIZE_FIELDS + METRIC_FIELDS
SUMMARY_FIELDS = CONFIG_FIELDS + ["n_queries"] + METRIC_FIELDS + SIZE_FIELDS

# family -> the factor it varies; all other configuration fields stay fixed.
FAMILIES = {"rerank": "rerank", "chunking": "chunking", "retriever": "retriever"}
COMPARISON_FIELDS = CONFIG_FIELDS + [
    "family", "baseline", "variant", "metric", "diff", "diff_unique", "direction_changes", "n_queries",
]
CONTRAST_FIELDS = [
    "family", "retriever", "cut", "baseline", "variant", "metric", "n",
    "mean_diff", "n_positive", "mean_diff_unique", "n_positive_unique", "n_direction_changes",
]
BEST_FIELDS = ["dataset", "cut", "depth", "best", "recall_unique", "precision_unique", "best_by_recall", "same_best"]

EPS = 1e-12


def query_metrics(ranked_cut, query: Query) -> dict:
    """All metrics for one query at one depth; ``ranked_cut`` are the Chunks returned."""
    precision, recall = precision_recall(ranked_cut, query.gold_spans, query.doc_id)
    precision_u, recall_u = unique_precision_recall(ranked_cut, query.gold_spans, query.doc_id)
    return {
        "n_passages": len(ranked_cut),
        "retrieved_chars": sum(c.end_char - c.start_char for c in ranked_cut),
        "unique_retrieved_chars": unique_length(ranked_cut),
        "precision": precision,
        "recall": recall,
        "precision_unique": precision_u,
        "recall_unique": recall_u,
    }


def per_query_rows(
    logged: runlog.LoggedFile,
    gold: dict[tuple[str, str], Query],
    k_values: Sequence[int],
    budgets: Sequence[int],
    candidate_depths: Sequence[int] = (),
) -> list[dict]:
    rows = []
    for rerank in logged.rerank_settings:
        for log in logged.logs:
            query = gold[(log.dataset, log.query_id)]
            ranked = runlog.as_chunks(runlog.ranking(log, rerank))
            cuts = [("k", k, ranked[:k]) for k in k_values] + [("chars", b, cut_to_budget(ranked, b)) for b in budgets]
            if not rerank:
                cuts += [("candidates", n, ranked[:n]) for n in candidate_depths]
            for cut, depth, chunks in cuts:
                rows.append(
                    {
                        "dataset": logged.dataset,
                        "chunking": logged.chunking,
                        "retriever": logged.retriever,
                        "rerank": rerank,
                        "cut": cut,
                        "depth": depth,
                        "query_id": log.query_id,
                        "source": log.source,
                        "doc_id": log.doc_id,
                        **query_metrics(chunks, query),
                    }
                )
    return rows


def summarize(per_query: Sequence[dict]) -> list[dict]:
    """Means per configuration and depth, in first-seen order."""
    groups: dict[tuple, list[dict]] = {}
    for row in per_query:
        groups.setdefault(tuple(row[f] for f in CONFIG_FIELDS), []).append(row)
    summary = []
    for key, rows in groups.items():
        out = dict(zip(CONFIG_FIELDS, key))
        out["n_queries"] = len(rows)
        for field in METRIC_FIELDS + SIZE_FIELDS:
            out[field] = sum(r[field] for r in rows) / len(rows)
        summary.append(out)
    return summary


def _sign(x: float) -> int:
    return 0 if abs(x) <= EPS else (1 if x > 0 else -1)


def comparisons(summary: Sequence[dict]) -> list[dict]:
    """Every pair of values of one factor with everything else fixed.

    ``diff`` = variant − baseline under paper 1's metric, ``diff_unique``
    the same under the distinct-character one; baseline is the value that
    comes first in the config (no rerank, naive before rcts, ...).
    ``direction_changes`` marks pairs where the two disagree on which side
    is better (or one calls it a tie). The paired per-query version of
    these differences, with intervals, is step O3.
    """
    rows = []
    for family, factor in FAMILIES.items():
        context_fields = [f for f in CONFIG_FIELDS if f != factor]
        groups: dict[tuple, dict] = {}
        for row in summary:
            groups.setdefault(tuple(row[f] for f in context_fields), {})[row[factor]] = row
        for context, by_value in groups.items():
            for baseline, variant in combinations(list(by_value), 2):
                a, b = by_value[baseline], by_value[variant]
                for metric in ("recall", "precision"):
                    diff = b[metric] - a[metric]
                    diff_u = b[f"{metric}_unique"] - a[f"{metric}_unique"]
                    rows.append(
                        {
                            **dict(zip(context_fields, context)),
                            factor: "",
                            "family": family,
                            "baseline": baseline,
                            "variant": variant,
                            "metric": metric,
                            "diff": diff,
                            "diff_unique": diff_u,
                            "direction_changes": _sign(diff) != _sign(diff_u),
                            "n_queries": min(a["n_queries"], b["n_queries"]),
                        }
                    )
    return rows


def contrasts(comparison_rows: Sequence[dict]) -> list[dict]:
    """Paper 1, Table 3, under both metric versions.

    For reranking and chunking, the matched differences of one retriever
    (over collections, the other factor and depths of one kind) are summed
    up as their mean and the number that are strictly positive. With k in
    {1, 5, 10} each cell covers 12 differences, as in paper 1, which
    computed them from means rounded to four decimals; these use the
    unrounded means.
    """
    groups: dict[tuple, list[dict]] = {}
    for row in comparison_rows:
        if row["family"] not in ("rerank", "chunking"):
            continue
        key = (row["family"], row["retriever"], row["cut"], row["baseline"], row["variant"], row["metric"])
        groups.setdefault(key, []).append(row)
    out = []
    for (family, retriever, cut, baseline, variant, metric), rows in groups.items():
        out.append(
            {
                "family": family,
                "retriever": retriever,
                "cut": cut,
                "baseline": baseline,
                "variant": variant,
                "metric": metric,
                "n": len(rows),
                "mean_diff": sum(r["diff"] for r in rows) / len(rows),
                "n_positive": sum(r["diff"] > EPS for r in rows),
                "mean_diff_unique": sum(r["diff_unique"] for r in rows) / len(rows),
                "n_positive_unique": sum(r["diff_unique"] > EPS for r in rows),
                "n_direction_changes": sum(bool(r["direction_changes"]) for r in rows),
            }
        )
    return out


def _config_name(row: dict) -> str:
    return f"{row['chunking']}/{row['retriever']}/{'rerank' if row['rerank'] else 'no-rerank'}"


def best(summary: Sequence[dict]) -> list[dict]:
    """Best configuration per (dataset, cut, depth) by R_unique (the first in
    config order wins ties), next to the one R_k would choose. ``same_best``
    is true when R_k's choice is also best by R_unique, ties included."""
    groups: dict[tuple, list[dict]] = {}
    for row in summary:
        groups.setdefault((row["dataset"], row["cut"], row["depth"]), []).append(row)
    rows = []
    for (dataset, cut, depth), candidates in groups.items():
        by_unique = max(candidates, key=lambda r: r["recall_unique"])
        by_recall = max(candidates, key=lambda r: r["recall"])
        rows.append(
            {
                "dataset": dataset,
                "cut": cut,
                "depth": depth,
                "best": _config_name(by_unique),
                "recall_unique": by_unique["recall_unique"],
                "precision_unique": by_unique["precision_unique"],
                "best_by_recall": _config_name(by_recall),
                "same_best": by_recall["recall_unique"] >= by_unique["recall_unique"] - EPS,
            }
        )
    return rows


def candidate_depths(run_config: dict) -> list[int]:
    """Configured candidate depths the logs can serve (at most candidate_depth)."""
    logged_depth = run_config.get("candidate_depth", runlog.DEFAULT_CANDIDATE_DEPTH)
    wanted = run_config["config"].get("candidate_depths", DEFAULT_CANDIDATE_DEPTHS)
    return [n for n in wanted if n <= logged_depth]


def build_tables(run_dir: Path, budgets: Sequence[int] | None = None) -> dict[str, list[dict]]:
    run_dir = Path(run_dir)
    run_config = runlog.read_run_config(run_dir)
    config = run_config["config"]
    budgets = list(budgets or config.get("budgets", DEFAULT_BUDGETS))
    depths = candidate_depths(run_config)
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)

    per_query = []
    for logged in runlog.logged_files(run_dir, config):
        per_query.extend(per_query_rows(logged, gold, config["k_values"], budgets, depths))
    summary = summarize(per_query)
    comparison_rows = comparisons(summary)
    return {
        "per_query": per_query,
        "summary": summary,
        "comparisons": comparison_rows,
        "contrasts": contrasts(comparison_rows),
        "best": best(summary),
    }


TABLE_FIELDS = {
    "per_query": PER_QUERY_FIELDS,
    "summary": SUMMARY_FIELDS,
    "comparisons": COMPARISON_FIELDS,
    "contrasts": CONTRAST_FIELDS,
    "best": BEST_FIELDS,
}


def write_tables(run_dir: Path, budgets: Sequence[int] | None = None) -> Path:
    out_dir = Path(run_dir) / TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in build_tables(run_dir, budgets).items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=TABLE_FIELDS[name])
            writer.writeheader()
            writer.writerows(rows)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=None, help="Character budgets (default: config)")
    args = parser.parse_args(argv)
    out_dir = write_tables(args.run_dir, args.budgets)
    print(f"Wrote tables to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
