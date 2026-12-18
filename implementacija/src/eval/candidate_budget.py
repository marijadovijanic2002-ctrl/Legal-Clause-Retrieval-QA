"""Candidate recall at equal amounts of text (paper 2, RQ3).

``tables`` measures candidate recall as R_unique of the first-stage top n
passages. Long passages then hold more text, so a splitter with long
passages wins by construction. Here the same first-stage ranking (no
rerank, the logged top 100) is cut to a character budget instead, as
``metrics.cut_to_budget`` does for the reader, so every splitter hands over
the same amount of text.

For each budget the output has, per collection, splitter and retriever:
the mean R_unique, the mean number of passages it takes, and the share of
queries whose logged top 100 is shorter than the budget (their candidate
list ends early, which favours no one but should be known). Each splitter
is compared with fixed windows with the document-level statistics of
``stats`` and Holm within the family of all those comparisons.

    python -m src.eval.candidate_budget runs/paper2-corpus --dataset legalbenchrag \\
        --n-perm 100000 --out-dir runs/paper2-corpus/tables-perm100k

writes ``candidate_budget_levels.csv`` and ``candidate_budget_comparisons.csv``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.eval import runlog, stats
from src.eval.metrics import cut_to_budget, unique_precision_recall

DEFAULT_BUDGETS = [5_000, 10_000, 25_000]  # 25,000 = what the reranker gets from fixed windows (50 x 500)
BASELINE = "naive"
LEVEL_FIELDS = ["dataset", "chunking", "retriever", "budget", "n_queries", "recall_unique", "mean_passages", "share_short"]
COMPARISON_FIELDS = ["dataset", "retriever", "budget", "baseline", "variant"] + stats.RESULT_FIELDS


def per_query(logged: runlog.LoggedFile, gold: dict, budgets) -> dict:
    """budget -> (query ids, doc ids, R_unique, passages taken, list shorter than budget)."""
    out = {b: ([], [], [], [], []) for b in budgets}
    for log in logged.logs:
        query = gold[(log.dataset, log.query_id)]
        ranked = runlog.as_chunks(runlog.ranking(log, False))
        total = sum(c.end_char - c.start_char for c in ranked)
        for b in budgets:
            cut = cut_to_budget(ranked, b)
            _, recall_u = unique_precision_recall(cut, query.gold_spans, query.doc_id)
            qids, docs, rec, n, short = out[b]
            qids.append(log.query_id)
            docs.append(log.doc_id)
            rec.append(recall_u)
            n.append(len(cut))
            short.append(total < b)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dataset", required=True, help="The collection to read from this run")
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=None, help="Default: the run's seed")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    run_config = runlog.read_run_config(args.run_dir)
    config = dict(run_config["config"], datasets=[args.dataset])
    seed = args.seed if args.seed is not None else run_config.get("seed", 0)
    gold = runlog.read_gold(args.run_dir / runlog.GOLD_FILE)

    values: dict[tuple, dict] = {}  # (chunking, retriever) -> per_query output
    files = [(c, r) for c in config["chunking"] for r in config["retrievers"]]
    for i, logged in enumerate(runlog.logged_files(args.run_dir, config)):
        values[(logged.chunking, logged.retriever)] = per_query(logged, gold, args.budgets)
        print(f"candidate_budget: {args.dataset} read {i + 1}/{len(files)} {logged.chunking} {logged.retriever}", flush=True)

    levels = []
    for (chunking, retriever), by_budget in values.items():
        for b, (qids, _, rec, n, short) in by_budget.items():
            levels.append({"dataset": args.dataset, "chunking": chunking, "retriever": retriever, "budget": b,
                           "n_queries": len(qids), "recall_unique": float(np.mean(rec)),
                           "mean_passages": float(np.mean(n)), "share_short": float(np.mean(short))})

    rng = np.random.default_rng(seed)
    resampler = None
    rows = []
    for retriever in config["retrievers"]:
        for b in args.budgets:
            base = values[(BASELINE, retriever)][b]
            for chunking in config["chunking"]:
                if chunking == BASELINE:
                    continue
                var = values[(chunking, retriever)][b]
                if var[0] != base[0]:
                    raise ValueError(f"{chunking}/{retriever}: queries differ from the baseline")
                if resampler is None:
                    resampler = stats.DocResampler(base[1], args.n_boot, args.n_perm, rng)
                diff = np.array(var[2]) - np.array(base[2])
                sums = resampler.doc_sums(diff)
                low, high = np.quantile(resampler.boot_means(sums), [0.025, 0.975])
                exact = resampler.exact_signs is not None
                p = stats.p_values(np.array([diff.mean()]), resampler.flip_means(sums[:, None], exact), exact)[0]
                rows.append({"dataset": args.dataset, "retriever": retriever, "budget": b, "baseline": BASELINE,
                             "variant": chunking, "n_queries": resampler.n_queries, "n_docs": resampler.n_docs,
                             "mean_diff": float(diff.mean()), "ci_low": float(low), "ci_high": float(high),
                             **stats._counts(diff), "p_value": float(p), "p_exact": exact})
        print(f"candidate_budget: tested {retriever}", flush=True)
    for r, p in zip(rows, stats.holm([r["p_value"] for r in rows])):
        r["p_holm"], r["holm_m"], r["significant"] = float(p), len(rows), bool(p < stats.ALPHA)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, fields, data in (("candidate_budget_levels", LEVEL_FIELDS, levels),
                               ("candidate_budget_comparisons", COMPARISON_FIELDS, rows)):
        with open(args.out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    print(f"Wrote candidate_budget_levels.csv and candidate_budget_comparisons.csv to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
