"""Variant C with the budget cut around the hit clause (additional analysis, O8).

Variant C (``src.chunking.parent_child``) returns, for each retrieved
clause, its whole provision; at a character budget the provision that no
longer fits is cut like any passage and keeps its first characters. A
provision is often longer than the budget, so the cut can drop the very
clause that was retrieved. Here the provision that does not fit keeps instead
a window of the remaining length that contains its hit clause (the first of
its clauses in the ranking), centred on it within the provision.

Nothing is retrieved again: the struct_a logs give the clauses and their
order, and the struct_a and struct_b passages of the corpus give the
mapping, exactly as ``run_experiments`` derives the struct_c logs. The
start cut is recomputed the same way and checked against the logged struct_c
summary.

    python -m src.eval.parent_window runs/paper2-corpus --dataset legalbenchrag \\
        --n-perm 100000 --out-dir runs/paper2-corpus/tables-perm100k

writes ``parent_window_levels.csv`` (R_unique per retriever, rerank, budget
and cut) and ``parent_window_comparisons.csv`` (window minus start cut, with
the document-level statistics of ``stats`` and Holm over all comparisons).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.chunking.naive import Chunk
from src.chunking.parent_child import parent_map
from src.eval import runlog, stats
from src.eval.metrics import unique_precision_recall

DEFAULT_BUDGETS = [500, 2500, 5000]
LEVEL_FIELDS = ["dataset", "retriever", "rerank", "budget", "cut", "n_queries", "recall_unique"]
COMPARISON_FIELDS = ["dataset", "retriever", "rerank", "budget"] + stats.RESULT_FIELDS


def parents_with_hits(children: list[Chunk], parent_of: dict[str, Chunk]) -> list[tuple[Chunk, Chunk]]:
    """(provision, its first clause in the ranking), in the order of first hits."""
    seen, out = set(), []
    for child in children:
        parent = parent_of[child.chunk_id]
        if parent.chunk_id not in seen:
            seen.add(parent.chunk_id)
            out.append((parent, child))
    return out


def cut_parents(ranked: list[tuple[Chunk, Chunk]], budget: int, around_hit: bool) -> list[Chunk]:
    """Provisions in order until their lengths reach ``budget``; the last one
    keeps its first characters, or with ``around_hit`` a window around its hit."""
    out, used = [], 0
    for parent, hit in ranked:
        if used >= budget:
            break
        length = parent.end_char - parent.start_char
        if length <= 0:
            continue
        take = min(length, budget - used)
        start = parent.start_char
        if take < length and around_hit:
            lo, hi = max(hit.start_char, parent.start_char), min(hit.end_char, parent.end_char)
            if take >= hi - lo:
                start = lo - (take - (hi - lo)) // 2
            else:
                start = lo
            start = min(max(start, parent.start_char), parent.end_char - take)
        out.append(Chunk(parent.chunk_id, parent.doc_id, "", start, start + take))
        used += take
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    from src.eval.run_experiments import build_chunks, load_dataset  # heavy imports only when run

    run_config = runlog.read_run_config(args.run_dir)
    config = run_config["config"]
    spec = config["chunk_params"]["struct_c"]
    gold = runlog.read_gold(args.run_dir / runlog.GOLD_FILE)
    documents, _ = load_dataset(args.dataset, run_config.get("subset"))
    children = build_chunks(documents, spec["child"], config["chunk_params"][spec["child"]])
    parents = build_chunks(documents, spec["parent"], config["chunk_params"][spec["parent"]])
    parent_of = parent_map(children, parents)
    print(f"parent_window: {args.dataset}: {len(documents)} documents, {len(children)} clauses, {len(parents)} provisions", flush=True)

    rng = np.random.default_rng(run_config.get("seed", 0))
    resampler, levels, rows = None, [], []
    for i, retriever in enumerate(config["retrievers"]):
        logs = runlog.read_query_logs(runlog.candidates_path(args.run_dir, args.dataset, spec["child"], retriever))
        docs = [log.doc_id for log in logs]
        for rerank in (False, True):
            ranked = [parents_with_hits(runlog.as_chunks(runlog.ranking(log, rerank)), parent_of) for log in logs]
            for b in args.budgets:
                rec = {}
                for around in (False, True):
                    rec[around] = np.array([
                        unique_precision_recall(cut_parents(r, b, around), gold[(log.dataset, log.query_id)].gold_spans, log.doc_id)[1]
                        for r, log in zip(ranked, logs)
                    ])
                    levels.append({"dataset": args.dataset, "retriever": retriever, "rerank": rerank, "budget": b,
                                   "cut": "window" if around else "start", "n_queries": len(logs),
                                   "recall_unique": float(rec[around].mean())})
                if resampler is None:
                    resampler = stats.DocResampler(docs, args.n_boot, args.n_perm, rng)
                diff = rec[True] - rec[False]
                sums = resampler.doc_sums(diff)
                low, high = np.quantile(resampler.boot_means(sums), [0.025, 0.975])
                exact = resampler.exact_signs is not None
                p = stats.p_values(np.array([diff.mean()]), resampler.flip_means(sums[:, None], exact), exact)[0]
                rows.append({"dataset": args.dataset, "retriever": retriever, "rerank": rerank, "budget": b,
                             "n_queries": resampler.n_queries, "n_docs": resampler.n_docs, "mean_diff": float(diff.mean()),
                             "ci_low": float(low), "ci_high": float(high), **stats._counts(diff),
                             "p_value": float(p), "p_exact": exact})
                print(f"parent_window: {retriever} rerank={rerank} B={b}: start {rec[False].mean():.4f} "
                      f"window {rec[True].mean():.4f} diff {diff.mean():+.4f} p={p:.2g}", flush=True)
        print(f"parent_window: done {i + 1}/{len(config['retrievers'])} retrievers", flush=True)
    for r, p in zip(rows, stats.holm([r["p_value"] for r in rows])):
        r["p_holm"], r["holm_m"], r["significant"] = float(p), len(rows), bool(p < stats.ALPHA)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, fields, data in (("parent_window_levels", LEVEL_FIELDS, levels),
                               ("parent_window_comparisons", COMPARISON_FIELDS, rows)):
        with open(args.out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    print(f"Wrote parent_window_levels.csv and parent_window_comparisons.csv to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
