"""Two cross-encoders on the same first stage (plan step O7).

Run B is made with ``--first-stage-from`` run A and another reranker
(configs/o7_rerank.yaml after configs/o7.yaml), so for every query both
rerank the same top ``rerank_depth`` candidates. This joins the two runs
into one rerank factor with three values, the first stage alone and each
reranker, and runs the paired statistics of step O3 (``src/eval/stats.py``)
on it: every pair of the three, per setting and pooled per retriever over
collections, chunkings and depths of one kind, with Holm within
comparison x metric x kind of depth.

    python -m src.eval.reranker_compare runs/o7-corpus runs/o7-corpus-rerank \
        --labels minilm bge --out runs/o7-corpus-rerank/tables-rerankers

writes ``summary.csv`` (means per configuration and depth),
``stats_comparisons.csv``, ``stats_contrasts.csv`` and
``stats_settings.json`` to ``--out``. Statistics run file by file, so
memory stays bounded for the eleven retrievers of O7.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.eval import runlog, stats, tables


def first_stage(log: runlog.QueryLog) -> list[tuple]:
    return [(c.rank, c.chunk_id, c.score) for c in sorted(log.candidates, key=lambda c: c.rank)]


def relabel(rows: list[dict], label: str, keep_first_stage: bool) -> list[dict]:
    out = []
    for row in rows:
        if row["rerank"]:
            out.append({**row, "rerank": label})
        elif keep_first_stage:
            out.append(row)
    return out


def compare(
    run_a: Path,
    run_b: Path,
    labels: tuple[str, str],
    n_boot: int = stats.DEFAULT_N_BOOT,
    n_perm: int = stats.DEFAULT_N_PERM,
    seed: int | None = None,
    retrievers: list[str] | None = None,
) -> dict[str, list[dict]]:
    config_a, config_b = runlog.read_run_config(run_a), runlog.read_run_config(run_b)
    if config_a["gold_sha256"] != config_b["gold_sha256"]:
        raise SystemExit(f"{run_a} and {run_b} have different gold files")
    config = config_a["config"]
    budgets = config.get("budgets", tables.DEFAULT_BUDGETS)
    gold = runlog.read_gold(Path(run_a) / runlog.GOLD_FILE)
    seed = config_a.get("seed", 0) if seed is None else seed

    files_b = {(f.dataset, f.chunking, f.retriever): f for f in runlog.logged_files(run_b, config_b["config"])}
    comparisons: list[stats.Comparison] = []
    summary: list[dict] = []
    queries: dict[str, tuple[list[str], list[str]]] = {}
    for file_a in runlog.logged_files(run_a, config):
        key = (file_a.dataset, file_a.chunking, file_a.retriever)
        if retrievers and file_a.retriever not in retrievers:
            continue
        file_b = files_b.get(key)
        if file_b is None or True not in file_a.rerank_settings or True not in file_b.rerank_settings:
            print(f"reranker_compare: {' | '.join(key)} is not reranked in both runs, skipped", flush=True)
            continue
        for log_a, log_b in zip(file_a.logs, file_b.logs, strict=True):
            if log_a.query_id != log_b.query_id or first_stage(log_a) != first_stage(log_b):
                raise SystemExit(f"{' | '.join(key)}: query {log_a.query_id} has another first stage in {run_b}")
        rows = relabel(tables.per_query_rows(file_a, gold, config["k_values"], budgets), labels[0], True)
        rows += relabel(tables.per_query_rows(file_b, gold, config["k_values"], budgets), labels[1], False)
        file_queries = stats.dataset_queries(rows)
        for dataset, value in file_queries.items():
            if queries.setdefault(dataset, value) != value:
                raise SystemExit(f"{' | '.join(key)}: queries differ from the other files of {dataset}")
        comparisons += [c for c in stats.paired_comparisons(rows) if c.family == "rerank"]
        summary += tables.summarize(rows)
        print(f"reranker_compare: {' | '.join(key)}, {len(comparisons)} comparisons so far", flush=True)

    rng = np.random.default_rng(seed)
    resamplers = {d: stats.DocResampler(doc_ids, n_boot, n_perm, rng) for d, (_, doc_ids) in queries.items()}
    settings = stats.setting_stats(comparisons, resamplers)
    pooled = stats.pooled_stats(comparisons, resamplers)
    stats._apply_holm(settings, stats.ALPHA)
    stats._apply_holm(pooled, stats.ALPHA)
    return {"summary": summary, "stats_comparisons": settings, "stats_contrasts": pooled, "seed": seed}


def write(results: dict, out_dir: Path, run_a: Path, run_b: Path, labels, n_boot: int, n_perm: int) -> Path:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; pick another --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = {
        "summary": tables.SUMMARY_FIELDS,
        "stats_comparisons": stats.COMPARISON_FIELDS,
        "stats_contrasts": stats.CONTRAST_FIELDS,
    }
    for name, names in fields.items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=names)
            writer.writeheader()
            writer.writerows(results[name])
    settings = {
        "runs": {labels[0]: str(run_a), labels[1]: str(run_b)},
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": results["seed"],
        "alpha": stats.ALPHA,
        "holm_families": list(stats.HOLM_KEYS),
        "rerank_values": ["False (first stage)", *labels],
    }
    (out_dir / "stats_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path, help="Run with the first reranker, e.g. runs/o7-corpus (MiniLM)")
    parser.add_argument("run_b", type=Path, help="Run made with --first-stage-from run_a and another reranker")
    parser.add_argument("--labels", nargs=2, default=["minilm", "bge"], help="Names of the two rerankers")
    parser.add_argument("--out", type=Path, required=True, help="Output directory; must be new or empty")
    parser.add_argument("--retrievers", nargs="+", default=None, help="Only these retrievers (default: all)")
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=None, help="Default: run_a's seed")
    args = parser.parse_args(argv)
    results = compare(args.run_a, args.run_b, tuple(args.labels), args.n_boot, args.n_perm, args.seed, args.retrievers)
    out_dir = write(results, args.out, args.run_a, args.run_b, args.labels, args.n_boot, args.n_perm)
    print(f"Wrote reranker comparison to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
