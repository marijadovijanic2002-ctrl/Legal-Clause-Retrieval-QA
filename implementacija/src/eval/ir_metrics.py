"""Standard IR metrics over a run's logs (plan step O6, journal appendix).

    python -m src.eval.ir_metrics runs/paper2-corpus

A passage's relevance to a query is defined two ways:

- binary: the passage overlaps a gold span of the query's document;
- graded: the share of the passage's characters that are gold (0 to 1).

For each configuration (dataset, chunking, retriever, rerank) and query:

- nDCG@10, binary and graded. The ideal ranking is built from every passage
  of the gold document, not only from the logged candidates, so a query
  whose gold text no retriever reaches still has its full ideal gain. For
  a derived chunking (variant C) the passages are its parents (variant B),
  which is what it returns.
- MRR@10: reciprocal rank of the first binary-relevant passage, 0 if none.
- Document recall@k for k in 1, 5, 10: the gold document is among the
  documents of the top k passages. In document scope it is 1 by design.

Overlapping passages (fixed windows, RCTS) each count, as in R_k; these
metrics have no distinct-coverage correction, which is why the paper's main
measure is R_unique.

Writes ``runs/<id>/ir_metrics/{per_query,summary}.csv``; existing run files
are only read.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections.abc import Sequence
from pathlib import Path

from src.chunking.naive import Chunk
from src.data.schema import Query
from src.eval import runlog
from src.eval.metrics import intersection_length, merge_intervals

OUT_DIR = "ir_metrics"
DEPTH = 10
DOC_K = (1, 5, 10)
CONFIG_FIELDS = ["dataset", "chunking", "retriever", "rerank"]
METRICS = ["ndcg_binary", "ndcg_graded", "mrr", *[f"doc_recall_{k}" for k in DOC_K]]
PER_QUERY_FIELDS = CONFIG_FIELDS + ["query_id", "source", "doc_id", "n_relevant", *METRICS]
SUMMARY_FIELDS = CONFIG_FIELDS + ["n_queries", *METRICS]


def gold_intervals(query: Query) -> list[tuple[int, int]]:
    return merge_intervals((g.start_char, g.end_char) for g in query.gold_spans)


def graded_gain(doc_id: str, start: int, end: int, query: Query, gold: Sequence[tuple[int, int]]) -> float:
    """Share of the passage's characters that are gold; 0 for another document."""
    if doc_id != query.doc_id or end <= start:
        return 0.0
    return intersection_length([(start, end)], gold) / (end - start)


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:DEPTH]))


def ndcg(gains: Sequence[float], ideal: Sequence[float]) -> float:
    best = dcg(sorted(ideal, reverse=True))
    return dcg(gains) / best if best > 0 else 0.0


def mrr(binary: Sequence[float]) -> float:
    for i, g in enumerate(binary[:DEPTH]):
        if g > 0:
            return 1.0 / (i + 1)
    return 0.0


def doc_recall(doc_ids: Sequence[str], gold_doc: str, k: int) -> float:
    return float(gold_doc in doc_ids[:k])


def query_row(ranked: Sequence[runlog.Candidate], query: Query, doc_passages: Sequence[Chunk]) -> dict:
    gold = gold_intervals(query)
    graded = [graded_gain(c.doc_id, c.start, c.end, query, gold) for c in ranked[:DEPTH]]
    binary = [float(g > 0) for g in graded]
    ideal_graded = [graded_gain(p.doc_id, p.start_char, p.end_char, query, gold) for p in doc_passages]
    ideal_binary = [float(g > 0) for g in ideal_graded]
    doc_ids = [c.doc_id for c in ranked[: max(DOC_K)]]
    return {
        "n_relevant": int(sum(ideal_binary)),
        "ndcg_binary": ndcg(binary, ideal_binary),
        "ndcg_graded": ndcg(graded, ideal_graded),
        "mrr": mrr(binary),
        **{f"doc_recall_{k}": doc_recall(doc_ids, query.doc_id, k) for k in DOC_K},
    }


def summarize(rows: Sequence[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[f] for f in CONFIG_FIELDS), []).append(row)
    out = []
    for key, group in groups.items():
        summary = dict(zip(CONFIG_FIELDS, key))
        summary["n_queries"] = len(group)
        for metric in METRICS:
            summary[metric] = sum(r[metric] for r in group) / len(group)
        out.append(summary)
    return out


def passages_by_doc(run_config: dict, dataset: str, chunking: str, doc_ids: set[str]) -> dict[str, list[Chunk]]:
    """Every passage of the gold documents, built as the runner built them."""
    from src.eval.run_experiments import load_dataset, passages

    documents, _ = load_dataset(dataset, run_config.get("subset"))
    documents = {d: doc for d, doc in documents.items() if d in doc_ids}
    by_doc: dict[str, list[Chunk]] = {}
    for chunk in passages(documents, chunking, run_config["config"]):
        by_doc.setdefault(chunk.doc_id, []).append(chunk)
    return by_doc


def build(run_dir: Path, log=print) -> tuple[list[dict], list[dict]]:
    run_config = runlog.read_run_config(run_dir)
    config = run_config["config"]
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    files = list(runlog.logged_files(run_dir, config))
    passage_cache: dict[tuple[str, str], dict[str, list[Chunk]]] = {}
    rows: list[dict] = []
    started = time.time()
    for i, logged in enumerate(files, 1):
        key = (logged.dataset, logged.chunking)
        if key not in passage_cache:
            doc_ids = {q.doc_id for (ds, _), q in gold.items() if ds == logged.dataset}
            passage_cache[key] = passages_by_doc(run_config, logged.dataset, logged.chunking, doc_ids)
            log(f"ir_metrics: passages {logged.dataset}/{logged.chunking}: "
                f"{sum(map(len, passage_cache[key].values()))} in {len(passage_cache[key])} documents")
        by_doc = passage_cache[key]
        for rerank in logged.rerank_settings:
            for qlog in logged.logs:
                query = gold[(qlog.dataset, qlog.query_id)]
                ranked = runlog.ranking(qlog, rerank)
                rows.append({
                    "dataset": logged.dataset, "chunking": logged.chunking, "retriever": logged.retriever,
                    "rerank": rerank, "query_id": qlog.query_id, "source": qlog.source, "doc_id": qlog.doc_id,
                    **query_row(ranked, query, by_doc.get(query.doc_id, [])),
                })
        log(f"ir_metrics: {i}/{len(files)} {logged.dataset}/{logged.chunking}/{logged.retriever} "
            f"({time.time() - started:.0f} s)")
    return rows, summarize(rows)


def write(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    rows, summary = build(args.run_dir, log)
    out = args.run_dir / OUT_DIR
    out.mkdir(exist_ok=True)
    write(out / "per_query.csv", rows, PER_QUERY_FIELDS)
    write(out / "summary.csv", summary, SUMMARY_FIELDS)
    log(f"ir_metrics: wrote {len(rows)} rows and {len(summary)} configurations to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
