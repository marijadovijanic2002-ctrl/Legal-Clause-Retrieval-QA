"""Gold text the reranker lifts from deep first-stage ranks (plan step O4.3).

    python -m src.eval.rerank_lift --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed

Paper 1 saw LEGAL-BERT gain from reranking and could not tell how much of
the gain came from passages deep in its candidate list. For each query and
cut of the reranked list (k in 1, 5, 10 and budgets), the cut's passages are
split by their first-stage rank: shallow (rank <= SHALLOW, i.e. already in
the first-stage top 10) and deep (rank 11-50, reachable only by
reranking). ``lifted`` is the share of the query's gold characters covered
by deep passages and by no shallow passage of the same cut; ``any_lift``
marks queries with lifted > 0. ``recall_unique`` is the cut's R_unique, so
lifted / recall_unique is the part of the reranked recall that came from
depth.

Each dataset is read from its main scope (LegalBench-RAG: corpus, CUAD:
document). Writes ``runs/rerank-lift/{per_setting,summary}.csv``; run
files are only read.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from src.eval import runlog
from src.eval.metrics import cut_to_budget, intersection_length, merge_intervals, total_length

MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
SHALLOW = 10
K_VALUES = (1, 5, 10)
BUDGETS = (500, 2500, 5000)
FIELDS = ["dataset", "chunking", "retriever", "cut", "depth", "n_queries", "recall_unique", "lifted", "any_lift",
          "lifted_share_of_recall"]


def _covered(chunks, doc_id: str) -> list[tuple[int, int]]:
    return merge_intervals((c.start_char, c.end_char) for c in chunks if c.doc_id == doc_id)


def lift(cut_candidates: list[runlog.Candidate], gold: list[tuple[int, int]], doc_id: str) -> tuple[float, float]:
    """(R_unique of the cut, share of gold covered only by deep passages)."""
    total = total_length(gold)
    if not total:
        return 0.0, 0.0
    chunks = runlog.as_chunks(cut_candidates)
    by_rank = {c.chunk_id: c.rank for c in cut_candidates}
    shallow = _covered([c for c in chunks if by_rank[c.chunk_id] <= SHALLOW], doc_id)
    all_cov = _covered(chunks, doc_id)
    recall = intersection_length(all_cov, gold) / total
    only_deep = recall - intersection_length(shallow, gold) / total
    return recall, max(0.0, only_deep)


def cuts(ranked: list[runlog.Candidate]) -> list[tuple[str, int, list[runlog.Candidate]]]:
    chunks = runlog.as_chunks(ranked)
    by_id = {c.chunk_id: c for c in ranked}
    out = [("k", k, ranked[:k]) for k in K_VALUES]
    for b in BUDGETS:
        kept = cut_to_budget(chunks, b)
        # A budget cut may shorten the last passage: keep its candidate rank, use the cut offsets.
        out.append(("chars", b, [runlog.Candidate(rank=by_id[c.chunk_id].rank, chunk_id=c.chunk_id, doc_id=c.doc_id,
                                                  start=c.start_char, end=c.end_char, score=0.0) for c in kept]))
    return out


def settings(run_dir: Path, dataset: str, log) -> list[dict]:
    config = runlog.read_run_config(run_dir)["config"]
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    rows = []
    for logged in runlog.logged_files(run_dir, config):
        if logged.dataset != dataset or True not in logged.rerank_settings:
            continue
        acc: dict[tuple[str, int], list[tuple[float, float]]] = {}
        for qlog in logged.logs:
            query = gold[(qlog.dataset, qlog.query_id)]
            spans = merge_intervals((g.start_char, g.end_char) for g in query.gold_spans)
            for cut, depth, cand in cuts(runlog.ranking(qlog, True)):
                acc.setdefault((cut, depth), []).append(lift(cand, spans, query.doc_id))
        for (cut, depth), values in acc.items():
            n = len(values)
            recall = sum(v[0] for v in values) / n
            lifted = sum(v[1] for v in values) / n
            rows.append({"dataset": dataset, "chunking": logged.chunking, "retriever": logged.retriever, "cut": cut,
                         "depth": depth, "n_queries": n, "recall_unique": recall, "lifted": lifted,
                         "any_lift": sum(v[1] > 0 for v in values) / n,
                         "lifted_share_of_recall": lifted / recall if recall else 0.0})
        log(f"rerank_lift: {dataset}/{logged.chunking}/{logged.retriever}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/rerank-lift"))
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    runs = {"corpus": args.corpus, "document": args.doc}
    started = time.time()
    rows = []
    for dataset, scope in MAIN_SCOPE.items():
        rows += settings(runs[scope], dataset, log)
        log(f"rerank_lift: {dataset} done ({time.time() - started:.0f} s)")
    args.out.mkdir(parents=True, exist_ok=False)
    with open(args.out / "per_setting.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    log(f"rerank_lift: wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
