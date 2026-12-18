"""Samples for the error analysis (plan step O11.1).

    python -m src.eval.error_sample --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out annotations/o11

Each dataset is read from its main scope (LegalBench-RAG: corpus, CUAD:
document; Odluke, 17. 12. 2026). Two samples, drawn with a fixed seed and
split evenly between the datasets:

- **demoted**: a passage that overlaps the query's gold spans, was in the
  first-stage top K and is not in the reranked top K (K = 5), for any
  retriever and for fixed windows or variant A;
- **missed**: a gold span (merged per query) of which no configuration of
  the run (every chunking, retriever and rerank setting) returns a single
  character in its top 10.

Writes ``demoted.csv`` and ``missed.csv`` with the text an annotator needs
(question, passage or span with context) and an empty ``cause`` column. The
causes to choose from are in CAUSES (plan O11.2). Run files are only read.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from collections import defaultdict
from pathlib import Path

from src.eval import runlog
from src.eval.metrics import intersection_length, merge_intervals

MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
K = 5
MISS_DEPTH = 10
CONTEXT = 300
DEMOTED_CHUNKINGS = ("naive", "struct_a")
CAUSES = (
    "general_answer",      # a general provision instead of the specific clause
    "boundary_cut",        # the passage boundary cuts the clause
    "needs_definition",    # needs a definition or cross-reference outside the passage
    "lexical_mismatch",    # query and text use different words
    "other",
)
DEMOTED_FIELDS = ["sample_id", "dataset", "source", "query_id", "question", "chunking", "retriever",
                  "first_rank", "rerank_rank", "gold_share", "passage", "context_before", "context_after", "cause", "comment"]
MISSED_FIELDS = ["sample_id", "dataset", "source", "query_id", "question", "span_start", "span_end",
                 "span", "context_before", "context_after", "cause", "comment"]


def demoted_candidates(logged: runlog.LoggedFile, gold: dict) -> list[dict]:
    """Gold-overlapping passages in the first-stage top K that reranking pushes out of the top K."""
    out = []
    for log in logged.logs:
        query = gold[(log.dataset, log.query_id)]
        spans = merge_intervals((g.start_char, g.end_char) for g in query.gold_spans)
        reranked = runlog.ranking(log, True)
        kept = {c.chunk_id for c in reranked[:K]}
        for c in log.candidates[:K]:
            if c.doc_id != query.doc_id or c.chunk_id in kept:
                continue
            overlap = intersection_length([(c.start, c.end)], spans)
            if overlap:
                out.append({"dataset": log.dataset, "source": log.source, "query_id": log.query_id,
                            "chunking": logged.chunking, "retriever": logged.retriever, "doc_id": c.doc_id,
                            "start": c.start, "end": c.end, "first_rank": c.rank, "rerank_rank": c.rerank_rank,
                            "gold_share": round(overlap / max(1, c.end - c.start), 3)})
    return out


def covered_spans(run_dir: Path, dataset: str, gold: dict, log=print) -> dict[str, list[tuple[int, int]]]:
    """Per query: characters of its gold document returned in any configuration's top MISS_DEPTH."""
    config = runlog.read_run_config(run_dir)["config"]
    covered: dict[str, list[tuple[int, int]]] = defaultdict(list)
    files = [f for f in runlog.logged_files(run_dir, config) if f.dataset == dataset]
    for i, logged in enumerate(files, 1):
        for rerank in logged.rerank_settings:
            for qlog in logged.logs:
                doc = gold[(qlog.dataset, qlog.query_id)].doc_id
                covered[qlog.query_id] += [(c.start, c.end) for c in runlog.ranking(qlog, rerank)[:MISS_DEPTH] if c.doc_id == doc]
        log(f"error_sample: coverage {dataset} {i}/{len(files)}")
    return {q: merge_intervals(ivs) for q, ivs in covered.items()}


def missed_spans(gold: dict, dataset: str, covered: dict[str, list[tuple[int, int]]]) -> list[dict]:
    out = []
    for (ds, query_id), query in gold.items():
        if ds != dataset:
            continue
        for start, end in merge_intervals((g.start_char, g.end_char) for g in query.gold_spans):
            if end > start and intersection_length([(start, end)], covered.get(query_id, [])) == 0:
                out.append({"dataset": ds, "source": query.source, "query_id": query_id, "doc_id": query.doc_id,
                            "start": start, "end": end})
    return out


def with_text(row: dict, documents: dict, question: str) -> dict:
    text = documents[row["doc_id"]].text
    s, e = row["start"], row["end"]
    return {**row, "question": question, "text": text[s:e],
            "context_before": text[max(0, s - CONTEXT):s], "context_after": text[e:e + CONTEXT]}


def sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    return rng.sample(rows, min(n, len(rows)))


def main(argv: list[str] | None = None) -> int:
    from src.eval.run_experiments import load_dataset

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-demoted", type=int, default=40, help="Total, split evenly between datasets")
    parser.add_argument("--n-missed", type=int, default=40, help="Total, split evenly between datasets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    runs = {"corpus": args.corpus, "document": args.doc}
    rng = random.Random(args.seed)
    started = time.time()
    demoted_out, missed_out = [], []
    for dataset, scope in MAIN_SCOPE.items():
        run_dir = runs[scope]
        gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
        config = runlog.read_run_config(run_dir)["config"]
        demoted = []
        for logged in runlog.logged_files(run_dir, config):
            if logged.dataset == dataset and logged.chunking in DEMOTED_CHUNKINGS and True in logged.rerank_settings:
                demoted += demoted_candidates(logged, gold)
        log(f"error_sample: {dataset}: {len(demoted)} demoted passages ({time.time() - started:.0f} s)")
        missed = missed_spans(gold, dataset, covered_spans(run_dir, dataset, gold, log))
        log(f"error_sample: {dataset}: {len(missed)} gold spans missed by every configuration ({time.time() - started:.0f} s)")
        documents, _ = load_dataset(dataset, runlog.read_run_config(run_dir).get("subset"))
        question = {qid: q.question for (ds, qid), q in gold.items() if ds == dataset}
        for row in sample(demoted, args.n_demoted // 2, rng):
            row = with_text(row, documents, question[row["query_id"]])
            demoted_out.append({**{f: row.get(f, "") for f in DEMOTED_FIELDS}, "passage": row["text"]})
        for row in sample(missed, args.n_missed // 2, rng):
            row = with_text(row, documents, question[row["query_id"]])
            missed_out.append({**{f: row.get(f, "") for f in MISSED_FIELDS},
                               "span_start": row["start"], "span_end": row["end"], "span": row["text"]})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows, fields in (("demoted", demoted_out, DEMOTED_FIELDS), ("missed", missed_out, MISSED_FIELDS)):
        for i, row in enumerate(rows, 1):
            row["sample_id"] = f"{name}-{i:03d}"
        with open(args.out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        log(f"error_sample: wrote {len(rows)} rows to {args.out / f'{name}.csv'}")
    log(f"error_sample: causes to choose from: {', '.join(CAUSES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
