"""Per-query run logs (plan step O1).

A run directory holds everything needed to recompute any metric without
re-embedding the corpus::

    runs/<run_id>/
        run_config.json      config, sample, seed, model revisions, library versions
        gold.jsonl           one line per query: gold doc and character spans
        candidates/<dataset>__<chunking>__<retriever>.jsonl
                             one line per query: first-stage candidates
        results.csv          mean P_k / R_k per configuration, computed from the logs

A candidates file stores, for every query, the first-stage ranking down to
``candidate_depth`` (100 by default) and the cross-encoder score of the top
``rerank_depth`` candidates (50 by default, as in paper 1). Each evaluated
configuration is a view of that list:

- without reranking, depth k: the first k candidates by first-stage rank;
- with reranking, depth k: the top ``rerank_depth`` candidates ordered by
  rerank score (ties keep first-stage order), then the first k.

This is the same ordering ``RerankingRetriever.query`` returns, since both
use ``rerank_order``. One file therefore covers both rerank settings and
every k of paper 1's grid, plus the deeper candidate lists that O4 needs.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from src.chunking.naive import Chunk
from src.data.schema import GoldSpan, Query
from src.eval.metrics import precision_recall
from src.retrieval.base import Retriever
from src.retrieval.reranker import rerank_order

DEFAULT_CANDIDATE_DEPTH = 100
DEFAULT_RERANK_DEPTH = 50
RETRIEVAL_SCOPES = ("corpus", "document")

RUN_CONFIG_FILE = "run_config.json"
GOLD_FILE = "gold.jsonl"
CANDIDATES_DIR = "candidates"
RESULTS_FILE = "results.csv"

RESULT_FIELDS = ["dataset", "chunking", "retriever", "rerank", "k", "precision", "recall", "n_queries"]

# question, passage texts -> one rerank score per passage
RerankFn = Callable[[str, list[str]], Sequence[float]]


@dataclass(frozen=True)
class Candidate:
    rank: int  # first-stage rank, 1-based
    chunk_id: str
    doc_id: str
    start: int
    end: int
    score: float  # first-stage score (BM25, cosine or RRF)
    rerank_rank: int | None = None  # 1-based, only for the top rerank_depth
    rerank_score: float | None = None


@dataclass(frozen=True)
class QueryLog:
    dataset: str
    query_id: str
    source: str  # sub-collection, e.g. "legalbenchrag_maud" or "cuad"
    doc_id: str  # gold document
    candidates: list[Candidate]
    first_stage_ms: float
    rerank_ms: float | None = None


def candidates_path(run_dir: Path, dataset: str, chunking: str, retriever: str) -> Path:
    return Path(run_dir) / CANDIDATES_DIR / f"{dataset}__{chunking}__{retriever}.jsonl"


def parse_candidates_filename(path: Path) -> tuple[str, str, str]:
    parts = Path(path).stem.split("__")
    if len(parts) != 3:
        raise ValueError(f"Unexpected candidates file name: {path.name}")
    return parts[0], parts[1], parts[2]


# --- collecting -----------------------------------------------------------


def collect_query_log(
    retriever: Retriever,
    query: Query,
    dataset: str,
    candidate_depth: int = DEFAULT_CANDIDATE_DEPTH,
    rerank_fn: RerankFn | None = None,
    rerank_depth: int = DEFAULT_RERANK_DEPTH,
    scope: str = "corpus",
) -> QueryLog:
    """Runs one query through a first-stage retriever (and the reranker,
    if given) and keeps every score and rank needed later. With scope
    "corpus" the retriever ranks every loaded passage of the dataset; with
    "document" only the passages of the query's gold document."""
    if scope not in RETRIEVAL_SCOPES:
        raise ValueError(f"Unknown retrieval scope '{scope}'; known: {', '.join(RETRIEVAL_SCOPES)}")
    doc_id = query.doc_id if scope == "document" else None
    started = time.perf_counter()
    first_stage = retriever.query(query.question, candidate_depth, doc_id)
    first_stage_ms = (time.perf_counter() - started) * 1000

    rerank_rank, rerank_scores, rerank_ms = _rerank(
        query.question, [sc.chunk.text for sc in first_stage], rerank_fn, rerank_depth
    )
    candidates = [
        Candidate(
            rank=index + 1,
            chunk_id=sc.chunk.chunk_id,
            doc_id=sc.chunk.doc_id,
            start=sc.chunk.start_char,
            end=sc.chunk.end_char,
            score=float(sc.score),
            rerank_rank=rerank_rank.get(index),
            rerank_score=rerank_scores[index] if index in rerank_rank else None,
        )
        for index, sc in enumerate(first_stage)
    ]
    return QueryLog(
        dataset=dataset,
        query_id=query.query_id,
        source=query.source,
        doc_id=query.doc_id,
        candidates=candidates,
        first_stage_ms=first_stage_ms,
        rerank_ms=rerank_ms,
    )


def _rerank(
    question: str, texts: list[str], rerank_fn: RerankFn | None, rerank_depth: int
) -> tuple[dict[int, int], list[float], float | None]:
    """Rerank scores of the first ``rerank_depth`` texts (in first-stage
    order), their 1-based rerank ranks by first-stage index, and the time."""
    if rerank_fn is None:
        return {}, [], None
    head = texts[:rerank_depth]
    rerank_scores: list[float] = []
    started = time.perf_counter()
    if head:  # the cross-encoder is not called on an empty list
        rerank_scores = [float(s) for s in rerank_fn(question, head)]
    rerank_ms = (time.perf_counter() - started) * 1000
    if len(rerank_scores) != len(head):
        raise ValueError(f"rerank_fn returned {len(rerank_scores)} scores for {len(head)} passages")
    rerank_rank = {index: position for position, index in enumerate(rerank_order(rerank_scores), start=1)}
    return rerank_rank, rerank_scores, rerank_ms


def rerank_logged(
    log: QueryLog, question: str, text_of: dict[str, str], rerank_fn: RerankFn | None, rerank_depth: int
) -> QueryLog:
    """The same query log with the rerank scores of another cross-encoder
    (plan step O7): the first-stage candidates, scores and time are kept;
    ``text_of`` maps chunk_id to the passage text the reranker reads."""
    first_stage = sorted(log.candidates, key=lambda c: c.rank)
    rerank_rank, rerank_scores, rerank_ms = _rerank(
        question, [text_of[c.chunk_id] for c in first_stage], rerank_fn, rerank_depth
    )
    candidates = [
        replace(
            c,
            rerank_rank=rerank_rank.get(index),
            rerank_score=rerank_scores[index] if index in rerank_rank else None,
        )
        for index, c in enumerate(first_stage)
    ]
    return replace(log, candidates=candidates, rerank_ms=rerank_ms)


# --- views ----------------------------------------------------------------


def ranking(log: QueryLog, rerank: bool) -> list[Candidate]:
    """The ranked list a configuration returns, before cutting at k."""
    if not rerank:
        return sorted(log.candidates, key=lambda c: c.rank)
    reranked = [c for c in log.candidates if c.rerank_rank is not None]
    if log.candidates and not reranked:
        raise ValueError(f"Query {log.query_id} has no rerank scores; the run was made without reranking")
    return sorted(reranked, key=lambda c: c.rerank_rank)


def as_chunks(candidates: Iterable[Candidate]) -> list[Chunk]:
    """Metric functions take Chunks; text is not needed for character overlap."""
    return [
        Chunk(chunk_id=c.chunk_id, doc_id=c.doc_id, text="", start_char=c.start, end_char=c.end)
        for c in candidates
    ]


def has_rerank(logs: Sequence[QueryLog]) -> bool:
    return any(c.rerank_rank is not None for log in logs for c in log.candidates)


def summarize(
    logs: Sequence[QueryLog],
    gold: dict[tuple[str, str], Query],
    chunking: str,
    retriever: str,
    k_values: Sequence[int],
    rerank_settings: Sequence[bool],
) -> list[dict]:
    """Mean P_k / R_k (paper 1, equation 2) per (rerank, k), in the format
    of results.csv. Queries keep their log order, as in the original runner."""
    if not logs:
        return []
    dataset = logs[0].dataset
    rows = []
    for rerank in rerank_settings:
        rankings = []
        for log in logs:
            if log.dataset != dataset:
                raise ValueError("summarize() expects logs from a single dataset")
            rankings.append((ranking(log, rerank), gold[(log.dataset, log.query_id)]))
        for k in k_values:
            precisions, recalls = [], []
            for ranked, query in rankings:
                p, r = precision_recall(as_chunks(ranked[:k]), query.gold_spans, query.doc_id)
                precisions.append(p)
                recalls.append(r)
            rows.append(
                {
                    "dataset": dataset,
                    "chunking": chunking,
                    "retriever": retriever,
                    "rerank": rerank,
                    "k": k,
                    "precision": sum(precisions) / len(precisions),
                    "recall": sum(recalls) / len(recalls),
                    "n_queries": len(logs),
                }
            )
    return rows


# --- reading and writing --------------------------------------------------


def _write_lines_atomic(path: Path, lines: Iterable[str]) -> None:
    """Writes to a temporary file first, so an interrupted run never leaves
    a half-written log that a resumed run would treat as finished."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line)
            f.write("\n")
    os.replace(tmp, path)


def _check_unique(keys: Iterable[tuple[str, str]], what: str) -> None:
    seen = set()
    for key in keys:
        if key in seen:
            raise ValueError(f"Duplicate query {key} in {what}")
        seen.add(key)


def write_query_logs(path: Path, logs: Sequence[QueryLog]) -> None:
    _check_unique(((log.dataset, log.query_id) for log in logs), str(path))
    _write_lines_atomic(path, (json.dumps(asdict(log), ensure_ascii=False) for log in logs))


def read_query_logs(path: Path) -> list[QueryLog]:
    logs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            record["candidates"] = [Candidate(**c) for c in record["candidates"]]
            logs.append(QueryLog(**record))
    return logs


def gold_lines(dataset_queries: dict[str, list[Query]]) -> list[str]:
    lines = []
    for dataset, queries in dataset_queries.items():
        for q in queries:
            record = {
                "dataset": dataset,
                "query_id": q.query_id,
                "source": q.source,
                "doc_id": q.doc_id,
                "question": q.question,
                "spans": [[g.start_char, g.end_char] for g in q.gold_spans],
            }
            lines.append(json.dumps(record, ensure_ascii=False))
    return lines


def write_gold(path: Path, dataset_queries: dict[str, list[Query]]) -> None:
    _check_unique(((d, q.query_id) for d, qs in dataset_queries.items() for q in qs), str(path))
    _write_lines_atomic(path, gold_lines(dataset_queries))


def read_gold(path: Path) -> dict[tuple[str, str], Query]:
    gold: dict[tuple[str, str], Query] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            gold[(r["dataset"], r["query_id"])] = Query(
                query_id=r["query_id"],
                doc_id=r["doc_id"],
                question=r["question"],
                gold_spans=[GoldSpan(start_char=s, end_char=e) for s, e in r["spans"]],
                source=r["source"],
            )
    return gold


def read_run_config(run_dir: Path) -> dict:
    with open(Path(run_dir) / RUN_CONFIG_FILE, encoding="utf-8") as f:
        return json.load(f)


def write_run_config(run_dir: Path, run_config: dict) -> None:
    _write_lines_atomic(Path(run_dir) / RUN_CONFIG_FILE, [json.dumps(run_config, indent=2, ensure_ascii=False)])


@dataclass(frozen=True)
class LoggedFile:
    dataset: str
    chunking: str
    retriever: str
    logs: list[QueryLog]
    rerank_settings: list[bool]  # the configured ones the logs can serve


def logged_files(run_dir: Path, config: dict) -> Iterable[LoggedFile]:
    """The run's candidates files, in config order; missing ones are skipped."""
    for dataset in config["datasets"]:
        for chunking in config["chunking"]:
            for retriever in config["retrievers"]:
                path = candidates_path(run_dir, dataset, chunking, retriever)
                if not path.exists():
                    continue
                logs = read_query_logs(path)
                rerank_settings = [r for r in config["rerank"] if not r or has_rerank(logs)]
                yield LoggedFile(dataset, chunking, retriever, logs, rerank_settings)


def summarize_run(run_dir: Path) -> list[dict]:
    """Recomputes results.csv rows from a run directory alone."""
    run_dir = Path(run_dir)
    config = read_run_config(run_dir)["config"]
    gold = read_gold(run_dir / GOLD_FILE)
    rows = []
    for f in logged_files(run_dir, config):
        rows.extend(summarize(f.logs, gold, f.chunking, f.retriever, config["k_values"], f.rerank_settings))
    return rows


def write_results(path: Path, rows: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
