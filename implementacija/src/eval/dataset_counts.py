"""Queries, documents and distractors per sub-collection (plan step O5.4).

    python -m src.eval.dataset_counts runs/paper2-corpus

For each dataset and sub-collection of a run: number of queries, number of
gold documents (documents with at least one query), number of documents of
that sub-collection in the index, and the number of distractors a query
faces in each scope. In corpus scope a query ranks every document of its
dataset, so its distractors are all other documents of the dataset; in
document scope it ranks only its own document, so there are none. Also the
mean length in characters of the documents in the index and of the gold
spans (each span once per query that cites it).

Writes ``runs/<id>/dataset_counts.csv`` (or ``--out``); run files are only read.

    python -m src.eval.dataset_counts runs/paper2-corpus --out runs/paper2-corpus/dataset_counts_lengths.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from src.eval import runlog

FIELDS = ["dataset", "source", "n_queries", "n_gold_documents", "n_documents", "corpus_distractors", "document_distractors"]
LENGTH_FIELDS = ["mean_doc_chars", "n_spans", "mean_span_chars"]


def _mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else float("nan")


def counts(gold: dict, documents_by_dataset: dict[str, dict[str, str]],
           doc_chars: dict[str, dict[str, int]] | None = None) -> list[dict]:
    """``documents_by_dataset``: dataset -> {doc_id: source}. With ``doc_chars``
    (dataset -> {doc_id: length}) the rows also carry LENGTH_FIELDS."""
    queries: Counter = Counter()
    gold_docs: dict[tuple[str, str], set[str]] = defaultdict(set)
    spans: dict[tuple[str, str], list[int]] = defaultdict(list)
    for (dataset, _), query in gold.items():
        queries[(dataset, query.source)] += 1
        gold_docs[(dataset, query.source)].add(query.doc_id)
        spans[(dataset, query.source)] += [s.end_char - s.start_char for s in query.gold_spans]

    def lengths(dataset: str, doc_ids, span_keys) -> dict:
        if doc_chars is None:
            return {}
        span_lengths = [n for k in span_keys for n in spans[k]]
        return {"mean_doc_chars": _mean([doc_chars[dataset][d] for d in doc_ids]),
                "n_spans": len(span_lengths), "mean_span_chars": _mean(span_lengths)}

    rows = []
    for dataset, docs in documents_by_dataset.items():
        per_source = Counter(docs.values())
        total = len(docs)
        for source in sorted(per_source):
            rows.append({
                "dataset": dataset, "source": source, "n_queries": queries[(dataset, source)],
                "n_gold_documents": len(gold_docs[(dataset, source)]), "n_documents": per_source[source],
                "corpus_distractors": total - 1, "document_distractors": 0,
                **lengths(dataset, [d for d, s in docs.items() if s == source], [(dataset, source)]),
            })
        rows.append({
            "dataset": dataset, "source": "all",
            "n_queries": sum(v for (d, _), v in queries.items() if d == dataset),
            "n_gold_documents": len(set().union(*(v for (d, _), v in gold_docs.items() if d == dataset))),
            "n_documents": total, "corpus_distractors": total - 1, "document_distractors": 0,
            **lengths(dataset, list(docs), [k for k in spans if k[0] == dataset]),
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    from src.eval.run_experiments import load_dataset, restrict

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, help="Default: <run_dir>/dataset_counts.csv")
    args = parser.parse_args(argv)
    run_config = runlog.read_run_config(args.run_dir)
    gold = runlog.read_gold(args.run_dir / runlog.GOLD_FILE)
    documents_by_dataset = {}
    doc_chars = {}
    for dataset in run_config["datasets"]:
        documents, queries = load_dataset(dataset, run_config.get("subset"))
        if run_config.get("documents"):
            keep = set(run_config["documents"]) if isinstance(run_config["documents"], list) else None
            if keep:
                documents, queries = restrict(documents, queries, keep)
        documents_by_dataset[dataset] = {d: doc.source for d, doc in documents.items()}
        doc_chars[dataset] = {d: len(doc.text) for d, doc in documents.items()}
        print(f"dataset_counts: {dataset}: {len(documents)} documents", flush=True)
    rows = counts(gold, documents_by_dataset, doc_chars)
    out = args.out or args.run_dir / "dataset_counts.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS + LENGTH_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)
    print(f"dataset_counts: wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
