"""How often a splitter cuts the evidence apart (plan step O8.7, paper 2 Table 1).

A gold span is intact under a splitter when one passage contains all of it
(whitespace at the span's edges ignored). The fragmentation rate is the
share of distinct gold spans that are not intact. Passage lengths are
reported for the documents of the same sub-collection.

    python -m src.eval.fragmentation --datasets cuad --chunking naive struct_a struct_b
    python -m src.eval.fragmentation --max-docs 15 --max-queries-per-source 15   # paper 1's sample

The runner writes the same table for its sample to ``tables/fragmentation.csv``.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import statistics
from collections.abc import Sequence
from pathlib import Path

from src.chunking.naive import Chunk
from src.data.schema import Document, Query

FIELDS = [
    "dataset", "chunking", "source", "n_spans", "n_intact", "share_intact", "fragmentation_rate",
    "n_passages", "mean_passage_len", "median_passage_len",
]


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


class _Containment:
    """Answers "is [s, e) inside one passage?" for one document's passages."""

    def __init__(self, chunks: Sequence[Chunk]):
        ordered = sorted(chunks, key=lambda c: c.start_char)
        self.starts = [c.start_char for c in ordered]
        self.max_end: list[int] = []
        best = -1
        for c in ordered:
            best = max(best, c.end_char)
            self.max_end.append(best)

    def contains(self, start: int, end: int) -> bool:
        i = bisect.bisect_right(self.starts, start) - 1
        return i >= 0 and self.max_end[i] >= end


def fragmentation_rows(
    dataset: str, chunking: str, documents: dict[str, Document], chunks: Sequence[Chunk], queries: Sequence[Query]
) -> list[dict]:
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    containment = {doc_id: _Containment(cs) for doc_id, cs in by_doc.items()}

    spans_by_source: dict[str, set[tuple[str, int, int]]] = {}
    for q in queries:
        text = documents[q.doc_id].text
        for g in q.gold_spans:
            s, e = _trim_span(text, g.start_char, g.end_char)
            if s < e:
                spans_by_source.setdefault(q.source, set()).add((q.doc_id, s, e))

    def row(source: str, spans: set, docs: Sequence[str]) -> dict:
        intact = sum(doc_id in containment and containment[doc_id].contains(s, e) for doc_id, s, e in spans)
        lengths = [c.end_char - c.start_char for d in docs for c in by_doc.get(d, [])]
        return {
            "dataset": dataset,
            "chunking": chunking,
            "source": source,
            "n_spans": len(spans),
            "n_intact": intact,
            "share_intact": intact / len(spans) if spans else 0.0,
            "fragmentation_rate": 1 - intact / len(spans) if spans else 0.0,
            "n_passages": len(lengths),
            "mean_passage_len": statistics.fmean(lengths) if lengths else 0.0,
            "median_passage_len": statistics.median(lengths) if lengths else 0.0,
        }

    rows = []
    for source in sorted(spans_by_source):
        docs = [d for d, doc in documents.items() if doc.source == source]
        rows.append(row(source, spans_by_source[source], docs))
    if len(rows) > 1:
        rows.append(row("all", set().union(*spans_by_source.values()), list(documents)))
    return rows


def write_rows(path: Path, rows: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    import yaml

    from src.eval.run_experiments import CHUNKERS, load_dataset, passages

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--datasets", nargs="+", default=None, help="Default: config datasets")
    parser.add_argument("--chunking", nargs="+", default=None, help=f"Default: config chunking; known: {', '.join(CHUNKERS)}")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--max-queries-per-source", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Also write the table as CSV")
    args = parser.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.chunking:
        config["chunking"] = args.chunking  # a derived chunking (struct_c) is measured on its parents
    subset = None
    if args.max_docs is not None or args.max_queries_per_source is not None:
        subset = {"max_docs": args.max_docs or 10**9, "max_queries_per_source": args.max_queries_per_source}

    rows = []
    for dataset in args.datasets or config["datasets"]:
        documents, queries = load_dataset(dataset, subset)
        if not documents:
            print(f"Skipping '{dataset}': no data")
            continue
        for chunking in config["chunking"]:
            chunks = passages(documents, chunking, config)
            rows.extend(fragmentation_rows(dataset, chunking, documents, chunks, queries))

    print(f"{'dataset':<14} {'chunking':<9} {'source':<26} {'spans':>6} {'intact':>7} {'frag.':>6} {'passages':>9} {'mean len':>9}")
    for r in rows:
        print(
            f"{r['dataset']:<14} {r['chunking']:<9} {r['source']:<26} {r['n_spans']:>6} {r['share_intact']:>7.3f} "
            f"{r['fragmentation_rate']:>6.3f} {r['n_passages']:>9} {r['mean_passage_len']:>9.0f}"
        )
    if args.output:
        write_rows(args.output, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
