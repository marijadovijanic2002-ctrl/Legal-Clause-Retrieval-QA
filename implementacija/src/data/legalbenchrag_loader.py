"""Loader for the LegalBench-RAG benchmark.

Expects the official data package (downloaded manually from the Dropbox link
in https://github.com/zeroentropy-ai/legalbenchrag) extracted under
``data/raw/legalbenchrag/`` with the original layout:

    data/raw/legalbenchrag/corpus/<source>/<file>.txt
    data/raw/legalbenchrag/benchmarks/<source>.json

Each benchmark json has the shape ``{"tests": [{"query": str,
"snippets": [{"file_path": str, "span": [start, end]}], "tags": [...]}]}``,
matching ``legalbenchrag.benchmark_types.Benchmark`` in the upstream repo.
"""

import json
from pathlib import Path

from src.data.schema import Document, GoldSpan, Query

RAW_DIR = Path("data/raw/legalbenchrag")
CORPUS_DIR = RAW_DIR / "corpus"
BENCHMARKS_DIR = RAW_DIR / "benchmarks"

SOURCES = ["cuad", "contractnli", "maud", "privacy_qa"]


def load_documents(sources: list[str] | None = None) -> dict[str, Document]:
    sources = sources or SOURCES
    documents: dict[str, Document] = {}
    for source in sources:
        source_dir = CORPUS_DIR / source
        if not source_dir.is_dir():
            continue
        for file_path in sorted(source_dir.rglob("*.txt")):
            doc_id = f"{source}/{file_path.relative_to(source_dir).as_posix()}"
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            documents[doc_id] = Document(
                doc_id=doc_id,
                text=text,
                source=f"legalbenchrag_{source}",
            )
    return documents


def load_queries(
    sources: list[str] | None = None, max_queries_per_source: int | None = None
) -> list[Query]:
    sources = sources or SOURCES
    queries: list[Query] = []
    for source in sources:
        benchmark_path = BENCHMARKS_DIR / f"{source}.json"
        if not benchmark_path.is_file():
            continue
        with open(benchmark_path, encoding="utf-8") as f:
            benchmark = json.load(f)

        tests = benchmark["tests"]
        if max_queries_per_source is not None:
            tests = tests[:max_queries_per_source]

        for i, test in enumerate(tests):
            snippets = test["snippets"]
            if not snippets:
                continue
            # A test case's snippets may span multiple documents; we split
            # into one Query per (document, question) pair so retrieval is
            # always scoped to a single document's chunks.
            spans_by_doc: dict[str, list[GoldSpan]] = {}
            for snippet in snippets:
                # snippet['file_path'] is already source-prefixed (e.g.
                # "cuad/Foo.txt"), matching load_documents()'s doc_id format
                # directly - do not prefix with `source` again here.
                doc_id = snippet["file_path"]
                span = GoldSpan(start_char=snippet["span"][0], end_char=snippet["span"][1])
                spans_by_doc.setdefault(doc_id, []).append(span)

            for doc_id, gold_spans in spans_by_doc.items():
                queries.append(
                    Query(
                        query_id=f"{source}_{i}_{doc_id}",
                        doc_id=doc_id,
                        question=test["query"],
                        gold_spans=gold_spans,
                        source=f"legalbenchrag_{source}",
                    )
                )
    return queries


if __name__ == "__main__":
    docs = load_documents()
    qs = load_queries()
    print(f"Loaded {len(docs)} documents and {len(qs)} queries from LegalBench-RAG.")
    if not docs:
        print(
            f"No documents found under {CORPUS_DIR}. "
            "Download the data package per the README and extract it there."
        )
