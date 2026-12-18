"""Loader for the LegalBench-RAG benchmark.

Expects the official data package (the Dropbox folder linked from
https://github.com/zeroentropy-ai/legalbenchrag, fetched and extracted by
``python -m src.data.fetch_legalbenchrag``) under ``data/raw/legalbenchrag/``
with the original layout:

    data/raw/legalbenchrag/corpus/<source>/<file>.txt
    data/raw/legalbenchrag/benchmarks/<source>.json

Each benchmark json has the shape ``{"tests": [{"query": str,
"snippets": [{"file_path": str, "span": [start, end]}], "tags": [...]}]}``,
matching ``legalbenchrag.benchmark_types.Benchmark`` in the upstream repo.

Two quirks of the package are handled here, so that a document's id is
always the ``file_path`` its snippets use:

- 17 corpus file names contain characters Windows forbids (``:`` in one
  privacy_qa policy, ``||`` in 16 MAUD amendments). On disk they are stored
  as U+F000 + the character's code, the convention WSL uses on NTFS, and
  ``from_disk_name`` maps them back.
- One CUAD snippet names its file in NFD (``LECLANCHE`` + combining acute)
  while the file itself is NFC; ids are normalized to NFC on both sides.
"""

import json
import unicodedata
from pathlib import Path

from src.data.schema import Document, GoldSpan, Query

RAW_DIR = Path("data/raw/legalbenchrag")
CORPUS_DIR = RAW_DIR / "corpus"
BENCHMARKS_DIR = RAW_DIR / "benchmarks"

SOURCES = ["cuad", "contractnli", "maud", "privacy_qa"]

WINDOWS_RESERVED = '<>:"\\|?*'
_ESCAPE_BASE = 0xF000


def to_disk_name(name: str) -> str:
    """A file name Windows accepts; ``from_disk_name`` reverses it."""
    return "".join(chr(_ESCAPE_BASE + ord(c)) if c in WINDOWS_RESERVED else c for c in name)


def from_disk_name(name: str) -> str:
    return "".join(
        chr(ord(c) - _ESCAPE_BASE)
        if _ESCAPE_BASE <= ord(c) < _ESCAPE_BASE + 0x80 and chr(ord(c) - _ESCAPE_BASE) in WINDOWS_RESERVED
        else c
        for c in name
    )


def normalize_doc_id(doc_id: str) -> str:
    return unicodedata.normalize("NFC", doc_id)


def load_documents(sources: list[str] | None = None) -> dict[str, Document]:
    sources = sources or SOURCES
    documents: dict[str, Document] = {}
    for source in sources:
        source_dir = CORPUS_DIR / source
        if not source_dir.is_dir():
            continue
        for file_path in sorted(source_dir.rglob("*.txt")):
            relative = from_disk_name(file_path.relative_to(source_dir).as_posix())
            doc_id = normalize_doc_id(f"{source}/{relative}")
            # read_text turns CRLF into LF. Keep it: the 148 MAUD files with
            # CRLF have their gold spans on the LF text (each snippet's
            # "answer" matches only there).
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
                doc_id = normalize_doc_id(snippet["file_path"])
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
