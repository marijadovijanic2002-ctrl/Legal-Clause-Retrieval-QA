"""Loader for the full ContractNLI release (training data only, plan step O9).

LegalBench-RAG uses 95 of its 607 NDAs. Expects ``train.json``, ``dev.json``
and ``test.json`` from https://stanfordnlp.github.io/contract-nli/ in
``data/raw/contractnli/``. The release's own split is ignored: what may be
trained on is decided by ``src/training/split.py``.

A query is one of the 17 hypotheses; its gold spans are the evidence spans
annotated for it. Hypotheses marked NotMentioned have no evidence and are
skipped.
"""

import json
from pathlib import Path

from src.data.schema import Document, GoldSpan, Query

RAW_DIR = Path("data/raw/contractnli")
SOURCE = "contractnli_full"
FILES = ("train.json", "dev.json", "test.json")


def load_contractnli(raw_dir: Path = RAW_DIR) -> tuple[dict[str, Document], list[Query]]:
    documents: dict[str, Document] = {}
    queries: list[Query] = []
    for name in FILES:
        path = raw_dir / name
        if not path.is_file():
            continue
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        for entry in raw["documents"]:
            # File names repeat across the release; the numeric id does not.
            doc_id = f"{SOURCE}/{entry['id']}/{entry['file_name']}"
            documents[doc_id] = Document(doc_id=doc_id, text=entry["text"], source=SOURCE)
            for label, annotation in entry["annotation_sets"][0]["annotations"].items():
                spans = [GoldSpan(*entry["spans"][i]) for i in annotation["spans"]]
                if spans:
                    queries.append(
                        Query(
                            query_id=f"{doc_id}::{label}",
                            doc_id=doc_id,
                            question=raw["labels"][label]["hypothesis"],
                            gold_spans=spans,
                            source=SOURCE,
                        )
                    )
    return documents, queries
