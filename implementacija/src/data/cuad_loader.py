"""Loader for CUAD v1 (Contract Understanding Atticus Dataset).

Expects the official CUAD_v1.zip (from https://zenodo.org/records/4595826)
extracted under ``data/raw/cuad/CUAD_v1/``. We use ``CUAD_v1.json``, which is
already in SQuAD format: one entry per contract (``title`` + a single
paragraph ``context``), with one question-answer pair per clause category
(41 categories), each answer given as ``{"text": ..., "answer_start": ...}``.
Questions with no clause of that type present have ``is_impossible: true``
and are skipped — they have no gold span to evaluate retrieval against.
"""

import json
from pathlib import Path

from src.data.schema import Document, GoldSpan, Query

RAW_DIR = Path("data/raw/cuad/CUAD_v1")
SQUAD_JSON = RAW_DIR / "CUAD_v1.json"


def load_cuad(json_path: Path = SQUAD_JSON) -> tuple[dict[str, Document], list[Query]]:
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)

    documents: dict[str, Document] = {}
    queries: list[Query] = []

    for entry in raw["data"]:
        doc_id = entry["title"]
        paragraph = entry["paragraphs"][0]
        context = paragraph["context"]

        documents[doc_id] = Document(
            doc_id=doc_id,
            text=context,
            source="cuad",
        )

        for qa in paragraph["qas"]:
            if qa["is_impossible"] or not qa["answers"]:
                continue
            gold_spans = [
                GoldSpan(
                    start_char=answer["answer_start"],
                    end_char=answer["answer_start"] + len(answer["text"]),
                )
                for answer in qa["answers"]
            ]
            queries.append(
                Query(
                    query_id=qa["id"],
                    doc_id=doc_id,
                    question=qa["question"],
                    gold_spans=gold_spans,
                    source="cuad",
                )
            )

    return documents, queries


if __name__ == "__main__":
    docs, qs = load_cuad()
    print(f"Loaded {len(docs)} documents and {len(qs)} answerable queries from CUAD.")
