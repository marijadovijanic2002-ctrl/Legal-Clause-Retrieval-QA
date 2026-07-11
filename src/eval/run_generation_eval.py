"""Evaluates the LLM answer-generation step: for a sample of queries, retrieve
top-k context, generate an answer constrained to that context, and score it
against the gold clause text with BERTScore-F1 (as in the UCL and RAGBench
papers cited in the proposal). Requires OPENAI_API_KEY in the environment.
"""

import argparse
import csv
from pathlib import Path

import yaml

from src.chunking.metadata import build_embedding_text
from src.chunking.rcts import chunk_rcts
from src.data.schema import Document
from src.eval.metrics import bertscore_f1, gold_text
from src.eval.run_experiments import load_dataset
from src.generation.qa import answer_question
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


def build_retriever(documents: dict[str, Document], models: dict, chunk_params: dict):
    chunks = []
    for document in documents.values():
        chunks.extend(chunk_rcts(document, **chunk_params))

    def embed_fn(chunk):
        return build_embedding_text(chunk, documents[chunk.doc_id])

    bm25 = BM25Retriever()
    bm25.index(chunks)
    dense = DenseRetriever(models["dense_generic"], embed_fn=embed_fn)
    dense.index(chunks)
    return HybridRetriever(bm25, dense)


def run(config_path: str, dataset_name: str, max_docs: int, max_queries: int, k: int, output_path: str) -> None:
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    dev_subset = {"max_docs": max_docs, "max_queries_per_source": max_queries}
    documents, queries = load_dataset(dataset_name, dev_subset)
    queries = queries[:max_queries]
    print(f"Evaluating generation on {len(queries)} queries from {dataset_name}")

    retriever = build_retriever(documents, config["models"], config["chunk_params"]["rcts"])

    rows: list[dict] = []
    candidates: list[str] = []
    references: list[str] = []

    for query in queries:
        scored_chunks = retriever.query(query.question, k)
        answer = answer_question(query.question, scored_chunks)
        reference = gold_text(documents[query.doc_id], query)

        candidates.append(answer)
        references.append(reference)
        rows.append(
            {
                "query_id": query.query_id,
                "doc_id": query.doc_id,
                "question": query.question,
                "answer": answer,
                "reference": reference,
            }
        )
        print(f"  {query.query_id}: generated {len(answer)} chars")

    print("Scoring with BERTScore-F1...")
    f1_scores = bertscore_f1(candidates, references)
    for row, f1 in zip(rows, f1_scores):
        row["bertscore_f1"] = f1

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    mean_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    print(f"Mean BERTScore-F1: {mean_f1:.3f}")
    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--dataset", default="cuad", choices=["cuad", "legalbenchrag"])
    parser.add_argument("--max-docs", type=int, default=10)
    parser.add_argument("--max-queries", type=int, default=10)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default="results/generation_eval.csv")
    args = parser.parse_args()
    run(args.config, args.dataset, args.max_docs, args.max_queries, args.k, args.output)
