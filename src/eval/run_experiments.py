import argparse
import csv
from pathlib import Path

import yaml
from sentence_transformers import CrossEncoder

from src.chunking.metadata import build_embedding_text
from src.chunking.naive import Chunk, chunk_naive
from src.chunking.rcts import chunk_rcts
from src.data import cuad_loader, legalbenchrag_loader
from src.data.schema import Document, Query
from src.eval.metrics import mean_precision_recall_at_k
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import RerankingRetriever

CHUNKERS = {"naive": chunk_naive, "rcts": chunk_rcts}


def load_dataset(name: str, dev_subset: dict | None) -> tuple[dict[str, Document], list[Query]]:
    if name == "legalbenchrag":
        max_q = dev_subset["max_queries_per_source"] if dev_subset else None
        documents = legalbenchrag_loader.load_documents()
        queries = legalbenchrag_loader.load_queries(max_queries_per_source=max_q)
        if dev_subset:
            # Queries are sampled independently of document iteration order
            # (they come from a separate benchmark file), so the doc subset
            # must be derived FROM the sampled queries' gold doc_ids -
            # capping documents first and then filtering queries against
            # that unrelated subset would drop nearly all queries.
            max_docs = dev_subset["max_docs"]
            gold_doc_ids = {q.doc_id for q in queries}
            filler_doc_ids = [d for d in documents if d not in gold_doc_ids]
            kept_doc_ids = gold_doc_ids | set(filler_doc_ids[: max(0, max_docs - len(gold_doc_ids))])
            documents = {doc_id: doc for doc_id, doc in documents.items() if doc_id in kept_doc_ids}
            queries = [q for q in queries if q.doc_id in kept_doc_ids]
    elif name == "cuad":
        documents, queries = cuad_loader.load_cuad()
        if dev_subset:
            # CUAD queries are generated per-document in the same order as
            # `documents`, so capping documents first keeps a matching subset.
            max_docs = dev_subset["max_docs"]
            kept_doc_ids = set(list(documents.keys())[:max_docs])
            documents = {doc_id: doc for doc_id, doc in documents.items() if doc_id in kept_doc_ids}
            queries = [q for q in queries if q.doc_id in kept_doc_ids]
            max_q = dev_subset.get("max_queries_per_source")
            if max_q:
                queries = queries[:max_q]
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return documents, queries


def build_chunks(documents: dict[str, Document], chunking_name: str, chunk_params: dict) -> list[Chunk]:
    chunk_fn = CHUNKERS[chunking_name]
    chunks: list[Chunk] = []
    for document in documents.values():
        chunks.extend(chunk_fn(document, **chunk_params))
    return chunks


def build_base_retrievers(chunks: list[Chunk], documents: dict[str, Document], models: dict) -> dict:
    """Builds each first-stage retriever once per chunking strategy so
    hybrid variants reuse the same indexed BM25/dense objects instead of
    re-embedding the corpus twice."""

    def embed_fn(chunk: Chunk) -> str:
        return build_embedding_text(chunk, documents[chunk.doc_id])

    bm25 = BM25Retriever()
    bm25.index(chunks)

    dense_generic = DenseRetriever(models["dense_generic"], embed_fn=embed_fn)
    dense_generic.index(chunks)

    dense_legalbert = DenseRetriever(models["dense_legalbert"], embed_fn=embed_fn)
    dense_legalbert.index(chunks)

    return {
        "bm25": bm25,
        "dense_generic": dense_generic,
        "dense_legalbert": dense_legalbert,
        "hybrid_generic": HybridRetriever(bm25, dense_generic),
        "hybrid_legalbert": HybridRetriever(bm25, dense_legalbert),
    }


def run(
    config_path: str,
    dev: bool,
    output_path: str | None = None,
    max_docs: int | None = None,
    max_queries_per_source: int | None = None,
) -> None:
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if max_docs is not None or max_queries_per_source is not None:
        dev_subset = {
            "max_docs": max_docs or config["dev_subset"]["max_docs"],
            "max_queries_per_source": max_queries_per_source or config["dev_subset"]["max_queries_per_source"],
        }
    else:
        dev_subset = config["dev_subset"] if dev else None
    output_path = Path(output_path or config["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Loaded once and reused by every RerankingRetriever in the grid instead
    # of reloading the same cross-encoder weights for each (dataset,
    # chunking, retriever) combination.
    cross_encoder = CrossEncoder(config["models"]["reranker"]) if True in config["rerank"] else None

    rows: list[dict] = []

    for dataset_name in config["datasets"]:
        documents, queries = load_dataset(dataset_name, dev_subset)
        if not documents or not queries:
            print(f"Skipping '{dataset_name}': no data found (see README for download steps).")
            continue

        for chunking_name in config["chunking"]:
            chunk_params = config["chunk_params"][chunking_name]
            chunks = build_chunks(documents, chunking_name, chunk_params)
            base_retrievers = build_base_retrievers(chunks, documents, config["models"])

            for retriever_name in config["retrievers"]:
                base = base_retrievers[retriever_name]

                for rerank in config["rerank"]:
                    retriever = (
                        RerankingRetriever(base, cross_encoder=cross_encoder) if rerank else base
                    )

                    max_k = max(config["k_values"])
                    per_query_results = [retriever.query(q.question, max_k) for q in queries]

                    for k in config["k_values"]:
                        precision, recall = mean_precision_recall_at_k(per_query_results, queries, k)
                        rows.append(
                            {
                                "dataset": dataset_name,
                                "chunking": chunking_name,
                                "retriever": retriever_name,
                                "rerank": rerank,
                                "k": k,
                                "precision": precision,
                                "recall": recall,
                                "n_queries": len(queries),
                            }
                        )
                        print(
                            f"{dataset_name} | {chunking_name} | {retriever_name} | "
                            f"rerank={rerank} | k={k} -> P={precision:.3f} R={recall:.3f}"
                        )

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--dev", action="store_true", help="Run on a small subset for fast iteration")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-docs", type=int, default=None, help="Override subset doc cap per dataset")
    parser.add_argument(
        "--max-queries-per-source", type=int, default=None, help="Override subset query cap per source"
    )
    args = parser.parse_args()
    run(
        args.config,
        dev=args.dev,
        output_path=args.output,
        max_docs=args.max_docs,
        max_queries_per_source=args.max_queries_per_source,
    )
