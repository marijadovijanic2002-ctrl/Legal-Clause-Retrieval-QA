from src.chunking.naive import Chunk
from src.data.schema import Document, GoldSpan, Query
from src.retrieval.base import ScoredChunk


def _overlap_len(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    return max(0, hi - lo)


def precision_recall(retrieved: list[Chunk], gold_spans: list[GoldSpan], doc_id: str) -> tuple[float, float]:
    """Character-overlap precision/recall, matching LegalBenchRAG's own
    methodology (legalbenchrag/run_benchmark.py): precision is the fraction
    of retrieved characters that fall inside a gold span in the correct
    document; recall is the fraction of gold characters covered by any
    retrieved span. Chunks from the wrong document count toward the
    retrieved-length denominator (hurting precision) but never toward
    relevant-retrieved length.
    """
    total_retrieved_len = sum(c.end_char - c.start_char for c in retrieved)
    total_relevant_len = sum(g.end_char - g.start_char for g in gold_spans)

    relevant_retrieved_len = 0
    for chunk in retrieved:
        if chunk.doc_id != doc_id:
            continue
        for gold in gold_spans:
            relevant_retrieved_len += _overlap_len(
                chunk.start_char, chunk.end_char, gold.start_char, gold.end_char
            )

    precision = relevant_retrieved_len / total_retrieved_len if total_retrieved_len else 0.0
    recall = relevant_retrieved_len / total_relevant_len if total_relevant_len else 0.0
    return precision, recall


def precision_recall_at_k(
    scored_chunks: list[ScoredChunk], query: Query, k: int
) -> tuple[float, float]:
    top_k_chunks = [sc.chunk for sc in scored_chunks[:k]]
    return precision_recall(top_k_chunks, query.gold_spans, query.doc_id)


def mean_precision_recall_at_k(
    per_query_results: list[list[ScoredChunk]], queries: list[Query], k: int
) -> tuple[float, float]:
    precisions: list[float] = []
    recalls: list[float] = []
    for scored_chunks, query in zip(per_query_results, queries):
        precision, recall = precision_recall_at_k(scored_chunks, query, k)
        precisions.append(precision)
        recalls.append(recall)
    mean_precision = sum(precisions) / len(precisions) if precisions else 0.0
    mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
    return mean_precision, mean_recall


def gold_text(document: Document, query: Query) -> str:
    """Concatenates a query's gold spans (in span order) into the reference
    text used for generation-quality metrics (BERTScore-F1)."""
    spans = sorted(query.gold_spans, key=lambda g: g.start_char)
    return " ".join(document.text[g.start_char : g.end_char] for g in spans)


def bertscore_f1(candidates: list[str], references: list[str], lang: str = "en") -> list[float]:
    from bert_score import score as bert_score  # heavy import, deferred

    _, _, f1 = bert_score(candidates, references, lang=lang, verbose=False)
    return f1.tolist()
