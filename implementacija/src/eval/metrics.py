from collections.abc import Iterable, Sequence
from dataclasses import replace

from src.chunking.naive import Chunk
from src.data.schema import Document, GoldSpan, Query
from src.retrieval.base import ScoredChunk

Interval = tuple[int, int]  # [start, end) character offsets


def _overlap_len(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    return max(0, hi - lo)


# --- Interval arithmetic for distinct-character metrics (plan step O2) ----


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    """Union of half-open intervals as a sorted list of disjoint ones.
    Touching intervals ([0, 5) and [5, 9)) merge; empty ones are dropped."""
    merged: list[list[int]] = []
    for start, end in sorted(iv for iv in intervals if iv[1] > iv[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def total_length(merged: Sequence[Interval]) -> int:
    return sum(end - start for start, end in merged)


def intersect_intervals(a: Sequence[Interval], b: Sequence[Interval]) -> list[Interval]:
    """Intersection of two merged (sorted, disjoint) interval lists, merged."""
    i = j = 0
    out: list[Interval] = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def intersection_length(a: Sequence[Interval], b: Sequence[Interval]) -> int:
    """Length of the intersection of two merged (sorted, disjoint) interval lists."""
    return total_length(intersect_intervals(a, b))


def _merged_by_doc(chunks: Iterable[Chunk]) -> dict[str, list[Interval]]:
    """Offsets are per document, so intervals are merged within a document only."""
    by_doc: dict[str, list[Interval]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.doc_id, []).append((chunk.start_char, chunk.end_char))
    return {doc_id: merge_intervals(ivs) for doc_id, ivs in by_doc.items()}


def unique_precision_recall(
    retrieved: Sequence[Chunk], gold_spans: Sequence[GoldSpan], doc_id: str
) -> tuple[float, float]:
    """Character-overlap precision/recall where every character counts once
    (paper 1, equation 3).

    Retrieved passages are merged per document, so text that two
    overlapping passages share is counted once, and gold spans are merged
    too. R_unique = |retrieved ∩ gold| / |gold| and is at most 1.
    Precision without duplicates = |retrieved ∩ gold| / |retrieved|, where
    |retrieved| counts distinct characters over all documents, so passages
    from the wrong document still lower it, as in ``precision_recall``.
    """
    merged_by_doc = _merged_by_doc(retrieved)
    unique_retrieved = sum(total_length(m) for m in merged_by_doc.values())
    gold = merge_intervals((g.start_char, g.end_char) for g in gold_spans)
    relevant = intersection_length(merged_by_doc.get(doc_id, []), gold)

    precision = relevant / unique_retrieved if unique_retrieved else 0.0
    recall = relevant / total_length(gold) if gold else 0.0
    return precision, recall


def unique_length(chunks: Iterable[Chunk]) -> int:
    """Distinct characters covered by the passages, over all documents."""
    return sum(total_length(m) for m in _merged_by_doc(chunks).values())


def cut_to_budget(ranked: Sequence[Chunk], budget: int) -> list[Chunk]:
    """Passages in rank order until their summed length reaches ``budget``
    characters; the last one is cut to fit (it keeps its first characters).

    Lengths are summed as returned, overlaps included: the budget is the
    amount of text handed to a reader or an LLM, so a splitter whose
    passages overlap spends part of it on repeated text. If the ranking is
    shorter than the budget, all of it is returned.
    """
    if budget <= 0:
        raise ValueError("budget must be positive")
    selected: list[Chunk] = []
    used = 0
    for chunk in ranked:
        if used >= budget:
            break
        length = chunk.end_char - chunk.start_char
        if length <= 0:
            continue
        take = min(length, budget - used)
        if take < length:
            chunk = replace(chunk, end_char=chunk.start_char + take, text=chunk.text[:take])
        selected.append(chunk)
        used += take
    return selected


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
