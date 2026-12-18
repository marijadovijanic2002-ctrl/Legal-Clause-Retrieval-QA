"""Training triplets for Legal SBERT (plan steps O9.2 and O9.3).

Usage: ``python -m src.training.pairs --config configs/legal_sbert.yaml``

- **Positive**: a passage of the query's document, cut by an evaluation
  splitter, that satisfies ``positive_rule`` at ``positive_threshold``:
  ``span_coverage`` (it covers that share of one gold span) or
  ``passage_relevance`` (that share of it is gold).
- **Hard negatives**: from the BM25 top ``bm25_depth`` of the same document,
  in rank order, the passages that share no character with the query's gold
  spans. A positive without enough of them is dropped and counted.

Writes ``<output_dir>/<scope>/{split.json, train.jsonl, dev.jsonl,
stats.json}``. Passage text is stored as the retriever embeds it, with the
document header of ``build_embedding_text``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from src.chunking.metadata import build_embedding_text
from src.chunking.naive import Chunk
from src.data import contractnli_loader, cuad_loader, legalbenchrag_loader
from src.data.schema import Document, Query
from src.eval.metrics import intersection_length, merge_intervals
from src.eval.run_experiments import build_chunks
from src.training import split as splitting

POSITIVE_RULES = ("span_coverage", "passage_relevance")


def load_pool() -> tuple[dict[str, dict[str, Document]], list[Query]]:
    """Every annotated document available locally, by dataset name."""
    cuad_docs, cuad_queries = cuad_loader.load_cuad()
    nli_docs, nli_queries = contractnli_loader.load_contractnli()
    pool = {
        "legalbenchrag": legalbenchrag_loader.load_documents(),
        "cuad": cuad_docs,
        "contractnli_full": nli_docs,
    }
    missing = [name for name, docs in pool.items() if not docs]
    if missing:
        raise SystemExit(f"No data for {', '.join(missing)} (see README, Data)")
    return pool, legalbenchrag_loader.load_queries() + cuad_queries + nli_queries


def is_positive(chunk: Chunk, query: Query, rule: str, threshold: float) -> bool:
    passage = [(chunk.start_char, chunk.end_char)]
    if rule == "span_coverage":
        return any(
            g.end_char > g.start_char
            and intersection_length(passage, [(g.start_char, g.end_char)]) >= threshold * (g.end_char - g.start_char)
            for g in query.gold_spans
        )
    if rule == "passage_relevance":
        gold = merge_intervals((g.start_char, g.end_char) for g in query.gold_spans)
        return intersection_length(passage, gold) >= threshold * (chunk.end_char - chunk.start_char)
    raise ValueError(f"Unknown positive_rule '{rule}'; known: {', '.join(POSITIVE_RULES)}")


def overlaps_gold(chunk: Chunk, query: Query) -> bool:
    return any(chunk.start_char < g.end_char and g.start_char < chunk.end_char for g in query.gold_spans)


def query_rows(
    query: Query, document: Document, chunks: Sequence[Chunk], retriever, params: Mapping
) -> tuple[list[dict], str]:
    """Rows for one query and the outcome: ``ok``, ``no_positive`` or
    ``few_negatives``. ``retriever`` is indexed on this document's chunks."""
    positives = [c for c in chunks if is_positive(c, query, params["positive_rule"], params["positive_threshold"])]
    if not positives:
        return [], "no_positive"
    ranked = [sc.chunk for sc in retriever.query(query.question, params["bm25_depth"])]
    negatives = [c for c in ranked if not overlaps_gold(c, query)][: params["negatives_per_pair"]]
    if len(negatives) < params["negatives_per_pair"]:
        return [], "few_negatives"
    rows = [
        {
            "query_id": query.query_id,
            "doc_id": query.doc_id,
            "source": query.source,
            "positive_id": positive.chunk_id,
            "negative_ids": [n.chunk_id for n in negatives],
            "anchor": query.question,
            "positive": build_embedding_text(positive, document),
            "negatives": [build_embedding_text(n, document) for n in negatives],
        }
        for positive in positives
    ]
    return rows, "ok"


def build_rows(
    doc_ids: Sequence[str],
    documents: Mapping[str, Document],
    queries: Sequence[Query],
    chunking: str,
    chunk_params: Mapping,
    params: Mapping,
) -> tuple[list[dict], dict]:
    from src.retrieval.bm25 import BM25Retriever

    by_doc: dict[str, list[Query]] = defaultdict(list)
    for q in queries:
        by_doc[q.doc_id].append(q)

    rows: list[dict] = []
    outcomes: dict[str, Counter] = defaultdict(Counter)
    for doc_id in doc_ids:
        if not by_doc[doc_id]:
            continue
        chunks = build_chunks({doc_id: documents[doc_id]}, chunking, chunk_params)
        retriever = BM25Retriever()
        retriever.index(chunks)
        for q in by_doc[doc_id]:
            new, outcome = query_rows(q, documents[doc_id], chunks, retriever, params)
            rows += new
            outcomes[q.source].update({"queries": 1, outcome: 1, "pairs": len(new)})
    stats = {
        "documents": len(doc_ids),
        "pairs": len(rows),
        "distinct_questions": len({r["anchor"] for r in rows}),
        "by_source": {source: dict(counts) for source, counts in sorted(outcomes.items())},
    }
    return rows, stats


def build(config: Mapping) -> Path:
    pool, queries = load_pool()
    documents = {doc_id: doc for docs in pool.values() for doc_id, doc in docs.items()}
    if len(documents) != sum(map(len, pool.values())):
        raise ValueError("Two datasets share a doc_id")

    held_out, params = config["held_out"], config["split"]
    eval_ids = splitting.evaluation_doc_ids(
        held_out, {n: pool[n] for n in splitting.EVAL_DATASETS}, documents, params
    )
    split = splitting.split_documents(documents, eval_ids, params["dev_fraction"], params["seed"], params["threshold"])
    splitting.check_split(split, splitting.group_documents(documents, params["threshold"]), eval_ids)
    if not split["train"] or not split["dev"]:
        raise SystemExit("No documents left for training or dev")

    out = Path(config["output_dir"]) / held_out["scope"]
    out.mkdir(parents=True, exist_ok=True)
    stats = {"config": dict(config), "split_sha256": splitting.split_sha256(split), "held_out": len(split["held_out"])}
    chunking = config["chunking"]
    for part in ("train", "dev"):
        rows, stats[part] = build_rows(
            split[part], documents, queries, chunking, config["chunk_params"][chunking], config["pairs"]
        )
        with open(out / f"{part}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (out / "split.json").write_text(json.dumps(split, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/legal_sbert.yaml")
    parser.add_argument("--scope", choices=splitting.SCOPES, help="Override held_out.scope")
    parser.add_argument("--positive-rule", choices=POSITIVE_RULES, help="Override pairs.positive_rule")
    parser.add_argument("--output-dir", help="Override output_dir")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.scope:
        cfg["held_out"]["scope"] = args.scope
    if args.positive_rule:
        cfg["pairs"]["positive_rule"] = args.positive_rule
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    out_dir = build(cfg)
    result = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
    print(json.dumps({k: v for k, v in result.items() if k != "config"}, indent=1))
    print(f"Wrote {out_dir}")
