"""What the reranker changes, and what it could not have changed (plan step O4).

For every query, configuration (dataset, chunking, retriever) and depth
(k, or a character budget), with G the query's distinct gold characters:

- ``recall_first`` / ``recall_rerank``: R_unique of the first-stage list and
  of the reranked list at that depth;
- ``recall_pool``: R_unique of the whole reranker input (the first-stage top
  ``rerank_depth``, 50 in paper 1), the most any reordering could reach;
- ``gained``: gold text in the reranked cut that was not in the first-stage
  cut (lifted from below the cut);
- ``lost``: gold text in the first-stage cut that the reranker pushed out;
  ``recall_rerank − recall_first = gained − lost``;
- ``missed_candidates``: gold text not among the reranker's candidates
  (1 − recall_pool): a candidate-generation failure no reranker can fix;
- ``missed_order``: gold text among the candidates but left below the cut
  (recall_pool − recall_rerank): an ordering failure;
  ``1 − recall_rerank = missed_candidates + missed_order``.

All of these are fractions of G. Because the reranker reorders the
first-stage list, the first-stage cut lies inside its input whenever the
cut has at most ``rerank_depth`` passages, so a recall drop after reranking
is always an ordering effect; the candidate/ordering split applies to what
is still missing after reranking.

Passage counts use passages that overlap a gold span: ``n_lifted`` relevant
passages in the reranked cut that were not in the first-stage cut,
``n_lifted_deep`` those of them from first-stage ranks beyond the largest k
(ranks 11–50 in paper 1), and ``n_demoted`` relevant passages the reranker
pushed out of the cut.

    python -m src.eval.rerank_effect runs/<run_id>

writes ``tables/rerank_per_query.csv`` and ``tables/rerank_decomposition.csv``.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

from src.chunking.naive import Chunk
from src.data.schema import Query
from src.eval import runlog, tables
from src.eval.metrics import cut_to_budget, intersect_intervals, merge_intervals, total_length

EPS = 1e-12

KEY_FIELDS = ["dataset", "chunking", "retriever", "cut", "depth"]
FRACTION_FIELDS = [
    "recall_first", "recall_rerank", "change", "gained", "lost", "recall_pool", "missed_candidates", "missed_order",
]
COUNT_FIELDS = ["n_relevant_first", "n_relevant_rerank", "n_lifted", "n_lifted_deep", "n_demoted"]
PER_QUERY_FIELDS = KEY_FIELDS + ["query_id", "source", "doc_id", "gold_chars"] + FRACTION_FIELDS + COUNT_FIELDS
SUMMARY_FIELDS = (
    KEY_FIELDS
    + ["n_queries", "n_dropped", "n_rose", "n_unchanged"]
    + FRACTION_FIELDS
    + ["candidate_share_of_miss"]
    + COUNT_FIELDS
)


def _gold_part(chunks: Sequence[Chunk], doc_id: str, gold: list) -> list:
    """Gold intervals covered by the passages (only the gold document counts)."""
    return intersect_intervals(merge_intervals((c.start_char, c.end_char) for c in chunks if c.doc_id == doc_id), gold)


def _relevant(chunk: Chunk, doc_id: str, gold: list) -> bool:
    return chunk.doc_id == doc_id and bool(intersect_intervals([(chunk.start_char, chunk.end_char)], gold))


def _cut(chunks: list[Chunk], cut: str, depth: int) -> list[Chunk]:
    return chunks[:depth] if cut == "k" else cut_to_budget(chunks, depth)


def query_decomposition(log: runlog.QueryLog, query: Query, cut: str, depth: int, deep_rank: int) -> dict:
    first_ranking = runlog.ranking(log, rerank=False)
    pool_ranking = runlog.ranking(log, rerank=True)  # the reranker's whole input, in reranked order
    first = _cut(runlog.as_chunks(first_ranking), cut, depth)
    reranked = _cut(runlog.as_chunks(pool_ranking), cut, depth)
    first_rank = {c.chunk_id: c.rank for c in first_ranking}

    gold = merge_intervals((g.start_char, g.end_char) for g in query.gold_spans)
    gold_chars = total_length(gold)
    in_first = _gold_part(first, query.doc_id, gold)
    in_rerank = _gold_part(reranked, query.doc_id, gold)
    in_pool = _gold_part(runlog.as_chunks(pool_ranking), query.doc_id, gold)
    in_both = total_length(intersect_intervals(in_first, in_rerank))

    def share(chars: int) -> float:
        return chars / gold_chars if gold_chars else 0.0

    recall_first, recall_rerank, recall_pool = share(total_length(in_first)), share(total_length(in_rerank)), share(total_length(in_pool))

    first_ids = {c.chunk_id for c in first}
    rerank_ids = {c.chunk_id for c in reranked}
    relevant_first = {c.chunk_id for c in first if _relevant(c, query.doc_id, gold)}
    relevant_rerank = {c.chunk_id for c in reranked if _relevant(c, query.doc_id, gold)}
    lifted = relevant_rerank - first_ids

    return {
        "gold_chars": gold_chars,
        "recall_first": recall_first,
        "recall_rerank": recall_rerank,
        "change": recall_rerank - recall_first,
        "gained": share(total_length(in_rerank) - in_both),
        "lost": share(total_length(in_first) - in_both),
        "recall_pool": recall_pool,
        "missed_candidates": 1.0 - recall_pool if gold_chars else 0.0,
        "missed_order": recall_pool - recall_rerank,
        "n_relevant_first": len(relevant_first),
        "n_relevant_rerank": len(relevant_rerank),
        "n_lifted": len(lifted),
        "n_lifted_deep": sum(first_rank[c] > deep_rank for c in lifted),
        "n_demoted": len(relevant_first - rerank_ids),
    }


def per_query_rows(
    logged: runlog.LoggedFile,
    gold: dict[tuple[str, str], Query],
    k_values: Sequence[int],
    budgets: Sequence[int],
) -> list[dict]:
    """Empty when the run was made without reranking."""
    if True not in logged.rerank_settings:
        return []
    cuts = [("k", k) for k in k_values] + [("chars", b) for b in budgets]
    rows = []
    for log in logged.logs:
        query = gold[(log.dataset, log.query_id)]
        for cut, depth in cuts:
            rows.append(
                {
                    "dataset": logged.dataset,
                    "chunking": logged.chunking,
                    "retriever": logged.retriever,
                    "cut": cut,
                    "depth": depth,
                    "query_id": log.query_id,
                    "source": log.source,
                    "doc_id": log.doc_id,
                    **query_decomposition(log, query, cut, depth, deep_rank=max(k_values)),
                }
            )
    return rows


def summarize(per_query: Sequence[dict]) -> list[dict]:
    """Means per configuration and depth; ``candidate_share_of_miss`` is the
    part of the recall still missing after reranking that no reordering of
    the candidates could have recovered."""
    groups: dict[tuple, list[dict]] = {}
    for row in per_query:
        groups.setdefault(tuple(row[f] for f in KEY_FIELDS), []).append(row)
    out = []
    for key, rows in groups.items():
        n = len(rows)
        means = {f: sum(r[f] for r in rows) / n for f in FRACTION_FIELDS + COUNT_FIELDS}
        missing = means["missed_candidates"] + means["missed_order"]
        out.append(
            {
                **dict(zip(KEY_FIELDS, key)),
                "n_queries": n,
                "n_dropped": sum(r["change"] < -EPS for r in rows),
                "n_rose": sum(r["change"] > EPS for r in rows),
                "n_unchanged": sum(abs(r["change"]) <= EPS for r in rows),
                **means,
                "candidate_share_of_miss": means["missed_candidates"] / missing if missing > EPS else 0.0,
            }
        )
    return out


def build(run_dir: Path, budgets: Sequence[int] | None = None) -> dict[str, list[dict]]:
    run_dir = Path(run_dir)
    config = runlog.read_run_config(run_dir)["config"]
    budgets = list(budgets or config.get("budgets", tables.DEFAULT_BUDGETS))
    gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
    per_query = []
    for logged in runlog.logged_files(run_dir, config):
        per_query.extend(per_query_rows(logged, gold, config["k_values"], budgets))
    return {"rerank_per_query": per_query, "rerank_decomposition": summarize(per_query)}


def write(run_dir: Path, budgets: Sequence[int] | None = None) -> Path:
    out_dir = Path(run_dir) / tables.TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = {"rerank_per_query": PER_QUERY_FIELDS, "rerank_decomposition": SUMMARY_FIELDS}
    for name, rows in build(run_dir, budgets).items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields[name])
            writer.writeheader()
            writer.writerows(rows)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=None, help="Character budgets (default: config)")
    args = parser.parse_args(argv)
    print(f"Wrote rerank decomposition to {write(args.run_dir, args.budgets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
