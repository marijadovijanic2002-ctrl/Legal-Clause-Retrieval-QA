"""Checks on real data that BM25Retriever.query (posting lists) returns the
same top-100 ids and scores as the original rank_bm25 loop, compared with
==, over the whole corpus and restricted to the query's document.

    python scripts/verify_bm25.py [--n 300] [--seed 0]
"""

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.eval.run_experiments import build_chunks, load_dataset  # noqa: E402
from src.retrieval.bm25 import BM25Retriever, reference_query  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depth", type=int, default=100)
    args = parser.parse_args()
    config = yaml.safe_load(open("configs/experiments.yaml", encoding="utf-8"))

    failures = 0
    for dataset in config["datasets"]:
        documents, queries = load_dataset(dataset, None)
        chunks = build_chunks(documents, "naive", config["chunk_params"]["naive"])
        bm25 = BM25Retriever()
        started = time.perf_counter()
        bm25.index(chunks)
        index_s = time.perf_counter() - started
        sample = random.Random(args.seed).sample(queries, args.n)
        new_s = old_s = 0.0
        mismatched = 0
        for i, q in enumerate(sample, start=1):
            if i % 25 == 0:
                print(f"{dataset}: {i}/{len(sample)} queries, mismatches so far {mismatched}", flush=True)
            for doc_id in (None, q.doc_id):
                t0 = time.perf_counter()
                new = [(sc.chunk.chunk_id, sc.score) for sc in bm25.query(q.question, args.depth, doc_id)]
                t1 = time.perf_counter()
                old = [(sc.chunk.chunk_id, sc.score) for sc in reference_query(bm25._bm25, chunks, q.question, args.depth, doc_id)]
                t2 = time.perf_counter()
                new_s, old_s = new_s + t1 - t0, old_s + t2 - t1
                if new != old:
                    mismatched += 1
                    print(f"MISMATCH {dataset} {q.query_id} doc_id={doc_id}", flush=True)
        n_calls = 2 * len(sample)
        print(
            f"{dataset}: {len(documents)} documents, {len(chunks)} passages, {len(sample)} queries x 2 scopes; "
            f"mismatches {mismatched}; index {index_s:.1f} s; per query old {1000 * old_s / n_calls:.1f} ms, "
            f"new {1000 * new_s / n_calls:.2f} ms",
            flush=True,
        )
        failures += mismatched
    print("IDENTICAL" if failures == 0 else f"{failures} MISMATCHES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
