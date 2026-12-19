"""Check that modes of a new expansion output equal the same modes of a stored one.

    python scripts/a3_compare_expansion.py <old per_query.csv> <new per_query.csv> --modes none defs [--log ...]

Rows are matched on (dataset, chunking, retriever, rerank, mode, budget,
query_id); every new row must exist in the old file and all size and metric
fields must be equal (exactly, as written to CSV). Exit code 1 on any
difference.
"""

import argparse
import sys
import time

import pandas as pd

KEYS = ["dataset", "chunking", "retriever", "rerank", "mode", "budget", "query_id"]
VALUES = ["n_passages", "n_added", "retrieved_chars", "added_chars", "unique_retrieved_chars",
          "precision", "recall", "precision_unique", "recall_unique"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--modes", nargs="+", required=True)
    p.add_argument("--log", required=True)
    args = p.parse_args()
    log_file = open(args.log, "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    log(f"compare: old {args.old}, new {args.new}, modes {args.modes}")
    dtype = {"query_id": str, "mode": str}
    new = pd.read_csv(args.new, dtype=dtype, keep_default_na=False)
    new = new[new["mode"].isin(args.modes)]
    queries = set(new["query_id"])
    parts = []
    for i, chunk in enumerate(pd.read_csv(args.old, dtype=dtype, keep_default_na=False, chunksize=500_000), 1):
        parts.append(chunk[chunk["mode"].isin(args.modes) & chunk["query_id"].isin(queries)])
        log(f"compare: read old chunk {i}")
    old = pd.concat(parts)
    merged = new.merge(old, on=KEYS, how="left", suffixes=("_new", "_old"), indicator=True)
    missing = int((merged["_merge"] != "both").sum())
    log(f"compare: {len(new)} new rows, {len(old)} matching old rows, {missing} new rows missing in old")
    bad = 0
    for v in VALUES:
        diff = merged[v + "_new"].astype(str) != merged[v + "_old"].astype(str)
        n = int(diff[merged["_merge"] == "both"].sum())
        bad += n
        log(f"compare: {v}: {n} different")
    status = "IDENTICAL" if bad == 0 and missing == 0 else "DIFFERENT"
    log(f"compare: {status}")
    return 0 if status == "IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
