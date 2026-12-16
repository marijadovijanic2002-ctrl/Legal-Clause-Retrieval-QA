"""Recomputes P_k / R_k from a run's per-query logs and compares them with a
reference table (plan step O1.5-6).

    python -m src.eval.recompute runs/<run_id>
    python -m src.eval.recompute runs/<run_id> --compare results/results_grid.csv
    python -m src.eval.recompute runs/<run_id> --compare reference/paper1_reported.csv --partial

The reference is any CSV with the columns of results.csv (dataset,
chunking, retriever, rerank, k, precision, recall), e.g. the run behind
paper 1's tables. A blank precision or recall in the reference is not
compared. Exits with status 1 if any value differs by more than
--tolerance (default 1e-4, "to the fourth decimal") or if a configuration
is missing on either side; with --partial (a reference that lists only some
configurations, such as the values printed in paper 1) configurations
missing from the reference are fine.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

from src.eval import runlog

KEY_FIELDS = ("dataset", "chunking", "retriever", "rerank", "k")
VALUE_FIELDS = ("precision", "recall")


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Not a boolean: {value!r}")


def row_key(row: dict) -> tuple:
    return (row["dataset"], row["chunking"], row["retriever"], _parse_bool(row["rerank"]), int(row["k"]))


def read_results(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@dataclass
class Comparison:
    matched: int
    mismatches: list[tuple[tuple, str, float, float]]  # key, field, ours, reference
    only_ours: list[tuple]
    only_reference: list[tuple]
    max_diff: dict[str, float]
    n_values: int = 0
    partial: bool = False

    @property
    def ok(self) -> bool:
        return not (self.mismatches or self.only_reference or (self.only_ours and not self.partial))


def compare(ours: list[dict], reference: list[dict], tolerance: float = 1e-4, partial: bool = False) -> Comparison:
    ours_by_key = {row_key(r): r for r in ours}
    ref_by_key = {row_key(r): r for r in reference}
    mismatches = []
    max_diff = {field: 0.0 for field in VALUE_FIELDS}
    common = sorted(ours_by_key.keys() & ref_by_key.keys())
    n_values = 0
    for key in common:
        for field in VALUE_FIELDS:
            if str(ref_by_key[key].get(field, "")).strip() == "":
                continue  # the reference does not report this value
            n_values += 1
            a, b = float(ours_by_key[key][field]), float(ref_by_key[key][field])
            diff = abs(a - b)
            max_diff[field] = max(max_diff[field], diff)
            if diff > tolerance:
                mismatches.append((key, field, a, b))
    return Comparison(
        matched=len(common),
        mismatches=mismatches,
        only_ours=sorted(ours_by_key.keys() - ref_by_key.keys()),
        only_reference=sorted(ref_by_key.keys() - ours_by_key.keys()),
        max_diff=max_diff,
        n_values=n_values,
        partial=partial,
    )


def _fmt_key(key: tuple) -> str:
    dataset, chunking, retriever, rerank, k = key
    return f"{dataset} | {chunking} | {retriever} | rerank={rerank} | k={k}"


def report(result: Comparison, tolerance: float) -> str:
    lines = [
        f"Compared {result.n_values} values in {result.matched} configurations (tolerance {tolerance:g}).",
        "Max |difference|: " + ", ".join(f"{f} {d:.6f}" for f, d in result.max_diff.items()),
    ]
    if result.mismatches:
        lines.append(f"{len(result.mismatches)} values differ:")
        lines += [f"  {_fmt_key(k)}  {field}: ours {a:.6f}, reference {b:.6f}" for k, field, a, b in result.mismatches]
    if result.only_ours and result.partial:
        lines.append(f"{len(result.only_ours)} configurations of this run are not in the (partial) reference.")
    elif result.only_ours:
        lines.append(f"{len(result.only_ours)} configurations only in this run:")
        lines += [f"  {_fmt_key(k)}" for k in result.only_ours]
    if result.only_reference:
        lines.append(f"{len(result.only_reference)} configurations only in the reference:")
        lines += [f"  {_fmt_key(k)}" for k in result.only_reference]
    lines.append("MATCH" if result.ok else "MISMATCH: find the cause before any new experiment (plan O1.6)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--compare", type=Path, default=None, help="Reference results CSV")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--partial", action="store_true", help="The reference lists only some configurations (e.g. paper 1's tables)"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Where to write the recomputed CSV (default: <run_dir>/results_recomputed.csv)"
    )
    args = parser.parse_args(argv)

    rows = runlog.summarize_run(args.run_dir)
    output = args.output or args.run_dir / "results_recomputed.csv"
    runlog.write_results(output, rows)
    print(f"Recomputed {len(rows)} rows from {args.run_dir} -> {output}")

    if args.compare is None:
        return 0
    result = compare(rows, read_results(args.compare), args.tolerance, partial=args.partial)
    print(report(result, args.tolerance))
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
