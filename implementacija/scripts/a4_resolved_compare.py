"""A4.2 check: analyses with the settled labels against the pre-registered ones.

    python scripts/a4_resolved_compare.py [--out runs/a4-resolved-compare]

Reads the five pairs of output folders (original, resolved) and, for every
table, joins the rows on their keys and counts how many significance
outcomes (Holm, or for the exploratory O11.3 table: interval excludes 0)
and signs of the estimate change. Nothing is recomputed. Log:
runs/a4-resolved-compare.log; outputs in --out (refused if not empty).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = {
    "a1_contrasts": ("runs/a1-qualification/contrasts.csv", "runs/a1-qualification-resolved/contrasts.csv",
                     ["dataset", "weighting", "length_group", "comparison", "retriever", "chunking", "rerank"],
                     "contrast", "significant"),
    "a1_deltas": ("runs/a1-qualification/deltas.csv", "runs/a1-qualification-resolved/deltas.csv",
                  ["dataset", "weighting", "length_group", "comparison", "chunking", "retriever", "rerank"],
                  "delta", "p<0.05"),
    "a1_type_effects": ("runs/a1-span-types/type_effects.csv", "runs/a1-span-types-resolved/type_effects.csv",
                        ["dataset", "weighting", "type", "retriever", "effect"], "mean_diff", "significant"),
    "o11_by_type": ("runs/o11-types/by_type.csv", "runs/o11-types-resolved/by_type.csv",
                    ["dataset", "weighting", "type", "measure"], "value", "ci_excludes_0"),
    "o11_passages_by_type": ("runs/o11-types/passages_by_type.csv", "runs/o11-types-resolved/passages_by_type.csv",
                             ["dataset", "weighting", "chunking", "type", "measure", "base"], "value", "ci_excludes_0"),
    "a3_effects": ("runs/a3-expansion-types/effects.csv", "runs/a3-expansion-types-resolved/effects.csv",
                   ["dataset", "metric", "weighting", "type", "scope", "chunking", "retriever", "rerank", "budget", "mode"],
                   "mean_diff", "significant"),
    "a3v2_effects": ("runs/a3-expansion-types-v2/effects.csv", "runs/a3-expansion-types-v2-resolved/effects.csv",
                     ["dataset", "metric", "weighting", "type", "scope", "chunking", "retriever", "rerank", "budget",
                      "mode"], "mean_diff", "significant"),
}


def log_to(path: Path):
    f = open(path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def outcome(df: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "significant":
        return df["significant"].astype(str).str.lower().eq("true")
    if kind == "p<0.05":
        return df["p_value"] < 0.05
    return (df["ci_low"] > 0) | (df["ci_high"] < 0)


def sign(x: pd.Series) -> pd.Series:
    return np.sign(x.round(12))


def compare(name: str, old: str, new: str, keys: list[str], est: str, kind: str) -> tuple[pd.DataFrame, dict]:
    a, b = pd.read_csv(old), pd.read_csv(new)
    a["outcome"], b["outcome"] = outcome(a, kind), outcome(b, kind)
    m = a.merge(b, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    both = m[m["_merge"] == "both"].copy()
    both["diff"] = both[f"{est}_new"] - both[f"{est}_old"]
    defined = both[f"{est}_old"].notna() & both[f"{est}_new"].notna()
    both["sign_change"] = defined & (sign(both[f"{est}_old"]) * sign(both[f"{est}_new"]) < 0)
    both["outcome_change"] = both["outcome_old"] != both["outcome_new"]
    info = {"table": name, "rows_old": len(a), "rows_new": len(b), "joined": len(both),
            "only_old": int((m["_merge"] == "left_only").sum()), "only_new": int((m["_merge"] == "right_only").sum()),
            "outcome": kind, "positive_old": int(a["outcome"].sum()), "positive_new": int(b["outcome"].sum()),
            "outcome_changes": int(both["outcome_change"].sum()), "sign_changes": int(both["sign_change"].sum()),
            "max_abs_diff": float(both.loc[defined, "diff"].abs().max()) if defined.any() else float("nan")}
    changed = both[both["outcome_change"] | both["sign_change"]]
    cols = keys + [f"{est}_old", f"{est}_new", "diff", "outcome_old", "outcome_new", "sign_change"]
    if "n_spans_old" in both:
        cols += ["n_spans_old", "n_spans_new"]
    elif "n_qualification_old" in both:
        cols += ["n_qualification_old", "n_qualification_new", "n_general_rule_old", "n_general_rule_new"]
    return changed[cols], info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--out", default="runs/a4-resolved-compare")
    p.add_argument("--log", default="runs/a4-resolved-compare.log")
    args = p.parse_args(argv)
    out = Path(args.out)
    log = log_to(Path(args.log))
    if out.exists() and any(out.iterdir()):
        log(f"{out} is not empty; refusing to overwrite")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for i, (name, spec) in enumerate(PAIRS.items(), start=1):
        changed, info = compare(name, *spec)
        summary.append(info)
        changed.to_csv(out / f"{name}_changes.csv", index=False)
        log(f"{i}/{len(PAIRS)} {name}: joined {info['joined']} rows (only old {info['only_old']}, only new "
            f"{info['only_new']}); {info['outcome']} {info['positive_old']} -> {info['positive_new']}, "
            f"outcome changes {info['outcome_changes']}, sign changes {info['sign_changes']}, "
            f"max |diff| {info['max_abs_diff']:.4f}")
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
