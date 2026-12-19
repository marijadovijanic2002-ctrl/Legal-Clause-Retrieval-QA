"""Summary of the second A3 run against the first (B = 2500, R_unique).

    python scripts/a3_v2_summary.py [--budget 2500] [--log runs/a3-v2-summary.log]

Reads effects.csv of runs/<id>/expansion (first run) and expansion-v2
(second run), and for standalone CUAD the per_query.csv files: per mode,
the significant settings and ranges of the mean change, the share of the
summed change that comes from the four preamble categories, and the mean
change without them (per setting, then the range and mean over settings).
"""

import argparse
import time

import pandas as pd

RUNS = {"cuad": "runs/paper2-doc-fixed", "legalbenchrag": "runs/paper2-corpus"}
PREAMBLE_CATS = ["Agreement Date", "Document Name", "Parties", "Effective Date"]
SETTING = ["chunking", "retriever", "rerank"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=int, default=2500)
    p.add_argument("--log", default="runs/a3-v2-summary.log")
    args = p.parse_args()
    f = open(args.log, "a", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        f.write(msg + "\n")
        f.flush()

    log(f"== {time.strftime('%F %T')} A3 second run summary, B = {args.budget}, metric recall_unique")
    for ds, run in RUNS.items():
        for folder in ("expansion", "expansion-v2"):
            eff = pd.read_csv(f"{run}/{folder}/effects.csv")
            eff = eff[(eff["budget"] == args.budget) & (eff["metric"] == "recall_unique")]
            for mode, g in eff.groupby("mode", sort=False):
                up = g[g["significant"] & (g["mean_diff"] > 0)]
                down = g[g["significant"] & (g["mean_diff"] < 0)]
                log(f"{ds:14s} {folder:13s} {mode:19s} n={len(g)} sig up {len(up):2d} sig down {len(down):2d} "
                    f"mean diff {g['mean_diff'].min():+.4f} .. {g['mean_diff'].max():+.4f} "
                    f"(mean {g['mean_diff'].mean():+.4f}); CI low min {g['ci_low'].min():+.4f} "
                    f"CI high max {g['ci_high'].max():+.4f}")
    # preamble categories on standalone CUAD
    for folder in ("expansion", "expansion-v2"):
        path = f"{RUNS['cuad']}/{folder}/per_query.csv"
        cols = [*SETTING, "mode", "budget", "query_id", "recall_unique"]
        parts = [c[c["budget"] == args.budget] for c in pd.read_csv(path, usecols=cols, dtype={"query_id": str},
                                                                     chunksize=1_000_000)]
        df = pd.concat(parts)
        df["category"] = df["query_id"].str.split("__", n=1).str[1]
        wide = df.pivot_table(index=[*SETTING, "query_id", "category"], columns="mode",
                              values="recall_unique").reset_index()
        for mode in [m for m in wide.columns if m not in (*SETTING, "query_id", "category", "none")]:
            wide["d"] = wide[mode] - wide["none"]
            rows = []
            for key, g in wide.groupby(SETTING):
                pre = g["category"].isin(PREAMBLE_CATS)
                total = g["d"].sum()
                rows.append({"total_mean": g["d"].mean(), "pre_mean": g.loc[pre, "d"].mean(),
                             "rest_mean": g.loc[~pre, "d"].mean(),
                             "pre_share": g.loc[pre, "d"].sum() / total if total else float("nan")})
            r = pd.DataFrame(rows)
            log(f"cuad {folder:13s} {mode:19s} all {r['total_mean'].mean():+.4f} "
                f"[{r['total_mean'].min():+.4f}, {r['total_mean'].max():+.4f}]; 4 preamble categories "
                f"{r['pre_mean'].mean():+.4f} [{r['pre_mean'].min():+.4f}, {r['pre_mean'].max():+.4f}]; "
                f"other 37 {r['rest_mean'].mean():+.4f} [{r['rest_mean'].min():+.4f}, {r['rest_mean'].max():+.4f}]; "
                f"share of summed change from the 4: {r['pre_share'].median():.2f} (median over settings)")
    # category effects
    for folder in ("expansion", "expansion-v2"):
        cat = pd.read_csv(f"{RUNS['cuad']}/{folder}/category_effects.csv")
        cat = cat[cat["metric"] == "recall_unique"]
        for mode, g in cat.groupby("mode", sort=False):
            per = g.groupby("category").agg(mean=("mean_diff", "mean"),
                                            up=("significant", lambda s: int((s & (g.loc[s.index, "mean_diff"] > 0)).sum())),
                                            down=("significant", lambda s: int((s & (g.loc[s.index, "mean_diff"] < 0)).sum())))
            log(f"cuad categories {folder:13s} {mode:19s}: categories with any significant gain "
                f"{int((per['up'] > 0).sum())}, any significant loss {int((per['down'] > 0).sum())}, "
                f"loss in all 30 settings {int((per['down'] == 30).sum())}")
            top = per.sort_values("mean")
            log("   lowest: " + "; ".join(f"{c} {v['mean']:+.3f} ({v['down']}/30 down)" for c, v in top.head(6).iterrows()))
            log("   highest: " + "; ".join(f"{c} {v['mean']:+.3f} ({v['up']}/30 up)" for c, v in top.tail(6)[::-1].iterrows()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
