"""Paired statistics for one-factor comparisons (plan step O3).

Every comparison pairs two configurations that differ in one factor
(reranking, chunking or retriever) on the same queries, and works on the
per-query differences variant − baseline from ``tables.per_query_rows``.

Two levels are tested:

- **setting**: one comparison at a fixed collection, the other factors and
  one depth (k or character budget), e.g. rerank vs no rerank for MPNet on
  LegalBench-RAG, RCTS, k = 5;
- **pooled**: the mean of those setting differences over collections, the
  other factor and the depths of one kind, per retriever for reranking and
  chunking (paper 1, Table 3: 2 collections x 2 x 3 cutoffs = 12 settings)
  and over everything for a pair of retrievers. Settings get equal weight,
  so each collection counts equally, as in paper 1.

Uncertainty respects that queries on the same document are not
independent:

- 95% interval: paired bootstrap resampling documents with replacement,
  each drawn document bringing all of its queries; percentile interval.
- p-value: sign-flip permutation test at the document level (all queries of
  a document flip together). Exact enumeration when the test involves at
  most ``EXACT_MAX_DOCS`` documents, otherwise random flips. A test over very
  few documents cannot give a small p-value, and that is the honest answer.
- Holm correction within each family of tests, ``HOLM_KEYS``: kind of
  comparison x metric x kind of depth.

The same bootstrap draws and sign flips are reused for all comparisons on a
collection, so the results are reproducible from the seed.

    python -m src.eval.stats runs/<run_id> [--n-boot 10000] [--seed 42]

writes ``tables/stats_comparisons.csv``, ``tables/stats_contrasts.csv`` and
``tables/stats_settings.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path

import numpy as np

from src.eval import runlog, tables

METRICS = tables.METRIC_FIELDS
CONFIG_FIELDS = tables.CONFIG_FIELDS
FAMILIES = tables.FAMILIES  # family -> the factor it varies
POOLED_BY = {"rerank": ("retriever",), "chunking": ("retriever",), "retriever": ()}
HOLM_KEYS = ("family", "metric", "cut")

DEFAULT_N_BOOT = 10_000
DEFAULT_N_PERM = 10_000
EXACT_MAX_DOCS = 12
ALPHA = 0.05
EPS = 1e-12
BATCH = 256  # comparisons per matrix product, to bound memory

RESULT_FIELDS = [
    "n_queries", "n_docs", "mean_diff", "ci_low", "ci_high",
    "n_better", "n_worse", "n_ties", "p_value", "p_exact", "p_holm", "holm_m", "significant",
]
COMPARISON_FIELDS = ["family"] + CONFIG_FIELDS + ["baseline", "variant", "metric"] + RESULT_FIELDS
CONTRAST_FIELDS = ["family", "retriever", "cut", "baseline", "variant", "metric", "n_settings"] + RESULT_FIELDS


@dataclass
class Comparison:
    family: str
    context: dict  # CONFIG_FIELDS; the varied factor is ""
    baseline: object
    variant: object
    metric: str
    diffs: np.ndarray  # variant − baseline per query, in the collection's query order

    @property
    def dataset(self) -> str:
        return self.context["dataset"]


# --- building paired differences -------------------------------------------


def dataset_queries(per_query: Sequence[dict]) -> dict[str, tuple[list[str], list[str]]]:
    """Per collection: query ids and their gold documents, in first-seen order."""
    seen: dict[str, dict[str, str]] = {}
    for row in per_query:
        seen.setdefault(row["dataset"], {}).setdefault(row["query_id"], row["doc_id"])
    return {d: (list(q), list(q.values())) for d, q in seen.items()}


def paired_comparisons(per_query: Sequence[dict], metrics: Sequence[str] = METRICS) -> list[Comparison]:
    """All one-factor comparisons, with pairs in config order (baseline first)."""
    queries = dataset_queries(per_query)
    position = {d: {q: i for i, q in enumerate(qids)} for d, (qids, _) in queries.items()}

    values: dict[tuple, np.ndarray] = {}
    for row in per_query:
        key = tuple(row[f] for f in CONFIG_FIELDS)
        dataset = row["dataset"]
        array = values.get(key)
        if array is None:
            array = values[key] = np.full((len(position[dataset]), len(metrics)), np.nan)
        array[position[dataset][row["query_id"]]] = [float(row[m]) for m in metrics]
    for key, array in values.items():
        if np.isnan(array).any():
            raise ValueError(f"Configuration {key} lacks some queries of its collection")

    comparisons = []
    for family, factor in FAMILIES.items():
        factor_index = CONFIG_FIELDS.index(factor)
        groups: dict[tuple, dict] = {}
        for key in values:
            context = key[:factor_index] + ("",) + key[factor_index + 1 :]
            groups.setdefault(context, {})[key[factor_index]] = key
        for context, by_value in groups.items():
            for baseline, variant in combinations(list(by_value), 2):
                diff = values[by_value[variant]] - values[by_value[baseline]]
                for i, metric in enumerate(metrics):
                    comparisons.append(
                        Comparison(family, dict(zip(CONFIG_FIELDS, context)), baseline, variant, metric, diff[:, i])
                    )
    return comparisons


# --- resampling ------------------------------------------------------------


class DocResampler:
    """Bootstrap draws and sign flips over the documents of one collection."""

    def __init__(self, doc_ids: Sequence[str], n_boot: int, n_perm: int, rng: np.random.Generator):
        docs = list(dict.fromkeys(doc_ids))
        index = {d: i for i, d in enumerate(docs)}
        self.doc_index = np.array([index[d] for d in doc_ids])
        self.n_docs = len(docs)
        self.n_queries = len(doc_ids)
        self.per_doc = np.bincount(self.doc_index, minlength=self.n_docs).astype(float)

        # Drawing n_docs documents with replacement = multinomial counts per document.
        self.boot_weights = rng.multinomial(self.n_docs, np.full(self.n_docs, 1 / self.n_docs), size=n_boot).astype(float)
        self._boot_queries = self.boot_weights @ self.per_doc  # queries in each bootstrap sample
        self.random_signs = rng.choice([-1.0, 1.0], size=(n_perm, self.n_docs))
        self.exact_signs = (
            np.array(list(product([1.0, -1.0], repeat=self.n_docs))) if self.n_docs <= EXACT_MAX_DOCS else None
        )

    def doc_sums(self, x: np.ndarray) -> np.ndarray:
        """Per-query values (n_queries[, m]) summed per document."""
        out = np.zeros((self.n_docs,) + x.shape[1:])
        np.add.at(out, self.doc_index, x)
        return out

    def boot_means(self, sums: np.ndarray) -> np.ndarray:
        """Mean per-query value in each bootstrap sample, from document sums."""
        means = self.boot_weights @ sums
        return means / (self._boot_queries if means.ndim == 1 else self._boot_queries[:, None])

    def flip_means(self, sums: np.ndarray, exact: bool) -> np.ndarray:
        signs = self.exact_signs if exact else self.random_signs
        return (signs @ sums) / self.n_queries


def p_values(observed: np.ndarray, null: np.ndarray, exact: bool) -> np.ndarray:
    """Two-sided: share of the null distribution at least as extreme.
    Exact enumeration includes the observed sign pattern; random flips get
    the usual +1 correction."""
    threshold = np.abs(observed) * (1 - 1e-9) - EPS
    extreme = (np.abs(null) >= threshold).sum(axis=0)
    if exact:
        return extreme / null.shape[0]
    return (1 + extreme) / (1 + null.shape[0])


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values, in input order."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.maximum.accumulate(adjusted)
    out = np.empty(m)
    out[order] = adjusted
    return out


def _apply_holm(rows: list[dict], alpha: float) -> None:
    families: dict[tuple, list[int]] = {}
    for i, row in enumerate(rows):
        families.setdefault(tuple(row[k] for k in HOLM_KEYS), []).append(i)
    for members in families.values():
        adjusted = holm([rows[i]["p_value"] for i in members])
        for i, p in zip(members, adjusted):
            rows[i]["p_holm"] = float(p)
            rows[i]["holm_m"] = len(members)
            rows[i]["significant"] = bool(p < alpha)


def _counts(per_query_diff: np.ndarray) -> dict:
    return {
        "n_better": int((per_query_diff > EPS).sum()),
        "n_worse": int((per_query_diff < -EPS).sum()),
        "n_ties": int((np.abs(per_query_diff) <= EPS).sum()),
    }


# --- the two levels ----------------------------------------------------------


def setting_stats(comparisons: Sequence[Comparison], resamplers: dict[str, DocResampler]) -> list[dict]:
    rows: list[dict | None] = [None] * len(comparisons)
    by_dataset: dict[str, list[int]] = {}
    for i, c in enumerate(comparisons):
        by_dataset.setdefault(c.dataset, []).append(i)

    for dataset, indices in by_dataset.items():
        r = resamplers[dataset]
        exact = r.exact_signs is not None
        for start in range(0, len(indices), BATCH):
            batch = indices[start : start + BATCH]
            print(f"stats: {dataset} settings {start + len(batch)}/{len(indices)}", flush=True)
            x = np.column_stack([comparisons[i].diffs for i in batch])
            sums = r.doc_sums(x)
            observed = x.mean(axis=0)
            low, high = np.quantile(r.boot_means(sums), [0.025, 0.975], axis=0)
            p = p_values(observed, r.flip_means(sums, exact), exact)
            for j, i in enumerate(batch):
                c = comparisons[i]
                rows[i] = {
                    "family": c.family,
                    **c.context,
                    "baseline": c.baseline,
                    "variant": c.variant,
                    "metric": c.metric,
                    "n_queries": r.n_queries,
                    "n_docs": r.n_docs,
                    "mean_diff": float(observed[j]),
                    "ci_low": float(low[j]),
                    "ci_high": float(high[j]),
                    **_counts(c.diffs),
                    "p_value": float(p[j]),
                    "p_exact": exact,
                }
    return rows


def pooled_stats(comparisons: Sequence[Comparison], resamplers: dict[str, DocResampler]) -> list[dict]:
    """Mean over settings of the setting mean differences, collections
    resampled independently. Sign flips are enumerated exactly when the
    collections involved have at most ``EXACT_MAX_DOCS`` documents in total.
    Query counts use each query's mean difference over the settings it
    appears in."""
    groups: dict[tuple, list[Comparison]] = {}
    for c in comparisons:
        pooled = tuple(c.context[f] for f in POOLED_BY[c.family])
        retriever = pooled[0] if pooled else ""
        groups.setdefault((c.family, retriever, c.context["cut"], c.baseline, c.variant, c.metric), []).append(c)

    rows = []
    for (family, retriever, cut, baseline, variant, metric), members in groups.items():
        n_settings = len(members)
        by_dataset: dict[str, list[Comparison]] = {}
        for c in members:
            by_dataset.setdefault(c.dataset, []).append(c)

        observed = sum(float(c.diffs.mean()) for c in members) / n_settings
        total_docs = sum(resamplers[d].n_docs for d in by_dataset)
        exact = total_docs <= EXACT_MAX_DOCS
        joint_signs = np.array(list(product([1.0, -1.0], repeat=total_docs))) if exact else None
        boot = 0.0
        null = 0.0
        offset = 0
        counts = {"n_better": 0, "n_worse": 0, "n_ties": 0}
        for dataset, cs in by_dataset.items():
            r = resamplers[dataset]
            summed = np.sum([c.diffs for c in cs], axis=0)  # per query, summed over this collection's settings
            sums = r.doc_sums(summed)
            boot = boot + r.boot_means(sums) / n_settings
            if exact:
                signs = joint_signs[:, offset : offset + r.n_docs]
                null = null + (signs @ sums) / r.n_queries / n_settings
            else:
                null = null + r.flip_means(sums, exact=False) / n_settings
            offset += r.n_docs
            for key, value in _counts(summed / len(cs)).items():
                counts[key] += value
        low, high = np.quantile(boot, [0.025, 0.975])
        rows.append(
            {
                "family": family,
                "retriever": retriever,
                "cut": cut,
                "baseline": baseline,
                "variant": variant,
                "metric": metric,
                "n_settings": n_settings,
                "n_queries": sum(resamplers[d].n_queries for d in by_dataset),
                "n_docs": sum(resamplers[d].n_docs for d in by_dataset),
                "mean_diff": observed,
                "ci_low": float(low),
                "ci_high": float(high),
                **counts,
                "p_value": float(p_values(np.array([observed]), null[:, None], exact=exact)[0]),
                "p_exact": exact,
            }
        )
    return rows


def compute(
    per_query: Sequence[dict],
    n_boot: int = DEFAULT_N_BOOT,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = 0,
    alpha: float = ALPHA,
) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    resamplers = {
        dataset: DocResampler(doc_ids, n_boot, n_perm, rng)
        for dataset, (_, doc_ids) in dataset_queries(per_query).items()
    }
    comparisons = paired_comparisons(per_query)
    print(f"stats: {len(comparisons)} paired comparisons, {n_perm} permutations, {n_boot} bootstrap draws", flush=True)
    settings = setting_stats(comparisons, resamplers)
    print("stats: pooled contrasts", flush=True)
    pooled = pooled_stats(comparisons, resamplers)
    _apply_holm(settings, alpha)
    _apply_holm(pooled, alpha)
    return {"stats_comparisons": settings, "stats_contrasts": pooled}


def write_stats(
    run_dir: Path,
    budgets: Sequence[int] | None = None,
    n_boot: int = DEFAULT_N_BOOT,
    n_perm: int = DEFAULT_N_PERM,
    seed: int | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Writes to ``out_dir`` (default: the run's tables/)."""
    run_dir = Path(run_dir)
    if seed is None:
        seed = runlog.read_run_config(run_dir).get("seed", 0)
    print(f"stats: building per-query metrics from {run_dir}", flush=True)
    per_query = tables.build_tables(run_dir, budgets)["per_query"]
    results = compute(per_query, n_boot=n_boot, n_perm=n_perm, seed=seed)

    out_dir = Path(out_dir) if out_dir is not None else run_dir / tables.TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = {"stats_comparisons": COMPARISON_FIELDS, "stats_contrasts": CONTRAST_FIELDS}
    for name, rows in results.items():
        with open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields[name])
            writer.writeheader()
            writer.writerows(rows)
    settings = {
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": seed,
        "exact_max_docs": EXACT_MAX_DOCS,
        "alpha": ALPHA,
        "holm_families": list(HOLM_KEYS),
        "interval": "95% percentile, paired bootstrap resampling documents with all their queries",
        "p_value": "two-sided sign-flip permutation test at document level",
        "pooled": "mean of setting mean differences, equal weight per setting; collections resampled independently",
    }
    (out_dir / "stats_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=None, help="Default: the run's seed")
    parser.add_argument("--budgets", type=int, nargs="+", default=None, help="Character budgets (default: config)")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Write here instead of the run's tables/, e.g. runs/<id>/tables-perm100k"
    )
    args = parser.parse_args(argv)
    out_dir = write_stats(args.run_dir, args.budgets, args.n_boot, args.n_perm, args.seed, args.out_dir)
    print(f"Wrote statistics to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
