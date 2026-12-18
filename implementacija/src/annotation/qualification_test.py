"""A1.7: are qualifications (exceptions, conditions) covered worse than general rules?

The test was fixed in advance by the team (``odgovori.xlsx``, 18. 12. 2026);
this module implements it as decided.

Subcommands (run from ``implementacija/``)::

    python -m src.annotation.qualification_test analyze [--labels F1 F2 ...]   # main analysis
    python -m src.annotation.qualification_test analyze --dry-run              # pilot labels only, PILOT
    python -m src.annotation.qualification_test second-sample                  # 50 spans for the 2nd annotator
    python -m src.annotation.qualification_test reliability A.xlsx B.xlsx      # kappa on the A1.7 groups

**Groups** (decisions 1-4; every span is counted once):

- ``qualification``: ``izuzetak`` or ``uslov``; takes precedence over every
  other label. Sub-flag ``mixed``: a qualification that also has ``obaveza``
  or ``zabrana_pravilo``; reported as its own subgroup (``qualification_mixed``,
  and the rest as ``qualification_pure``) but stays in ``qualification``.
- ``general_rule``: ``obaveza`` or ``zabrana_pravilo`` without ``izuzetak``
  and ``uslov``; extra ``definicija``, ``upucivanje`` or ``rok_trajanje`` do
  not change it.
- ``definition_reference``: ``definicija`` and/or ``upucivanje`` without a
  qualification or a general rule; outside the main comparison, reported.
- ``excluded``: only ``rok_trajanje`` and/or ``ostalo``.

**Measure** (decision 6): per-span R_unique at a budget of B = 2500
characters, ``span_types.span_recall`` (share of the span's characters
covered by the passages kept by ``metrics.cut_to_budget``; overlaps count
once). CUAD from ``runs/paper2-doc-fixed`` (document scope), LegalBench-RAG
from ``runs/paper2-corpus`` (corpus scope); every dataset separately.

**Configurations**: 5 retrievers x {naive, struct_a} x {no rerank, rerank}.
Per dataset, retriever and configuration::

    Δ = weighted mean R_unique(qualification) − weighted mean R_unique(general_rule)
    weighted mean = Σ weight·R / Σ weight within the group (sample column ``weight``)

Contrasts: Δ(config) − Δ(struct_a, no rerank) for the three other
configurations of the same retriever; negative = qualifications relatively
worse covered. Sensitivity: everything again with equal weights
(``weighting = equal``). The subgroups ``qualification_mixed`` and
``qualification_pure`` get the same Δ and contrasts against
``general_rule`` (``comparison`` column), as a secondary report.

**Uncertainty**: paired bootstrap over documents (``stats.DocResampler``:
documents drawn with replacement, each with all its spans; one draw set per
dataset, shared by all configurations, weightings and length groups); 95%
percentile interval. A draw in which a group has no span gives no value and
is dropped (``n_boot_valid``).

p-values are bootstrap p-values from the same draws, not the sign-flip test
of ``src.eval.stats``: the null hypothesis here is "the configuration
changes the coverage of qualifications and general rules equally", and
flipping the sign of a document's per-span differences is not a symmetry
of that null (it tests "the configuration changes nothing"). The null
distribution is the bootstrap distribution centred on the estimate::

    p = (1 + #{|T* − T| ≥ |T|}) / (1 + n_boot_valid)

two-sided, with the +1 correction of ``stats.p_values``. Holm
(``stats.holm``) over the five retrievers, per dataset × weighting × length
group × comparison × contrast. Δ rows carry an uncorrected p-value.

**Length control** (decision 7): per dataset, cut points at the 1/3 and 2/3
quantiles (numpy default, linear interpolation, unweighted) of the lengths
in characters of all included spans (qualification + general rule); a
length equal to a cut point goes to the lower group. The same cut points for
all configurations; Δ and contrasts are repeated inside each group; if a
group lacks qualifications or general rules, its rows are NA.

**Reliability** (decision 9): Cohen's kappa over the four A1.7 groups
(``excluded`` as its own category) between two annotators, before they
reconcile, plus percent agreement and the confusion matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.annotation import span_types as st

# --- constants -----------------------------------------------------------------

QUALIFICATION = "qualification"
GENERAL_RULE = "general_rule"
DEFINITION_REFERENCE = "definition_reference"
EXCLUDED = "excluded"
GROUPS = [QUALIFICATION, GENERAL_RULE, DEFINITION_REFERENCE, EXCLUDED]
# groups and subgroups reported in levels.csv
LEVEL_GROUPS = [QUALIFICATION, "qualification_mixed", "qualification_pure", GENERAL_RULE, DEFINITION_REFERENCE]
# comparison name -> the group compared with general rules
COMPARISONS = {"main": QUALIFICATION, "mixed": "qualification_mixed", "pure": "qualification_pure"}

BUDGET = 2500
CHUNKINGS = ["naive", "struct_a"]
RETRIEVERS = ["bm25", "dense_generic", "dense_legalbert", "hybrid_generic", "hybrid_legalbert"]
REFERENCE = ("struct_a", False)  # Δ of every other configuration is compared with A without rerank
CONFIGS = [("struct_a", False), ("struct_a", True), ("naive", False), ("naive", True)]
RUNS = {"cuad": Path("runs/paper2-doc-fixed"), "legalbenchrag": Path("runs/paper2-corpus")}
WEIGHTINGS = ["weighted", "equal"]
ALL_LENGTHS = "all"

DEFAULT_LABELS = [st.OUT_DIR / "pilot_konacno.csv", st.OUT_DIR / "glavna_anotacija.xlsx"]
PILOT_LABELS = [st.OUT_DIR / "pilot_konacno.csv"]
DEFAULT_OUT = Path("runs/a1-qualification")
PILOT_OUT = Path("runs/a1-qualification-PILOT")
SECOND_FILE = st.OUT_DIR / "drugo_oznacavanje_50.xlsx"
SECOND_SIZE = 50
DEFAULT_N_BOOT = 10_000
ALPHA = 0.05

PILOT_STATUS = "PILOT (pilot labels only; not for the paper)"
MAIN_STATUS = "MAIN"


# --- grouping ----------------------------------------------------------------------


def a17_group(labels: dict) -> str:
    """A1.7 group of one span from its type keys (``span_types.TYPE_KEYS``, 0/1)."""
    on = lambda k: bool(int(labels.get(k, 0) or 0))  # noqa: E731
    if on("exception") or on("condition"):
        return QUALIFICATION
    if on("obligation") or on("prohibition_rule"):
        return GENERAL_RULE
    if on("definition") or on("cross_reference"):
        return DEFINITION_REFERENCE
    if on("deadline_duration") or on("other"):
        return EXCLUDED
    raise ValueError("span has no type")


def is_mixed(labels: dict) -> bool:
    on = lambda k: bool(int(labels.get(k, 0) or 0))  # noqa: E731
    return a17_group(labels) == QUALIFICATION and (on("obligation") or on("prohibition_rule"))


def level_groups(group: str, mixed: bool) -> list[str]:
    """The LEVEL_GROUPS a span belongs to."""
    if group == QUALIFICATION:
        return [QUALIFICATION, "qualification_mixed" if mixed else "qualification_pure"]
    return [group] if group in LEVEL_GROUPS else []


def tercile_cuts(lengths: Sequence[float]) -> tuple[float, float]:
    c1, c2 = np.quantile(np.asarray(lengths, dtype=float), [1 / 3, 2 / 3])
    return float(c1), float(c2)


def length_group(length: float, cuts: tuple[float, float]) -> str:
    """A length on a cut point goes to the lower group."""
    if length <= cuts[0]:
        return "short"
    if length <= cuts[1]:
        return "medium"
    return "long"


LENGTH_GROUPS = ["short", "medium", "long"]


def grouped_spans(label_rows: Sequence[dict]) -> tuple[list[dict], dict[str, tuple[float, float]]]:
    """Rows of span_types.merge (labels + sample metadata) with group, mixed and
    length group (cut points per dataset over qualification + general rule)."""
    out = []
    for r in label_rows:
        g = a17_group(r)
        out.append({**r, "length": int(r["end"]) - int(r["start"]), "group": g, "mixed": int(is_mixed(r))})
    cuts = {}
    for d in sorted({r["dataset"] for r in out}):
        included = [r["length"] for r in out if r["dataset"] == d and r["group"] in (QUALIFICATION, GENERAL_RULE)]
        cuts[d] = tercile_cuts(included) if included else (math.nan, math.nan)
    for r in out:
        r["length_group"] = length_group(r["length"], cuts[r["dataset"]]) \
            if r["group"] in (QUALIFICATION, GENERAL_RULE) else ""
    return out, cuts


# --- statistics ----------------------------------------------------------------------


def _group_masks(spans: Sequence[dict], length: str) -> dict[str, np.ndarray]:
    in_length = np.array([length == ALL_LENGTHS or s["length_group"] == length for s in spans])
    masks = {}
    for g in LEVEL_GROUPS:
        masks[g] = np.array([g in level_groups(s["group"], bool(s["mixed"])) for s in spans]) & in_length
    return masks


def _wmean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """values (n, c), weights (n,): weighted column means, nan without weight."""
    total = weights.sum()
    return values.T @ weights / total if total > 0 else np.full(values.shape[1], np.nan)


def _boot_wmean(res, values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Bootstrap weighted means (n_boot, c) of the masked spans; nan in draws
    without any of them."""
    w = np.where(mask, weights, 0.0)
    num = res.doc_sums(values * w[:, None])
    den = res.doc_sums(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (res.boot_weights @ num) / (res.boot_weights @ den)[:, None]


def _interval_p(observed: float, boot: np.ndarray) -> dict:
    valid = boot[~np.isnan(boot)]
    if math.isnan(observed) or len(valid) == 0:
        return {"ci_low": math.nan, "ci_high": math.nan, "p_value": math.nan, "n_boot_valid": len(valid)}
    low, high = np.quantile(valid, [0.025, 0.975])
    threshold = abs(observed) * (1 - 1e-9) - 1e-12
    extreme = int((np.abs(valid - observed) >= threshold).sum())
    return {"ci_low": float(low), "ci_high": float(high), "p_value": (1 + extreme) / (1 + len(valid)),
            "n_boot_valid": len(valid)}


def analyze_dataset(spans: Sequence[dict], recall: dict[tuple[str, str, str, bool], float], dataset: str,
                    n_boot: int = DEFAULT_N_BOOT, seed: int = 0, retrievers: Sequence[str] = RETRIEVERS,
                    configs: Sequence[tuple[str, bool]] = CONFIGS) -> dict[str, list[dict]]:
    """spans: grouped_spans rows of one dataset (all groups). recall:
    (span_id, chunking, retriever, rerank) -> R_unique at the budget.
    Returns rows for levels, deltas and contrasts."""
    from src.eval.stats import DocResampler

    spans = [s for s in spans if s["dataset"] == dataset and s["group"] != EXCLUDED]
    if not spans:
        return {"levels": [], "deltas": [], "contrasts": []}
    columns = [(c, r, rr) for r in retrievers for c, rr in configs]
    values = np.array([[recall[(s["span_id"], c, r, rr)] for c, r, rr in columns] for s in spans])
    res = DocResampler([s["doc_id"] for s in spans], n_boot, 0, np.random.default_rng(seed))
    docs = np.array([s["doc_id"] for s in spans])
    weightings = {"weighted": np.array([float(s["weight"]) for s in spans]), "equal": np.ones(len(spans))}

    levels, deltas, contrasts = [], [], []
    for weighting, weights in weightings.items():
        for length in [ALL_LENGTHS, *LENGTH_GROUPS]:
            masks = _group_masks(spans, length)
            means = {g: _wmean(values[m], weights[m]) for g, m in masks.items()}
            boots = {g: _boot_wmean(res, values, weights, m) for g, m in masks.items()}
            base = {"dataset": dataset, "weighting": weighting, "length_group": length}
            if length == ALL_LENGTHS:  # group levels only over all lengths
                for g in LEVEL_GROUPS:
                    for j, (c, r, rr) in enumerate(columns):
                        ip = _interval_p(float(means[g][j]), boots[g][:, j])
                        levels.append({**base, "group": g, "chunking": c, "retriever": r, "rerank": rr,
                                       "n_spans": int(masks[g].sum()), "n_docs": len(set(docs[masks[g]])),
                                       "sum_weight": float(weights[masks[g]].sum()),
                                       "mean_r_unique": float(means[g][j]), "ci_low": ip["ci_low"],
                                       "ci_high": ip["ci_high"], "n_boot_valid": ip["n_boot_valid"]})
            for comparison, group in COMPARISONS.items():
                n_q, n_g = int(masks[group].sum()), int(masks[GENERAL_RULE].sum())
                delta = means[group] - means[GENERAL_RULE]
                delta_boot = boots[group] - boots[GENERAL_RULE]
                estimable = n_q > 0 and n_g > 0
                for j, (c, r, rr) in enumerate(columns):
                    ip = _interval_p(float(delta[j]) if estimable else math.nan, delta_boot[:, j])
                    deltas.append({**base, "comparison": comparison, "chunking": c, "retriever": r, "rerank": rr,
                                   "n_qualification": n_q, "n_general_rule": n_g,
                                   "mean_qualification": float(means[group][j]) if n_q else math.nan,
                                   "mean_general_rule": float(means[GENERAL_RULE][j]) if n_g else math.nan,
                                   "delta": float(delta[j]) if estimable else math.nan, **ip})
                for r in retrievers:
                    ref = columns.index((REFERENCE[0], r, REFERENCE[1]))
                    for c, rr in configs:
                        if (c, rr) == REFERENCE:
                            continue
                        j = columns.index((c, r, rr))
                        observed = float(delta[j] - delta[ref]) if estimable else math.nan
                        ip = _interval_p(observed, delta_boot[:, j] - delta_boot[:, ref])
                        contrasts.append({**base, "comparison": comparison, "retriever": r, "chunking": c,
                                          "rerank": rr, "reference": f"{REFERENCE[0]}/rerank={REFERENCE[1]}",
                                          "n_qualification": n_q, "n_general_rule": n_g,
                                          "delta": float(delta[j]) if estimable else math.nan,
                                          "delta_reference": float(delta[ref]) if estimable else math.nan,
                                          "contrast": observed, **ip})
    apply_holm(contrasts)
    return {"levels": levels, "deltas": deltas, "contrasts": contrasts}


HOLM_KEYS = ("dataset", "weighting", "length_group", "comparison", "chunking", "rerank")


def apply_holm(rows: list[dict], alpha: float = ALPHA) -> None:
    """Holm over the retrievers of one contrast; NA rows are left out."""
    from src.eval.stats import holm

    families: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if not math.isnan(r["p_value"]):
            families[tuple(r[k] for k in HOLM_KEYS)].append(i)
        r.update({"p_holm": math.nan, "holm_m": 0, "significant": ""})
    for members in families.values():
        for i, p in zip(members, holm([rows[i]["p_value"] for i in members])):
            rows[i].update({"p_holm": float(p), "holm_m": len(members), "significant": bool(p < alpha)})


# --- recall from the runs -------------------------------------------------------------


def recall_at_budget(runs: dict[str, Path], spans: Sequence[dict], log=None, budget: int = BUDGET,
                     retrievers: Sequence[str] = RETRIEVERS) -> tuple[list[dict], dict]:
    """Per-span R_unique at the budget for the analysed configurations, each
    dataset from its own run (span_types.span_recall_rows)."""
    rows = []
    for dataset, run in runs.items():
        ds_spans = [s for s in spans if s["dataset"] == dataset and s["group"] != EXCLUDED]
        if not ds_spans:
            continue
        if log:
            log(f"{dataset}: {len(ds_spans)} spans from {run}")
        all_rows = st.span_recall_rows(run, ds_spans, CHUNKINGS, retrievers, log)
        rows += [r for r in all_rows if r["cut"] == "chars" and int(r["depth"]) == budget]
    recall = {(r["span_id"], r["chunking"], r["retriever"], bool(r["rerank"])): float(r["span_recall"]) for r in rows}
    return rows, recall


# --- reliability ----------------------------------------------------------------------


def cohen_kappa_nominal(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa for two nominal label sequences; nan when chance agreement is 1."""
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty sequences of equal length")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / n**2
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def group_agreement(a: dict[str, dict], b: dict[str, dict]) -> tuple[dict, list[dict], list[dict]]:
    """Kappa and percent agreement on the A1.7 groups over spans both annotators
    finished; confusion matrix and per-span rows."""
    common = sorted(s for s in a.keys() & b.keys() if a[s]["done"] and b[s]["done"])
    if not common:
        raise ValueError("no span finished by both annotators")
    ga = [a17_group(a[s]) for s in common]
    gb = [a17_group(b[s]) for s in common]
    info = {"n": len(common), "only_in_one": len(a.keys() ^ b.keys()),
            "unfinished": len([s for s in a.keys() & b.keys() if not (a[s]["done"] and b[s]["done"])]),
            "percent_agreement": 100 * sum(x == y for x, y in zip(ga, gb)) / len(common),
            "kappa": cohen_kappa_nominal(ga, gb)}
    counts = Counter(zip(ga, gb))
    confusion = [{"annotator_a": g, **{f"b_{h}": counts[(g, h)] for h in GROUPS}} for g in GROUPS]
    per_span = [{"span_id": s, "group_a": x, "group_b": y, "agree": int(x == y)} for s, x, y in zip(common, ga, gb)]
    return info, confusion, per_span


# --- second annotation sample ---------------------------------------------------------


def draw_second(sample: Sequence[st.SampledSpan], size: int = SECOND_SIZE,
                seed: int = st.DEFAULT_SEED) -> list[st.SampledSpan]:
    """``size`` random spans of the main annotation (non-pilot spans), in sample order."""
    main = [s for s in sample if s.pilot == 0]
    if len(main) < size:
        raise ValueError(f"only {len(main)} non-pilot spans")
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(len(main), size=size, replace=False).tolist())
    return [s for i, s in enumerate(main) if i in chosen]


def write_second_file(path: Path, spans: Sequence[st.SampledSpan], texts, questions, seed: int = st.DEFAULT_SEED) -> int:
    """Annotator xlsx in the format of glavna_anotacija.xlsx (empty type
    columns with 0/1 drop-downs, shuffled rows). Refuses to overwrite."""
    from src.annotation.to_xlsx import convert

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; not overwriting (it may hold annotations)")
    rows = st.export_rows(spans, texts, questions, np.random.default_rng(seed))
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / (path.stem + ".csv")
        st.write_annotator_file(csv_path, rows)
        path.parent.mkdir(parents=True, exist_ok=True)
        return convert(csv_path, path, binary=st.TYPE_COLUMNS)


# --- output ----------------------------------------------------------------------------

GROUP_FIELDS = ["status", "span_id", "dataset", "source", "category", "doc_id", "query_id", "start", "end",
                "length", "weight", *st.TYPE_KEYS, "group", "mixed", "length_group"]
LEVEL_FIELDS = ["status", "dataset", "weighting", "length_group", "group", "chunking", "retriever", "rerank",
                "n_spans", "n_docs", "sum_weight", "mean_r_unique", "ci_low", "ci_high", "n_boot_valid"]
DELTA_FIELDS = ["status", "dataset", "weighting", "length_group", "comparison", "chunking", "retriever", "rerank",
                "n_qualification", "n_general_rule", "mean_qualification", "mean_general_rule", "delta", "ci_low",
                "ci_high", "p_value", "n_boot_valid"]
CONTRAST_FIELDS = ["status", "dataset", "weighting", "length_group", "comparison", "retriever", "chunking", "rerank",
                   "reference", "n_qualification", "n_general_rule", "delta", "delta_reference", "contrast",
                   "ci_low", "ci_high", "p_value", "n_boot_valid", "p_holm", "holm_m", "significant"]
CUT_FIELDS = ["status", "dataset", "cut_1", "cut_2", "length_group", "group", "n_spans"]
COUNT_FIELDS = ["status", "dataset", "group", "n_spans", "n_mixed", "sum_weight"]


def _write(path: Path, rows: Sequence[dict], fields: Sequence[str], status: str) -> None:
    st.write_csv(path, [{"status": status, **r} for r in rows], fields)


def group_counts(spans: Sequence[dict]) -> list[dict]:
    out = []
    for d in sorted({s["dataset"] for s in spans}):
        for g in GROUPS:
            ss = [s for s in spans if s["dataset"] == d and s["group"] == g]
            out.append({"dataset": d, "group": g, "n_spans": len(ss), "n_mixed": sum(s["mixed"] for s in ss),
                        "sum_weight": sum(float(s["weight"]) for s in ss)})
    return out


def cut_rows(spans: Sequence[dict], cuts: dict) -> list[dict]:
    out = []
    for d, (c1, c2) in sorted(cuts.items()):
        for lg in LENGTH_GROUPS:
            for g in (QUALIFICATION, GENERAL_RULE):
                n = sum(1 for s in spans if s["dataset"] == d and s["group"] == g and s["length_group"] == lg)
                out.append({"dataset": d, "cut_1": c1, "cut_2": c2, "length_group": lg, "group": g, "n_spans": n})
    return out


# --- CLI --------------------------------------------------------------------------------


def cmd_analyze(args) -> int:
    status = PILOT_STATUS if args.dry_run else MAIN_STATUS
    labels = [Path(p) for p in (args.labels or (PILOT_LABELS if args.dry_run else DEFAULT_LABELS))]
    out_dir = Path(args.out_dir or (PILOT_OUT if args.dry_run else DEFAULT_OUT))
    log = st.Log(Path(args.log or f"runs/{out_dir.name}.log"))
    log(f"A1.7 qualification test [{status}]: labels {[str(p) for p in labels]}, out {out_dir}, "
        f"n_boot {args.n_boot}, seed {args.seed}, budget {BUDGET}")
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        log(f"{out_dir} is not empty; refusing to overwrite (use --force or another --out-dir)")
        log.close()
        return 1
    sample = st.read_sample(Path(args.sample))
    merged = st.merge(labels, sample, partial=args.dry_run or args.partial)
    spans, cuts = grouped_spans(merged)
    log(f"{len(spans)} labelled spans of {len(sample)}")
    for c in group_counts(spans):
        log(f"  {c['dataset']:14s} {c['group']:22s} n={c['n_spans']:3d} mixed={c['n_mixed']:3d}")
    for d, (c1, c2) in sorted(cuts.items()):
        log(f"  {d}: length tercile cut points {c1:.1f}, {c2:.1f}")
    runs = {d: Path(p) for d, p in RUNS.items()}
    recall_rows, recall = recall_at_budget(runs, spans, log)
    log(f"{len(recall_rows)} span x configuration rows at B = {BUDGET}")
    results: dict[str, list[dict]] = defaultdict(list)
    for i, dataset in enumerate(sorted({s["dataset"] for s in spans})):
        log(f"bootstrap {dataset} ({i + 1}/{len({s['dataset'] for s in spans})})")
        for name, rows in analyze_dataset(spans, recall, dataset, args.n_boot, args.seed).items():
            results[name] += rows
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "span_groups.csv", spans, GROUP_FIELDS, status)
    _write(out_dir / "span_recall.csv", recall_rows, ["status", *st.SPAN_RECALL_FIELDS], status)
    _write(out_dir / "group_counts.csv", group_counts(spans), COUNT_FIELDS, status)
    _write(out_dir / "length_cuts.csv", cut_rows(spans, cuts), CUT_FIELDS, status)
    _write(out_dir / "levels.csv", results["levels"], LEVEL_FIELDS, status)
    _write(out_dir / "deltas.csv", results["deltas"], DELTA_FIELDS, status)
    _write(out_dir / "contrasts.csv", results["contrasts"], CONTRAST_FIELDS, status)
    settings = {
        "status": status, "labels": [str(p) for p in labels], "sample": str(args.sample),
        "label_sha256": {str(p): st.sha256(p) for p in labels}, "runs": {d: str(p) for d, p in runs.items()},
        "budget": BUDGET, "chunkings": CHUNKINGS, "retrievers": RETRIEVERS,
        "reference": f"{REFERENCE[0]}, rerank={REFERENCE[1]}", "n_boot": args.n_boot, "seed": args.seed,
        "alpha": ALPHA, "holm_families": list(HOLM_KEYS) + ["(over the 5 retrievers)"],
        "interval": "95% percentile, paired bootstrap over documents, one draw set per dataset",
        "p_value": "two-sided bootstrap p from the centred bootstrap distribution, (1 + #|T*-T|>=|T|)/(1 + B)",
        "length_cuts": {d: list(c) for d, c in cuts.items()},
    }
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log(f"wrote {out_dir}: {len(results['levels'])} level, {len(results['deltas'])} delta, "
        f"{len(results['contrasts'])} contrast rows")
    log.close()
    return 0


def cmd_second_sample(args) -> int:
    log = st.Log(Path(args.log))
    out = Path(args.out)
    if out.exists():
        log(f"{out} exists; refusing to overwrite")
        log.close()
        return 1
    sample = st.read_sample(Path(args.sample))
    spans = draw_second(sample, args.size, args.seed)
    records = st.read_gold_records(args.gold)
    questions = {(r["dataset"], r["query_id"]): r["question"] for r in records}
    texts = st.load_texts(s.dataset for s in spans)
    n = write_second_file(out, spans, texts, questions, args.seed)
    log(f"second annotation: {n} spans (seed {args.seed}) from {len(sample)} sampled, non-pilot only -> {out}")
    log(f"  span ids: {', '.join(s.span_id for s in spans)}")
    log(f"  per source: {dict(Counter(s.source for s in spans))}")
    log.close()
    return 0


def cmd_reliability(args) -> int:
    log = st.Log(Path(args.log))
    a, b = st.read_annotations(Path(args.a)), st.read_annotations(Path(args.b))
    if args.only_second:
        ids = set(st.read_annotations(SECOND_FILE)) if Path(SECOND_FILE).exists() else None
        if ids:
            a = {k: v for k, v in a.items() if k in ids}
            b = {k: v for k, v in b.items() if k in ids}
    info, confusion, per_span = group_agreement(a, b)
    log(f"A1.7 group agreement {args.a} vs {args.b}: n={info['n']} (only in one {info['only_in_one']}, "
        f"unfinished {info['unfinished']}), agreement {info['percent_agreement']:.1f}%, kappa {info['kappa']:.3f}")
    for row in confusion:
        log("  " + row["annotator_a"].ljust(22) + " ".join(f"{row[f'b_{h}']:4d}" for h in GROUPS))
    if args.out_dir:
        out = Path(args.out_dir)
        st.write_csv(out / "reliability.csv", [info], list(info))
        st.write_csv(out / "reliability_confusion.csv", confusion, ["annotator_a", *[f"b_{h}" for h in GROUPS]])
        st.write_csv(out / "reliability_spans.csv", per_span, list(per_span[0]))
        log(f"wrote {out}/reliability*.csv")
    log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="the A1.7 test")
    a.add_argument("--labels", nargs="*", help="final label files (default: pilot_konacno.csv glavna_anotacija.xlsx)")
    a.add_argument("--sample", default=str(st.SAMPLE_FILE))
    a.add_argument("--dry-run", action="store_true", help="pilot labels only; outputs marked PILOT")
    a.add_argument("--partial", action="store_true", help="allow sampled spans without labels")
    a.add_argument("--out-dir")
    a.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--force", action="store_true")
    a.add_argument("--log")
    a.set_defaults(func=cmd_analyze)

    s = sub.add_parser("second-sample", help="50 spans for the independent second annotation")
    s.add_argument("--sample", default=str(st.SAMPLE_FILE))
    s.add_argument("--gold", type=Path, default=st.DEFAULT_GOLD)
    s.add_argument("--size", type=int, default=SECOND_SIZE)
    s.add_argument("--seed", type=int, default=st.DEFAULT_SEED)
    s.add_argument("--out", default=str(SECOND_FILE))
    s.add_argument("--log", default="runs/a1-second-sample.log")
    s.set_defaults(func=cmd_second_sample)

    r = sub.add_parser("reliability", help="Cohen's kappa on the A1.7 groups between two annotators")
    r.add_argument("a")
    r.add_argument("b")
    r.add_argument("--only-second", action="store_true", help="restrict to the spans of drugo_oznacavanje_50.xlsx")
    r.add_argument("--out-dir", default=str(DEFAULT_OUT))
    r.add_argument("--log", default="runs/a1-reliability.log")
    r.set_defaults(func=cmd_reliability)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
