"""Analyses added for the first revision of the journal article.

    python -m src.eval.revision usability   # comment 6: rating vs conventional recall and any overlap
    python -m src.eval.revision heldout     # minor 6: legal MiniLM vs bge-reranker-v2-m3 on the held-out queries
    python -m src.eval.revision splits      # minor 7: which rule placed each cut of splitter A
    python -m src.eval.revision partial     # comment 2: spans with rule and qualification returned in part
    python -m src.eval.revision splitters   # comment 1: A against controls, and against RCTS for all first stages
    python -m src.eval.revision header      # comment 3: question x document header for MiniLM
    python -m src.eval.revision inputs      # minor 1, 2: unanswered questions, provisions longer than a model reads
    python -m src.eval.revision numbers     # \\res keys and tables for journal_short/tables

Each subcommand reads logged runs only and writes ``runs/revision/<name>/*.csv``;
they do not depend on each other, except ``numbers``, which reads their output.
Statistics are those of the article: differences paired by query, percentile
intervals from 10,000 bootstrap draws of documents, sign-flip tests over
documents with 100,000 draws, Holm within the family named in each function.
These analyses were specified in answer to the reviewer, after the main results
were known.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.eval import runlog, stats
from src.eval.metrics import cut_to_budget, intersection_length, merge_intervals, precision_recall, total_length, unique_length, unique_precision_recall

OUT = Path("runs/revision")
LATEX = Path("../journal_short/tables")
BUDGET = 2500
POOL = 50
N_BOOT, N_PERM, SEED = 10_000, 100_000, 42
WORKERS = min(10, max(1, (os.cpu_count() or 2) // 2))
FIRST = {
    "bm25": "BM25", "dense_generic": "MPNet", "dense_legalbert": "LEGAL-BERT", "hybrid_generic": "BM25+MPNet",
    "hybrid_legalbert": "BM25+LEGAL-BERT", "dense_bge": "BGE", "dense_e5": "E5", "dense_gte": "GTE",
    "hybrid_bge": "BM25+BGE", "hybrid_e5": "BM25+E5", "hybrid_gte": "BM25+GTE",
}
KEY = {
    "bm25": "bm25", "dense_generic": "mpnet", "dense_legalbert": "legalbert", "hybrid_generic": "hybmpnet",
    "hybrid_legalbert": "hyblegalbert", "dense_bge": "bge", "dense_e5": "e5", "dense_gte": "gte",
    "hybrid_bge": "hybbge", "hybrid_e5": "hybe5", "hybrid_gte": "hybgte",
}
ESTABLISHED = list(FIRST)[:5]
DS = {"legalbenchrag": "lbr", "cuad": "cuad"}
MEASURES = ("ru", "unique_chars", "passages", "repeated", "right_doc", "pool_gold", "pool_right")


def log(message: str) -> None:
    print(message, flush=True)


def write(name: str, file: str, rows: Sequence[dict]) -> None:
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log(f"revision: wrote {folder / file} ({len(rows)} rows)")


def read(name: str, file: str) -> list[dict]:
    with open(OUT / name / file, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- per-query measures from a log --------------------------------------------


def query_measures(ranked: Sequence, pool: Sequence, query) -> tuple[float, ...]:
    """MEASURES of one ranking cut to BUDGET; ``pool`` is the first-stage top 50."""
    kept = cut_to_budget(runlog.as_chunks(ranked), BUDGET)
    used = sum(c.end_char - c.start_char for c in kept)
    _, ru = unique_precision_recall(kept, query.gold_spans, query.doc_id)
    unique = unique_length(kept)
    right = sum(c.end_char - c.start_char for c in kept if c.doc_id == query.doc_id)
    in_doc = [c for c in pool if c.doc_id == query.doc_id]
    gold = merge_intervals((g.start_char, g.end_char) for g in query.gold_spans)
    hit = intersection_length(merge_intervals((c.start, c.end) for c in in_doc), gold) > 0
    return ru, unique, len(kept), used - unique, right / used if used else 0.0, float(hit), len(in_doc) / len(pool) if pool else 0.0


def measure_file(job: tuple) -> dict[str, tuple[float, ...]]:
    """query_id -> MEASURES for one candidates file; job = (run, dataset, chunking, retriever, rerank, documents)."""
    run, dataset, chunking, retriever, rerank, documents = job
    gold = runlog.read_gold(Path(run) / runlog.GOLD_FILE)
    out = {}
    with open(runlog.candidates_path(Path(run), dataset, chunking, retriever), encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if documents is not None and record["doc_id"] not in documents:
                continue
            candidates = [runlog.Candidate(**c) for c in record["candidates"]]
            first = sorted(candidates, key=lambda c: c.rank)
            ranked = first
            if rerank:
                ranked = sorted((c for c in candidates if c.rerank_rank is not None), key=lambda c: c.rerank_rank)
            out[record["query_id"]] = query_measures(ranked, first[:POOL], gold[(dataset, record["query_id"])])
    return out


def measure(jobs: dict[tuple, tuple]) -> dict[tuple, dict[str, tuple[float, ...]]]:
    out = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (key, value) in enumerate(zip(jobs, pool.map(measure_file, jobs.values())), 1):
            out[key] = value
            if i % 10 == 0 or i == len(jobs):
                log(f"revision: read {i}/{len(jobs)} logs")
    return out


def doc_of(run: str, dataset: str, ids: Sequence[str]) -> list[str]:
    gold = runlog.read_gold(Path(run) / runlog.GOLD_FILE)
    return [gold[(dataset, q)].doc_id for q in ids]


class Tester:
    """Paired differences of one collection; the same draws for every comparison."""

    def __init__(self, doc_ids: Sequence[str], n_perm: int = N_PERM):
        self.r = stats.DocResampler(doc_ids, N_BOOT, n_perm, np.random.default_rng(SEED))

    def __call__(self, diff: np.ndarray) -> dict:
        sums = self.r.doc_sums(np.asarray(diff, dtype=float))
        low, high = np.quantile(self.r.boot_means(sums), [0.025, 0.975])
        exact = self.r.exact_signs is not None
        p = stats.p_values(np.array([diff.mean()]), self.r.flip_means(sums, exact)[:, None], exact)[0]
        return {"n_queries": self.r.n_queries, "n_docs": self.r.n_docs, "diff": float(diff.mean()),
                "ci_low": float(low), "ci_high": float(high), "p_value": float(p)}


def add_holm(rows: list[dict]) -> None:
    for row, p in zip(rows, stats.holm([r["p_value"] for r in rows])):
        row.update({"p_holm": float(p), "holm_m": len(rows), "significant": bool(p < stats.ALPHA)})


def column(values: dict[str, tuple], ids: Sequence[str], name: str) -> np.ndarray:
    i = MEASURES.index(name)
    return np.array([values[q][i] for q in ids])


# --- comment 1: splitter controls ------------------------------------------------

CONTROLS = ["naive", "naive0", "rcts", "rcts0", "matched"]
CONTROL_RETRIEVERS = ["bm25", "dense_generic", "dense_e5"]
CONTROL_RUNS = {"legalbenchrag": "runs/rev-controls-lbr", "cuad": "runs/rev-controls-cuad"}
ALL_RUNS = {"legalbenchrag": "runs/o7-corpus", "cuad": "runs/o7-doc"}


def splitters() -> None:
    """Family 1: A minus each of the five controls x 3 first stages x 2 collections (30 tests).
    Family 2: A minus RCTS x 11 first stages x 2 collections (22 tests)."""
    logged = ("naive", "rcts", "struct_a")  # scored in the o7 runs, on the same queries
    jobs = {("controls", d, c, r): (ALL_RUNS[d] if c in logged else run, d, c, r, False, None)
            for d, run in CONTROL_RUNS.items() for c in [*CONTROLS, "struct_a"] for r in CONTROL_RETRIEVERS}
    jobs |= {("all", d, c, r): (run, d, c, r, False, None) for d, run in ALL_RUNS.items() for c in ("rcts", "struct_a") for r in FIRST}
    got = measure(jobs)
    levels, families = [], {"controls": [], "all": []}
    for d, run in CONTROL_RUNS.items():
        ids = list(got[("controls", d, "struct_a", "bm25")])
        golds = [runlog.read_gold(Path(x) / runlog.GOLD_FILE) for x in (run, ALL_RUNS[d])]
        if any(golds[0][(d, q)] != golds[1][(d, q)] for q in ids):
            raise SystemExit(f"{run}: gold spans differ from {ALL_RUNS[d]}")
        test = Tester(doc_of(run, d, ids))
        for (family, dataset, c, r), values in got.items():
            if dataset != d:
                continue
            if family == "controls":
                levels.append({"dataset": d, "chunking": c, "retriever": r, "n_queries": len(ids),
                               **{m: float(column(values, ids, m).mean()) for m in MEASURES}})
            if c != "struct_a":
                diff = column(got[(family, d, "struct_a", r)], ids, "ru") - column(values, ids, "ru")
                families[family].append({"dataset": d, "retriever": r, "baseline": c, "variant": "struct_a", **test(diff)})
    write("splitters", "levels.csv", levels)
    for name, rows in families.items():
        add_holm(rows)
        write("splitters", f"comparisons_{name}.csv", rows)


# --- comment 3: question x header ------------------------------------------------

CORPUS = "runs/paper2-corpus"
CELLS = {  # state -> (run, reranked)
    "none": (CORPUS, False), "orig": (CORPUS, True), "short": ("runs/o11-lbr-template-ablation-corpus", True),
    "orig_header": ("runs/rev-header-orig-v2", True), "short_header": ("runs/rev-header-core", True),
}
CONTRASTS = {
    "header_orig": {"orig_header": 1, "orig": -1},
    "header_short": {"short_header": 1, "short": -1},
    "short_plain": {"short": 1, "orig": -1},
    "short_header": {"short_header": 1, "orig_header": -1},
    "interaction": {"short_header": 1, "short": -1, "orig_header": -1, "orig": 1},
    "orig_none": {"orig": 1, "none": -1}, "short_none": {"short": 1, "none": -1},
    "orig_header_none": {"orig_header": 1, "none": -1}, "short_header_none": {"short_header": 1, "none": -1},
}


def header() -> None:
    """Holm over 9 contrasts x 5 first stages x 2 splitters (90 tests on distinct coverage)."""
    d = "legalbenchrag"
    got = measure({(c, r, s): (run, d, c, r, rerank, None)
                   for c in ("naive", "struct_a") for r in ESTABLISHED for s, (run, rerank) in CELLS.items()})
    ids = list(got[("struct_a", "bm25", "none")])
    gold = runlog.read_gold(Path(CORPUS) / runlog.GOLD_FILE)
    sources = np.array([gold[(d, q)].source for q in ids])
    test = Tester([gold[(d, q)].doc_id for q in ids])
    levels, rows = [], []
    for c in ("naive", "struct_a"):
        for r in ESTABLISHED:
            for s in CELLS:
                for source in ["all", *dict.fromkeys(sources)]:
                    keep = np.ones(len(ids), bool) if source == "all" else sources == source
                    levels.append({"chunking": c, "retriever": r, "state": s, "source": source, "n_queries": int(keep.sum()),
                                   **{m: float(column(got[(c, r, s)], ids, m)[keep].mean()) for m in MEASURES}})
            for name, weights in CONTRASTS.items():
                diff = sum(w * column(got[(c, r, s)], ids, "ru") for s, w in weights.items())
                rows.append({"chunking": c, "retriever": r, "contrast": name, **test(diff)})
    add_holm(rows)
    write("header", "levels.csv", levels)
    write("header", "contrasts.csv", rows)


# --- minor 6: matched comparison of the two adapted options ------------------------

HELDOUT = {  # dataset -> (run with BGE scores, seeds' runs for established / newer first stages)
    "legalbenchrag": "runs/o7-corpus-rerank", "cuad": "runs/o7-doc-rerank",
}
SEEDS = (42, 43, 44)


def heldout() -> None:
    """Legal MiniLM minus bge-reranker-v2-m3 with A; per seed Holm over 11 first stages x 2 collections."""
    documents = {d: set(v) for d, v in json.loads(Path("splits/o9_test.json").read_text(encoding="utf-8"))["documents"].items()}
    jobs = {}
    for d, run in HELDOUT.items():
        for r in FIRST:
            jobs[(d, r, "bge")] = (run, d, "struct_a", r, True, documents[d])
            for s in SEEDS:
                folder = f"runs/o10-minilm-seed{s}" if r in ESTABLISHED else f"runs/o10-o7-minilm-seed{s}"
                jobs[(d, r, s)] = (folder, d, "struct_a", r, True, documents[d])
    got = measure(jobs)
    rows = {s: [] for s in SEEDS}
    levels = []
    for d, run in HELDOUT.items():
        ids = list(got[(d, "bm25", "bge")])
        test = Tester(doc_of(run, d, ids))
        for r in FIRST:
            bge = column(got[(d, r, "bge")], ids, "ru")
            legal = {s: column(got[(d, r, s)], ids, "ru") for s in SEEDS}
            levels.append({"dataset": d, "retriever": r, "n_queries": len(ids), "bge": float(bge.mean()),
                           "legal": float(np.mean([v.mean() for v in legal.values()]))})
            for s in SEEDS:
                rows[s].append({"dataset": d, "retriever": r, "seed": s, **test(legal[s] - bge)})
    for s in SEEDS:
        add_holm(rows[s])
    write("heldout", "levels.csv", levels)
    write("heldout", "comparisons.csv", [x for s in SEEDS for x in rows[s]])


# --- minor 7: origin of A's cuts -----------------------------------------------------

LEVEL_NAMES = ["paragraph", "sentence", "semicolon", "space"]


def cut_origins(document) -> Counter:
    """Origin of every passage start of A but the first: the kind of parser unit
    that starts there, or the fallback rule that divided a long unit."""
    from src.chunking.structural import SPLIT_LEVELS, chunk_struct_a
    from src.chunking.structure import parse

    units = parse(document)
    kind = {u.start: u.kind for u in units}
    counts: Counter = Counter()
    ends = None
    for chunk in chunk_struct_a(document)[1:]:
        if chunk.start_char in kind:
            counts["unit:" + kind[chunk.start_char]] += 1
            continue
        if ends is None:
            ends = [{m.end() for u in units for m in p.finditer(document.text, u.start, u.end)} for p in SPLIT_LEVELS]
        level = next((n for n, e in zip(LEVEL_NAMES, ends) if chunk.start_char in e), "character")
        counts["fallback:" + level] += 1
    return counts


def _origins_job(job) -> tuple[str, str, Counter]:
    dataset, document = job
    return dataset, document.source, cut_origins(document)


def splits() -> None:
    from src.eval.run_experiments import load_dataset

    jobs = [(d, doc) for d in DS for doc in load_dataset(d, None)[0].values()]
    totals: dict[tuple[str, str], Counter] = defaultdict(Counter)
    with ProcessPoolExecutor(WORKERS) as pool:
        for dataset, source, counts in pool.map(_origins_job, jobs, chunksize=8):
            for key in {(dataset, "all"), (dataset, source)}:
                totals[key] += counts
    kinds = sorted({k for c in totals.values() for k in c})
    write("splits", "origins.csv", [
        {"dataset": d, "source": s, "n_cuts": c.total(), "unit": sum(v for k, v in c.items() if k.startswith("unit:")),
         **{k: c[k] for k in kinds}} for (d, s), c in sorted(totals.items())])


# --- minor 1 and 2: unanswerable questions, long provisions ----------------------------


def inputs() -> None:
    """Questions with and without an annotated answer, and the share of B passages (with the header,
    as embedded) longer than the input of MPNet, and (text only) of the MiniLM reranker."""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    from src.chunking.metadata import build_embedding_text
    from src.eval.run_experiments import build_chunks, load_dataset

    hf_logging.set_verbosity_error()
    path = next(Path("data/raw/cuad").rglob("CUAD_v1.json"))
    qas = [q for doc in json.loads(path.read_text(encoding="utf-8"))["data"] for p in doc["paragraphs"] for q in p["qas"]]
    write("inputs", "questions.csv", [{"dataset": "cuad", "questions": len(qas), "answered": sum(bool(q["answers"]) for q in qas)}])
    models = {"mpnet": ("sentence-transformers/all-mpnet-base-v2", 384, True), "minilm": ("cross-encoder/ms-marco-MiniLM-L-6-v2", 512, False)}
    rows = []
    for d in DS:
        documents, _ = load_dataset(d, None)
        chunks = build_chunks(documents, "struct_b", {"min_len": 100})
        for name, (model, limit, with_header) in models.items():
            texts = [build_embedding_text(c, documents[c.doc_id]) if with_header else c.text for c in chunks]
            lengths = np.array([len(x) for x in AutoTokenizer.from_pretrained(model)(texts)["input_ids"]])
            rows.append({"dataset": d, "model": name, "limit": limit, "n_passages": len(chunks), "share_longer": float((lengths > limit).mean())})
    write("inputs", "long_provisions.csv", rows)


# --- comment 2: spans returned in part --------------------------------------------------


def partial() -> None:
    """For the annotated spans that hold a rule and its qualification: weighted share returned in full,
    in part and not at all within the budget. Only a span returned in part can show the rule without
    its qualification, so that share bounds how often this happens. Descriptive, from the A1.7 files."""
    folder = Path("runs/a1-qualification")
    with open(folder / "span_groups.csv", newline="", encoding="utf-8") as f:
        spans = {r["span_id"]: r for r in csv.DictReader(f)}
    values = defaultdict(dict)
    with open(folder / "span_recall.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            values[(r["dataset"], r["chunking"], r["retriever"], r["rerank"])][r["span_id"]] = float(r["span_recall"])
    rows = []
    for (d, c, r, rr), recall in values.items():
        for group in ("mixed", "general_rule"):
            ids = [s for s in recall if (spans[s]["mixed"] == "1" if group == "mixed" else spans[s]["group"] == group)]
            x = np.array([recall[s] for s in ids])
            w = np.array([float(spans[s]["weight"]) for s in ids])
            missing = np.array([(1 - recall[s]) * int(spans[s]["length"]) for s in ids])
            sampler = stats.DocResampler([spans[s]["doc_id"] for s in ids], N_BOOT, 1, np.random.default_rng(SEED))
            part = (x > 0) & (x < 1 - 1e-6)
            row = {"dataset": d, "chunking": c, "retriever": r, "rerank": rr, "group": group, "n_spans": len(ids),
                   "median_missing_chars": float(np.median(missing[part])) if part.any() else ""}
            for name, mask in (("full", x >= 1 - 1e-6), ("part", part), ("none", x == 0), ("part_of_found", part)):
                base = w * (x > 0) if name == "part_of_found" else w
                num, den = sampler.doc_sums(w * mask), sampler.doc_sums(base)
                with np.errstate(invalid="ignore", divide="ignore"):
                    boot = (sampler.boot_weights @ num) / (sampler.boot_weights @ den)
                low, high = np.nanquantile(boot, [0.025, 0.975])
                row |= {name: float(num.sum() / den.sum()), f"{name}_low": float(low), f"{name}_high": float(high)}
            rows.append(row)
    write("partial", "shares.csv", rows)


# --- comment 6: what the ratings follow --------------------------------------------------


def _boot_rho(columns: dict[str, np.ndarray], rating: np.ndarray, docs: Sequence, rng) -> dict[str, np.ndarray]:
    from src.annotation.usability import doc_draws, spearman

    index, counts = doc_draws(docs, N_BOOT, rng)
    out = {m: np.full(N_BOOT, np.nan) for m in columns}
    for b in range(N_BOOT):
        rows = np.repeat(np.arange(len(rating)), counts[b][index])
        for m, x in columns.items():
            out[m][b] = spearman(rating[rows], x[rows])
    return out


def usability() -> None:
    """Spearman of the expert's rating with four measures of exactly the passages shown (uncut), and with
    distinct coverage of the same rankings at the 2,500-character budget. Differences between correlations
    are paired: every draw takes documents with all their queries and ratings."""
    from itertools import combinations

    from src.annotation.usability import read_csv, read_design, spearman
    from src.eval.metrics import Chunk

    key = {r["rating_id"]: r for r in read_csv(Path("annotations/a4/kljuc.csv"))}
    ratings = read_csv(Path("runs/a4-usability/ratings.csv"))
    design = read_design(Path("annotations/a4/design.json"))
    at_budget, golds = {}, {}
    for d, spec in design["datasets"].items():
        golds[d] = runlog.read_gold(Path(spec["run"]) / runlog.GOLD_FILE)
        docs = {r["doc_id"] for r in ratings if r["dataset"] == d}
        for s in spec["systems"]:
            for q, v in measure_file((spec["run"], d, s["chunking"], s["retriever"], s["rerank"], docs)).items():
                at_budget[(d, q, s["name"])] = v[0]
    rows = []
    for r in ratings:
        query = golds[r["dataset"]][(r["dataset"], r["query_id"])]
        shown = [Chunk("", doc, "", a, b) for doc, a, b in json.loads(key[r["rating_id"]]["passages"])]
        _, distinct = unique_precision_recall(shown, query.gold_spans, query.doc_id)
        if abs(distinct - float(r["r_unique"])) > 1e-5:
            raise SystemExit(f"{r['rating_id']}: distinct coverage does not reproduce the key")
        rows.append({"rating_id": r["rating_id"], "dataset": r["dataset"], "query_id": r["query_id"], "doc_id": r["doc_id"],
                     "system": r["system"], "rating": int(r["rating"]), "distinct": distinct,
                     "conventional": precision_recall(shown, query.gold_spans, query.doc_id)[1], "any": float(distinct > 0),
                     "budget": at_budget[(r["dataset"], r["query_id"], r["system"])],
                     "chars": sum(c.end_char - c.start_char for c in shown)})
    write("usability", "sets.csv", rows)
    measures = ["distinct", "conventional", "any", "budget"]
    by_query = defaultdict(list)
    for r in rows:
        by_query[(r["dataset"], r["query_id"])].append(r)
    # Differences run in design order (fixed, A, A + rerank), as in the analysis fixed before the ratings:
    # the rank correlation of differences depends on their direction.
    order = {s["name"]: i for i, s in enumerate(next(iter(design["datasets"].values()))["systems"])}
    pairs = [{"doc_id": a["doc_id"], "dataset": a["dataset"], "rating": b["rating"] - a["rating"], **{m: b[m] - a[m] for m in measures}}
             for items in by_query.values() for a, b in combinations(sorted(items, key=lambda r: order[r["system"]]), 2)]
    out = []
    for scope, data, use in (("all", rows, measures), ("within_query", pairs, measures),
                             ("hits_only", [r for r in rows if r["any"]], ["distinct", "conventional", "budget"])):
        rating = np.array([float(r["rating"]) for r in data])
        columns = {m: np.array([r[m] for r in data]) for m in use}
        docs = [(r["dataset"], r["doc_id"]) for r in data]
        boot = _boot_rho(columns, rating, docs, np.random.default_rng(SEED))
        rho = {m: spearman(rating, x) for m, x in columns.items()}
        for m in use:
            low, high = np.nanquantile(boot[m], [0.025, 0.975])
            row = {"scope": scope, "measure": m, "n": len(data), "n_docs": len(set(docs)), "rho": rho[m], "ci_low": low, "ci_high": high}
            dl, dh = np.nanquantile(boot["distinct"] - boot[m], [0.025, 0.975]) if m != "distinct" else (0.0, 0.0)
            out.append(row | {"distinct_minus": rho["distinct"] - rho[m], "diff_low": dl, "diff_high": dh})
    write("usability", "correlations.csv", out)


COMMANDS = {"usability": usability, "heldout": heldout, "splits": splits, "partial": partial, "splitters": splitters, "header": header, "inputs": inputs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=[*COMMANDS, "numbers"])
    command = parser.parse_args().command
    if command == "numbers":
        from src.eval.revision_tables import write_all

        write_all()
    else:
        COMMANDS[command]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
