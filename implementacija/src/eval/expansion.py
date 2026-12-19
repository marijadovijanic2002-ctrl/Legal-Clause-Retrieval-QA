"""Expansion with definitions and cross-references, at a character budget (plan step A3.5).

    python -m src.eval.expansion runs/paper2-doc-fixed --dataset cuad \\
        --chunking struct_a --retriever dense_generic [--max-queries 200] [--out-dir ...]

Nothing is retrieved again: each configuration's logged ranking (with and
without reranking) is expanded with ``definitions.expand`` (the definitions
of the defined terms a passage uses and the provisions it cites, added after
it) and cut to the same character budget B as in O2. Modes:

- ``none``: the logged ranking cut to B, as in ``tables`` (a check: equal to
  ``tables/per_query.csv`` at ``cut = chars``);
- ``defs``: definitions only; ``refs``: references only; ``both``.

Modes of the second A3 run (team decision of 18. 12. 2026,
``annotations/a3/stop_lista_odluka.xlsx``; definitions only, same caps):

- ``defs_stoplist``: definitions, without the terms of the stop-list
  (``--stoplist``, default ``configs/a3_stoplist.yaml``) and without any
  definition located in the preamble (``definitions.preamble_end``);
- ``defs_stop_only`` and ``defs_preamble_only``: one of the two rules, to
  show what each removes.

``--modes`` defaults to the four modes of the first run. With a mode that
excludes definitions, ``excluded_definitions.csv`` lists every excluded
definition of the expanded documents and its reason, and the log and
``settings.json`` give the counts.

Writes to ``runs/<id>/expansion/`` (or ``--out-dir``), never over an
existing file:

per_query.csv  one row per configuration, mode, budget and query: passage
               and character counts, P / R and precision_unique / R_unique
summary.csv    means per configuration, mode and budget, with the mean
               difference from mode ``none`` for R_unique and precision_unique
settings.json  arguments, caps and the git state
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

from src.chunking import definitions as defs
from src.chunking.naive import Chunk
from src.data.schema import Document, Query
from src.eval import runlog
from src.eval.metrics import cut_to_budget, precision_recall, unique_length, unique_precision_recall

OUT_DIR = "expansion"
DEFAULT_BUDGETS = [500, 2500, 5000]
MODES = {"none": (False, False), "defs": (True, False), "refs": (False, True), "both": (True, True)}
# mode -> (definitions, references, stop-list, exclude the preamble)
EXCLUDING_MODES = {
    "defs_stoplist": (True, False, True, True),
    "defs_stop_only": (True, False, True, False),
    "defs_preamble_only": (True, False, False, True),
}
ALL_MODES = [*MODES, *EXCLUDING_MODES]
EXCLUDED_FIELDS = ["doc_id", "term", "style", "term_start", "preamble_end", "stoplist", "preamble"]
CONFIG_FIELDS = ["dataset", "chunking", "retriever", "rerank", "mode", "budget"]
SIZE_FIELDS = ["n_passages", "n_added", "retrieved_chars", "added_chars", "unique_retrieved_chars"]
METRIC_FIELDS = ["precision", "recall", "precision_unique", "recall_unique"]
PER_QUERY_FIELDS = CONFIG_FIELDS + ["query_id", "source", "doc_id"] + SIZE_FIELDS + METRIC_FIELDS
SUMMARY_FIELDS = CONFIG_FIELDS + ["n_queries"] + METRIC_FIELDS + SIZE_FIELDS + [
    "diff_recall_unique", "diff_precision_unique", "n_recall_unique_up", "n_recall_unique_down",
]


def is_addition(chunk: Chunk) -> bool:
    return "::def::" in chunk.chunk_id or "::ref::" in chunk.chunk_id


@functools.lru_cache(maxsize=None)
def default_stoplist() -> frozenset[str]:
    from src.chunking import stoplist

    return stoplist.load(stoplist.DEFAULT_PATH)


def cut(ranked: Sequence[Chunk], mode: str, budget: int, extractions: dict[str, defs.Extraction],
        texts: dict[str, str], max_def_chars: int, max_ref_chars: int,
        stoplist: frozenset[str] | None = None) -> list[Chunk]:
    """``stoplist`` (``definitions.stop_key`` values) is used by the modes of
    ``EXCLUDING_MODES`` only; ``None`` reads ``configs/a3_stoplist.yaml``."""
    if mode in EXCLUDING_MODES:
        use_defs, use_refs, use_stop, use_preamble = EXCLUDING_MODES[mode]
        terms = (default_stoplist() if stoplist is None else stoplist) if use_stop else frozenset()
        return defs.expand_to_budget(ranked, extractions, texts, budget, max_def_chars=max_def_chars,
                                     max_ref_chars=max_ref_chars, definitions=use_defs, references=use_refs,
                                     stoplist=terms, exclude_preamble=use_preamble)
    use_defs, use_refs = MODES[mode]
    if not (use_defs or use_refs):
        return cut_to_budget(ranked, budget)
    return defs.expand_to_budget(ranked, extractions, texts, budget, max_def_chars=max_def_chars,
                                 max_ref_chars=max_ref_chars, definitions=use_defs, references=use_refs)


def excluded_definitions(extractions: dict[str, defs.Extraction], stoplist: frozenset[str]) -> list[dict]:
    """Every definition of the extracted documents that a stop-list or the preamble rule excludes."""
    rows = []
    for doc_id in sorted(extractions):
        e = extractions[doc_id]
        for term, d in e.definitions.items():
            on_list, in_preamble = defs.stop_key(term) in stoplist, e.in_preamble(term)
            if on_list or in_preamble:
                rows.append({"doc_id": doc_id, "term": term, "style": d.style, "term_start": d.term_start,
                             "preamble_end": e.preamble_end, "stoplist": on_list, "preamble": in_preamble})
    return rows


def query_metrics(chunks: Sequence[Chunk], query: Query) -> dict:
    precision, recall = precision_recall(list(chunks), query.gold_spans, query.doc_id)
    precision_u, recall_u = unique_precision_recall(chunks, query.gold_spans, query.doc_id)
    added = [c for c in chunks if is_addition(c)]
    return {
        "n_passages": len(chunks) - len(added),
        "n_added": len(added),
        "retrieved_chars": sum(c.end_char - c.start_char for c in chunks),
        "added_chars": sum(c.end_char - c.start_char for c in added),
        "unique_retrieved_chars": unique_length(chunks),
        "precision": precision,
        "recall": recall,
        "precision_unique": precision_u,
        "recall_unique": recall_u,
    }


class Extractions(dict):
    """doc_id -> Extraction, computed on first use."""

    def __init__(self, documents: dict[str, Document]):
        super().__init__()
        self.documents = documents

    def __missing__(self, doc_id: str) -> defs.Extraction:
        value = defs.extract(self.documents[doc_id])
        self[doc_id] = value
        return value

    def get(self, doc_id, default=None):
        return self[doc_id] if doc_id in self.documents else default


def per_query_rows(logged: runlog.LoggedFile, gold: dict[tuple[str, str], Query], documents: dict[str, Document],
                   extractions: dict[str, defs.Extraction], budgets: Sequence[int], modes: Sequence[str],
                   rerank_settings: Sequence[bool], max_queries: int | None, max_def_chars: int,
                   max_ref_chars: int, log=print, stoplist: frozenset[str] | None = None) -> list[dict]:
    texts = {doc_id: d.text for doc_id, d in documents.items()}
    logs = logged.logs[:max_queries] if max_queries else logged.logs
    rows = []
    started = time.time()
    for rerank in rerank_settings:
        for i, qlog in enumerate(logs, 1):
            query = gold[(qlog.dataset, qlog.query_id)]
            ranked = runlog.as_chunks(runlog.ranking(qlog, rerank))
            for mode in modes:
                for budget in budgets:
                    chunks = cut(ranked, mode, budget, extractions, texts, max_def_chars, max_ref_chars, stoplist)
                    rows.append({
                        "dataset": logged.dataset, "chunking": logged.chunking, "retriever": logged.retriever,
                        "rerank": rerank, "mode": mode, "budget": budget, "query_id": qlog.query_id,
                        "source": qlog.source, "doc_id": qlog.doc_id, **query_metrics(chunks, query),
                    })
            if i % 500 == 0 or i == len(logs):
                log(f"expansion: {logged.dataset}/{logged.chunking}/{logged.retriever} rerank={rerank} "
                    f"{i}/{len(logs)} queries ({time.time() - started:.0f} s)")
    return rows


def summarize(rows: Sequence[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[f] for f in CONFIG_FIELDS), []).append(row)
    baseline = {}
    for key, group in groups.items():
        if key[4] == "none":
            baseline[key[:4] + key[5:]] = {r["query_id"]: r for r in group}
    out = []
    for key, group in groups.items():
        summary = dict(zip(CONFIG_FIELDS, key))
        summary["n_queries"] = len(group)
        for field in METRIC_FIELDS + SIZE_FIELDS:
            summary[field] = sum(r[field] for r in group) / len(group)
        base = baseline.get(key[:4] + key[5:])
        if base is not None:
            diffs = [r["recall_unique"] - base[r["query_id"]]["recall_unique"] for r in group]
            summary["diff_recall_unique"] = sum(diffs) / len(diffs)
            summary["diff_precision_unique"] = sum(
                r["precision_unique"] - base[r["query_id"]]["precision_unique"] for r in group) / len(group)
            summary["n_recall_unique_up"] = sum(d > 1e-12 for d in diffs)
            summary["n_recall_unique_down"] = sum(d < -1e-12 for d in diffs)
        out.append(summary)
    return out


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--chunking", nargs="+", help="default: all chunkings of the run")
    parser.add_argument("--retriever", nargs="+", help="default: all retrievers of the run")
    parser.add_argument("--rerank", choices=["both", "yes", "no"], default="both")
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--modes", nargs="+", choices=ALL_MODES, default=list(MODES))
    parser.add_argument("--stoplist", type=Path, help="stop-list YAML of the excluding modes "
                        "(default: configs/a3_stoplist.yaml)")
    parser.add_argument("--max-queries", type=int, help="only the first N queries of each log (smoke runs)")
    parser.add_argument("--max-def-chars", type=int, default=defs.DEFAULT_MAX_DEF_CHARS)
    parser.add_argument("--max-ref-chars", type=int, default=defs.DEFAULT_MAX_REF_CHARS)
    parser.add_argument("--out-dir", type=Path, help=f"default: <run_dir>/{OUT_DIR}")
    args = parser.parse_args(argv)
    if "none" not in args.modes:
        args.modes = ["none", *args.modes]  # the baseline for the differences

    out = args.out_dir or args.run_dir / OUT_DIR
    targets = [out / "per_query.csv", out / "summary.csv", out / "settings.json", out / "excluded_definitions.csv"]
    if any(p.exists() for p in targets):
        parser.error(f"{out} already holds results; choose another --out-dir")

    log = lambda msg: print(msg, flush=True)  # noqa: E731
    run_config = runlog.read_run_config(args.run_dir)
    config = run_config["config"]
    gold = runlog.read_gold(args.run_dir / runlog.GOLD_FILE)

    from src.eval.provenance import git_state
    from src.eval.run_experiments import load_dataset

    documents, _ = load_dataset(args.dataset, run_config.get("subset"))
    extractions = Extractions(documents)
    log(f"expansion: {len(documents)} documents of {args.dataset}; modes {args.modes}; budgets {args.budgets}")
    from src.chunking import stoplist as stoplist_module

    excluding = any(m in EXCLUDING_MODES for m in args.modes)
    stoplist_path = args.stoplist or Path(os.path.relpath(stoplist_module.DEFAULT_PATH))
    stoplist = None
    if excluding:
        stoplist = stoplist_module.load(stoplist_path)
        log(f"expansion: stop-list {stoplist_path} ({len(stoplist)} terms): {sorted(stoplist)}")
    rows: list[dict] = []
    for logged in runlog.logged_files(args.run_dir, {**config, "datasets": [args.dataset]}):
        if args.chunking and logged.chunking not in args.chunking:
            continue
        if args.retriever and logged.retriever not in args.retriever:
            continue
        settings = [r for r in logged.rerank_settings if args.rerank == "both" or r == (args.rerank == "yes")]
        rows += per_query_rows(logged, gold, documents, extractions, args.budgets, args.modes, settings,
                               args.max_queries, args.max_def_chars, args.max_ref_chars, log, stoplist)
    if not rows:
        parser.error("no candidates file matches the selection")
    summary = summarize(rows)
    for s in summary:
        if s["mode"] != "none":
            log(f"expansion: {s['chunking']}/{s['retriever']} rerank={s['rerank']} {s['mode']:>4} B={s['budget']}: "
                f"R_unique {s['recall_unique']:.4f} ({s['diff_recall_unique']:+.4f}), precision_unique "
                f"{s['precision_unique']:.4f} ({s['diff_precision_unique']:+.4f}), up/down "
                f"{s['n_recall_unique_up']}/{s['n_recall_unique_down']} of {s['n_queries']}")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_query.csv", rows, PER_QUERY_FIELDS)
    write_csv(out / "summary.csv", summary, SUMMARY_FIELDS)
    settings = {**vars(args), "run_dir": str(args.run_dir), "out_dir": str(out), "git": git_state(),
                "n_documents_extracted": len(extractions)}
    if excluding:
        excluded = excluded_definitions(extractions, stoplist)
        write_csv(out / "excluded_definitions.csv", excluded, EXCLUDED_FIELDS)
        n_defs = sum(len(e.definitions) for e in extractions.values())
        counts = {
            "n_definitions": n_defs,
            "n_documents_with_definitions": sum(bool(e.definitions) for e in extractions.values()),
            "n_excluded": len(excluded),
            "n_stoplist": sum(r["stoplist"] for r in excluded),
            "n_preamble": sum(r["preamble"] for r in excluded),
            "n_stoplist_and_preamble": sum(r["stoplist"] and r["preamble"] for r in excluded),
            "n_preamble_not_stoplist": sum(r["preamble"] and not r["stoplist"] for r in excluded),
            "n_stoplist_not_preamble": sum(r["stoplist"] and not r["preamble"] for r in excluded),
        }
        log("expansion: excluded definitions: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        settings.update(stoplist=str(stoplist_path), stoplist_terms=sorted(stoplist),
                        stoplist_sha256=hashlib.sha256(stoplist_path.read_bytes()).hexdigest(),
                        excluded_counts=counts)
    with open(out / "settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, default=str)
    log(f"expansion: wrote {len(rows)} rows and {len(summary)} summaries to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
