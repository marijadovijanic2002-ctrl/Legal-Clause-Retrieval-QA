"""Runs the retrieval grid and logs every query (plan step O1).

For each (dataset, chunking, retriever) the first stage runs once per query
down to ``candidate_depth``; the cross-encoder scores the top
``rerank_depth``. The per-query logs go to ``runs/<run_id>/`` (layout in
``src/eval/runlog.py``) and every number in ``results.csv`` is computed
from those logs, so ``python -m src.eval.recompute`` reproduces it exactly.
The distinct-character tables of step O2 (``src/eval/tables.py``), the
paired statistics of step O3 (``src/eval/stats.py``) and the rerank
decomposition of step O4 (``src/eval/rerank_effect.py``) are written to
``runs/<run_id>/tables/`` from the same logs.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.chunking.metadata import build_embedding_text
from src.chunking.naive import Chunk, chunk_naive
from src.chunking.parent_child import expand_log, parent_map
from src.chunking.rcts import chunk_rcts
from src.chunking.structural import chunk_struct_a, chunk_struct_b
from src.data import cuad_loader, legalbenchrag_loader
from src.data.schema import Document, Query
from src.eval import fragmentation, provenance, rerank_effect, runlog, stats, tables

CHUNKERS = {"naive": chunk_naive, "rcts": chunk_rcts, "struct_a": chunk_struct_a, "struct_b": chunk_struct_b}

# Retriever -> the base indexes it is built from.
RETRIEVER_PARTS = {
    "bm25": {"bm25"},
    "dense_generic": {"dense_generic"},
    "dense_legalbert": {"dense_legalbert"},
    "hybrid_generic": {"bm25", "dense_generic"},
    "hybrid_legalbert": {"bm25", "dense_legalbert"},
}

# Changing any of these makes an existing run directory a different run.
RESUME_KEYS = ["config", "subset", "documents", "seed", "candidate_depth", "rerank_depth", "retrieval_scope", "datasets", "gold_sha256"]


def load_dataset(name: str, dev_subset: dict | None) -> tuple[dict[str, Document], list[Query]]:
    if name == "legalbenchrag":
        max_q = dev_subset["max_queries_per_source"] if dev_subset else None
        documents = legalbenchrag_loader.load_documents()
        queries = legalbenchrag_loader.load_queries(max_queries_per_source=max_q)
        if dev_subset:
            # Queries are sampled independently of document iteration order
            # (they come from a separate benchmark file), so the doc subset
            # must be derived FROM the sampled queries' gold doc_ids -
            # capping documents first and then filtering queries against
            # that unrelated subset would drop nearly all queries.
            max_docs = dev_subset["max_docs"]
            gold_doc_ids = {q.doc_id for q in queries}
            filler_doc_ids = [d for d in documents if d not in gold_doc_ids]
            kept_doc_ids = gold_doc_ids | set(filler_doc_ids[: max(0, max_docs - len(gold_doc_ids))])
            documents = {doc_id: doc for doc_id, doc in documents.items() if doc_id in kept_doc_ids}
            queries = [q for q in queries if q.doc_id in kept_doc_ids]
    elif name == "cuad":
        documents, queries = cuad_loader.load_cuad()
        if dev_subset:
            # CUAD queries are generated per-document in the same order as
            # `documents`, so capping documents first keeps a matching subset.
            max_docs = dev_subset["max_docs"]
            kept_doc_ids = set(list(documents.keys())[:max_docs])
            documents = {doc_id: doc for doc_id, doc in documents.items() if doc_id in kept_doc_ids}
            queries = [q for q in queries if q.doc_id in kept_doc_ids]
            max_q = dev_subset.get("max_queries_per_source")
            if max_q:
                queries = queries[:max_q]
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return documents, queries


def restrict(
    documents: dict[str, Document], queries: list[Query], keep: set[str]
) -> tuple[dict[str, Document], list[Query]]:
    """Only the listed documents, and the queries whose gold document is one of them."""
    return {d: doc for d, doc in documents.items() if d in keep}, [q for q in queries if q.doc_id in keep]


def build_chunks(documents: dict[str, Document], chunking_name: str, chunk_params: dict) -> list[Chunk]:
    chunk_fn = CHUNKERS[chunking_name]
    chunks: list[Chunk] = []
    for document in documents.values():
        chunks.extend(chunk_fn(document, **chunk_params))
    return chunks


def is_derived(chunking_name: str, config: dict) -> bool:
    """Derived chunkings (parent-child, O8 variant C) have no index of their
    own: their logs come from the logs of their ``child`` chunking."""
    return "child" in config["chunk_params"].get(chunking_name, {})


def check_chunkings(config: dict) -> None:
    for name in config["chunking"]:
        if not is_derived(name, config):
            if name not in CHUNKERS:
                raise ValueError(f"Unknown chunking '{name}'; known: {', '.join(CHUNKERS)}")
            continue
        spec = config["chunk_params"][name]
        child, parent = spec.get("child"), spec.get("parent")
        if child not in config["chunking"] or is_derived(child, config):
            raise ValueError(f"'{name}' needs its child chunking '{child}' in the run, and it must not be derived")
        if parent not in CHUNKERS or parent not in config["chunk_params"]:
            raise ValueError(f"'{name}' needs chunk_params for its parent chunking '{parent}'")


def passages(documents: dict[str, Document], chunking_name: str, config: dict) -> list[Chunk]:
    """The passages a chunking returns; a derived chunking returns its parents."""
    params = config["chunk_params"]
    if is_derived(chunking_name, config):
        parent = params[chunking_name]["parent"]
        return build_chunks(documents, parent, params[parent])
    return build_chunks(documents, chunking_name, params[chunking_name])


def derived_logs(
    run_dir: Path, dataset: str, chunking_name: str, retriever_name: str, parent_of: dict[str, Chunk], config: dict
) -> list[runlog.QueryLog]:
    child = config["chunk_params"][chunking_name]["child"]
    child_path = runlog.candidates_path(run_dir, dataset, child, retriever_name)
    if not child_path.exists():
        raise FileNotFoundError(f"{chunking_name} needs the {child} log {child_path}")
    return [expand_log(log, parent_of, chunking_name) for log in runlog.read_query_logs(child_path)]


def _print_summary(logged: runlog.LoggedFile, gold: dict, k_values, budgets) -> None:
    for row in tables.summarize(tables.per_query_rows(logged, gold, k_values, budgets)):
        print(
            f"{logged.dataset} | {logged.chunking} | {logged.retriever} | rerank={row['rerank']} | "
            f"{row['cut']}={row['depth']} -> P={row['precision']:.3f} R={row['recall']:.3f} "
            f"P_u={row['precision_unique']:.3f} R_u={row['recall_unique']:.3f}"
        )


def build_base_retrievers(
    chunks: list[Chunk], documents: dict[str, Document], models: dict, names: list[str] | None = None
) -> dict:
    """Builds each first-stage index once per chunking strategy so hybrid
    variants reuse the same BM25/dense objects instead of re-embedding the
    corpus twice. Only the indexes that ``names`` need are built, so a
    resumed run does not re-embed for retrievers it already logged."""
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRetriever

    names = list(names or RETRIEVER_PARTS)
    parts = set().union(*(RETRIEVER_PARTS[n] for n in names))

    def embed_fn(chunk: Chunk) -> str:
        return build_embedding_text(chunk, documents[chunk.doc_id])

    built: dict = {}
    if "bm25" in parts:
        built["bm25"] = BM25Retriever()
        built["bm25"].index(chunks)
    for dense_name in ("dense_generic", "dense_legalbert"):
        if dense_name in parts:
            built[dense_name] = DenseRetriever(models[dense_name], embed_fn=embed_fn)
            built[dense_name].index(chunks)
    if "hybrid_generic" in names:
        built["hybrid_generic"] = HybridRetriever(built["bm25"], built["dense_generic"])
    if "hybrid_legalbert" in names:
        built["hybrid_legalbert"] = HybridRetriever(built["bm25"], built["dense_legalbert"])
    return {n: built[n] for n in names}


def collect_with_progress(label: str, queries: list[Query], collect, every: int = 500) -> list[runlog.QueryLog]:
    """Collects one log per query and prints progress with an ETA, so a long
    run's log shows where it is."""
    started = time.perf_counter()
    logs = []
    for i, query in enumerate(queries, start=1):
        logs.append(collect(query))
        if i % every == 0 or i == len(queries):
            elapsed = time.perf_counter() - started
            print(
                f"{label}: {i}/{len(queries)} queries, {elapsed:.0f} s, ETA {elapsed / i * (len(queries) - i):.0f} s",
                flush=True,
            )
    return logs


def model_revisions(models: dict) -> dict:
    return {key: {"name": name, "revision": provenance.model_revision(name)} for key, name in models.items()}


def prepare_run_dir(run_dir: Path, run_config: dict, resume: bool) -> dict:
    """Creates the run directory, or checks that a resumed one was made with
    the same config, sample and data. Returns the run config to keep."""
    config_path = run_dir / runlog.RUN_CONFIG_FILE
    if config_path.exists():
        if not resume:
            raise SystemExit(f"{run_dir} already exists; pass --resume to continue it or pick another --run-id")
        stored = runlog.read_run_config(run_dir)
        stored.setdefault("retrieval_scope", "corpus")  # runs made before the option ranked the corpus
        changed = [key for key in RESUME_KEYS if stored.get(key) != run_config.get(key)]
        if changed:
            raise SystemExit(f"Cannot resume {run_dir}: {', '.join(changed)} differ from the stored run")
        stored.setdefault("resumed", []).append(
            {
                "at": run_config["created_at"],
                "git": run_config["git"],
                "command": run_config["command"],
                "environment": run_config["environment"],
            }
        )
        return stored
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_config


def run(
    config_path: str,
    dev: bool,
    output_path: str | None = None,
    max_docs: int | None = None,
    max_queries_per_source: int | None = None,
    runs_dir: str = "runs",
    run_id: str | None = None,
    resume: bool = False,
    command: list[str] | None = None,
    retrieval_scope: str = "corpus",
    documents_file: str | None = None,
) -> Path:
    """``documents_file``: JSON whose ``documents`` maps a dataset name to
    the doc_ids to keep, such as the O9 test documents (splits/o9_test.json)."""
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    check_chunkings(config)
    if retrieval_scope not in runlog.RETRIEVAL_SCOPES:
        raise ValueError(f"Unknown retrieval scope '{retrieval_scope}'; known: {', '.join(runlog.RETRIEVAL_SCOPES)}")

    if max_docs is not None or max_queries_per_source is not None:
        dev_subset = {
            "max_docs": max_docs or config["dev_subset"]["max_docs"],
            "max_queries_per_source": max_queries_per_source or config["dev_subset"]["max_queries_per_source"],
        }
    else:
        dev_subset = config["dev_subset"] if dev else None

    k_values = config["k_values"]
    budgets = config.get("budgets", tables.DEFAULT_BUDGETS)
    candidate_depth = config.get("candidate_depth", runlog.DEFAULT_CANDIDATE_DEPTH)
    rerank_depth = config.get("rerank_depth", runlog.DEFAULT_RERANK_DEPTH)
    if not max(k_values) <= rerank_depth <= candidate_depth:
        raise ValueError("Need max(k_values) <= rerank_depth <= candidate_depth")
    use_rerank = True in config["rerank"]
    seed = config.get("seed", 0)
    provenance.set_seeds(seed)

    keep = None
    if documents_file:
        keep = json.loads(Path(documents_file).read_text(encoding="utf-8"))["documents"]
    datasets: dict[str, tuple[dict[str, Document], list[Query]]] = {}
    for dataset_name in config["datasets"]:
        documents, queries = load_dataset(dataset_name, dev_subset)
        if keep is not None:
            documents, queries = restrict(documents, queries, set(keep.get(dataset_name, [])))
        if not documents or not queries:
            print(f"Skipping '{dataset_name}': no data found (see README for download steps).")
            continue
        datasets[dataset_name] = (documents, queries)
    if not datasets:
        raise SystemExit("No dataset has data; nothing to run.")

    gold_queries = {name: queries for name, (_, queries) in datasets.items()}
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(runs_dir) / run_id
    run_config = prepare_run_dir(
        run_dir,
        {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "command": command,
            "config_path": str(config_path),
            "config": config,
            "subset": dev_subset,
            "documents": documents_file
            and {"file": documents_file, "sha256": provenance.sha256_lines([json.dumps(keep, sort_keys=True)])},
            "sampling": provenance.SAMPLING_RULE,
            "seed": seed,
            "candidate_depth": candidate_depth,
            "rerank_depth": rerank_depth,
            "retrieval_scope": retrieval_scope,
            "datasets": {name: provenance.dataset_stats(docs, qs) for name, (docs, qs) in datasets.items()},
            "gold_sha256": provenance.sha256_lines(runlog.gold_lines(gold_queries)),
            "git": provenance.git_state(),
            "environment": provenance.environment(),
            "models": model_revisions(config["models"]),
        },
        resume,
    )
    runlog.write_run_config(run_dir, run_config)
    runlog.write_gold(run_dir / runlog.GOLD_FILE, gold_queries)

    rerank_fn = None
    if use_rerank:
        from sentence_transformers import CrossEncoder

        # Loaded once and shared by every (dataset, chunking, retriever).
        cross_encoder = CrossEncoder(config["models"]["reranker"])

        def rerank_fn(question: str, texts: list[str]):
            # Same input as RerankingRetriever: the raw chunk text, no metadata header.
            return cross_encoder.predict([(question, text) for text in texts])

    fragmentation_rows = []
    for dataset_name, (documents, queries) in datasets.items():
        gold = {(dataset_name, q.query_id): q for q in queries}
        # Base chunkings first: a derived one (parent-child) reads its child's logs.
        for chunking_name in sorted(config["chunking"], key=lambda name: is_derived(name, config)):
            # Chunking is cheap; every run reports fragmentation for every splitter (O8).
            chunks = passages(documents, chunking_name, config)
            fragmentation_rows += fragmentation.fragmentation_rows(dataset_name, chunking_name, documents, chunks, queries)
            pending = [
                name
                for name in config["retrievers"]
                if not (resume and runlog.candidates_path(run_dir, dataset_name, chunking_name, name).exists())
            ]
            if not pending:
                print(f"{dataset_name} | {chunking_name}: already logged, skipping")
                continue

            if is_derived(chunking_name, config):
                spec = config["chunk_params"][chunking_name]
                children = build_chunks(documents, spec["child"], config["chunk_params"][spec["child"]])
                parent_of = parent_map(children, chunks)
                make_logs = lambda name: derived_logs(run_dir, dataset_name, chunking_name, name, parent_of, config)  # noqa: E731
            else:
                retrievers = build_base_retrievers(chunks, documents, config["models"], pending)
                make_logs = lambda name: collect_with_progress(  # noqa: E731
                    f"{dataset_name} | {chunking_name} | {name}",
                    queries,
                    lambda q: runlog.collect_query_log(
                        retrievers[name], q, dataset_name, candidate_depth, rerank_fn, rerank_depth, retrieval_scope
                    ),
                )

            for retriever_name in pending:
                logs = make_logs(retriever_name)
                runlog.write_query_logs(
                    runlog.candidates_path(run_dir, dataset_name, chunking_name, retriever_name), logs
                )
                logged = runlog.LoggedFile(dataset_name, chunking_name, retriever_name, logs, config["rerank"])
                _print_summary(logged, gold, k_values, budgets)

    # Models are in the local cache only now, so their revisions can be read.
    run_config["models"] = model_revisions(config["models"])
    runlog.write_run_config(run_dir, run_config)

    rows = runlog.summarize_run(run_dir)
    runlog.write_results(run_dir / runlog.RESULTS_FILE, rows)
    print(f"Wrote {len(rows)} rows to {run_dir / runlog.RESULTS_FILE}")
    print(f"Wrote evidence-coverage tables to {tables.write_tables(run_dir, budgets)}")
    fragmentation.write_rows(run_dir / tables.TABLES_DIR / "fragmentation.csv", fragmentation_rows)
    print(f"Wrote paired statistics to {stats.write_stats(run_dir, budgets, seed=seed)}")
    if use_rerank:
        print(f"Wrote rerank decomposition to {rerank_effect.write(run_dir, budgets)}")
    output_path = output_path or config.get("output")
    if output_path:
        runlog.write_results(Path(output_path), rows)
        print(f"Wrote {len(rows)} rows to {output_path}")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--dev", action="store_true", help="Run on a small subset for fast iteration")
    parser.add_argument("--output", default=None, help="Also write results.csv here (default: config output)")
    parser.add_argument("--max-docs", type=int, default=None, help="Override subset doc cap per dataset")
    parser.add_argument(
        "--max-queries-per-source", type=int, default=None, help="Override subset query cap per source"
    )
    parser.add_argument("--runs-dir", default="runs", help="Parent directory of run directories")
    parser.add_argument("--run-id", default=None, help="Run directory name (default: timestamp)")
    parser.add_argument(
        "--resume", action="store_true", help="Continue an interrupted run; skips logs that already exist"
    )
    parser.add_argument(
        "--retrieval-scope",
        choices=runlog.RETRIEVAL_SCOPES,
        default="corpus",
        help="corpus: rank every passage of the dataset (paper 1); document: only the query's gold document",
    )
    parser.add_argument(
        "--documents", default=None, help="JSON with the doc_ids to keep per dataset, e.g. splits/o9_test.json (O9)"
    )
    args = parser.parse_args()
    run(
        args.config,
        dev=args.dev,
        output_path=args.output,
        max_docs=args.max_docs,
        max_queries_per_source=args.max_queries_per_source,
        runs_dir=args.runs_dir,
        run_id=args.run_id,
        resume=args.resume,
        command=sys.argv,
        retrieval_scope=args.retrieval_scope,
        documents_file=args.documents,
    )
