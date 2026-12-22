"""No rerank vs MS MARCO reranker vs legal reranker (plan step O10.3-4).

The legal reranker (``src/training/rerank_train.py``) rescores the same top
``rerank_depth`` candidates that the MS MARCO reranker scored in paper 2's
logs, for every first-stage system in them, but only for queries whose
document is an O9 test document (``held_out.test_file``): the rest was
trained on. Each collection comes from the run paper 2 reports it in
(``compare.sources``: LegalBench-RAG from the corpus run, CUAD from the
document run).

- Passage text is the raw chunk text, rebuilt with the source run's chunker
  parameters, as ``runlog.collect_query_log`` gave it to the MS MARCO
  reranker. Before scoring, the MS MARCO model rescores the first
  ``--verify`` test queries of every file with this text and must reproduce
  the logged rerank scores.
- The legal reranker's scores are raw logits; ranks follow ``rerank_order``
  as in the logs. A (question, passage) pair is scored once per chunking and
  reused for every retriever.
- A derived chunking (``struct_c``) is rebuilt from the rescored child logs
  with ``parent_child.expand_log``, as ``run_experiments`` does.

The rerank factor gets three values, ``none``, ``msmarco`` and ``legal``,
and the paired statistics of step O3 (``src/eval/stats.py``) run on every
pair of them: per setting, and pooled per retriever over collections,
chunkings and depths of one kind, with Holm within comparison x metric x
kind of depth.

    python -m src.eval.rerank_compare --model models/legal_reranker/split/minilm-seed42 \
        --out runs/o10-minilm-seed42

A2 query-template ablation: the MS MARCO reranker rescores the same logs
with each CUAD question cut to its "Details" text (``cuad_details``), over
all queries of paper 2, as a third rerank value ``msmarco_details``::

    python -m src.eval.rerank_compare --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
        --datasets cuad --chunkings naive struct_a --all-queries \
        --query-rewrite cuad_details --label msmarco_details --out runs/a2-template-ablation

O11 query-template ablation on LegalBench-RAG: the same, with each
question cut after its "Consider the ...;" document reference
(``lbr_core``). ``--source`` picks the run whose logs are rescored; the
main run is the document-scope one, where every candidate is from the right
contract and the reference can only steer the reranker within it::

    python -m src.eval.rerank_compare --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
        --datasets legalbenchrag --source legalbenchrag=runs/paper2-doc-fixed \
        --chunkings naive struct_a --all-queries --query-rewrite lbr_core \
        --label msmarco_core --out runs/o11-lbr-template-ablation-doc

Header test of the journal revision: ``--passage-header`` gives the rescoring
model the document header that the dense encoders embed with a passage
(``metadata.build_embedding_text``), with the original or a rewritten question::

    python -m src.eval.rerank_compare --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
        --datasets legalbenchrag --chunkings naive struct_a --all-queries \
        --passage-header --label msmarco_header --out runs/rev-header-orig

writes to ``--out`` (must be new): ``run_config.json``, ``gold.jsonl`` (test
queries), ``candidates/`` (legal reranker logs, in the runlog format),
and ``tables/{per_query.csv, summary.csv, stats_comparisons.csv,
stats_contrasts.csv, stats_settings.json}``.

Statistics only (plan step O13.5): ``--rescored-from RUN`` takes the
rescored logs from ``RUN``, an earlier run of the same command, instead of
scoring: no model is loaded and no passage is rebuilt, so it runs on a CPU.
The tables are computed from the source runs' logs and ``RUN``'s logs
exactly as in the scoring run; ``--out/candidates`` is a link to
``RUN/candidates`` (only read)::

    python -m src.eval.rerank_compare --model models/legal_reranker/split/minilm-seed42 \
        --n-perm 100000 --rescored-from runs/o10-minilm-seed42 --out runs/<new>/o10-minilm-seed42
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from src.eval import provenance, runlog, stats, tables
from src.eval.question_clusters import PREFIX as LBR_PREFIX
from src.retrieval.reranker import rerank_order

STATES = ("none", "msmarco", "legal")
DEFAULT_VERIFY = 20
VERIFY_ATOL = 1e-3

# (question, passage) pairs -> one score each
ScoreFn = Callable[[list[tuple[str, str]]], Sequence[float]]


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


# --- pure parts (tested without models) ------------------------------------

# Every standalone CUAD question (41 distinct, one per category) has this form.
CUAD_TEMPLATE = re.compile(
    r'Highlight the parts \(if any\) of this contract related to "(?P<category>[^"]+)" '
    r"that should be reviewed by a lawyer\. Details: (?P<details>.+)",
    re.S,
)


def cuad_details(question: str) -> str:
    """A2 template ablation: only the category-specific "Details" text of a
    CUAD question, without the boilerplate around the category name (and
    its "...reviewed by a lawyer"). Refuses any other question."""
    match = CUAD_TEMPLATE.fullmatch(question)
    if match is None:
        raise ValueError(f"Not a CUAD template question: {question[:100]!r}")
    return match.group("details")


def lbr_core(question: str) -> str:
    """O11 template ablation: a LegalBench-RAG question without its
    "Consider the <document type> between <parties>;" reference, as
    ``question_clusters.question_key`` cuts it. Refuses any other question."""
    match = LBR_PREFIX.match(question)
    core = question[match.end():] if match else ""
    if not core.strip():
        raise ValueError(f"Not a LegalBench-RAG question with a document reference: {question[:100]!r}")
    return core


QUERY_REWRITES: dict[str, Callable[[str], str]] = {
    "none": lambda q: q,
    "cuad_details": cuad_details,
    "lbr_core": lbr_core,
}
STEP_OF_REWRITE = {"none": "O10", "cuad_details": "A2 query template ablation", "lbr_core": "O11 query template ablation"}


def parse_sources(items: Sequence[str] | None) -> dict[str, Path]:
    """``--source dataset=run`` pairs; each dataset at most once."""
    out: dict[str, Path] = {}
    for item in items or ():
        dataset, sep, run = item.partition("=")
        if not sep or not dataset or not run:
            raise SystemExit(f"--source wants dataset=run, got {item!r}")
        if dataset in out:
            raise SystemExit(f"--source names {dataset} twice")
        out[dataset] = Path(run)
    return out


def load_test_documents(test_file: Path) -> dict[str, set[str]]:
    data = json.loads(Path(test_file).read_text(encoding="utf-8"))
    return {dataset: set(docs) for dataset, docs in data["documents"].items()}


def select_logs(
    logs: Sequence[runlog.QueryLog], keep_docs: set[str] | None, max_queries: int | None = None
) -> list[runlog.QueryLog]:
    """Queries whose gold document is a test document (all if ``keep_docs``
    is None), in log order."""
    kept = [lg for lg in logs if keep_docs is None or lg.doc_id in keep_docs]
    return kept[:max_queries] if max_queries else kept


def head(log: runlog.QueryLog, depth: int) -> list[runlog.Candidate]:
    """The candidates the reranker scores: first-stage top ``depth``."""
    return sorted(log.candidates, key=lambda c: c.rank)[:depth]


def check_text(log: runlog.QueryLog, chunk_of: Mapping) -> None:
    """Each candidate must be the rebuilt chunk with the same offsets."""
    for c in log.candidates:
        chunk = chunk_of.get(c.chunk_id)
        if chunk is None or (chunk.doc_id, chunk.start_char, chunk.end_char) != (c.doc_id, c.start, c.end):
            raise SystemExit(f"Query {log.query_id}: candidate {c.chunk_id} does not match the rebuilt chunks")


def score_pairs(
    logs_by_file: Mapping[str, Sequence[runlog.QueryLog]],
    question_of: Callable[[runlog.QueryLog], str],
    text_of: Mapping[str, str],
    score_fn: ScoreFn,
    depth: int,
) -> dict[tuple[str, str], float]:
    """Scores every distinct (question, chunk_id) in the heads of all logs once."""
    keys: dict[tuple[str, str], None] = {}
    for logs in logs_by_file.values():
        for lg in logs:
            q = question_of(lg)
            for c in head(lg, depth):
                keys.setdefault((q, c.chunk_id), None)
    ordered = list(keys)
    scores = score_fn([(q, text_of[cid]) for q, cid in ordered])
    if len(scores) != len(ordered):
        raise ValueError(f"score_fn returned {len(scores)} scores for {len(ordered)} pairs")
    return {key: float(s) for key, s in zip(ordered, scores)}


def rescore_log(
    log: runlog.QueryLog, question: str, scores: Mapping[tuple[str, str], float], depth: int, rerank_ms=None
) -> runlog.QueryLog:
    """The same log with another reranker's scores on the first-stage top ``depth``."""
    first_stage = sorted(log.candidates, key=lambda c: c.rank)
    head_scores = [scores[(question, c.chunk_id)] for c in first_stage[:depth]]
    rank_of = {i: r for r, i in enumerate(rerank_order(head_scores), start=1)}
    candidates = [
        replace(
            c,
            rerank_rank=rank_of.get(i),
            rerank_score=head_scores[i] if i in rank_of else None,
        )
        for i, c in enumerate(first_stage)
    ]
    return replace(log, candidates=candidates, rerank_ms=rerank_ms)


def three_state_rows(
    original: runlog.LoggedFile,
    legal: runlog.LoggedFile,
    gold: Mapping,
    k_values: Sequence[int],
    budgets: Sequence[int],
    label: str = STATES[2],
) -> list[dict]:
    """Per-query rows for none / msmarco (the logs) / ``label`` (rescored)."""
    if [lg.query_id for lg in original.logs] != [lg.query_id for lg in legal.logs]:
        raise ValueError(f"{original.dataset} {original.chunking} {original.retriever}: query order differs")
    rows = []
    for row in tables.per_query_rows(replace(original, rerank_settings=[False, True]), gold, k_values, budgets):
        rows.append({**row, "rerank": STATES[1] if row["rerank"] else STATES[0]})
    for row in tables.per_query_rows(replace(legal, rerank_settings=[True]), gold, k_values, budgets):
        rows.append({**row, "rerank": label})
    return rows


def rerank_comparisons(rows: Sequence[dict], metrics: Sequence[str]) -> list[stats.Comparison]:
    return [c for c in stats.paired_comparisons(rows, tables.METRIC_FIELDS) if c.family == "rerank" and c.metric in metrics]


def run_stats(
    comparisons: Sequence[stats.Comparison],
    queries: Mapping[str, tuple[list[str], list[str]]],
    n_boot: int,
    n_perm: int,
    seed: int,
) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    resamplers = {d: stats.DocResampler(doc_ids, n_boot, n_perm, rng) for d, (_, doc_ids) in queries.items()}
    settings = stats.setting_stats(comparisons, resamplers)
    pooled = stats.pooled_stats(comparisons, resamplers)
    stats._apply_holm(settings, stats.ALPHA)
    stats._apply_holm(pooled, stats.ALPHA)
    return {"stats_comparisons": settings, "stats_contrasts": pooled}


class Collector:
    """Per-file rows -> per_query.csv (streamed), summary and comparisons."""

    def __init__(self, per_query_path: Path | None, metrics: Sequence[str]):
        self.metrics = list(metrics)
        self.summary: list[dict] = []
        self.comparisons: list[stats.Comparison] = []
        self.queries: dict[str, tuple[list[str], list[str]]] = {}
        self._file = open(per_query_path, "w", newline="", encoding="utf-8") if per_query_path else None
        self._writer = csv.DictWriter(self._file, fieldnames=tables.PER_QUERY_FIELDS) if self._file else None
        if self._writer:
            self._writer.writeheader()

    def add(self, rows: list[dict]) -> None:
        for dataset, value in stats.dataset_queries(rows).items():
            if self.queries.setdefault(dataset, value) != value:
                raise ValueError(f"Queries of {dataset} differ between files")
        if self._writer:
            self._writer.writerows(rows)
            self._file.flush()
        self.summary += tables.summarize(rows)
        self.comparisons += rerank_comparisons(rows, self.metrics)

    def close(self) -> None:
        if self._file:
            self._file.close()


# --- IO ----------------------------------------------------------------------


def make_score_fn(model_name: str, batch_size: int, identity: bool) -> ScoreFn:
    """Pairs are scored longest first, so batches pad little; scores come
    back in input order. fp32, as paper 2 ran the reranker."""
    import torch
    from sentence_transformers.cross_encoder import CrossEncoder

    kwargs = {"activation_fn": torch.nn.Identity()} if identity else {}
    model = CrossEncoder(model_name, **kwargs)

    def score(pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.zeros(0)
        order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][1]))
        out = np.empty(len(pairs))
        step = 20_000
        started = time.perf_counter()
        for start in range(0, len(order), step):
            part = order[start : start + step]
            out[part] = model.predict([pairs[i] for i in part], batch_size=batch_size, show_progress_bar=False)
            done = start + len(part)
            elapsed = time.perf_counter() - started
            log(f"  scored {done}/{len(pairs)} pairs, {elapsed:.0f} s, ETA {elapsed / done * (len(pairs) - done):.0f} s")
        return out

    return score


def verify_text(
    logs_by_file: Mapping[str, Sequence[runlog.QueryLog]],
    question_of,
    text_of: Mapping[str, str],
    score_fn: ScoreFn,
    depth: int,
    n: int,
) -> float:
    """Largest |rescored - logged| of the original reranker on the first n
    queries of each file; fails above VERIFY_ATOL."""
    sample = {name: list(logs)[:n] for name, logs in logs_by_file.items()}
    scores = score_pairs(sample, question_of, text_of, score_fn, depth)
    worst = 0.0
    for name, logs in sample.items():
        for lg in logs:
            q = question_of(lg)
            for c in head(lg, depth):
                if c.rerank_score is None:
                    raise SystemExit(f"{name}: query {lg.query_id} has no logged rerank score")
                worst = max(worst, abs(scores[(q, c.chunk_id)] - c.rerank_score))
    if worst > VERIFY_ATOL:
        raise SystemExit(f"Rebuilt text does not reproduce the logged MS MARCO scores: max diff {worst:.2e}")
    return worst


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


RESCORED_SOURCE_KEYS = ("retrieval_scope", "gold_sha256", "rerank_depth", "reranker", "chunkings", "retrievers")


def check_rescored(rescored: Mapping, expected: Mapping, datasets: Iterable[str]) -> None:
    """``--rescored-from`` must name a run of the same command: the same
    model, label, question, queries, cuts and collections."""
    got = {k: rescored.get(k) for k in expected}
    diff = {k: (got[k], expected[k]) for k in expected if got[k] != expected[k]}
    if sorted(rescored.get("sources", {})) != sorted(datasets):
        diff["datasets"] = (sorted(rescored.get("sources", {})), sorted(datasets))
    if diff:
        raise SystemExit(f"--rescored-from is a run of another command (logged, now): {diff}")


def check_rescored_source(rescored: Mapping, dataset: str, info: Mapping, keys: Sequence[str]) -> None:
    """The source run must be the one the earlier run read: compared by its
    gold file and settings, not by its path."""
    logged = rescored["sources"][dataset]
    diff = {k: (logged.get(k), info.get(k)) for k in keys if logged.get(k) != info.get(k)}
    if diff:
        raise SystemExit(f"--rescored-from read other {dataset} logs (logged, now): {diff}")


def compare(
    config: Mapping,
    test_file: Path,
    model: str,
    out_dir: Path,
    chunkings: Sequence[str] | None = None,
    retrievers: Sequence[str] | None = None,
    datasets: Sequence[str] | None = None,
    max_queries: int | None = None,
    verify: int = DEFAULT_VERIFY,
    n_boot: int = stats.DEFAULT_N_BOOT,
    n_perm: int = stats.DEFAULT_N_PERM,
    seed: int | None = None,
    all_queries: bool = False,
    query_rewrite: str = "none",
    label: str = STATES[2],
    source_runs: Mapping[str, Path] | None = None,
    rescored_from: Path | None = None,
    passage_header: bool = False,
) -> Path:
    """``all_queries`` keeps every query instead of the O9 test documents'
    (for analyses of paper 2's own results, not of a trained model);
    ``query_rewrite`` changes the question the rescoring model reads
    (``QUERY_REWRITES``), while ``--verify`` keeps the logged question;
    ``passage_header`` puts the dense encoders' document header before each
    passage the rescoring model reads (``--verify`` keeps the logged text);
    ``source_runs`` replaces the configured run of a collection;
    ``rescored_from`` takes the rescored logs from that earlier run of the
    same command instead of scoring (statistics only: no model, no
    rebuilt passages, no verification)."""
    from src.chunking.metadata import build_embedding_text
    from src.chunking.parent_child import expand_log, parent_map
    from src.eval.run_experiments import build_chunks, is_derived, load_dataset

    cmp = config["compare"]
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty; pick another --out")
    rescored = None
    if rescored_from is not None:
        # Checked before anything is written, so a refused --out stays empty.
        rescored_from = Path(rescored_from)
        rescored = runlog.read_run_config(rescored_from)
        expected = {
            "model": model, "label": label, "query_rewrite": query_rewrite, "all_queries": all_queries,
            "max_queries": max_queries, "k_values": cmp["k_values"], "budgets": cmp["budgets"],
            "test_file_sha256": sha256_file(test_file),
        }
        if passage_header:  # runs made before the option do not have the key
            expected["passage_header"] = True
        wanted = (source_runs or {}).keys() | cmp["sources"].keys()
        check_rescored(rescored, expected, [d for d in wanted if not datasets or d in datasets])
    (out_dir / tables.TABLES_DIR).mkdir(parents=True, exist_ok=True)
    if label in STATES[:2]:
        raise SystemExit(f"--label must differ from {STATES[0]} and {STATES[1]}")
    rewrite = QUERY_REWRITES[query_rewrite]
    keep_all = load_test_documents(test_file)
    configured = {d: Path(p) for d, p in cmp["sources"].items()}
    unknown = set(source_runs or {}) - set(configured)
    if unknown:
        raise SystemExit(f"--source: no configured collection {sorted(unknown)}")
    configured.update(source_runs or {})
    sources = {d: p for d, p in configured.items() if not datasets or d in datasets}

    if rescored_from is not None:
        verify = 0  # no model: the scores are the earlier run's
        legal_score = None
    else:
        legal_score = make_score_fn(model, cmp["batch_size"], identity=True)
    collector = Collector(out_dir / tables.TABLES_DIR / "per_query.csv", cmp["metrics"])
    record: dict = {
        "step": STEP_OF_REWRITE[query_rewrite],
        "label": label,
        "query_rewrite": query_rewrite,
        "all_queries": all_queries,
        "passage_header": passage_header,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "training_run": _training_run(model),
        "test_file": str(test_file),
        "test_file_sha256": sha256_file(test_file),
        "sources": {},
        "k_values": cmp["k_values"],
        "budgets": cmp["budgets"],
        "max_queries": max_queries,
        "verify_queries_per_file": verify,
        "git": provenance.git_state(),
        "environment": provenance.environment(),
    }
    if rescored_from is not None:
        record["rescored_from"] = str(rescored_from)
    gold_out: dict[str, list] = {}
    run_seed = None
    for dataset, run_dir in sources.items():
        run_config = runlog.read_run_config(run_dir)
        rc = run_config["config"]
        run_seed = run_seed if run_seed is not None else run_config.get("seed", 0)
        depth = run_config.get("rerank_depth", runlog.DEFAULT_RERANK_DEPTH)
        gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
        if rescored_from is None:
            documents, _ = load_dataset(dataset, None)
        base_name = provenance_name(run_config["models"]["reranker"])
        base_score = make_score_fn(base_name, cmp["batch_size"], identity=False) if verify else None
        chosen = [c for c in rc["chunking"] if not chunkings or c in chosen_with_children(chunkings, rc)]
        names = [r for r in rc["retrievers"] if not retrievers or r in retrievers]
        source_info = {
            "run": str(run_dir),
            "retrieval_scope": run_config.get("retrieval_scope", "corpus"),
            "gold_sha256": run_config.get("gold_sha256"),
            "rerank_depth": depth,
            "reranker": run_config["models"]["reranker"],
            "chunkings": chosen,
            "retrievers": names,
            "verify_max_abs_diff": {},
            "files": {},
        }
        record["sources"][dataset] = source_info
        children = {rc["chunk_params"][c]["child"] for c in chosen if is_derived(c, rc)}
        chunks_of: dict[str, dict] = {}
        child_logs: dict[tuple[str, str], list[runlog.QueryLog]] = {}
        queries_kept: set[tuple[str, str]] = set()

        keep = None if all_queries else keep_all[dataset]

        def question_of(lg, _gold=gold):
            return _gold[(lg.dataset, lg.query_id)].question

        def scored_question_of(lg):
            return rewrite(question_of(lg))

        def emit(chunking: str, name: str, legal_logs: list[runlog.QueryLog], original_logs=None) -> None:
            if original_logs is None:
                path = runlog.candidates_path(run_dir, dataset, chunking, name)
                original_logs = select_logs(runlog.read_query_logs(path), keep, max_queries)
            original = runlog.LoggedFile(dataset, chunking, name, original_logs, [False, True])
            legal = runlog.LoggedFile(dataset, chunking, name, legal_logs, [True])
            if rescored_from is None:
                runlog.write_query_logs(runlog.candidates_path(out_dir, dataset, chunking, name), legal.logs)
            rows = three_state_rows(original, legal, gold, cmp["k_values"], cmp["budgets"], label)
            collector.add(rows)
            queries_kept.update((lg.dataset, lg.query_id) for lg in legal.logs)
            source_info["files"][f"{chunking}__{name}"] = len(legal.logs)
            _print_file_summary(rows)

        if rescored_from is not None:
            check_rescored_source(rescored, dataset, source_info, RESCORED_SOURCE_KEYS)
            # The earlier run's logs, in the order the scoring loop below emits them.
            for chunking in sorted(chosen, key=lambda name: is_derived(name, rc)):
                for name in names:
                    emit(chunking, name, runlog.read_query_logs(
                        runlog.candidates_path(rescored_from, dataset, chunking, name)))
            check_rescored_source(rescored, dataset, source_info, ["files"])
            gold_out[dataset] = [q for key, q in gold.items() if key in queries_kept]
            continue

        # Base chunkings first: a derived one (parent-child) needs its child's logs.
        for chunking in sorted(chosen, key=lambda name: is_derived(name, rc)):
            if is_derived(chunking, rc):
                spec = rc["chunk_params"][chunking]
                parents = build_chunks(documents, spec["parent"], rc["chunk_params"][spec["parent"]])
                parent_of = parent_map(list(chunks_of[spec["child"]].values()), parents)
                for name in names:
                    emit(chunking, name, [expand_log(lg, parent_of, chunking) for lg in child_logs[(spec["child"], name)]])
                continue
            started = time.perf_counter()
            chunks = build_chunks(documents, chunking, rc["chunk_params"][chunking])
            chunk_of = {c.chunk_id: c for c in chunks}
            if chunking in children:
                chunks_of[chunking] = chunk_of
            text_of = {cid: c.text for cid, c in chunk_of.items()}
            log(f"{dataset} | {chunking}: {len(chunks)} passages rebuilt in {time.perf_counter() - started:.0f} s")
            originals: dict[str, list[runlog.QueryLog]] = {}
            for name in names:
                path = runlog.candidates_path(run_dir, dataset, chunking, name)
                logs = select_logs(runlog.read_query_logs(path), keep, max_queries)
                for lg in logs:
                    check_text(lg, chunk_of)
                originals[name] = logs
            if verify:
                worst = verify_text(originals, question_of, text_of, base_score, depth, verify)
                source_info["verify_max_abs_diff"][chunking] = worst
                log(f"{dataset} | {chunking}: rebuilt text reproduces MS MARCO scores (max diff {worst:.1e})")
            started = time.perf_counter()
            scored_text_of = text_of
            if passage_header:
                scored_text_of = {cid: build_embedding_text(c, documents[c.doc_id]) for cid, c in chunk_of.items()}
            scores = score_pairs(originals, scored_question_of, scored_text_of, legal_score, depth)
            seconds = time.perf_counter() - started
            log(f"{dataset} | {chunking}: {len(scores)} distinct pairs scored in {seconds:.0f} s")
            per_query_ms = 1000 * seconds / max(1, sum(map(len, originals.values())))
            for name, logs in originals.items():
                legal_logs = [rescore_log(lg, scored_question_of(lg), scores, depth, per_query_ms) for lg in logs]
                if chunking in children:
                    child_logs[(chunking, name)] = legal_logs
                emit(chunking, name, legal_logs, logs)
            del originals, scores, text_of, scored_text_of
        gold_out[dataset] = [q for key, q in gold.items() if key in queries_kept]
    collector.close()
    if rescored_from is not None:
        (out_dir / runlog.CANDIDATES_DIR).symlink_to((rescored_from / runlog.CANDIDATES_DIR).resolve())
    runlog.write_gold(out_dir / runlog.GOLD_FILE, gold_out)
    record["gold_sha256"] = sha256_file(out_dir / runlog.GOLD_FILE)
    record["n_queries"] = {d: len(qs) for d, qs in gold_out.items()}
    record["n_documents"] = {d: len({q.doc_id for q in qs}) for d, qs in gold_out.items()}

    seed = run_seed if seed is None else seed
    log(f"stats: {len(collector.comparisons)} comparisons, {n_boot} bootstrap draws, {n_perm} permutations")
    results = run_stats(collector.comparisons, collector.queries, n_boot, n_perm, seed)
    tdir = out_dir / tables.TABLES_DIR
    _write_csv(tdir / "summary.csv", tables.SUMMARY_FIELDS, collector.summary)
    _write_csv(tdir / "stats_comparisons.csv", stats.COMPARISON_FIELDS, results["stats_comparisons"])
    _write_csv(tdir / "stats_contrasts.csv", stats.CONTRAST_FIELDS, results["stats_contrasts"])
    settings = {
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": seed,
        "alpha": stats.ALPHA,
        "holm_families": list(stats.HOLM_KEYS),
        "rerank_values": [*STATES[:2], label],
        "metrics": cmp["metrics"],
    }
    (tdir / "stats_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    runlog.write_run_config(out_dir, record)
    return out_dir


def chosen_with_children(chunkings: Iterable[str], rc: Mapping) -> set[str]:
    """A derived chunking needs its child chunking rescored too."""
    out = set(chunkings)
    for name in list(out):
        child = rc["chunk_params"].get(name, {}).get("child")
        if child:
            out.add(child)
    return out


def provenance_name(entry) -> str:
    return entry["name"] if isinstance(entry, dict) else entry


def _training_run(model: str) -> dict | None:
    path = Path(model) / "training_run.json"
    if not path.is_file():
        return None
    run = json.loads(path.read_text(encoding="utf-8"))
    return {k: run.get(k) for k in ("base_model", "seed", "trial", "steps", "split_sha256", "dev_metric", "dev_before", "dev_best", "best_checkpoint")}


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _print_file_summary(rows: Sequence[dict]) -> None:
    for row in tables.summarize(rows):
        if row["cut"] == "k" and row["depth"] == 5 or row["cut"] == "chars" and row["depth"] == 2500:
            log(
                f"  {row['dataset']} | {row['chunking']} | {row['retriever']} | {row['rerank']} | "
                f"{row['cut']}={row['depth']}: R_u={row['recall_unique']:.4f} P_u={row['precision_unique']:.4f} "
                f"(n={row['n_queries']})"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/legal_reranker.yaml")
    parser.add_argument("--model", required=True, help="Trained legal reranker (directory or HF name)")
    parser.add_argument("--out", type=Path, required=True, help="New output directory, e.g. runs/o10-minilm-seed42")
    parser.add_argument("--datasets", nargs="+", default=None, help="Only these collections (default: all sources)")
    parser.add_argument("--chunking", "--chunkings", nargs="+", default=None, help="Only these chunkings (default: all)")
    parser.add_argument("--retrievers", nargs="+", default=None, help="Only these retrievers (default: all)")
    parser.add_argument("--max-queries", type=int, default=None, help="Trial: first n (test) queries per file")
    parser.add_argument(
        "--all-queries", action="store_true", help="Keep every query, not only the O9 test documents' (A2 ablation)"
    )
    parser.add_argument(
        "--query-rewrite", choices=list(QUERY_REWRITES), default="none",
        help="Question the rescoring model reads; cuad_details keeps only a CUAD question's Details text, "
        "lbr_core a LegalBench-RAG question without its document reference",
    )
    parser.add_argument(
        "--source", action="append", default=None, metavar="DATASET=RUN",
        help="Rescore this run's logs for a collection instead of the configured one (repeatable)",
    )
    parser.add_argument("--label", default=STATES[2], help="Rerank value of the rescored state, e.g. msmarco_details")
    parser.add_argument(
        "--passage-header", action="store_true",
        help="The rescoring model reads each passage after the document header that the dense encoders embed",
    )
    parser.add_argument("--verify", type=int, default=DEFAULT_VERIFY, help="Test queries per file to verify text on; 0 = off")
    parser.add_argument("--n-boot", type=int, default=stats.DEFAULT_N_BOOT)
    parser.add_argument("--n-perm", type=int, default=stats.DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=None, help="Default: the first source run's seed")
    parser.add_argument(
        "--rescored-from", type=Path, default=None, metavar="RUN",
        help="Statistics only: take the rescored logs from RUN, an earlier run of the same command, "
        "instead of scoring (no model is loaded; --out/candidates links to RUN/candidates)",
    )
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    pairs_config = yaml.safe_load(Path(config["pairs_config"]).read_text(encoding="utf-8"))
    test_file = Path(pairs_config["held_out"]["test_file"])
    out = compare(
        config, test_file, args.model, args.out, args.chunking, args.retrievers, args.datasets,
        args.max_queries, args.verify, args.n_boot, args.n_perm, args.seed,
        args.all_queries, args.query_rewrite, args.label, parse_sources(args.source),
        rescored_from=args.rescored_from, passage_header=args.passage_header,
    )
    log(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
