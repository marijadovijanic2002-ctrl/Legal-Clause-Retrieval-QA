"""Fine-tunes the paper 1/2 reranker on legal relevance (plan step O10.1-2).

Usage: ``python -m src.training.rerank_train --seed 42``

- **Data**: the O9 triplets (``src/training/pairs.py`` with the config in
  ``pairs_config``), same split, positives and BM25 hard negatives. Every
  (question, positive) pair gets label 1, every (question, hard negative)
  label 0; a passage repeated for the same query (the negatives of a query
  come with each of its positives) is kept once.
- **Text**: the cross-encoder reads the raw passage text, as the reranker of
  papers 1 and 2 does (``runlog.collect_query_log`` passes ``chunk.text``),
  so the document header the bi-encoder triplets carry is removed.
- **Loss**: ``BinaryCrossEntropyLoss`` on the single logit of
  ``cross-encoder/ms-marco-MiniLM-L-6-v2``, whose head is kept.
- **Checkpoint**: the best dev ``R_unique@k`` after reranking, as
  ``train.py`` keeps the best dev recall. Each dev query takes the BM25 top
  ``rerank_depth`` passages in ``train.dev_scope`` (LegalBench-RAG ranks the
  whole dev corpus, the others their own document), the model reorders
  them, and R_unique of the first k is averaged. Same dev documents and
  chunking as O9. The score before training is that of the MS MARCO
  reranker.

Writes the model and ``training_run.json`` to
``<models_dir>/<scope>/minilm-seed<seed>/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import yaml

from src.chunking.naive import Chunk
from src.data.schema import Document, Query
from src.eval import provenance
from src.eval.metrics import unique_precision_recall
from src.retrieval.reranker import rerank_order
from src.training.train import dev_scope

HEADER_PREFIX = "Document: "
MODEL_KEY = "minilm"


def strip_header(text: str) -> str:
    """The passage text of ``build_embedding_text`` output: the header is one
    line ("Document: ... | Type: ...") followed by a blank line."""
    head, sep, body = text.partition("\n\n")
    if not sep or not head.startswith(HEADER_PREFIX) or "\n" in head:
        raise ValueError(f"Not a passage with a document header: {text[:80]!r}")
    return body


def cross_pairs(rows: Sequence[Mapping]) -> dict[str, list]:
    """Columns ``question``, ``passage``, ``label`` for CrossEncoderTrainer:
    each passage once per query, in row order (positive before its negatives)."""
    seen: set[tuple[str, str]] = set()
    columns: dict[str, list] = {"question": [], "passage": [], "label": []}
    for row in rows:
        items = [(row["positive_id"], row["positive"], 1.0)]
        items += [(cid, text, 0.0) for cid, text in zip(row["negative_ids"], row["negatives"], strict=True)]
        for chunk_id, text, label in items:
            key = (row["query_id"], chunk_id)
            if key in seen:
                continue
            seen.add(key)
            columns["question"].append(row["anchor"])
            columns["passage"].append(strip_header(text))
            columns["label"].append(label)
    return columns


def rerank_recall(
    candidates: Sequence[Sequence[Chunk]], scores: Sequence[Sequence[float]], queries: Sequence[Query], k: int
) -> list[float]:
    """R_unique of the first k after ordering each query's candidates by
    score (ties keep first-stage order, ``rerank_order``)."""
    out = []
    for cands, s, q in zip(candidates, scores, queries, strict=True):
        top = [cands[i] for i in rerank_order(s)[:k]]
        out.append(unique_precision_recall(top, q.gold_spans, q.doc_id)[1])
    return out


def _evaluator_base():
    try:
        from sentence_transformers.evaluation import SentenceEvaluator

        return SentenceEvaluator
    except ImportError:  # tests without sentence-transformers
        return object


class DevRerankRecall(_evaluator_base()):
    """Mean R_unique@k over dev queries after reranking their BM25 top
    ``depth``; the mean per scope is reported too."""

    def __init__(
        self,
        queries: Sequence[Query],
        chunks: Sequence[Chunk],
        k: int,
        depth: int,
        batch_size: int = 256,
    ):
        super().__init__()
        from src.retrieval.bm25 import BM25Retriever

        self.k = k
        self.batch_size = batch_size
        self.name = "dev"
        self.primary_metric = f"dev_rerank_recall_unique@{k}"
        self.queries = list(queries)
        bm25 = BM25Retriever()
        bm25.index(list(chunks))
        self.candidates = [
            [sc.chunk for sc in bm25.query(q.question, depth, None if dev_scope(q) == "corpus" else q.doc_id)]
            for q in self.queries
        ]
        self.n_pairs = sum(map(len, self.candidates))
        first_stage = [[-i for i in range(len(c))] for c in self.candidates]  # keeps BM25 order
        self.bm25_metrics = self._metrics(rerank_recall(self.candidates, first_stage, self.queries, k))

    def _metrics(self, recalls: Sequence[float]) -> dict[str, float]:
        by_scope: dict[str, list[float]] = defaultdict(list)
        for q, r in zip(self.queries, recalls):
            by_scope[dev_scope(q)].append(r)
        metrics = {self.primary_metric: float(np.mean(recalls))}
        for scope, rs in sorted(by_scope.items()):
            metrics[f"{self.primary_metric}_{scope}"] = float(np.mean(rs))
        return metrics

    def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
        started = time.perf_counter()
        pairs = [(q.question, c.text) for q, cands in zip(self.queries, self.candidates) for c in cands]
        flat = np.asarray(model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False), dtype=float)
        scores, offset = [], 0
        for cands in self.candidates:
            scores.append(flat[offset : offset + len(cands)])
            offset += len(cands)
        metrics = self._metrics(rerank_recall(self.candidates, scores, self.queries, self.k))
        print(
            f"dev: steps={steps} epoch={epoch} {self.primary_metric}={metrics[self.primary_metric]:.4f} "
            f"({len(pairs)} pairs, {time.perf_counter() - started:.0f} s)",
            flush=True,
        )
        return metrics


def load_config(path: Path) -> tuple[dict, dict]:
    """The reranker config and the O9 config its triplets were built with."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    pairs_config = yaml.safe_load(Path(config["pairs_config"]).read_text(encoding="utf-8"))
    return config, pairs_config


def _log_callback():
    from transformers import TrainerCallback

    class FlushLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            print(f"step {state.global_step}/{state.max_steps}: {json.dumps(logs)}", flush=True)

    return FlushLog()


def train(
    config: Mapping,
    pairs_config: Mapping,
    seed: int,
    max_steps: int = -1,
    max_dev_queries: int | None = None,
) -> Path:
    """``max_steps`` and ``max_dev_queries`` shorten a trial of the setup."""
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    from src.eval.run_experiments import build_chunks
    from src.training.train import load_data

    t, dev_cfg = config["training"], config["dev"]
    if dev_cfg.get("first_stage", "bm25") != "bm25":
        raise SystemExit("Only a BM25 first stage is implemented for dev")
    print("Loading O9 triplets and dev documents", flush=True)
    data_dir, stats, rows, dev_documents, dev_queries = load_data(pairs_config)
    columns = cross_pairs(rows)
    n_pos = int(sum(columns["label"]))
    print(f"Training pairs: {len(columns['label'])} ({n_pos} positive) from {len(rows)} triplets", flush=True)
    if max_dev_queries:
        dev_queries = dev_queries[:max_dev_queries]
        dev_documents = {d: dev_documents[d] for d in {q.doc_id for q in dev_queries}}
    trial = max_steps > 0 or max_dev_queries is not None
    out = Path(t["models_dir"]) / data_dir.name / f"{MODEL_KEY}-seed{seed}{'-trial' if trial else ''}"
    if (out / "training_run.json").exists() and not trial:
        raise SystemExit(f"{out} already holds a trained model")

    chunking = pairs_config["chunking"]
    chunks = build_chunks(dev_documents, chunking, pairs_config["chunk_params"][chunking])
    _check_dev_text(chunks, data_dir / "dev.jsonl")
    evaluator = DevRerankRecall(dev_queries, chunks, dev_cfg["recall_k"], dev_cfg["rerank_depth"])
    print(
        f"Dev: {len(dev_queries)} queries, {evaluator.n_pairs} pairs; BM25 alone {json.dumps(evaluator.bm25_metrics)}",
        flush=True,
    )

    provenance.set_seeds(seed)
    name = config["base_model"]
    model = CrossEncoder(name, num_labels=1)
    before = evaluator(model)

    steps = max_steps if max_steps > 0 else (len(columns["label"]) // t["batch_size"]) * t["epochs"]
    eval_steps = max(1, steps // (t["evals_per_epoch"] * t["epochs"]))
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    args = CrossEncoderTrainingArguments(
        output_dir=str(out / "checkpoints"),
        max_steps=steps,
        per_device_train_batch_size=t["batch_size"],
        learning_rate=t["learning_rate"],
        warmup_steps=math.ceil(t["warmup_fraction"] * steps),
        weight_decay=t["weight_decay"],
        seed=seed,
        data_seed=seed,
        bf16=bf16,
        fp16=fp16,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}",
        greater_is_better=True,
        logging_steps=max(1, eval_steps // 5),
        disable_tqdm=True,
        report_to="none",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(columns),
        loss=BinaryCrossEntropyLoss(model),
        evaluator=evaluator,
        callbacks=[_log_callback()],
    )
    from transformers.trainer_callback import PrinterCallback

    trainer.remove_callback(PrinterCallback)  # FlushLog prints the same logs with the step
    started = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - started
    model.save_pretrained(str(out))
    record = {
        "model": MODEL_KEY,
        "base_model": {"name": name, "revision": provenance.model_revision(name)},
        "seed": seed,
        "trial": trial,
        "config": dict(config),
        "pairs_config": dict(pairs_config),
        "split_sha256": stats["split_sha256"],
        "train_triplets": len(rows),
        "train_pairs": len(columns["label"]),
        "train_positives": n_pos,
        "steps": steps,
        "train_seconds": train_seconds,
        "batch_size": t["batch_size"],
        "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
        "loss": "BinaryCrossEntropyLoss",
        "dev_queries": len(dev_queries),
        "dev_pairs": evaluator.n_pairs,
        "dev_metric": evaluator.primary_metric,
        "dev_bm25": evaluator.bm25_metrics,
        "dev_before": before,
        "dev_best": trainer.state.best_metric,
        "dev_final_model": evaluator(model),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": trainer.state.log_history,
        "git": provenance.git_state(),
        "environment": provenance.environment(),
        "command": sys.argv,
    }
    (out / "training_run.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def _check_dev_text(chunks: Sequence[Chunk], dev_path: Path) -> None:
    """The header-free triplet text must be the chunk text the reranker reads."""
    text_of = {c.chunk_id: c.text for c in chunks}
    with open(dev_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for chunk_id, text in [(row["positive_id"], row["positive"]), *zip(row["negative_ids"], row["negatives"])]:
                if chunk_id in text_of and strip_header(text) != text_of[chunk_id]:
                    raise SystemExit(f"Triplet text of {chunk_id} is not its chunk text; rerun src.training.pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/legal_reranker.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--models-dir", help="Override training.models_dir")
    parser.add_argument("--max-steps", type=int, default=-1, help="Trial of the setup: stop after this many steps")
    parser.add_argument("--max-dev-queries", type=int, default=None, help="Trial of the setup: fewer dev queries")
    cli = parser.parse_args()
    cfg, pairs_cfg = load_config(Path(cli.config))
    if cli.models_dir:
        cfg["training"]["models_dir"] = cli.models_dir
    print(f"Wrote {train(cfg, pairs_cfg, cli.seed, cli.max_steps, cli.max_dev_queries)}", flush=True)
