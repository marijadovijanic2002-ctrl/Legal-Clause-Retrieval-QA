"""Trains one cell of the Legal SBERT 2x2 design (plan step O9.5).

Usage: ``python -m src.training.train --model d --seed 42``

Mean pooling, MultipleNegativesRankingLoss over the triplets written by
``src/training/pairs.py``, and the same ``training`` settings for every
model. The loss treats the other passages in a batch as wrong answers, so a
batch never holds the same question twice.

The checkpoint with the best dev recall is kept: mean R_unique@k over dev
queries, each in the scope paper 2 reports its collection in. LegalBench-RAG
questions name the contract, so they rank the whole dev corpus, which also
measures finding the right document, LEGAL-BERT's main failure in paper 2.
CUAD and ContractNLI questions do not name it, so they rank only their own
document.

Writes the model and ``training_run.json`` to
``<models_dir>/<scope>/<model>-seed<seed>/``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import yaml
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.evaluation import SentenceEvaluator
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from src.chunking.metadata import build_embedding_text
from src.chunking.naive import Chunk
from src.data.schema import Document, Query
from src.eval import provenance
from src.eval.metrics import unique_precision_recall
from src.eval.run_experiments import build_chunks
from src.retrieval.dense import _load_model
from src.training import pairs
from src.training import split as splitting

# A change in any of these makes the triplets on disk stale.
DATA_KEYS = ("held_out", "split", "chunking", "chunk_params", "pairs")


def dev_scope(query: Query) -> str:
    return "corpus" if query.source.startswith("legalbenchrag_") else "document"


class DevRecall(SentenceEvaluator):
    """Mean R_unique@k over dev queries, each ranked in its ``dev_scope``;
    the mean per scope is reported too."""

    def __init__(self, documents: Mapping[str, Document], queries: Sequence[Query], chunks: Sequence[Chunk], k: int):
        super().__init__()
        self.k = k
        self.name = "dev"
        self.primary_metric = f"dev_recall_unique@{k}"
        self.queries = list(queries)
        self.chunks = list(chunks)
        self.texts = [build_embedding_text(c, documents[c.doc_id]) for c in self.chunks]
        self.rows_of: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(self.chunks):
            self.rows_of[c.doc_id].append(i)
        self.all_rows = list(range(len(self.chunks)))

    def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
        passages = model.encode(self.texts, normalize_embeddings=True, show_progress_bar=False)
        questions = sorted({q.question for q in self.queries})
        encoded = dict(zip(questions, model.encode(questions, normalize_embeddings=True, show_progress_bar=False)))
        recalls: dict[str, list[float]] = defaultdict(list)
        for q in self.queries:
            scope = dev_scope(q)
            rows = self.all_rows if scope == "corpus" else self.rows_of[q.doc_id]
            order = np.argsort(-(passages[rows] @ encoded[q.question]), kind="stable")[: self.k]
            recall = unique_precision_recall([self.chunks[rows[i]] for i in order], q.gold_spans, q.doc_id)[1]
            recalls[scope].append(recall)
        metrics = {self.primary_metric: float(np.mean([r for rs in recalls.values() for r in rs]))}
        for scope, rs in sorted(recalls.items()):
            metrics[f"{self.primary_metric}_{scope}"] = float(np.mean(rs))
        return metrics


def read_rows(path: Path, allowed_docs: set[str]) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    outside = {r["doc_id"] for r in rows} - allowed_docs
    if outside:
        raise ValueError(f"{path} has documents outside its part of the split: {sorted(outside)[:3]}")
    return rows


def load_data(config: Mapping) -> tuple[Path, dict, list[dict], dict[str, Document], list[Query]]:
    """Training rows, plus the documents and queries of dev. Refuses triplets
    built with other settings, and any evaluation document in train or dev."""
    data_dir = Path(config["output_dir"]) / config["held_out"]["scope"]
    if not (data_dir / "stats.json").is_file():
        raise SystemExit(f"{data_dir} has no triplets; run python -m src.training.pairs first")
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))
    changed = [key for key in DATA_KEYS if stats["config"].get(key) != config[key]]
    if changed:
        raise SystemExit(f"{data_dir} was built with another {', '.join(changed)}; rerun src.training.pairs")
    split = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    if splitting.split_sha256(split) != stats["split_sha256"]:
        raise SystemExit(f"{data_dir}/split.json was edited; rerun src.training.pairs")

    pool, queries = pairs.load_pool()
    eval_ids = splitting.evaluation_doc_ids(config["held_out"], {n: pool[n] for n in splitting.EVAL_DATASETS})
    leaked = eval_ids & {*split["train"], *split["dev"]}
    if leaked:
        raise SystemExit(f"Evaluation documents in train or dev: {sorted(leaked)[:3]}")

    documents = {doc_id: doc for docs in pool.values() for doc_id, doc in docs.items()}
    dev = set(split["dev"])
    rows = read_rows(data_dir / "train.jsonl", set(split["train"]))
    return data_dir, stats, rows, {d: documents[d] for d in split["dev"]}, [q for q in queries if q.doc_id in dev]


def to_columns(rows: Sequence[Mapping], n_negatives: int) -> dict[str, list[str]]:
    columns = {"anchor": [r["anchor"] for r in rows], "positive": [r["positive"] for r in rows]}
    for i in range(n_negatives):
        columns[f"negative_{i + 1}"] = [r["negatives"][i] for r in rows]
    return columns


def check_batch_size(rows: Sequence[Mapping], batch_size: int) -> None:
    n = len({r["anchor"] for r in rows})
    if batch_size > n:
        raise SystemExit(f"batch_size {batch_size} needs that many distinct questions, training has {n}")


def train(
    config: Mapping, model_key: str, seed: int, max_steps: int = -1, max_dev_queries: int | None = None
) -> Path:
    """``max_steps`` and ``max_dev_queries`` shorten a trial of the setup."""
    from datasets import Dataset

    t = config["training"]
    data_dir, stats, rows, dev_documents, dev_queries = load_data(config)
    batch_size = t["batch_size"][config["held_out"]["scope"]]
    check_batch_size(rows, batch_size)
    if max_dev_queries:
        dev_queries = dev_queries[:max_dev_queries]
        dev_documents = {d: dev_documents[d] for d in {q.doc_id for q in dev_queries}}
    trial = max_steps > 0 or max_dev_queries is not None
    out = Path(t["models_dir"]) / data_dir.name / f"{model_key}-seed{seed}{'-trial' if trial else ''}"
    if (out / "training_run.json").exists() and not trial:
        raise SystemExit(f"{out} already holds a trained model")

    provenance.set_seeds(seed)
    name = config["models"][model_key]
    model: SentenceTransformer = _load_model(name)
    model.max_seq_length = t["max_seq_length"]

    chunks = build_chunks(dev_documents, config["chunking"], config["chunk_params"][config["chunking"]])
    evaluator = DevRecall(dev_documents, dev_queries, chunks, t["dev_recall_k"])
    before = evaluator(model)[evaluator.primary_metric]

    steps = max_steps if max_steps > 0 else (len(rows) // batch_size) * t["epochs"]
    eval_steps = max(1, steps // (t["evals_per_epoch"] * t["epochs"]))
    # Mixed precision on a GPU (bf16 where supported), full precision on CPU.
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "checkpoints"),
        max_steps=steps,
        per_device_train_batch_size=batch_size,
        learning_rate=t["learning_rate"],
        warmup_steps=math.ceil(t["warmup_fraction"] * steps),
        weight_decay=t["weight_decay"],
        seed=seed,
        data_seed=seed,
        bf16=bf16,
        fp16=fp16,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        # Full batches only: otherwise repeated questions leave many small
        # batches, more than the sampler reports, and an epoch is cut short.
        dataloader_drop_last=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{evaluator.primary_metric}",
        greater_is_better=True,
        logging_steps=max(1, eval_steps // 5),
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(to_columns(rows, config["pairs"]["negatives_per_pair"])),
        loss=MultipleNegativesRankingLoss(model),
        evaluator=evaluator,
    )
    trainer.train()
    model.save_pretrained(str(out))
    record = {
        "model": model_key,
        "base_model": {"name": name, "revision": provenance.model_revision(name)},
        "seed": seed,
        "trial": trial,
        "config": dict(config),
        "split_sha256": stats["split_sha256"],
        "train_pairs": len(rows),
        "steps": steps,
        "batch_size": batch_size,
        "precision": "bf16" if bf16 else "fp16" if fp16 else "fp32",
        "dev_queries": len(dev_queries),
        "dev_metric": evaluator.primary_metric,
        "dev_before": before,
        "dev_best": trainer.state.best_metric,
        "dev_final_model": evaluator(model)[evaluator.primary_metric],
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": trainer.state.log_history,
        "git": provenance.git_state(),
        "environment": provenance.environment(),
        "command": sys.argv,
    }
    (out / "training_run.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/legal_sbert.yaml")
    parser.add_argument("--model", required=True, help="Key in the config's models: b, d or e")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scope", choices=splitting.SCOPES, help="Override held_out.scope")
    parser.add_argument("--output-dir", help="Override output_dir, where the triplets are")
    parser.add_argument("--models-dir", help="Override training.models_dir")
    parser.add_argument("--max-steps", type=int, default=-1, help="Trial of the setup: stop after this many steps")
    parser.add_argument("--max-dev-queries", type=int, default=None, help="Trial of the setup: fewer dev queries")
    cli = parser.parse_args()
    cfg = yaml.safe_load(Path(cli.config).read_text(encoding="utf-8"))
    if cli.scope:
        cfg["held_out"]["scope"] = cli.scope
    if cli.output_dir:
        cfg["output_dir"] = cli.output_dir
    if cli.models_dir:
        cfg["training"]["models_dir"] = cli.models_dir
    if cli.model not in cfg["models"]:
        parser.error(f"unknown model '{cli.model}'; known: {', '.join(cfg['models'])}")
    print(f"Wrote {train(cfg, cli.model, cli.seed, cli.max_steps, cli.max_dev_queries)}")
