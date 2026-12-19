"""Size of every model in the journal (plan step O7.4), measured on the CPU.

Loads each encoder the way the evaluation loads it (``src.retrieval.dense``:
LEGAL-BERT with mean pooling, the others with their own modules) and each
cross-encoder with ``CrossEncoder``, and records the number of parameters,
the vector dimension (encoders only) and the maximum input length in tokens.
Nothing is timed here: times per query come from the logged runs. The GPU is
hidden from this process, so it can run beside GPU jobs.

    python -m src.eval.model_sizes --out runs/o7-models

writes ``models.csv`` to ``--out`` (refused if it exists) and logs to
``runs/o7-models.log``.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

# (slug, role, name or local path); trained models: seed 42 (the seeds share the architecture).
ENCODERS = [
    ("mpnet", "encoder", "sentence-transformers/all-mpnet-base-v2"),
    ("legalbert", "encoder", "nlpaueb/legal-bert-base-uncased"),
    ("bge", "encoder", "BAAI/bge-base-en-v1.5"),
    ("e5", "encoder", "intfloat/e5-base-v2"),
    ("gte", "encoder", "thenlper/gte-base"),
    ("o9b", "encoder", "models/legal_sbert/split/b-seed42"),
    ("o9d", "encoder", "models/legal_sbert/split/d-seed42"),
    ("o9e", "encoder", "models/legal_sbert/split/e-seed42"),
]
RERANKERS = [
    ("minilm", "reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    ("bgererank", "reranker", "BAAI/bge-reranker-v2-m3"),
    ("legalrerank", "reranker", "models/legal_reranker/split/minilm-seed42"),
]
FIELDS = ["slug", "role", "name", "params", "dim", "max_tokens"]


def measure_encoder(name: str) -> dict:
    from src.retrieval.dense import _load_model

    model = _load_model(name)
    return {"params": sum(p.numel() for p in model.parameters()),
            "dim": model.get_sentence_embedding_dimension(), "max_tokens": model.max_seq_length}


def measure_reranker(name: str, max_length: int | None = None) -> dict:
    """``max_length``: the truncation the runs used (configs/o7_rerank.yaml), if the model's own is longer."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(name, device="cpu")
    own = model.tokenizer.model_max_length if model.max_length is None else model.max_length
    return {"params": sum(p.numel() for p in model.model.parameters()), "dim": "",
            "max_tokens": min(own, max_length) if max_length else own}


def run_max_length(config: Path) -> int | None:
    import yaml

    spec = yaml.safe_load(config.read_text(encoding="utf-8"))["models"]["reranker"]
    return spec.get("max_length") if isinstance(spec, dict) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("runs/o7-models"))
    parser.add_argument("--log", type=Path, default=Path("runs/o7-models.log"))
    parser.add_argument("--rerank-config", type=Path, default=Path("configs/o7_rerank.yaml"),
                        help="Config of the bge-reranker-v2-m3 runs; its max_length is the input length used")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists; choose a new --out")
    args.out.mkdir(parents=True)
    models = ENCODERS + RERANKERS
    with open(args.log, "a", encoding="utf-8") as log:
        def say(msg: str) -> None:
            line = f"{time.strftime('%F %T')} {msg}"
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        say(f"model_sizes: {len(models)} models on the CPU -> {args.out}")
        rows = []
        for i, (slug, role, name) in enumerate(models, 1):
            row = {"slug": slug, "role": role, "name": name}
            if role == "encoder":
                row.update(measure_encoder(name))
            else:
                row.update(measure_reranker(name, run_max_length(args.rerank_config) if slug == "bgererank" else None))
            rows.append(row)
            say(f"model_sizes: {i}/{len(models)} {name}: {row['params']:,} parameters, dim {row['dim'] or '-'}, "
                f"max {row['max_tokens']} tokens")
        with open(args.out / "models.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        say(f"model_sizes: wrote {args.out / 'models.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
