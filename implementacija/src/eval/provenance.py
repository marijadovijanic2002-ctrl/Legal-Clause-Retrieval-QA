"""What a run needs to record to be repeatable (plan step O1.4): code
version, library versions, model revisions, seed, and fingerprints of the
documents and gold spans it was evaluated on."""

from __future__ import annotations

import hashlib
import platform
import random
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

from src.data.schema import Document, Query

LIBRARIES = [
    "numpy",
    "torch",
    "transformers",
    "sentence-transformers",
    "huggingface-hub",
    "faiss-cpu",
    "rank-bm25",
    "langchain-text-splitters",
    "pyyaml",
]

# LEGAL-BERT's main revision has only a pre-1.6 PyTorch checkpoint, which
# current PyTorch refuses to load. This is Hugging Face's own safetensors
# conversion of it (pull request 1 of the model); the weights are identical.
PINNED_REVISIONS = {"nlpaueb/legal-bert-base-uncased": "418b58a010be042386a2ad50f350a9881ef3c578"}

SAMPLING_RULE = (
    "Deterministic, no random draw. LegalBench-RAG: the first N tests of each "
    "source benchmark file, in file order; a test whose snippets span several "
    "documents becomes one query per document. CUAD: the first max_docs "
    "contracts of CUAD_v1.json, then the first N answerable questions among them."
)


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def git_state(repo_dir: Path | str = ".") -> dict:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def file_sha256(path: Path, block: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def model_revision(model_name: str) -> str | None:
    """Commit hash of the locally cached Hugging Face snapshot, or None if
    the model is not cached yet (call again after the models are loaded).
    Pinned models are only ever loaded at their pinned revision."""
    if model_name in PINNED_REVISIONS:
        return PINNED_REVISIONS[model_name]
    weights = Path(model_name) / "model.safetensors"
    if weights.is_file():  # a locally trained model (O9): the hash of its weights
        return "sha256:" + file_sha256(weights)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(model_name, local_files_only=True)).name
    except Exception:  # noqa: BLE001 - provenance must never fail a run
        return None


def set_seeds(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def corpus_sha256(documents: dict[str, Document]) -> str:
    digest = hashlib.sha256()
    for doc_id in sorted(documents):
        digest.update(doc_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(documents[doc_id].text.encode("utf-8")).digest())
    return digest.hexdigest()


def sha256_lines(lines: list[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def dataset_stats(documents: dict[str, Document], queries: list[Query]) -> dict:
    """n_query_docs matters for the document-level bootstrap in O3: a
    collection whose queries come from few documents gives wide intervals."""
    return {
        "n_documents": len(documents),
        "n_queries": len(queries),
        "n_query_docs": len({q.doc_id for q in queries}),
        "queries_per_source": dict(sorted(Counter(q.source for q in queries).items())),
        "corpus_sha256": corpus_sha256(documents),
    }


def environment() -> dict:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "libraries": library_versions(),
    }
