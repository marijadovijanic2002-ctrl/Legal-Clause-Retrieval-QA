"""Document-level train/dev/held-out split for Legal SBERT (plan step O9.1).

Documents are first grouped by content, and a group is never divided: the
462 contracts of LegalBench-RAG's CUAD part are also in standalone CUAD
under other ids, and CUAD holds near-identical versions of some contracts.
A group with any evaluation document is held out whole; the remaining groups
are divided into train and dev within each source.

``held_out.scope`` says what counts as an evaluation document:

- ``collections``: every document of LegalBench-RAG and standalone CUAD.
  Nothing of either is left for training, which then rests on ContractNLI.
- ``split``: a share of the groups of both collections, drawn once within
  each combination of sources and locked in ``held_out.test_file``. Legal
  SBERT is evaluated on those documents only (``run_experiments
  --documents``); the rest of both collections may be trained on.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path

from src.data.schema import Document

EVAL_DATASETS = ("legalbenchrag", "cuad")
SCOPES = ("collections", "split")
PARTS = ("train", "dev", "held_out")

SHINGLE_WORDS = 8
SHINGLE_SAMPLE = 16  # keep one shingle in 16, chosen by its hash
COMMON_SHINGLE_DOCS = 60  # shingles in more documents are boilerplate

_WORD_RE = re.compile(r"[a-z0-9]+")


def shingles(text: str) -> set[int]:
    words = _WORD_RE.findall(text.lower())
    if len(words) <= SHINGLE_WORDS * SHINGLE_SAMPLE:
        # Too short to sample: keep every shingle (or the whole text).
        n, sample = min(SHINGLE_WORDS, len(words)), 1
    else:
        n, sample = SHINGLE_WORDS, SHINGLE_SAMPLE
    hashes = (zlib.crc32(" ".join(words[i : i + n]).encode()) for i in range(len(words) - n + 1))
    return {h for h in hashes if h % sample == 0}


def group_documents(documents: Mapping[str, Document], threshold: float = 0.5) -> dict[str, str]:
    """doc_id -> group id (the smallest doc_id in the group). Two documents
    are linked if they share ``threshold`` of the shorter one's shingles, or
    if their words are identical; groups are the connected components."""
    parent = {doc_id: doc_id for doc_id in documents}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    by_words: dict[str, str] = {}
    sets: dict[str, set[int]] = {}
    index: dict[int, list[str]] = defaultdict(list)
    for doc_id in sorted(documents):
        words = " ".join(_WORD_RE.findall(documents[doc_id].text.lower()))
        union(doc_id, by_words.setdefault(words, doc_id))
        sets[doc_id] = shingles(words)
        for h in sets[doc_id]:
            index[h].append(doc_id)

    shared: Counter = Counter()
    for doc_ids in index.values():
        if len(doc_ids) <= COMMON_SHINGLE_DOCS:
            shared.update((a, b) for i, a in enumerate(doc_ids) for b in doc_ids[i + 1 :])
    for (a, b), n in shared.items():
        if n >= threshold * min(len(sets[a]), len(sets[b])):
            union(a, b)
    return {doc_id: find(doc_id) for doc_id in documents}


def split_documents(
    documents: Mapping[str, Document],
    held_out_ids: Iterable[str],
    dev_fraction: float = 0.1,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, list[str]]:
    """Returns ``{"train": [...], "dev": [...], "held_out": [...]}``; every
    document is in exactly one part."""
    held_out_ids = set(held_out_ids)
    unknown = held_out_ids - documents.keys()
    if unknown:
        raise ValueError(f"Held-out documents missing from the pool: {sorted(unknown)[:3]}")

    members: dict[str, list[str]] = defaultdict(list)
    for doc_id, group in group_documents(documents, threshold).items():
        members[group].append(doc_id)

    split: dict[str, list[str]] = {part: [] for part in PARTS}
    free: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for group, doc_ids in members.items():
        if held_out_ids.intersection(doc_ids):
            split["held_out"] += doc_ids
        else:
            free[tuple(sorted({documents[d].source for d in doc_ids}))].append(group)

    rng = random.Random(seed)
    for sources in sorted(free):
        groups = sorted(free[sources])
        rng.shuffle(groups)
        n_dev = round(dev_fraction * len(groups))
        for i, group in enumerate(groups):
            split["dev" if i < n_dev else "train"] += members[group]
    return {part: sorted(ids) for part, ids in split.items()}


def check_split(split: Mapping[str, list[str]], groups: Mapping[str, str], held_out_ids: Iterable[str]) -> None:
    """Raises if a document or a group is in two parts, or an evaluation
    document is outside held_out."""
    part_of: dict[str, str] = {}
    for part in PARTS:
        for doc_id in split[part]:
            if part_of.setdefault(groups[doc_id], part) != part:
                raise ValueError(f"Group of {doc_id} is in both {part_of[groups[doc_id]]} and {part}")
    leaked = set(held_out_ids) - set(split["held_out"])
    if leaked:
        raise ValueError(f"Evaluation documents outside held_out: {sorted(leaked)[:3]}")


def split_sha256(split: Mapping[str, list[str]]) -> str:
    return hashlib.sha256(json.dumps({p: split[p] for p in PARTS}, sort_keys=True).encode()).hexdigest()


def choose_test_ids(
    documents: Mapping[str, Document], eval_ids: Iterable[str], fraction: float, seed: int, threshold: float
) -> set[str]:
    """Evaluation documents of ``fraction`` of the groups that hold any,
    drawn within each combination of sources (e.g. a CUAD contract with its
    LegalBench-RAG copy), so every sub-collection keeps its share."""
    eval_ids = set(eval_ids)
    members: dict[str, list[str]] = defaultdict(list)
    for doc_id, group in group_documents(documents, threshold).items():
        members[group].append(doc_id)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for group, doc_ids in members.items():
        if eval_ids.intersection(doc_ids):
            strata[tuple(sorted({documents[d].source for d in doc_ids}))].append(group)
    rng = random.Random(seed)
    test: set[str] = set()
    for key in sorted(strata):
        groups = sorted(strata[key])
        rng.shuffle(groups)
        for group in groups[: round(fraction * len(groups))]:
            test.update(d for d in members[group] if d in eval_ids)
    return test


def evaluation_doc_ids(
    held_out: Mapping,
    full: Mapping[str, Mapping[str, Document]],
    documents: Mapping[str, Document] | None = None,
    split_params: Mapping | None = None,
) -> set[str]:
    """``full``: evaluation dataset name -> all of its documents. For
    ``split`` the test file is read; it is drawn from ``documents`` (every
    document of the pool) and written only if it does not exist yet."""
    scope = held_out["scope"]
    if scope not in SCOPES:
        raise ValueError(f"Unknown held_out scope '{scope}'; known: {', '.join(SCOPES)}")
    all_eval = {doc_id for docs in full.values() for doc_id in docs}
    if scope == "collections":
        return all_eval

    path = Path(held_out["test_file"])
    if not path.is_file():
        if documents is None or split_params is None:
            raise SystemExit(f"{path} does not exist; run python -m src.training.pairs first")
        test = choose_test_ids(
            documents, all_eval, held_out["test_fraction"], split_params["seed"], split_params["threshold"]
        )
        locked = {
            "rule": "groups of identical or near-identical documents, drawn within each combination of sources",
            "test_fraction": held_out["test_fraction"],
            "seed": split_params["seed"],
            "threshold": split_params["threshold"],
            "documents": {name: sorted(d for d in docs if d in test) for name, docs in full.items()},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(locked, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {path}: the O9 test documents. Commit it before training.")
    locked = json.loads(path.read_text(encoding="utf-8"))
    test = {doc_id for ids in locked["documents"].values() for doc_id in ids}
    unknown = test - all_eval
    if unknown:
        raise ValueError(f"{path} lists documents that are not in the collections: {sorted(unknown)[:3]}")
    return test
