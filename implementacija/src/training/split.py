"""Document-level train/dev/held-out split for Legal SBERT (plan step O9.1).

Documents are first grouped by content, and a group is never divided: the
462 contracts of LegalBench-RAG's CUAD part are also in standalone CUAD
under other ids, and CUAD holds near-identical versions of some contracts.
A group with any evaluation document is held out whole; the remaining groups
are divided into train and dev within each source.

``held_out.scope`` says what counts as an evaluation document:

- ``collections``: every document of LegalBench-RAG and standalone CUAD.
  Nothing of either is left for training, which then rests on ContractNLI.
- ``sample``: the corpus of one evaluation sample (gold documents and
  distractors), selected by the runner's own ``load_dataset``. Valid only
  for runs on that sample or a smaller one.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

from src.data.schema import Document

EVAL_DATASETS = ("legalbenchrag", "cuad")
SCOPES = ("collections", "sample")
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


def evaluation_doc_ids(held_out: Mapping, full: Mapping[str, Mapping[str, Document]]) -> set[str]:
    """``full``: evaluation dataset name -> all of its documents."""
    from src.eval.run_experiments import load_dataset

    scope = held_out["scope"]
    if scope not in SCOPES:
        raise ValueError(f"Unknown held_out scope '{scope}'; known: {', '.join(SCOPES)}")
    if scope == "collections":
        return {doc_id for documents in full.values() for doc_id in documents}
    subset = {key: held_out[key] for key in ("max_docs", "max_queries_per_source")}
    return {doc_id for name in full for doc_id in load_dataset(name, subset)[0]}
