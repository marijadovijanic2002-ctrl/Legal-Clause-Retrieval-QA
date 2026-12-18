"""Manual check of the structure parser's boundaries (plan step O8.3).

``export`` samples documents per sub-collection and writes each as a text
file with a token ``⟦B:kind⟧`` at every boundary the parser found. A
reviewer edits the files:

- delete the token of a wrong boundary;
- type ``⟦+⟧`` where a boundary is missing (before the first character of
  the clause it starts);
- change nothing else.

``score`` then reports boundary precision (detected boundaries kept) and
recall (kept / (kept + missing)), per sub-collection and overall. It checks
that the text without tokens is unchanged, and it needs neither the data
nor the parser: the detected boundaries are stored in ``index.jsonl``.

    python -m src.chunking.boundary_review export --out annotations/boundaries --per-source 20
    python -m src.chunking.boundary_review score --out annotations/boundaries
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path

from src.chunking.structure import parse
from src.data.schema import Document

TOKEN = re.compile(r"⟦([^⟧]*)⟧")
INDEX_FILE = "index.jsonl"
INSTRUCTIONS = """Each file is a document with a token ⟦B:kind⟧ at every clause boundary the
parser found (kind: article, section, numbered, enumerated, definition, ...).

- Delete the token of a wrong boundary.
- Type ⟦+⟧ where a boundary is missing, before the first character of the
  clause it starts.
- Change nothing else: the check fails if the text outside the tokens changed.
"""


def boundaries(document: Document) -> list[tuple[int, str]]:
    """Unit starts except the document start, with the unit kind."""
    return [(u.start, u.kind) for u in parse(document)[1:]]


def annotate(text: str, marks: Sequence[tuple[int, str]]) -> str:
    out, last = [], 0
    for pos, kind in sorted(marks):
        out.append(text[last:pos])
        out.append(f"⟦B:{kind}⟧")
        last = pos
    out.append(text[last:])
    return "".join(out)


def _next_non_space(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def read_annotations(annotated: str) -> tuple[str, list[int], list[int]]:
    """Clean text, positions of remaining ⟦B⟧ tokens and of ⟦+⟧ tokens."""
    clean, kept, added, last, offset = [], [], [], 0, 0
    for m in TOKEN.finditer(annotated):
        clean.append(annotated[last : m.start()])
        offset += m.start() - last
        (kept if m.group(1).startswith("B") else added).append(offset)
        last = m.end()
    clean.append(annotated[last:])
    return "".join(clean), kept, added


def score_text(original: str, detected: Sequence[int], annotated: str) -> dict:
    clean, kept_tokens, added_tokens = read_annotations(annotated)
    if clean != original:
        raise ValueError("the text outside the tokens was changed")
    detected = set(detected)
    tokens = {_next_non_space(original, p) for p in kept_tokens}
    kept = tokens & detected
    missing = (tokens - detected) | {_next_non_space(original, p) for p in added_tokens}
    return {"n_detected": len(detected), "n_kept": len(kept), "n_missing": len(missing - kept)}


def _safe_name(doc_id: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", doc_id)[:120] + ".txt"


def export(documents: dict[str, Document], out_dir: Path, per_source: int = 20, seed: int = 0) -> int:
    out_dir = Path(out_dir)
    if (out_dir / INDEX_FILE).exists():
        raise SystemExit(f"{out_dir} already holds a review; choose another --out")
    by_source: dict[str, list[str]] = {}
    for doc_id, doc in sorted(documents.items()):
        by_source.setdefault(doc.source, []).append(doc_id)
    rng = random.Random(seed)
    records = []
    for source, doc_ids in sorted(by_source.items()):
        for doc_id in sorted(rng.sample(doc_ids, min(per_source, len(doc_ids)))):
            doc = documents[doc_id]
            marks = boundaries(doc)
            path = Path(source) / _safe_name(doc_id)
            (out_dir / path).parent.mkdir(parents=True, exist_ok=True)
            (out_dir / path).write_text(annotate(doc.text, marks), encoding="utf-8", newline="")
            records.append(
                {
                    "source": source,
                    "doc_id": doc_id,
                    "file": path.as_posix(),
                    "boundaries": [p for p, _ in marks],
                    "text_sha256": hashlib.sha256(doc.text.encode("utf-8")).hexdigest(),
                }
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / INDEX_FILE).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (out_dir / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS, encoding="utf-8")
    return len(records)


def _clean_sha256(annotated: str) -> str:
    return hashlib.sha256(read_annotations(annotated)[0].encode("utf-8")).hexdigest()


def read_reviewed(path: Path, text_sha256: str) -> str:
    """A reviewed file as saved; tolerates what editors add: CRLF line ends
    (read_text turns them into LF), a byte order mark and a final newline."""
    annotated = path.read_text(encoding="utf-8")
    candidates = [annotated, annotated.removeprefix("﻿")]
    candidates += [c[:-1] for c in candidates if c.endswith("\n")]
    return next((c for c in candidates if _clean_sha256(c) == text_sha256), annotated)


def score(out_dir: Path) -> list[dict]:
    out_dir = Path(out_dir)
    totals: dict[str, dict] = {}
    for line in (out_dir / INDEX_FILE).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        annotated = read_reviewed(out_dir / record["file"], record["text_sha256"])
        clean, _, _ = read_annotations(annotated)
        if _clean_sha256(annotated) != record["text_sha256"]:
            raise ValueError(f"{record['file']}: the text outside the tokens was changed")
        result = score_text(clean, record["boundaries"], annotated)
        for key in (record["source"], "all"):
            t = totals.setdefault(key, {"source": key, "n_docs": 0, "n_detected": 0, "n_kept": 0, "n_missing": 0})
            t["n_docs"] += 1
            for field in ("n_detected", "n_kept", "n_missing"):
                t[field] += result[field]
    rows = []
    for t in totals.values():
        found = t["n_kept"] + t["n_missing"]
        rows.append(
            {
                **t,
                "precision": t["n_kept"] / t["n_detected"] if t["n_detected"] else 0.0,
                "recall": t["n_kept"] / found if found else 0.0,
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--per-source", type=int, default=20)
    ex.add_argument("--seed", type=int, default=0)
    ex.add_argument("--datasets", nargs="+", default=["legalbenchrag", "cuad"])
    sc = sub.add_parser("score")
    sc.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "export":
        from src.eval.run_experiments import load_dataset

        documents: dict[str, Document] = {}
        for dataset in args.datasets:
            docs, _ = load_dataset(dataset, None)
            documents.update(docs)
        n = export(documents, args.out, args.per_source, args.seed)
        print(f"Exported {n} documents to {args.out}; see {args.out / 'INSTRUCTIONS.txt'}")
    else:
        for row in score(args.out):
            print(
                f"{row['source']:<28} docs {row['n_docs']:>3}  detected {row['n_detected']:>5}  "
                f"precision {row['precision']:.3f}  recall {row['recall']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
