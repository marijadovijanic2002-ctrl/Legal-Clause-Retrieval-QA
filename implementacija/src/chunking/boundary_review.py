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


def review_positions(original: str, detected: Sequence[int], annotated: str) -> tuple[set[int], set[int], set[int]]:
    """Detected, kept and missing boundary positions of one reviewed file."""
    clean, kept_tokens, added_tokens = read_annotations(annotated)
    if clean != original:
        raise ValueError("the text outside the tokens was changed")
    detected = set(detected)
    tokens = {_next_non_space(original, p) for p in kept_tokens}
    kept = tokens & detected
    missing = (tokens - detected) | {_next_non_space(original, p) for p in added_tokens}
    return detected, kept, missing - kept


def score_text(original: str, detected: Sequence[int], annotated: str) -> dict:
    detected, kept, missing = review_positions(original, detected, annotated)
    return {"n_detected": len(detected), "n_kept": len(kept), "n_missing": len(missing)}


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


def reviewed_documents(out_dir: Path) -> list[dict]:
    """One record per reviewed file: the index record, the clean text and the
    detected, kept and missing boundary positions."""
    out_dir = Path(out_dir)
    docs = []
    for line in (out_dir / INDEX_FILE).read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        annotated = read_reviewed(out_dir / record["file"], record["text_sha256"])
        clean, _, _ = read_annotations(annotated)
        if _clean_sha256(annotated) != record["text_sha256"]:
            raise ValueError(f"{record['file']}: the text outside the tokens was changed")
        detected, kept, missing = review_positions(clean, record["boundaries"], annotated)
        docs.append({**record, "text": clean, "detected": detected, "kept": kept, "missing": missing})
    return docs


def _ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def _totals(docs: list[dict]) -> list[dict]:
    totals: dict[str, dict] = {}
    for doc in docs:
        for key in (doc["source"], "all"):
            t = totals.setdefault(key, {"source": key, "n_docs": 0, "n_detected": 0, "n_kept": 0, "n_missing": 0})
            t["n_docs"] += 1
            t["n_detected"] += len(doc["detected"])
            t["n_kept"] += len(doc["kept"])
            t["n_missing"] += len(doc["missing"])
    return [
        {
            **t,
            "precision": _ratio(t["n_kept"], t["n_detected"]),
            "recall": _ratio(t["n_kept"], t["n_kept"] + t["n_missing"]),
        }
        for t in totals.values()
    ]


def score(out_dir: Path) -> list[dict]:
    return _totals(reviewed_documents(out_dir))


# --- tables: intervals, parser kinds, kinds of missed boundaries --------------

MISSED_KINDS: list[tuple[str, re.Pattern]] = [
    ("article_exhibit", re.compile(r"(?:ARTICLE|Article|EXHIBIT|Exhibit|SCHEDULE|Schedule|ANNEX|Annex|APPENDIX|Appendix)\b")),
    ("recital", re.compile(r"(?:WHEREAS|Whereas|NOW,? THEREFORE|Now,? [Tt]herefore)\b")),
    ("numbered", re.compile(r"(?:Section|SECTION|Sec\.)\s+\d|\d{1,3}(?:\.\d{1,3})*[.)]?\s")),
    (
        "enumerated",
        re.compile(r"\((?:[a-z]{1,2}|[ivxl]{1,6}|[A-Z]{1,2}|[IVXL]{1,6}|\d{1,2})\)|(?:[a-z]|[ivx]{1,4})\.\s|[•●▪◦\-–]\s"),
    ),
    (
        "definition",
        re.compile(
            r"[\"“”'‘][^\"“”\n]{1,100}[\"”“'’]\s*(?:\([^)]{0,60}\)\s*)?"
            r"(?:means|shall mean|has the meaning|shall have the meaning|refers|includes|shall include)\b"
        ),
    ),
    ("heading", re.compile(r"[A-Z][A-Z0-9&,'’\-]+(?:\s+[A-Z0-9&,'’\-]+)+\b")),
]


def missed_kind(text: str, pos: int) -> str:
    """Kind of a boundary the parser missed, from the text that starts there."""
    head = text[pos : pos + 200]
    for kind, pattern in MISSED_KINDS:
        if pattern.match(head):
            return kind
    return "other"


def missed_context(text: str, pos: int) -> str:
    """Where a missed boundary sits: document start, line start, after the end
    of a sentence, after a colon or semicolon, or inside a sentence."""
    i = pos - 1
    while i >= 0 and text[i] in " \t\u00a0":
        i -= 1
    if i < 0:
        return "document_start"
    if text[i] == "\n":
        return "line_start"
    if text[i] in ".!?)\"”":
        return "after_sentence"
    if text[i] in ":;":
        return "after_colon_semicolon"
    return "inside_sentence"


def parser_kinds(doc: dict) -> dict[int, str]:
    """Kind of each detected boundary, by parsing the reviewed text again (the
    index stores positions only). Raises if the parser no longer reproduces
    the exported positions."""
    document = Document(doc_id=doc["doc_id"], text=doc["text"], source=doc["source"])
    kinds = dict(boundaries(document))
    if set(kinds) != set(doc["detected"]):
        raise ValueError(f"{doc['file']}: the parser no longer gives the exported boundaries")
    return kinds


def _bootstrap(groups: list[list[dict]], n_boot: int, seed: int) -> dict[str, tuple[float, float]]:
    """Percentile 95% intervals for pooled precision and recall, resampling
    documents with replacement within each group (sub-collection)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    sums = np.zeros((n_boot, 3))
    for docs in groups:
        counts = np.array([[len(d["detected"]), len(d["kept"]), len(d["missing"])] for d in docs], dtype=float)
        idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
        sums += counts[idx].sum(axis=1)
    detected, kept, missing = sums.T
    precision = np.divide(kept, detected, out=np.zeros(n_boot), where=detected > 0)
    found = kept + missing
    recall = np.divide(kept, found, out=np.zeros(n_boot), where=found > 0)
    return {
        "precision": tuple(float(x) for x in np.percentile(precision, [2.5, 97.5])),
        "recall": tuple(float(x) for x in np.percentile(recall, [2.5, 97.5])),
    }


def score_tables(out_dir: Path, n_boot: int = 10000, seed: int = 0, log=print) -> dict[str, list[dict]]:
    """Rows for summary.csv (with document-level bootstrap intervals; the
    point estimates equal ``score``), per_document.csv, parser_kinds.csv
    (precision by the kind the parser gave) and missed_kinds.csv (missed
    boundaries by the text that starts there and where they sit)."""
    docs = reviewed_documents(out_dir)
    log(f"read {len(docs)} reviewed documents")
    by_source: dict[str, list[dict]] = {}
    for doc in docs:
        by_source.setdefault(doc["source"], []).append(doc)
    point = {r["source"]: r for r in _totals(docs)}

    summary = []
    for key in [*sorted(by_source), "all"]:
        groups = list(by_source.values()) if key == "all" else [by_source[key]]
        ci = _bootstrap(groups, n_boot, seed)
        row = dict(point[key])
        row["n_deleted"] = row["n_detected"] - row["n_kept"]
        row["precision_lo"], row["precision_hi"] = ci["precision"]
        row["recall_lo"], row["recall_hi"] = ci["recall"]
        row["n_missing_at_document_start"] = sum(
            missed_context(d["text"], p) == "document_start" for g in groups for d in g for p in d["missing"]
        )
        summary.append(row)
        log(
            f"{key:<28} precision {row['precision']:.3f} [{row['precision_lo']:.3f}, {row['precision_hi']:.3f}]  "
            f"recall {row['recall']:.3f} [{row['recall_lo']:.3f}, {row['recall_hi']:.3f}]"
        )

    per_document, kind_counts, missed_counts = [], {}, {}
    for i, doc in enumerate(docs, 1):
        n_det, n_kept, n_miss = len(doc["detected"]), len(doc["kept"]), len(doc["missing"])
        per_document.append(
            {
                "source": doc["source"],
                "doc_id": doc["doc_id"],
                "file": doc["file"],
                "n_chars": len(doc["text"]),
                "n_detected": n_det,
                "n_kept": n_kept,
                "n_deleted": n_det - n_kept,
                "n_missing": n_miss,
                "precision": _ratio(n_kept, n_det),
                "recall": _ratio(n_kept, n_kept + n_miss),
            }
        )
        for pos, kind in parser_kinds(doc).items():
            for key in (doc["source"], "all"):
                c = kind_counts.setdefault((key, kind), [0, 0])
                c[0] += 1
                c[1] += pos in doc["kept"]
        for pos in doc["missing"]:
            mk, ctx = missed_kind(doc["text"], pos), missed_context(doc["text"], pos)
            for key in (doc["source"], "all"):
                missed_counts[(key, mk, ctx)] = missed_counts.get((key, mk, ctx), 0) + 1
        log(f"[{i}/{len(docs)}] {doc['file']}: detected {n_det}, kept {n_kept}, missing {n_miss}")

    parser_rows = [
        {"source": s, "kind": k, "n_detected": d, "n_kept": kept, "n_deleted": d - kept, "precision": _ratio(kept, d)}
        for (s, k), (d, kept) in sorted(kind_counts.items())
    ]
    missing_totals = {r["source"]: r["n_missing"] for r in summary}
    missed_rows = [
        {"source": s, "kind": k, "context": c, "n_missing": n, "share_of_missing": _ratio(n, missing_totals[s])}
        for (s, k, c), n in sorted(missed_counts.items())
    ]
    return {"summary": summary, "per_document": per_document, "parser_kinds": parser_rows, "missed_kinds": missed_rows}


def write_tables(tables: dict[str, list[dict]], csv_dir: Path) -> None:
    import csv

    csv_dir = Path(csv_dir)
    csv_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with open(csv_dir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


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
    sc.add_argument("--csv-dir", type=Path, help="also write summary, per-document and kind tables here (new folder)")
    sc.add_argument("--n-boot", type=int, default=10000)
    sc.add_argument("--seed", type=int, default=0)
    sc.add_argument("--log", type=Path, help="progress log for --csv-dir")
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
        if args.csv_dir:
            if args.csv_dir.exists() and any(args.csv_dir.iterdir()):
                raise SystemExit(f"{args.csv_dir} is not empty; choose a new folder")
            log_file = open(args.log, "a", encoding="utf-8") if args.log else None

            def log(message: str) -> None:
                print(message, flush=True)
                if log_file:
                    log_file.write(message + "\n")
                    log_file.flush()

            log(f"boundary review tables: {args.out} -> {args.csv_dir} (n_boot {args.n_boot}, seed {args.seed})")
            write_tables(score_tables(args.out, args.n_boot, args.seed, log), args.csv_dir)
            log(f"wrote {args.csv_dir}")
            if log_file:
                log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
