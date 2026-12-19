"""A2: share of top-5 passages that mention lawyers, arbitration or injunctions, before and after reranking.

    python scripts/a2_lawyer_word_check.py --doc runs/paper2-doc-fixed --out runs/<root>/a2-lawyer-word-check.log

Recomputes ``runs/a2-lawyer-word-check.log`` (an ad-hoc check of 18. 12. 2026, read by
``journal_tables --lawyer-log``) from the logged candidates of the document-scope run: standalone
CUAD, fixed windows and A, BM25, MPNet and LEGAL-BERT. A passage counts when its text matches
``error_causes.LAWYER`` (attorney, counsel, lawyer, legal fees, arbitrat*, injunct*); the share is
over all top-5 passages of all queries, by first-stage rank and by rerank rank. One line per
setting, in the format of the original log. Run files are only read; --out must be new.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval import runlog  # noqa: E402
from src.eval.error_causes import LAWYER  # noqa: E402

DATASET = "cuad"
CHUNKINGS = ("naive", "struct_a")
RETRIEVERS = ("bm25", "dense_generic", "dense_legalbert")
TOP = 5


def share(logs: list[runlog.QueryLog], texts: dict[str, str], rerank: bool) -> float:
    hits = total = 0
    for lg in logs:
        for c in runlog.ranking(lg, rerank)[:TOP]:
            total += 1
            hits += LAWYER.search(texts[c.doc_id][c.start:c.end]) is not None
    return hits / total


def main(argv: list[str] | None = None) -> int:
    from src.eval.run_experiments import load_dataset

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--doc", type=Path, default=Path("runs/paper2-doc-fixed"))
    p.add_argument("--out", type=Path, required=True, help="the log to write (must not exist)")
    args = p.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose a new --out")
    run_config = runlog.read_run_config(args.doc)
    documents, _ = load_dataset(DATASET, run_config.get("subset"))
    texts = {d: doc.text for d, doc in documents.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for chunking in CHUNKINGS:
            for retriever in RETRIEVERS:
                logs = runlog.read_query_logs(runlog.candidates_path(args.doc, DATASET, chunking, retriever))
                line = (f"{DATASET} {chunking} {retriever}: share of top-5 passages with lawyer/arbitration words: "
                        f"first stage {share(logs, texts, False):.3f}, reranked {share(logs, texts, True):.3f}")
                print(line, flush=True)
                out.write(line + "\n")
                out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
