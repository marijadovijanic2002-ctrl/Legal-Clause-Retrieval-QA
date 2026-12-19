"""A2.3: two descriptive checks the legal expert asked for (19. 12. 2026).

    python scripts/a2_expert_checks.py [--doc runs/paper2-doc-fixed] [--out runs/a2-expert-checks]

1. Agreement Date vs Effective Date: "before comparing with Effective Date,
   check how many answers coincide". For every contract with gold spans in
   both categories (standalone CUAD), the merged gold of the two queries is
   compared: identical, overlapping (share a character), or disjoint; plus
   the share of Agreement Date characters inside the Effective Date gold.
2. Covenant Not To Sue: the expert judged the table's example (a statement
   of intent) insufficient. Share of the category's gold texts (per query,
   merged spans) with an express promise not to sue or not to contest, by
   the lexical rule COVENANT_RE (descriptive, not a typology).

Exploratory and descriptive: no tests. Gold is only read. Log:
runs/a2-expert-checks.log; outputs in --out (refused if not empty).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COVENANT_RE = re.compile(
    r"covenant[s]? not to sue|not to (?:sue|bring|commence|institute|file|contest|challenge)"
    r"|(?:shall|will|may) not\b[^.;]{0,80}?\b(?:sue|bring (?:any |an )?(?:action|suit|claim)|commence|institute|contest"
    r"|challenge|oppose|dispute the (?:validity|ownership))"
    r"|(?:no|neither)[^.;]{0,40}?\b(?:shall|will)\b[^.;]{0,60}?\b(?:contest|challenge|sue)",
    re.IGNORECASE)


def merge(spans):
    out = []
    for s, e in sorted(map(tuple, spans)):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def inter(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--doc", type=Path, default=Path("runs/paper2-doc-fixed"))
    p.add_argument("--out", type=Path, default=Path("runs/a2-expert-checks"))
    p.add_argument("--log", type=Path, default=Path("runs/a2-expert-checks.log"))
    args = p.parse_args(argv)
    logf = open(args.log, "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if args.out.exists() and any(args.out.iterdir()):
        log(f"{args.out} is not empty; refusing to overwrite")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    gold = [r for r in map(json.loads, open(args.doc / "gold.jsonl", encoding="utf-8")) if r["dataset"] == "cuad"]
    by = {}
    for r in gold:
        doc, cat = r["query_id"].split("__", 1)
        by[(doc, cat)] = merge(r["spans"])
    log(f"A2 expert checks: {len(gold)} CUAD queries from {args.doc}")

    # 1. dates
    rows = []
    for (doc, cat), ag in sorted(by.items()):
        if cat != "Agreement Date" or (doc, "Effective Date") not in by:
            continue
        ef = by[(doc, "Effective Date")]
        shared = inter(ag, ef)
        rows.append({"doc_id": doc, "agreement_chars": length(ag), "effective_chars": length(ef),
                     "relation": "identical" if ag == ef else ("overlap" if shared else "disjoint"),
                     "share_of_agreement_in_effective": round(shared / length(ag), 4) if length(ag) else ""})
    n_ag = sum(1 for (_, c) in by if c == "Agreement Date")
    n_ef = sum(1 for (_, c) in by if c == "Effective Date")
    counts = {k: sum(r["relation"] == k for r in rows) for k in ("identical", "overlap", "disjoint")}
    with open(args.out / "date_overlap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"dates: Agreement Date {n_ag} contracts, Effective Date {n_ef}, both {len(rows)}: {counts} "
        f"(identical {counts['identical'] / len(rows):.3f}, any shared character "
        f"{(counts['identical'] + counts['overlap']) / len(rows):.3f})")

    # 2. covenant not to sue
    from src.data.cuad_loader import load_cuad

    documents, _ = load_cuad()
    cov = []
    for (doc, cat), iv in sorted(by.items()):
        if cat != "Covenant Not To Sue":
            continue
        text = " ".join(" ".join(documents[doc].text[s:e].split()) for s, e in iv)
        m = COVENANT_RE.search(text)
        cov.append({"doc_id": doc, "gold_chars": length(iv), "express_promise": int(bool(m)),
                    "match": m.group(0) if m else "", "text": text[:300]})
    with open(args.out / "covenant_cues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cov[0]))
        w.writeheader()
        w.writerows(cov)
    k = sum(r["express_promise"] for r in cov)
    log(f"covenant not to sue: {len(cov)} queries, express promise by COVENANT_RE in {k} ({k / len(cov):.3f})")
    summary = {"dates": {"agreement_date": n_ag, "effective_date": n_ef, "both": len(rows), **counts},
               "covenant": {"queries": len(cov), "express_promise": k}, "covenant_re": COVENANT_RE.pattern,
               "status": "EXPLORATORY (descriptive, not pre-registered)"}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
