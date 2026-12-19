"""Example clauses and descriptive numbers for the legal reading of CUAD categories (plan step A2.3).

    python -m src.eval.category_examples --doc runs/paper2-doc-fixed \
        --template-effects runs/journal-tables-v7/template_category_effects.csv \
        --out runs/category-examples \
        --latex-out ../journal/tables/results_category_examples.tex \
        --numbers-out ../journal/tables/category_examples_numbers.tex

For each category in CATEGORIES (chosen by the authors for the legal
reading: losses that remain without the question template, losses that
turn into gains, and formulaic gains; Section "Clause categories"):

- the example clause is chosen deterministically from the gold spans of
  standalone CUAD in the run: the shortest single annotated span with
  EXAMPLE_MIN..EXAMPLE_MAX characters after runs of white space are
  collapsed to one space, preferring whole sentences (capital letter or
  "(" first, full stop or semicolon last), ties by document id and offset;
  if a category has no span in that range, the longest span below
  EXAMPLE_MIN (so the example is the fullest one available);
- descriptive numbers from the gold: queries (contracts with the clause),
  median gold length per query (characters, overlaps merged), median
  relative position of the first gold character in the contract, and
  median share of the content words of the question's "Details" part that
  occur in the gold text (lower case, 5-letter prefixes as a crude stem,
  STOPWORDS removed);
- effects from the template ablation (``template_category_effects.csv``
  of ``src.eval.journal_tables``, R_unique at B = 2500, Holm over
  categories): per first stage with variant A, R_unique of the first stage,
  after reranking with the original question and with "Details" only;
  and, over the ten settings (fixed windows and A x five first stages),
  the number of settings with a significant loss or gain.

Writes examples.csv and numbers.csv to ``--out``, the LaTeX table to
``--latex-out`` and the \\res macros (prefix ``cex-``) to ``--numbers-out``.
Run files are only read. The legal reading itself is in the article text
and in docs/a2/tumacenja.md, to be confirmed by the legal expert (A4).

``--expert-flags annotations/a2/example_flags.csv`` (category, doc_id,
mark, note_en) marks examples the legal expert found disputed or
incomplete: the example stays the one the rule chose (nothing is replaced
by hand), gets a letter in the table and the note under it. Each flag must
name the example the rule chose, otherwise the run stops.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
from pathlib import Path

DATASET = "cuad"
EXAMPLE_MIN = 80
EXAMPLE_MAX = 300
CHUNKING = "struct_a"
PREFIX_LEN = 5

# Order of the categories in the table and the text.
CATEGORIES = [
    "Price Restrictions",
    "Most Favored Nation",
    "Change Of Control",
    "Minimum Commitment",
    "Rofr/Rofo/Rofn",
    "Covenant Not To Sue",
    "Governing Law",
    "Agreement Date",
]
GROUPS = {
    "Price Restrictions": "Loss with either wording",
    "Most Favored Nation": "Loss with either wording",
    "Change Of Control": "Loss with either wording",
    "Minimum Commitment": "Loss turns into gain",
    "Rofr/Rofo/Rofn": "Loss turns into gain",
    "Covenant Not To Sue": "Loss turns into gain",
    "Governing Law": "Formulaic gain",
    "Agreement Date": "Formulaic gain",
}
RETRIEVERS = {"bm25": "bm25", "dense_generic": "mpnet", "dense_legalbert": "legalbert",
              "hybrid_generic": "hybmpnet", "hybrid_legalbert": "hyblegalbert"}
STOPWORDS = set("""
a an and any are as at be been being but by can could do does each either for from has have if in into is it its
may might must no not of on or other such than that the their them then there these they this those to under
upon was were what when where whether which while who will with would shall should whose also only per same
contract agreement party parties clause provision provisions details specified specify specifies
""".split())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def category(query_id: str) -> str:
    return query_id.split("__", 1)[1]


def details(question: str) -> str:
    return question.split("Details:", 1)[1].strip() if "Details:" in question else question


def stems(text: str) -> set[str]:
    words = re.findall(r"[a-z]+", text.lower())
    return {w[:PREFIX_LEN] for w in words if len(w) >= 3 and w not in STOPWORDS}


def word_share(question: str, gold_text: str) -> float | None:
    q = stems(details(question))
    return len(q & stems(gold_text)) / len(q) if q else None


def merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def is_sentence(text: str) -> bool:
    return bool(text) and (text[0].isupper() or text[0] == "(") and text[-1] in ".;"


def choose_example(spans: list[dict]) -> dict | None:
    """``spans``: dicts with doc_id, start, end and text (white space collapsed). Shortest
    text in range (whole sentences first), ties by doc and offset; without one in range, the longest below EXAMPLE_MIN."""
    in_range = [s for s in spans if EXAMPLE_MIN <= len(s["text"]) <= EXAMPLE_MAX]
    in_range = [s for s in in_range if is_sentence(s["text"])] or in_range
    if in_range:
        return min(in_range, key=lambda s: (len(s["text"]), s["doc_id"], s["start"]))
    short = [s for s in spans if 0 < len(s["text"]) < EXAMPLE_MIN]
    if short:
        return min(short, key=lambda s: (-len(s["text"]), s["doc_id"], s["start"]))
    return None


def describe(queries: list[dict], texts: dict[str, str]) -> dict:
    """Descriptive numbers and the example for one category; ``queries`` are gold records."""
    lengths, positions, shares, spans = [], [], [], []
    for q in queries:
        text = texts[q["doc_id"]]
        merged = merge([tuple(s) for s in q["spans"]])
        lengths.append(sum(e - s for s, e in merged))
        positions.append(merged[0][0] / max(len(text), 1))
        share = word_share(q["question"], " ".join(text[s:e] for s, e in merged))
        if share is not None:
            shares.append(share)
        spans += [{"doc_id": q["doc_id"], "start": s, "end": e, "text": " ".join(text[s:e].split())}
                  for s, e in q["spans"]]
    ex = choose_example(spans)
    if ex is not None:
        ex = {**ex, "position": ex["start"] / max(len(texts[ex["doc_id"]]), 1)}
    return {
        "queries": len(queries),
        "span_len": statistics.median(lengths),
        "position": statistics.median(positions),
        "word_share": statistics.median(shares) if shares else float("nan"),
        "example": ex,
    }


# --- formatting ---------------------------------------------------------------

def signed(v: float) -> str:
    s = f"{v:+.3f}"
    return s.replace("-", "$-$")


def plain(v: float) -> str:
    return f"{v:.3f}"


def pct(v: float) -> str:
    return f"{100 * v:.0f}\\%"


def integer(v: float) -> str:
    return f"{int(round(v)):,}".replace(",", "{,}")


_TEX_ESCAPES = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(text: str) -> str:
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    out = "".join(_TEX_ESCAPES.get(ch, ch) for ch in text)
    out = re.sub(r"-(?=-)", "-{}", out)  # no en or em dash ligatures
    # Straight double quotes alternate as opening and closing quotes.
    parts = out.split('"')
    out = parts[0] + "".join(("``" if i % 2 == 0 else "''") + p for i, p in enumerate(parts[1:]))
    return out.replace("[", "{[}").replace("]", "{]}")


def contract_name(doc_id: str) -> str:
    """Company part of a CUAD contract id, e.g. 'ADAMSGOLFINC_03_21_2005-EX-...' -> 'ADAMSGOLFINC'."""
    return doc_id.split("_", 1)[0].split(" - ")[0].strip()


def effect_numbers(effects: list[dict], cat: str) -> dict:
    """Per first stage with A: R_unique first stage, after reranking (orig, details); counts over 10 settings."""
    rows = [r for r in effects if r["category"] == cat and r["metric"] == "recall_unique"]
    out: dict = {"retrievers": {}}
    for comp in ("orig", "details"):
        rs = [r for r in rows if r["comparison"] == comp]
        sig = [r for r in rs if r["significant"] == "True"]
        out[f"{comp}-n"] = len(rs)
        out[f"{comp}-nsigneg"] = sum(float(r["mean_diff"]) < 0 for r in sig)
        out[f"{comp}-nsigpos"] = sum(float(r["mean_diff"]) > 0 for r in sig)
        out[f"{comp}-mean"] = statistics.mean(float(r["mean_diff"]) for r in rs) if rs else float("nan")
        for r in rs:
            if r["chunking"] != CHUNKING:
                continue
            d = out["retrievers"].setdefault(RETRIEVERS[r["retriever"]], {})
            d["first"] = float(r["baseline_mean"])
            d[comp] = float(r["variant_mean"])
            d[f"{comp}-diff"] = float(r["mean_diff"])
    return out


def numbers_for(cat: str, desc: dict, eff: dict) -> list[tuple[str, str, str]]:
    s = slug(cat)
    rows = [
        (f"cex-{s}-queries", str(desc["queries"]), f"{cat}: CUAD queries (contracts with the clause)"),
        (f"cex-{s}-spanlen", integer(desc["span_len"]), f"{cat}: median gold length per query, characters"),
        (f"cex-{s}-pos", pct(desc["position"]), f"{cat}: median relative position of the first gold character"),
        (f"cex-{s}-wordshare", pct(desc["word_share"]),
         f"{cat}: median share of Details content words (5-letter prefixes) found in the gold text"),
    ]
    for comp in ("orig", "details"):
        for k in ("nsigneg", "nsigpos", "n"):
            rows.append((f"cex-{s}-{comp}-{k}", str(eff[f"{comp}-{k}"]),
                         f"{cat}: settings (fixed and A x 5 first stages) with reranking ({comp}) {k}"))
    rerank_vals = []
    for r, d in eff["retrievers"].items():
        rows.append((f"cex-{s}-a-{r}-first", plain(d["first"]), f"{cat}: R_unique B=2500, A, {r}, first stage"))
        for comp in ("orig", "details"):
            if comp in d:
                rows.append((f"cex-{s}-a-{r}-{comp}", plain(d[comp]),
                             f"{cat}: R_unique B=2500, A, {r}, reranked ({comp})"))
                rows.append((f"cex-{s}-a-{r}-{comp}-diff", signed(d[f"{comp}-diff"]),
                             f"{cat}: reranking effect, A, {r} ({comp})"))
        rerank_vals.append(d.get("orig"))
    firsts = [d["first"] for d in eff["retrievers"].values()]
    if firsts:
        rows.append((f"cex-{s}-a-first-min", plain(min(firsts)), f"{cat}: smallest first-stage R_unique, A"))
        rows.append((f"cex-{s}-a-first-max", plain(max(firsts)), f"{cat}: largest first-stage R_unique, A"))
    vals = [v for v in rerank_vals if v is not None]
    if vals:
        rows.append((f"cex-{s}-a-orig-min", plain(min(vals)), f"{cat}: smallest R_unique after reranking (orig), A"))
        rows.append((f"cex-{s}-a-orig-max", plain(max(vals)), f"{cat}: largest R_unique after reranking (orig), A"))
    for comp in ("details",):
        vals = [d[comp] for d in eff["retrievers"].values() if comp in d]
        if vals:
            rows.append((f"cex-{s}-a-{comp}-min", plain(min(vals)), f"{cat}: smallest R_unique after reranking ({comp}), A"))
            rows.append((f"cex-{s}-a-{comp}-max", plain(max(vals)), f"{cat}: largest R_unique after reranking ({comp}), A"))
    ex = desc["example"]
    if ex is not None:
        rows.append((f"cex-{s}-ex-len", str(len(ex["text"])), f"{cat}: length of the example span (white space collapsed)"))
        rows.append((f"cex-{s}-ex-pos", pct(ex["position"]), f"{cat}: relative position of the example span"))
    return rows


def numbers_tex(rows: list[tuple[str, str, str]]) -> str:
    lines = ["% Generated by python -m src.eval.category_examples; do not edit.", "\\makeatletter"]
    lines += [f"\\@namedef{{res@{k}}}{{{v}}}" for k, v, _ in rows]
    lines.append("\\makeatother")
    return "\n".join(lines) + "\n"


def read_flags(path: Path, records: list[dict]) -> dict[str, dict]:
    """category -> flag; every flag must name the rule-chosen example of its category."""
    with open(path, newline="", encoding="utf-8") as f:
        flags = {r["category"]: r for r in csv.DictReader(f)}
    chosen = {r["category"]: (r["example"] or {}).get("doc_id") for r in records}
    for cat, fl in flags.items():
        if cat not in chosen:
            raise SystemExit(f"category_examples: flag for unknown category {cat!r}")
        if fl["doc_id"] != chosen[cat]:
            raise SystemExit(f"category_examples: flag for {cat!r} names {fl['doc_id']!r}, "
                             f"but the rule chose {chosen[cat]!r}")
    return flags


def latex_table(records: list[dict], flags: dict[str, dict] | None = None) -> str:
    flags = flags or {}
    letters = {cat: chr(ord("a") + i) for i, cat in enumerate(c for c in CATEGORIES if c in flags)}
    lines = [
        "% Generated by python -m src.eval.category_examples; do not edit.",
        "\\begin{tabular}{@{}p{0.2\\linewidth}rrp{0.56\\linewidth}@{}}",
        "\\toprule",
        "Category & Orig. & Details & Example gold span (contract) \\\\",
        "\\midrule",
    ]
    group = None
    for rec in records:
        if rec["group"] != group:
            if group is not None:
                lines.append("\\addlinespace")
            lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{rec['group']}}}}} \\\\")
            group = rec["group"]
        ex = rec["example"]
        text = f"``{tex_escape(ex['text'])}'' ({tex_escape(contract_name(ex['doc_id']))})" if ex else "--"
        if rec["category"] in letters:
            text += f"\\textsuperscript{{{letters[rec['category']]}}}"
        lines.append(f"{tex_escape(rec['category'])} & {signed(rec['orig'])} & {signed(rec['details'])} & "
                     f"\\raggedright {text} \\tabularnewline")
    lines.append("\\bottomrule")
    for cat, letter in letters.items():
        lines.append(f"\\multicolumn{{4}}{{@{{}}p{{\\linewidth}}@{{}}}}{{\\textsuperscript{{{letter}}}"
                     f"{tex_escape(flags[cat]['note_en'])}}} \\\\")
    lines += ["\\end{tabular}"]
    return "\n".join(lines) + "\n"


def read_gold(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [r for r in map(json.loads, f) if r["dataset"] == DATASET]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--doc", type=Path, default=Path("runs/paper2-doc-fixed"))
    parser.add_argument("--template-effects", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/category-examples"))
    parser.add_argument("--latex-out", type=Path)
    parser.add_argument("--numbers-out", type=Path)
    parser.add_argument("--expert-flags", type=Path, help="examples the legal expert found disputed or incomplete")
    parser.add_argument("--log", type=Path, default=Path("runs/category-examples.log"))
    args = parser.parse_args(argv)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log, "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    started = time.time()
    log(f"category_examples: start {time.strftime('%Y-%m-%d %H:%M:%S')}, run {args.doc}, "
        f"effects {args.template_effects}, span {EXAMPLE_MIN}-{EXAMPLE_MAX} chars")
    from src.data.cuad_loader import load_cuad

    documents, _ = load_cuad()
    texts = {d: doc.text for d, doc in documents.items()}
    gold = read_gold(args.doc / "gold.jsonl")
    log(f"category_examples: {len(gold)} CUAD queries, {len(texts)} contracts")
    with open(args.template_effects, encoding="utf-8") as f:
        effects = list(csv.DictReader(f))

    records, all_numbers = [], []
    for i, cat in enumerate(CATEGORIES, 1):
        queries = [q for q in gold if category(q["query_id"]) == cat]
        if not queries:
            raise SystemExit(f"category_examples: no queries for {cat!r}")
        desc = describe(queries, texts)
        eff = effect_numbers(effects, cat)
        if not eff["retrievers"]:
            raise SystemExit(f"category_examples: no template effects for {cat!r}")
        all_numbers += numbers_for(cat, desc, eff)
        records.append({"category": cat, "group": GROUPS[cat], "orig": eff["orig-mean"],
                        "details": eff["details-mean"], **desc})
        ex = desc["example"]
        log(f"category_examples: {i}/{len(CATEGORIES)} {cat}: {desc['queries']} queries, "
            f"median len {desc['span_len']:.0f}, pos {desc['position']:.2f}, words {desc['word_share']:.2f}; "
            f"example {ex['doc_id'] if ex else None} [{ex['start'] if ex else ''}:{ex['end'] if ex else ''}] "
            f"{ex['text'][:80] if ex else ''!r}")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "examples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "group", "queries", "median_span_len", "median_position", "median_word_share",
                    "orig_mean", "details_mean", "doc_id", "start", "end", "position", "text"])
        for r in records:
            ex = r["example"] or {}
            w.writerow([r["category"], r["group"], r["queries"], r["span_len"], f"{r['position']:.4f}",
                        f"{r['word_share']:.4f}", f"{r['orig']:.4f}", f"{r['details']:.4f}", ex.get("doc_id"),
                        ex.get("start"), ex.get("end"), f"{ex.get('position', 0):.4f}", ex.get("text")])
    with open(args.out / "numbers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["key", "value", "description"])
        w.writerows(all_numbers)
    if args.latex_out:
        flags = read_flags(args.expert_flags, records) if args.expert_flags else None
        if flags:
            marks = ", ".join(f"{c}: {f['mark']}" for c, f in flags.items())
            log(f"category_examples: expert flags {marks}")
        args.latex_out.write_text(latex_table(records, flags), encoding="utf-8")
        log(f"category_examples: wrote {args.latex_out}")
    if args.numbers_out:
        args.numbers_out.write_text(numbers_tex(all_numbers), encoding="utf-8")
        log(f"category_examples: wrote {args.numbers_out} ({len(all_numbers)} values)")
    log(f"category_examples: done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
