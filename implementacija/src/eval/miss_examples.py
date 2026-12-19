"""Examples of missed qualifications for the legal discussion (plan step A7.1).

    python -m src.eval.miss_examples --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \
        --out runs/a7-miss-examples --latex-out ../journal/tables/discussion_misses.tex

Each dataset is read from its main scope (LegalBench-RAG: corpus, CUAD:
document). A *qualification* is found in a gold span with simple lexical
cues (QUALIFIER_CUES: "except", "provided that", "subject to", "shall
mean", "Section 4.2", ...); it runs from the cue to the end of its sentence
or semicolon-delimited part, inside the span. This is a heuristic selection
for illustration, not the span typology of A1.

A configuration (splitter, retriever, rerank) *misses the qualification* of
a query when, in its ranked list cut to the budget B (``cut_to_budget``,
default 2500 characters), the rest of the same gold span is found (at least
RULE_MIN_SHARE of it, and at least RULE_MIN_CHARS characters) while not a
single character of the qualification is: the rule is retrieved, its
exception or condition is not. Only fixed windows and variant A are
compared, each with and without the MS MARCO reranker, for all retrievers.

Writes to ``--out``:

- candidates.csv: every (query, span, qualification) that at least one
  configuration misses this way, with document, character offset and
  position in the document, CUAD category, the counts of configurations
  that find the rule and that miss the qualification, which of them, and
  a short excerpt;
- selected.csv: the examples chosen for the article, one per SLOTS entry
  (first matching candidate by a fixed order, ties broken with a fixed
  seed, one example per document).

With ``--latex-out`` the selected examples are also written as a LaTeX
table. The excerpts and positions come from the run; the column "possible
consequence" is the authors' reading of the kind of qualification
(SLOTS), to be confirmed by the legal expert (A4). Run files are only read.

Expert check (A7.2)::

    python -m src.eval.miss_examples --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed \
        --reuse-from runs/a7-miss-examples --out runs/a7-miss-examples-expert \
        --expert annotations/a7/posledice_en.csv --expert-xlsx annotations/a7/odgovori/A7_posledice.xlsx \
        --latex-out runs/a7-miss-examples-expert/discussion_misses.tex

``--expert`` reads the legal expert's verdict on each consequence (row
``rb`` = position in the selected list; ``verdict`` correct / partly
correct) and the English translation of the correction and comment;
``--expert-xlsx`` checks that the Serbian text of that file is the text of
the returned spreadsheet and that its rows are the selected examples. The
table then shows the verdict, and for a partly correct consequence the
expert's correction in place of the authors' reading. ``--reuse-from``
selects from the candidates.csv of an earlier run and checks that the
selection is the same as its selected.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.eval import runlog
from src.eval.metrics import cut_to_budget, intersection_length, merge_intervals, total_length

MAIN_SCOPE = {"legalbenchrag": "corpus", "cuad": "document"}
CHUNKINGS = ("naive", "struct_a")
BUDGET = 2500
RULE_MIN_SHARE = 0.5
RULE_MIN_CHARS = 100
QUALIFIER_MIN_CHARS = 30
EXCERPT_CHARS = 170

QUALIFIER_CUES = {
    "exception": r"\bexcept\b|\bexcluding\b|\bother than\b|\bnotwithstanding\b|\bshall not (?:apply|include)\b",
    "proviso": r"\bprovided,? (?:however,? )?that\b|\bprovided,? however\b|\bunless\b",
    "condition": r"\bsubject to\b|\bconditioned (?:up)?on\b|\bconditions? precedent\b|\bconditions? to\b",
    "definition": r"\bshall mean\b|\bmeans\b|\bshall have the meaning\b|\bas defined in\b",
    "cross_reference": r"\b(?:Section|Article|Clause|Exhibit|Schedule|Paragraph)\s+\d",
}
_CUE_RE = re.compile("|".join(f"(?P<{name}>{rx})" for name, rx in QUALIFIER_CUES.items()), re.IGNORECASE)
# End of the qualification: a semicolon, or a full stop that is not inside a
# number ("Section 2.1") or an abbreviation followed by lower case.
_END_RE = re.compile(r";|\.(?!\d)(?=\s+[A-Z(\"]|\s*$)")

RETRIEVER_NAMES = {"bm25": "BM25", "dense_generic": "MPNet", "dense_legalbert": "LEGAL-BERT",
                   "hybrid_generic": "BM25+MPNet", "hybrid_legalbert": "BM25+LEGAL-BERT"}
CHUNKING_NAMES = {"naive": "fixed", "struct_a": "A"}
# Order in which a configuration is named in the table when several miss.
CONFIG_ORDER = [(c, r, rr) for c in CHUNKINGS for rr in (True, False) for r in RETRIEVER_NAMES]


@dataclass(frozen=True)
class Slot:
    label: str  # kind of qualification, as printed in the table
    kinds: tuple[str, ...]  # qualification cue kinds (QUALIFIER_CUES)
    dataset: str | None = None
    category: str | None = None  # regex on the CUAD category, or LegalBench-RAG source
    text: str | None = None  # regex the qualification text must match
    consequence: str = ""


SLOTS = [
    Slot("Exception for affiliates (anti-assignment)", ("exception", "proviso"), "cuad", r"^Anti-Assignment$",
         r"(?i)(other than|to) (an |its |any of its )?affiliat",
         "Assignment is read as barred, or as needing consent, in every case, although a transfer to an "
         "affiliate may be permitted; an intra-group restructuring may be wrongly treated as a breach."),
    Slot("Carve-out from a limitation of liability", ("exception", "proviso"), "cuad", r"^Cap On Liability$",
         r"(?i)gross negligence|wil+ful misconduct|fraud|death|personal injury",
         "The limitation is read as covering every claim, although claims for gross negligence or wilful "
         "misconduct may fall outside it; the exposure of the liable party may be understated."),
    Slot("Condition precedent", ("condition", "proviso"), "legalbenchrag", r"legalbenchrag_maud",
         r"(?i)as a condition to|condition precedent",
         "The right to terminate is read as unconditional, although it may take effect only once the fee is "
         "paid; a termination without payment may be ineffective or itself a breach."),
    Slot("Definition narrowed by a carve-out", ("proviso", "exception", "definition"), "legalbenchrag",
         r"legalbenchrag_maud", r"(?i)Material Adverse Effect.{0,40}shall not include",
         "``Material Adverse Effect'' is read in its wide sense, although general changes (e.g.\\ in law or the "
         "economy) may be excluded; whether the buyer may refuse to close may be misjudged."),
    Slot("Termination on notice", ("proviso", "exception"), "cuad",
         r"^(Renewal Term|Notice Period To Terminate Renewal|Expiration Date)$", r"(?i)days.{0,30}notice|notice.{0,30}days",
         "The contract is read as running or renewing without an exit, although a party may end it on notice; "
         "the notice period is not seen, so the date by which notice must be given may be missed."),
    Slot("Cross-reference to another provision", ("cross_reference",), "cuad",
         r"^(Change Of Control|Termination For Convenience|Notice Period To Terminate Renewal)$", None,
         "The trigger is found, but the provision it points to (here payment under another section and a "
         "schedule) is not; the financial effect of the event may be misjudged."),
    Slot("Exclusion from confidential information", ("exception", "proviso"), "legalbenchrag",
         r"legalbenchrag_contractnli", r"(?i)not be deemed Confidential|shall not include|required by (law|court)",
         "Information is treated as confidential although it may fall under an exclusion (e.g.\\ public or "
         "independently developed information); a permitted use or disclosure may be taken for a breach."),
]


def category_of(dataset: str, query_id: str, source: str) -> str:
    """CUAD clause category for standalone CUAD; otherwise the LegalBench-RAG source."""
    if dataset == "cuad" and "__" in query_id:
        return query_id.split("__", 1)[1]
    return source


def qualifications(text: str, start: int, end: int) -> list[dict]:
    """Qualifications inside the span [start, end) of ``text``: from each cue
    to the next clause end, at least QUALIFIER_MIN_CHARS long; a cue inside
    an earlier qualification is skipped."""
    out: list[dict] = []
    span = text[start:end]
    for m in _CUE_RE.finditer(span):
        q_start = start + m.start()
        if out and q_start < out[-1]["end"]:
            continue
        end_m = _END_RE.search(span, m.end())
        q_end = start + (end_m.end() if end_m else len(span))
        if q_end - q_start < QUALIFIER_MIN_CHARS:
            continue
        out.append({"kind": m.lastgroup, "cue": m.group(0), "start": q_start, "end": q_end})
    return out


def subtract(span: tuple[int, int], part: tuple[int, int]) -> list[tuple[int, int]]:
    s, e = span
    ps, pe = part
    return [iv for iv in ((s, max(s, ps)), (min(e, pe), e)) if iv[1] > iv[0]]


def misses_qualification(covered: list[tuple[int, int]], span: tuple[int, int], qual: tuple[int, int]) -> tuple[bool, bool]:
    """(rule found, qualification missed) for one configuration's covered characters."""
    rest = subtract(span, qual)
    rest_len = total_length(rest)
    found = intersection_length(rest, covered)
    rule_found = rest_len > 0 and found >= RULE_MIN_CHARS and found >= RULE_MIN_SHARE * rest_len
    return rule_found, rule_found and intersection_length([qual], covered) == 0


def budget_coverage(qlog: runlog.QueryLog, rerank: bool, budget: int) -> list[tuple[int, int]]:
    """Characters of the gold document in the configuration's list cut to the budget."""
    chunks = cut_to_budget(runlog.as_chunks(runlog.ranking(qlog, rerank)), budget)
    return merge_intervals((c.start_char, c.end_char) for c in chunks if c.doc_id == qlog.doc_id)


def config_name(chunking: str, retriever: str, rerank: bool) -> str:
    return f"{CHUNKING_NAMES.get(chunking, chunking)}/{RETRIEVER_NAMES.get(retriever, retriever)}" + ("/rerank" if rerank else "")


def scan(gold: dict, dataset: str, documents: dict, files, budget: int, log=print, n_files: int | None = None) -> list[dict]:
    """Candidates for one dataset: qualifications that at least one configuration misses.
    ``files`` is an iterable of LoggedFile, read one at a time."""
    targets: dict[str, list[dict]] = {}
    for (ds, query_id), query in gold.items():
        if ds != dataset or query.doc_id not in documents:
            continue
        text = documents[query.doc_id].text
        rows = []
        for span in merge_intervals((g.start_char, g.end_char) for g in query.gold_spans):
            for q in qualifications(text, *span):
                rows.append({"span": span, **q})
        if rows:
            targets[query_id] = rows
    log(f"miss_examples: {dataset}: {sum(map(len, targets.values()))} qualifications in {len(targets)} queries")
    found = defaultdict(set)
    missed = defaultdict(set)
    for i, logged in enumerate(files, 1):
        for rerank in logged.rerank_settings:
            name = (logged.chunking, logged.retriever, rerank)
            for qlog in logged.logs:
                rows = targets.get(qlog.query_id)
                if not rows:
                    continue
                covered = budget_coverage(qlog, rerank, budget)
                for j, row in enumerate(rows):
                    rule, miss = misses_qualification(covered, row["span"], (row["start"], row["end"]))
                    if rule:
                        found[(qlog.query_id, j)].add(name)
                    if miss:
                        missed[(qlog.query_id, j)].add(name)
        log(f"miss_examples: {dataset}: {i}/{n_files or '?'} files ({logged.chunking}, {logged.retriever})")
    out = []
    for (query_id, j), names in sorted(missed.items()):
        query = gold[(dataset, query_id)]
        row = targets[query_id][j]
        text = documents[query.doc_id].text
        ordered = [n for n in CONFIG_ORDER if n in names]
        out.append({
            "dataset": dataset, "source": query.source, "query_id": query_id,
            "category": category_of(dataset, query_id, query.source), "doc_id": query.doc_id,
            "doc_chars": len(text), "span_start": row["span"][0], "span_end": row["span"][1],
            "kind": row["kind"], "cue": row["cue"], "qual_start": row["start"], "qual_end": row["end"],
            "position_pct": round(100 * row["start"] / max(1, len(text)), 1),
            "n_rule_found": len(found[(query_id, j)]), "n_missed": len(names),
            "fixed_rerank_missed": sum(1 for c, _, r in names if c == "naive" and r),
            "a_plain_missed": sum(1 for c, _, r in names if c == "struct_a" and not r),
            "first_config": config_name(*ordered[0]),
            "configs_missed": ";".join(config_name(*n) for n in ordered),
            "excerpt": excerpt(text, row["start"], row["end"]),
        })
    log(f"miss_examples: {dataset}: {len(out)} qualifications missed by at least one configuration")
    return out


def excerpt(text: str, start: int, end: int, limit: int = EXCERPT_CHARS) -> str:
    """The qualification, whitespace collapsed, cut at a word boundary to ``limit`` characters."""
    s = " ".join(text[start:end].split())
    if len(s) <= limit:
        return s
    cut = s[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + " ..."


def matches(slot: Slot, row: dict) -> bool:
    if row["kind"] not in slot.kinds:
        return False
    if slot.dataset and row["dataset"] != slot.dataset:
        return False
    if slot.category and not re.search(slot.category, row["category"]):
        return False
    if slot.text and not re.search(slot.text, row["excerpt"]):
        return False
    return True


def select(rows: list[dict], slots=SLOTS, seed: int = 0) -> list[dict]:
    """One example per slot: missed by the most retrievers with fixed windows
    and reranking, then by the largest share of the configurations that find
    the rule; ties broken with a fixed seed; one example per document."""
    rng = random.Random(seed)
    used_docs: set[str] = set()
    chosen = []
    for slot in slots:
        pool = [r for r in rows if matches(slot, r) and r["doc_id"] not in used_docs]
        if not pool:
            continue
        keyed = [(-r["fixed_rerank_missed"], -r["n_missed"] / max(1, r["n_rule_found"]), -r["n_missed"],
                  rng.random(), i) for i, r in enumerate(pool)]
        best = pool[min(keyed)[-1]]
        used_docs.add(best["doc_id"])
        chosen.append({"slot": slot.label, "consequence": slot.consequence, **best})
    return chosen


_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                  "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_escape(s: str) -> str:
    s = "".join(_LATEX_SPECIAL.get(ch, ch) for ch in s)
    s = re.sub(r'"([^"]*)"', r"`\1'", s)  # inner quotes: the excerpt is itself quoted
    return s.replace(" ...", r" \ldots").replace("“", "``").replace("”", "''")


def dataset_label(row: dict) -> str:
    if row["dataset"] == "cuad":
        return f"CUAD, {row['category']}"
    return {"legalbenchrag_maud": "MAUD", "legalbenchrag_contractnli": "ContractNLI",
            "legalbenchrag_cuad": "LBR-CUAD", "legalbenchrag_privacy_qa": "PrivacyQA"}.get(row["source"], row["source"])


EXPERT_VERDICTS = {"correct": "yes", "partly correct": "partly"}


def read_expert(path: Path, xlsx: Path | None = None) -> dict[int, dict]:
    """rb -> expert row (posledice_en.csv). With ``xlsx`` (the returned
    spreadsheet) the Serbian verdict, correction and comment must match it."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = {int(r["rb"]): r for r in csv.DictReader(f)}
    for rb, r in rows.items():
        if r["verdict"] not in EXPERT_VERDICTS:
            raise ValueError(f"{path}: rb {rb}: unknown verdict {r['verdict']!r}")
        if (r["verdict"] == "partly correct") != bool(r["correction_en"].strip()):
            raise ValueError(f"{path}: rb {rb}: a correction is given exactly when the verdict is 'partly correct'")
    if xlsx is not None:
        from openpyxl import load_workbook

        sheet = load_workbook(xlsx, read_only=True, data_only=True).worksheets[0]
        it = sheet.iter_rows(values_only=True)
        header = [str(h) for h in next(it)]
        for values in it:
            if values[0] is None:
                continue
            src = {h: ("" if v is None else str(v).strip()) for h, v in zip(header, values)}
            rb = int(float(src["rb"]))
            mine = rows.get(rb)
            if mine is None:
                raise ValueError(f"{path}: rb {rb} of {xlsx} is missing")
            for col in ("vrsta_propusta:slot", "ugovor:ugovor", "posledica_tacna:posledica_tacna",
                        "ispravka:ispravka", "komentar:komentar"):
                a, b = col.split(":")
                if src[a] != mine[b].strip():
                    raise ValueError(f"{path}: rb {rb}: {b} differs from {xlsx} ({a})")
    return rows


def attach_expert(chosen: list[dict], expert: dict[int, dict]) -> list[dict]:
    """Expert verdict per selected example; rows must be the selected examples in order."""
    if sorted(expert) != list(range(1, len(chosen) + 1)):
        raise ValueError(f"expert rows {sorted(expert)} do not match {len(chosen)} selected examples")
    out = []
    for i, r in enumerate(chosen, 1):
        e = expert[i]
        if e["slot"] != r["slot"] or e["ugovor"] != r["doc_id"]:
            raise ValueError(f"expert row {i} ({e['slot']}, {e['ugovor']}) is not selected example "
                             f"({r['slot']}, {r['doc_id']})")
        out.append({**r, "expert_verdict": e["verdict"], "expert_correction": e["correction_en"],
                    "expert_comment": e["comment_en"]})
    return out


def latex_table_expert(rows: list[dict], budget: int) -> str:
    """As latex_table, with the expert's verdict and, where partly correct, the correction."""
    lines = [
        "% Generated by src/eval/miss_examples.py (--expert) from runs/a7-miss-examples-expert; do not edit by hand.",
        r"\begin{table}[tbp]",
        r"\caption{Examples of missed qualifications at $B = " + str(budget) + r"$: the configuration returns "
        r"most of the gold span (the rule) but not a single character of its qualification. The examples are "
        r"chosen from the logged runs by lexical cues (``except'', ``provided that'', ``subject to'', section "
        r"numbers) and illustrate kinds of misses; they are not a sample, and the kinds are not the typology "
        r"of Section~\ref{sec:res-types}. Position: offset of the qualification in the contract. Missed by: "
        r"one configuration that misses it (splitter/first stage/reranker) and the number of configurations "
        r"that miss it out of those that find the rule (fixed windows and A, five first stages, with and "
        r"without reranking). Consequence: the authors' reading of the miss, checked by a legal expert "
        r"(column Exp.: yes = correct, partly = partly correct); where it was partly correct, the expert's "
        r"correction is shown instead.}",
        r"\label{tab:disc-misses}",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}p{0.12\textwidth}p{0.29\textwidth}rp{0.11\textwidth}lp{0.27\textwidth}@{}}",
        r"\toprule",
        r"Qualification & Excerpt (collection) & Pos. & Missed by & Exp. & Possible consequence of the miss \\",
        r"\midrule",
    ]
    for r in rows:
        config = latex_escape(r["first_config"]).replace("/", r"/\allowbreak ")
        missed_by = f"{config} ({r['n_missed']} of {r['n_rule_found']})"
        verdict = EXPERT_VERDICTS[r["expert_verdict"]]
        consequence = latex_escape(r["expert_correction"]) if r["expert_correction"] else r["consequence"]
        lines.append(
            f"{latex_escape(r['slot'])} & ``{latex_escape(r['excerpt'])}'' ({latex_escape(dataset_label(r))}) & "
            f"{r['position_pct']:.0f}\\% & {missed_by} & {verdict} & {consequence} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def latex_table(rows: list[dict], budget: int) -> str:
    lines = [
        "% Generated by src/eval/miss_examples.py from runs/a7-miss-examples; do not edit by hand.",
        r"\begin{table}[tbp]",
        r"\caption{Examples of missed qualifications at $B = " + str(budget) + r"$: the configuration returns "
        r"most of the gold span (the rule) but not a single character of its qualification. The examples are "
        r"chosen from the logged runs by lexical cues (``except'', ``provided that'', ``subject to'', section "
        r"numbers) and illustrate kinds of misses; they are not a sample, and the kinds are not the typology "
        r"of Section~\ref{sec:res-types}. Position: offset of the qualification in the contract. Missed by: "
        r"one configuration that misses it (splitter/first stage/reranker) and the number of configurations "
        r"that miss it out of those that find the rule (fixed windows and A, five first stages, with and "
        r"without reranking). The last column is the authors' reading and is to be confirmed by the legal "
        r"expert (A4).}",
        r"\label{tab:disc-misses}",
        r"\centering\scriptsize",
        r"\begin{tabular}{@{}p{0.13\textwidth}p{0.31\textwidth}rp{0.11\textwidth}p{0.29\textwidth}@{}}",
        r"\toprule",
        r"Qualification & Excerpt (collection) & Pos. & Missed by & Possible consequence of the miss \\",
        r"\midrule",
    ]
    for r in rows:
        config = latex_escape(r["first_config"]).replace("/", r"/\allowbreak ")
        missed_by = f"{config} ({r['n_missed']} of {r['n_rule_found']})"
        lines.append(
            f"{latex_escape(r['slot'])} & ``{latex_escape(r['excerpt'])}'' ({latex_escape(dataset_label(r))}) & "
            f"{r['position_pct']:.0f}\\% & {missed_by} & {r['consequence']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n_missed", "n_rule_found", "fixed_rerank_missed", "a_plain_missed", "doc_chars"):
            r[k] = int(r[k])
        r["position_pct"] = float(r["position_pct"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latex-out", type=Path)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log", type=Path, default=Path("runs/a7-miss-examples.log"))
    parser.add_argument("--reuse", action="store_true", help="Select from an existing candidates.csv")
    parser.add_argument("--reuse-from", type=Path, help="Select from <dir>/candidates.csv and check <dir>/selected.csv")
    parser.add_argument("--expert", type=Path, help="expert verdicts with translations (annotations/a7/posledice_en.csv)")
    parser.add_argument("--expert-xlsx", type=Path, help="returned spreadsheet to check --expert against")
    args = parser.parse_args(argv)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log, "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    started = time.time()
    log(f"miss_examples: start {time.strftime('%Y-%m-%d %H:%M:%S')}, budget {args.budget}, seed {args.seed}")
    args.out.mkdir(parents=True, exist_ok=True)
    cand_path = args.out / "candidates.csv"
    if args.reuse_from:
        rows = read_csv(args.reuse_from / "candidates.csv")
        log(f"miss_examples: {len(rows)} candidates from {args.reuse_from}")
    elif args.reuse:
        rows = read_csv(cand_path)
    else:
        from src.eval.run_experiments import load_dataset

        runs = {"corpus": args.corpus, "document": args.doc}
        rows = []
        for dataset, scope in MAIN_SCOPE.items():
            run_dir = runs[scope]
            run_config = runlog.read_run_config(run_dir)
            gold = runlog.read_gold(run_dir / runlog.GOLD_FILE)
            documents, _ = load_dataset(dataset, run_config.get("subset"))
            config = run_config["config"]
            sub = {**config, "datasets": [dataset], "chunking": list(CHUNKINGS)}
            files = runlog.logged_files(run_dir, sub)
            rows += scan(gold, dataset, documents, files, args.budget, log, len(CHUNKINGS) * len(config["retrievers"]))
            log(f"miss_examples: {dataset} done ({time.time() - started:.0f} s)")
        write_csv(cand_path, rows)
        log(f"miss_examples: wrote {len(rows)} rows to {cand_path}")
    chosen = select(rows, seed=args.seed)
    if args.reuse_from:
        with open(args.reuse_from / "selected.csv", newline="", encoding="utf-8") as f:
            before = [(r["slot"], r["query_id"], r["qual_start"]) for r in csv.DictReader(f)]
        if before != [(r["slot"], r["query_id"], str(r["qual_start"])) for r in chosen]:
            raise SystemExit(f"selection differs from {args.reuse_from / 'selected.csv'}")
        log(f"miss_examples: selection identical to {args.reuse_from / 'selected.csv'}")
    if args.expert:
        chosen = attach_expert(chosen, read_expert(args.expert, args.expert_xlsx))
        log(f"miss_examples: expert verdicts from {args.expert}: "
            + ", ".join(f"{v} {sum(r['expert_verdict'] == v for r in chosen)}" for v in EXPERT_VERDICTS))
    write_csv(args.out / "selected.csv", chosen)
    for r in chosen:
        log(f"miss_examples: selected [{r['slot']}] {r['query_id']} at {r['position_pct']}%: {r['first_config']} "
            f"({r['n_missed']}/{r['n_rule_found']}): {r['excerpt']}")
    if args.latex_out:
        table = latex_table_expert(chosen, args.budget) if args.expert else latex_table(chosen, args.budget)
        args.latex_out.write_text(table, encoding="utf-8")
        log(f"miss_examples: wrote {args.latex_out}")
    log(f"miss_examples: done ({time.time() - started:.0f} s)")
    log_file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
