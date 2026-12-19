"""Usability rating of retrieved passages by a legal expert (plan step A4, sub-steps 3-5).

    python -m src.annotation.usability sample --design annotations/a4/design.json --out annotations/a4
    python -m src.annotation.usability package --out annotations/a4 --zip ../A4_ocena_upotrebljivosti.zip
    python -m src.annotation.usability analyze RATINGS.xlsx --key annotations/a4/kljuc.csv --out-dir runs/a4-usability

``sample`` draws the queries, reads the top k passages of every system from
the logged runs and writes two things. For the expert: a booklet with the
question and, per query, the sets of passages (``odlomci.html``), a table
for the ratings (``ocene.csv``) and the instructions (``UPUTSTVO.html``).
For the team only: the key (``kljuc.csv``), which says which system each set
comes from and carries R_unique and P_unique of exactly the passages shown.
``package`` turns the expert's files into PDF and .xlsx and zips them; the
key never goes into the zip.

Design (``design.json``): per dataset the run, the retrieval scope, the
number of queries and the systems (name, chunking, retriever, rerank; a
system may name its own run). Queries are drawn from a pool file (the A1
sample, one typed gold span per query), optionally only from the documents
of a split file, with equal allocation over strata (CUAD category for
standalone CUAD, source for LegalBench-RAG) and a fixed seed.

Blinding: a set carries a number, not a system name, and the numbers are a
random permutation within each query. Systems that return the same passages
in the same order for a query are shown once; the rating then counts for
each of them (column ``systems`` of the key).

Scale (plan A4.4): 1 = not enough for a conclusion, 2 = partly, 3 = enough
for a legal conclusion, with a short comment on what is missing.

Analysis, fixed before any rating is returned (plan A4.5):

- per dataset and over both: mean rating and the share of ratings 3 and 1
  per system;
- paired differences in the mean rating between the systems of a dataset
  (later system of the design minus earlier one), with a sign-flip test over
  documents and Holm over the pairs of a dataset; over both datasets as a
  further family when the systems carry the same names in each;
- Spearman's rho between the rating and R_unique of the passages shown, over
  all (query, system) pairs, per dataset and over both; the same within each
  system, for P_unique, and for the differences between two systems on the
  same query (rating difference against R_unique difference).

Intervals are percentile intervals from a bootstrap over documents (all
ratings of a document are drawn together). Run files are only read.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np

from src.annotation import span_types as st

K = 5
DEFAULT_SEED = 2027
DEFAULT_OUT = Path("annotations/a4")
DEFAULT_DESIGN = DEFAULT_OUT / "design.json"
DEFAULT_ZIP = Path("../A4_ocena_upotrebljivosti.zip")
ZIP_FOLDER = "A4_ocena_upotrebljivosti"
KEY_FILE, RATINGS_FILE, BOOKLET_FILE, GUIDE_FILE, SETTINGS_FILE = "kljuc.csv", "ocene.csv", "odlomci.html", "UPUTSTVO.html", "settings.json"
SCALE = {1: "nedovoljno za zaključak", 2: "delimično", 3: "dovoljno za pravni zaključak"}
SCOPES = ("corpus", "document")
ALL = "all"
TEMPLATE_MARK = "Details:"  # the templated CUAD questions carry the actual question after this word

KEY_FIELDS = ["rating_id", "query_no", "set_no", "dataset", "scope", "source", "category", "query_id", "doc_id",
              "span_id", "systems", "n_systems", "n_passages", "n_other_doc", "shown_chars", "r_unique", "p_unique",
              "passages"]
RATING_FIELDS = ["rating_id", "upit", "skup", "pitanje", "ocena", "komentar"]

DEFAULT_N_BOOT = 10_000
DEFAULT_N_PERM = 100_000
ALPHA = 0.05
# Time estimate in the instructions: careful reading at 200 words a minute (about 1,200 characters),
# a passage repeated in a later set of the same query read once, plus the time to decide and write a rating.
READ_CHARS_PER_MIN = 1200
MINUTES_PER_RATING = 0.75


# --- design -------------------------------------------------------------------


def read_design(path: Path) -> dict:
    design = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = design_problems(design)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return design


def design_problems(design: dict) -> list[str]:
    problems = []
    if not isinstance(design.get("datasets"), dict) or not design["datasets"]:
        return ["no datasets"]
    if not design.get("pool"):
        problems.append("no pool file")
    for dataset, spec in design["datasets"].items():
        if spec.get("scope") not in SCOPES:
            problems.append(f"{dataset}: scope must be one of {SCOPES}")
        if int(spec.get("n_queries", 0)) <= 0:
            problems.append(f"{dataset}: n_queries must be positive")
        systems = spec.get("systems") or []
        names = [s.get("name") for s in systems]
        if len(systems) < 2:
            problems.append(f"{dataset}: at least two systems are needed")
        if len(set(names)) != len(names) or not all(names):
            problems.append(f"{dataset}: system names must be given and distinct")
        for s in systems:
            missing = [f for f in ("chunking", "retriever", "rerank") if f not in s]
            if missing:
                problems.append(f"{dataset}/{s.get('name')}: missing {', '.join(missing)}")
            if not (s.get("run") or spec.get("run")):
                problems.append(f"{dataset}/{s.get('name')}: no run")
    return problems


# --- queries ------------------------------------------------------------------


def stratum(row: dict) -> str:
    """CUAD category for standalone CUAD, the source otherwise (as in the A1 sample)."""
    return row.get("category") or row["source"]


def pool_queries(rows: Sequence[dict], dataset: str, documents: set[str] | None = None) -> list[dict]:
    """One row per query of the dataset, in a fixed order; optionally only the given documents."""
    seen, out = set(), []
    for row in sorted(rows, key=lambda r: (r["query_id"], r.get("span_id", ""))):
        if row["dataset"] != dataset or row["query_id"] in seen:
            continue
        if documents is not None and row["doc_id"] not in documents:
            continue
        seen.add(row["query_id"])
        out.append(row)
    return out


def equal_allocation(capacity: dict[str, int], n: int, rng: np.random.Generator) -> dict[str, int]:
    """n split as evenly as the capacities allow; what does not divide goes to strata drawn at random."""
    if n > sum(capacity.values()):
        raise ValueError(f"{n} queries wanted, the pool has {sum(capacity.values())}")
    alloc = {k: 0 for k in sorted(capacity)}
    remaining = n
    while remaining:
        open_keys = [k for k in alloc if alloc[k] < capacity[k]]
        if remaining >= len(open_keys):
            for k in open_keys:
                alloc[k] += 1
            remaining -= len(open_keys)
        else:
            for i in rng.choice(len(open_keys), size=remaining, replace=False):
                alloc[open_keys[int(i)]] += 1
            remaining = 0
    return alloc


def draw_queries(pool: Sequence[dict], n: int, rng: np.random.Generator) -> list[dict]:
    """Stratified draw without replacement; the result is in random order."""
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for row in pool:
        by_stratum[stratum(row)].append(row)
    alloc = equal_allocation({k: len(v) for k, v in by_stratum.items()}, n, rng)
    drawn = []
    for key in sorted(by_stratum):
        rows = by_stratum[key]
        drawn += [rows[int(i)] for i in rng.choice(len(rows), size=alloc[key], replace=False)]
    return [drawn[int(i)] for i in rng.permutation(len(drawn))]


# --- passages -----------------------------------------------------------------


def system_run(spec: dict, system: dict) -> Path:
    return Path(system.get("run") or spec["run"])


def top_passages(spec: dict, dataset: str, query_ids: set[str], k: int, log: Callable = print) -> dict:
    """{system name: {query_id: [Candidate, ...]}} from the logged runs, top k after the system's ranking."""
    from src.eval import runlog

    out = {}
    wanted = {(dataset, q) for q in query_ids}
    for system in spec["systems"]:
        path = runlog.candidates_path(system_run(spec, system), dataset, system["chunking"], system["retriever"])
        ranked = {q.query_id: runlog.ranking(q, bool(system["rerank"]))[:k] for q in st.iter_query_logs(path, wanted)}
        missing = sorted(query_ids - set(ranked))
        if missing:
            raise ValueError(f"{path}: {len(missing)} sampled queries are not in the log, e.g. {missing[0]}")
        out[system["name"]] = ranked
        log(f"usability: {dataset}/{system['name']}: top {k} of {len(ranked)} queries from {path}")
    return out


def gold_queries(spec: dict, dataset: str, query_ids: set[str]) -> dict:
    """Gold of the sampled queries; every run a system reads must agree on question, document and spans."""
    from src.eval import runlog

    reference, source = {}, None
    for run in dict.fromkeys(system_run(spec, s) for s in spec["systems"]):
        gold = runlog.read_gold(run / runlog.GOLD_FILE)
        found = {q: gold[(dataset, q)] for q in query_ids if (dataset, q) in gold}
        if len(found) != len(query_ids):
            raise ValueError(f"{run}: {len(query_ids) - len(found)} sampled queries are not in its gold file")
        if source is None:
            reference, source = found, run
            continue
        for q, query in found.items():
            ref = reference[q]
            same = (query.question, query.doc_id, [(g.start_char, g.end_char) for g in query.gold_spans]) == \
                   (ref.question, ref.doc_id, [(g.start_char, g.end_char) for g in ref.gold_spans])
            if not same:
                raise ValueError(f"gold of {q} differs between {source} and {run}")
    return reference


def shown_sets(passages: dict[str, list], rng: np.random.Generator) -> list[tuple[list[str], list]]:
    """Systems with the same passages in the same order form one set; sets come in random order.

    Returns [(system names, candidates)], the position in the list being the set number - 1."""
    groups: dict[tuple, list[str]] = {}
    for name, ranked in passages.items():
        groups.setdefault(tuple((c.doc_id, c.start, c.end) for c in ranked), []).append(name)
    sets = [(names, passages[names[0]]) for names in groups.values()]
    return [sets[int(i)] for i in rng.permutation(len(sets))]


def build(design: dict, pool_rows: Sequence[dict], texts: dict[tuple[str, str], str], documents: dict | None = None,
          loaders: tuple[Callable, Callable] = (top_passages, gold_queries), log: Callable = print) -> tuple[list[dict], list[dict]]:
    """Key rows (one per set shown) and query blocks for the booklet.

    A block: {query_no, dataset, scope, question, doc_id,
              sets: [{set_no, rating_id, passages: [{doc_id, start, end, text}]}]}."""
    from src.eval import runlog
    from src.eval.metrics import merge_intervals, total_length, unique_precision_recall

    read_passages, read_gold = loaders
    rng = np.random.default_rng(int(design.get("seed", DEFAULT_SEED)))
    k = int(design.get("k", K))
    key, blocks, query_no = [], [], 0
    for dataset, spec in design["datasets"].items():
        allowed = set(documents[dataset]) if documents is not None else None
        pool = pool_queries(pool_rows, dataset, allowed)
        drawn = draw_queries(pool, int(spec["n_queries"]), rng)
        log(f"usability: {dataset}: {len(drawn)} of {len(pool)} pooled queries drawn"
            + (f" (documents of the split file only: {len(allowed)})" if allowed is not None else ""))
        ids = {r["query_id"] for r in drawn}
        ranked = read_passages(spec, dataset, ids, k, log)
        gold = read_gold(spec, dataset, ids)
        for row in drawn:
            query_no += 1
            query = gold[row["query_id"]]
            sets = shown_sets({name: ranked[name][row["query_id"]] for name in ranked}, rng)
            block = {"query_no": query_no, "dataset": dataset, "scope": spec["scope"], "question": query.question,
                     "doc_id": query.doc_id, "sets": []}
            for set_no, (names, candidates) in enumerate(sets, 1):
                rating_id = f"u{query_no:03d}-s{set_no}"
                precision, recall = unique_precision_recall(runlog.as_chunks(candidates), query.gold_spans, query.doc_id)
                merged = defaultdict(list)
                for c in candidates:
                    merged[c.doc_id].append((c.start, c.end))
                shown = sum(total_length(merge_intervals(v)) for v in merged.values())
                key.append({
                    "rating_id": rating_id, "query_no": query_no, "set_no": set_no, "dataset": dataset,
                    "scope": spec["scope"], "source": row["source"], "category": row.get("category", ""),
                    "query_id": row["query_id"], "doc_id": query.doc_id, "span_id": row.get("span_id", ""),
                    "systems": ";".join(names), "n_systems": len(names), "n_passages": len(candidates),
                    "n_other_doc": sum(c.doc_id != query.doc_id for c in candidates), "shown_chars": shown,
                    "r_unique": round(recall, 6), "p_unique": round(precision, 6),
                    "passages": json.dumps([[c.doc_id, c.start, c.end] for c in candidates], ensure_ascii=False),
                })
                block["sets"].append({"set_no": set_no, "rating_id": rating_id, "passages": [
                    {"doc_id": c.doc_id, "start": c.start, "end": c.end,
                     "text": texts[(dataset, c.doc_id)][c.start:c.end]} for c in candidates]})
            blocks.append(block)
    return key, blocks


def rating_rows(blocks: Sequence[dict]) -> list[dict]:
    """The table the expert fills in: no system names, no metric values."""
    return [{"rating_id": s["rating_id"], "upit": b["query_no"], "skup": s["set_no"], "pitanje": b["question"],
             "ocena": "", "komentar": ""} for b in blocks for s in b["sets"]]


# --- what the expert reads -----------------------------------------------------


def display_name(doc_id: str) -> str:
    """Document name without folder and extension."""
    name = doc_id.rsplit("/", 1)[-1]
    return name[:-4] if name.lower().endswith(".txt") else name


CSS = """
@page { margin: 2cm; }
body, h1, h2, h3, p, td, th, li { font-family: 'Noto Serif', 'Liberation Serif', serif; }
body { font-size: 10.5pt; line-height: 1.3; }
h1 { font-size: 16pt; margin: 0 0 6pt 0; }
h2 { font-size: 13pt; margin: 0 0 4pt 0; }
h2.new { page-break-before: always; }
h3 { font-size: 11pt; margin: 12pt 0 3pt 0; }
p { margin: 0 0 6pt 0; }
p.q { font-weight: bold; }
p.doc { font-size: 9.5pt; }
p.src { font-size: 9pt; color: #555555; margin: 7pt 0 1pt 0; }
p.other { font-size: 9pt; color: #9a1b1b; font-weight: bold; margin: 7pt 0 1pt 0; }
p.pas { margin: 0 0 6pt 0; border-left: 2pt solid #999999; padding-left: 6pt; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; }
td, th { border: 0.5pt solid #777777; padding: 3pt 6pt; vertical-align: top; text-align: left; font-size: 10pt; }
"""

PART_TITLE = {
    "corpus": "pretraga cele zbirke dokumenata",
    "document": "pretraga jednog dokumenta",
}
PART_NOTE = {
    "corpus": "Pitanje imenuje dokument, a sistem pretražuje celu zbirku. Odlomak iz drugog dokumenta je označen crveno.",
    "document": "Sistem pretražuje samo dokument naveden ispod pitanja.",
}


def page(title: str, body: str) -> str:
    return (f"<!DOCTYPE html>\n<html lang=\"sr\"><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title>\n"
            f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n")


def passage_html(text: str) -> str:
    lines = [html.escape(line.strip()) for line in text.strip().splitlines() if line.strip()]
    return "<br>".join(lines) or "&nbsp;"


def parts(blocks: Sequence[dict]) -> list[tuple[str, list[dict]]]:
    """Consecutive blocks of the same dataset: [(scope, blocks)]; a dataset has one scope."""
    out: list[tuple[str, list[dict]]] = []
    last = None
    for b in blocks:
        if out and last == b["dataset"]:
            out[-1][1].append(b)
        else:
            out.append((b["scope"], [b]))
        last = b["dataset"]
    return out


def part_advice(scope: str, items: Sequence[dict]) -> str:
    """What the expert should know about the questions of one part."""
    advice = []
    if scope == "corpus":
        advice.append("Takav odlomak ne pomaže da se odgovori na pitanje o traženom dokumentu.")
    if all(TEMPLATE_MARK in b["question"] for b in items):
        advice.append("Pitanja ovog dela imaju isti oblik; odgovara se na ono što piše posle reči „Details:“.")
    return " ".join(advice)


def repeats(block: dict) -> dict[tuple[int, int], tuple[int, int]]:
    """{(set_no, passage number): (earlier set_no, passage number)} for passages already shown for this query."""
    first: dict[tuple, tuple[int, int]] = {}
    out = {}
    for s in block["sets"]:
        for n, p in enumerate(s["passages"], 1):
            where = (p["doc_id"], p.get("start"), p.get("end"), p["text"])
            if where in first and first[where][0] != s["set_no"]:
                out[(s["set_no"], n)] = first[where]
            else:
                first.setdefault(where, (s["set_no"], n))
    return out


def booklet_html(blocks: Sequence[dict]) -> str:
    body = ["<h1>Ocena upotrebljivosti: pitanja i odlomci</h1>",
            "<p>Ocene se upisuju u <b>ocene.xlsx</b>, u red sa istim brojem upita i skupa. Uputstvo je u UPUTSTVO.pdf.</p>"]
    grouped = parts(blocks)
    for i, (scope, items) in enumerate(grouped, 1):
        first, last = items[0]["query_no"], items[-1]["query_no"]
        body.append(f"<p><b>Deo {i}: {PART_TITLE[scope]}</b> (upiti {first}–{last}). {PART_NOTE[scope]}</p>")
    for i, (scope, items) in enumerate(grouped, 1):
        for b in items:
            body.append(f"<h2 class=\"new\">Upit {b['query_no']} <span style=\"font-weight: normal\">(deo {i})</span></h2>")
            body.append(f"<p class=\"q\">{html.escape(b['question'])}</p>")
            body.append(f"<p class=\"doc\">Dokument: {html.escape(display_name(b['doc_id']))}</p>")
            repeated = repeats(b)
            for s in b["sets"]:
                body.append(f"<h3>Upit {b['query_no']}, skup {s['set_no']}</h3>")
                for n, p in enumerate(s["passages"], 1):
                    same = repeated.get((s["set_no"], n))
                    note = f" · isti tekst kao skup {same[0]}, odlomak {same[1]}" if same else ""
                    if p["doc_id"] != b["doc_id"]:
                        body.append(f"<p class=\"other\">Odlomak {n} · IZ DRUGOG DOKUMENTA: {html.escape(display_name(p['doc_id']))}{note}</p>")
                    else:
                        body.append(f"<p class=\"src\">Odlomak {n}{note}</p>")
                    body.append(f"<p class=\"pas\">{passage_html(p['text'])}</p>")
    return page("Ocena upotrebljivosti: pitanja i odlomci", "\n".join(body))


def reading_minutes(blocks: Sequence[dict]) -> float:
    chars = 0
    for b in blocks:
        repeated = repeats(b)
        chars += len(b["question"]) + sum(len(p["text"]) for s in b["sets"] for n, p in enumerate(s["passages"], 1)
                                          if (s["set_no"], n) not in repeated)
    return chars / READ_CHARS_PER_MIN + MINUTES_PER_RATING * sum(len(b["sets"]) for b in blocks)


def hours_text(minutes: float) -> str:
    """Rounded up to the half hour, as a range of one hour: '5–6 sati'."""
    low = max(1.0, np.ceil(minutes / 30) / 2)
    fmt = lambda h: (str(int(h)) if float(h).is_integer() else f"{h:.1f}".replace(".", ","))  # noqa: E731
    return f"{fmt(low)}–{fmt(low + 1)} sati"


def guide_html(blocks: Sequence[dict], k: int = K) -> str:
    n_queries, n_sets = len(blocks), sum(len(b["sets"]) for b in blocks)
    counts = sorted({len(b["sets"]) for b in blocks})
    words = {1: "jedan skup", 2: "dva skupa", 3: "tri skupa", 4: "četiri skupa", 5: "pet skupova"}
    sets_per_query = " ili ".join(words.get(c, f"{c} skupova") for c in counts) if counts else "skupovi"
    part_lines = "".join(
        f"<li><b>Deo {i}, {PART_TITLE[scope]}</b> (upiti {items[0]['query_no']}–{items[-1]['query_no']}). {PART_NOTE[scope]}"
        + (" " + part_advice(scope, items)).rstrip() + "</li>"
        for i, (scope, items) in enumerate(parts(blocks), 1))
    scale = "".join(f"<tr><td><b>{value}</b></td><td>{html.escape(label)}</td><td>{html.escape(when)}</td></tr>" for value, label, when in (
        (1, SCALE[1], "iz odlomaka se o onome što pitanje traži ne može zaključiti ništa pouzdano: odredbe nema među odlomcima ili su odlomci iz drugog dokumenta"),
        (2, SCALE[2], "odredba je delom tu, ali za zaključak nedostaje nešto bitno, npr. izuzetak, uslov, definicija pojma, ostatak rečenice ili odredba na koju se upućuje"),
        (3, SCALE[3], "odlomci sadrže ono što je pravniku potrebno da na pitanje odgovori"),
    ))
    body = f"""<h1>Ocena upotrebljivosti pronađenih odlomaka</h1>
<p>Hvala na pomoći. Sistem za pretraživanje za svako pitanje o dokumentu (ugovoru ili politici privatnosti) vrati najviše {k} odlomaka. Zanima nas da li bi pravniku ti odlomci bili dovoljni. Ne očekuje se poznavanje računarstva.</p>
<p><b>Fajlovi.</b> <b>odlomci.pdf</b>: {n_queries} pitanja i, za svako, {sets_per_query} od po najviše {k} odlomaka (ukupno {n_sets} skupova). <b>ocene.xlsx</b>: tabela u koju se upisuju ocene (otvara se u Excelu ili LibreOffice-u).</p>
<p><b>Postupak.</b> Skupovi jednog pitanja dolaze iz različitih podešavanja sistema. Koje je koje nije navedeno, a redosled skupova je slučajan. Za svaki skup pročitajte pitanje i sve odlomke, pa u ocene.xlsx, u redu sa istim brojem upita i skupa, izaberite ocenu:</p>
<table><tr><th>Ocena</th><th>Značenje</th><th>Kada</th></tr>{scale}</table>
<p>U kolonu <b>komentar</b> kratko napišite šta nedostaje (kod ocena 1 i 2, kad to možete da kažete) i sve što vam je sporno, npr. pitanje koje nije jasno.</p>
<p><b>Na šta obratiti pažnju.</b></p>
<ul>
<li>Ocenjuje se samo ono što piše u odlomcima. Ceo dokument nemate i ne treba ga tražiti.</li>
<li>Svaki skup ocenite za sebe, a ne u odnosu na druge skupove istog pitanja. Skupovi se često delom poklapaju; odlomak koji je već bio u ranijem skupu istog pitanja nosi napomenu „isti tekst kao…“.</li>
<li>Odlomci su isečeni mašinski, pa mogu da počnu ili da se završe usred rečenice.</li>
{part_lines}
<li>Molimo da radite samostalno i da ne koristite ChatGPT ni druge modele.</li>
<li>Ne menjati kolone rating_id, upit i skup i ne dodavati redove; sačuvati kao .xlsx (isti fajl).</li>
</ul>
<p><b>Procena vremena:</b> {hours_text(reading_minutes(blocks))}. Može u više navrata.</p>
<p><b>Vraćanje:</b> popunjen ocene.xlsx poslati Matiji.</p>"""
    return page("Ocena upotrebljivosti: uputstvo", body)


# --- files --------------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_pdf(source: Path, out_dir: Path, log: Callable = print) -> Path:
    """HTML to PDF with LibreOffice Writer (the tool the earlier instruction sheets were made with)."""
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if office is None:
        raise RuntimeError("LibreOffice (soffice) is not installed; cannot make the PDF")
    result = subprocess.run([office, "--headless", "--infilter=HTML (StarWriter)", "--convert-to", "pdf:writer_pdf_Export",
                             "--outdir", str(out_dir), str(source)], capture_output=True, text=True, timeout=600)
    target = out_dir / (source.stem + ".pdf")
    if result.returncode != 0 or not target.exists():
        raise RuntimeError(f"LibreOffice failed on {source}: {result.stdout.strip()} {result.stderr.strip()}")
    log(f"usability: {source} -> {target} ({target.stat().st_size} bytes)")
    return target


def git_record() -> dict:
    try:
        from src.eval.provenance import git_state

        return git_state()
    except Exception:  # provenance is a record, not a requirement
        return {}


# --- ratings ------------------------------------------------------------------


def read_ratings(path: Path, key: Sequence[dict]) -> tuple[dict[str, dict], list[str]]:
    """{rating_id: {rating, comment}} and the problems found (unknown ids, missing or invalid ratings)."""
    _, rows = st.read_table(path)
    known = {r["rating_id"] for r in key}
    ratings, problems = {}, []
    for row in rows:
        rating_id = (row.get("rating_id") or "").strip()
        if not rating_id:
            continue
        if rating_id not in known:
            problems.append(f"{rating_id}: not in the key")
            continue
        if rating_id in ratings:
            problems.append(f"{rating_id}: listed twice")
            continue
        value = (row.get("ocena") or "").strip()
        if value not in {"1", "2", "3"}:
            problems.append(f"{rating_id}: " + ("no rating" if not value else f"rating {value!r} is not 1, 2 or 3"))
            continue
        ratings[rating_id] = {"rating": int(value), "comment": (row.get("komentar") or "").strip()}
    problems += [f"{r}: not in the returned file" for r in sorted(known - set(ratings) - {p.split(":")[0] for p in problems})]
    return ratings, problems


def system_rows(key: Sequence[dict], ratings: dict[str, dict]) -> list[dict]:
    """One row per (query, system): a set shown once for several systems counts for each of them."""
    out = []
    for row in key:
        if row["rating_id"] not in ratings:
            continue
        names = row["systems"].split(";")
        for name in names:
            out.append({
                "rating_id": row["rating_id"], "dataset": row["dataset"], "source": row["source"],
                "category": row["category"], "query_id": row["query_id"], "doc_id": row["doc_id"], "system": name,
                "rating": ratings[row["rating_id"]]["rating"], "r_unique": float(row["r_unique"]),
                "p_unique": float(row["p_unique"]), "n_other_doc": int(row["n_other_doc"]),
                "shared_with": ";".join(n for n in names if n != name), "comment": ratings[row["rating_id"]]["comment"],
            })
    return out


# --- statistics -----------------------------------------------------------------


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties given their mean rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho; nan when either variable is constant or fewer than three pairs remain."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    rx, ry = average_ranks(x), average_ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / denominator) if denominator > 0 else float("nan")


def interval(values: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if not len(values):
        return float("nan"), float("nan")
    low, high = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def doc_draws(doc_ids: Sequence[str], n_boot: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Index of each row's document and, per bootstrap draw, how often each document is drawn."""
    docs = list(dict.fromkeys(doc_ids))
    index = {d: i for i, d in enumerate(docs)}
    doc_index = np.array([index[d] for d in doc_ids])
    return doc_index, rng.multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=n_boot)


def boot_spearman(x: Sequence[float], y: Sequence[float], doc_ids: Sequence[str], n_boot: int,
                  rng: np.random.Generator) -> tuple[float, float, float, int]:
    """rho, interval and the number of bootstrap draws in which rho is defined."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rho = spearman(x, y)
    if not len(x):
        return rho, float("nan"), float("nan"), 0
    doc_index, counts = doc_draws(doc_ids, n_boot, rng)
    draws = np.full(n_boot, np.nan)
    for b in range(n_boot):
        rows = np.repeat(np.arange(len(x)), counts[b][doc_index])
        draws[b] = spearman(x[rows], y[rows])
    low, high = interval(draws)
    return rho, low, high, int((~np.isnan(draws)).sum())


def mean_stats(values: Sequence[float], doc_ids: Sequence[str], n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean over rows with a percentile interval from the bootstrap over documents."""
    from src.eval.stats import DocResampler

    values = np.asarray(values, dtype=float)
    sampler = DocResampler(list(doc_ids), n_boot, 1, rng)
    low, high = interval(sampler.boot_means(sampler.doc_sums(values)))
    return float(values.mean()), low, high


def paired_test(diff: Sequence[float], doc_ids: Sequence[str], n_boot: int, n_perm: int,
                rng: np.random.Generator) -> dict:
    """Mean paired difference, bootstrap interval and sign-flip p over documents (exact for few documents)."""
    from src.eval.stats import EXACT_MAX_DOCS, DocResampler, p_values

    diff = np.asarray(diff, dtype=float)
    sampler = DocResampler(list(doc_ids), n_boot, n_perm, rng)
    sums = sampler.doc_sums(diff)
    low, high = interval(sampler.boot_means(sums))
    exact = sampler.n_docs <= EXACT_MAX_DOCS
    observed = np.array([diff.mean()])
    p = float(p_values(observed, sampler.flip_means(sums, exact)[:, None], exact)[0])
    return {"diff": float(diff.mean()), "ci_low": low, "ci_high": high, "p_value": p, "n_docs": sampler.n_docs,
            "exact": exact}


def design_order(design: dict | None) -> dict[str, list[str]]:
    """{dataset: system names in the order of the design}; the first system is the baseline of a comparison."""
    if not design:
        return {}
    return {dataset: [s["name"] for s in spec["systems"]] for dataset, spec in design.get("datasets", {}).items()}


def systems_of(rows: Sequence[dict], dataset: str, order: dict[str, list[str]] | None) -> list[str]:
    """Systems rated in the dataset (or in any, for ALL), in design order; unknown ones follow alphabetically."""
    present = {r["system"] for r in rows if dataset in (ALL, r["dataset"])}
    known = []
    for ds, names in (order or {}).items():
        if dataset in (ALL, ds):
            known += [n for n in names if n in present and n not in known]
    return known + sorted(present - set(known))


def by_system(rows: Sequence[dict], n_boot: int, rng: np.random.Generator, order: dict | None = None) -> list[dict]:
    out = []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    for dataset in datasets + [ALL]:
        scope_rows = [r for r in rows if dataset in (ALL, r["dataset"])]
        for system in systems_of(rows, dataset, order):
            sel = [r for r in scope_rows if r["system"] == system]
            if dataset == ALL and len({r["dataset"] for r in sel}) < len(datasets):
                continue  # a system that exists in one dataset only has no pooled row
            docs = [(r["dataset"], r["doc_id"]) for r in sel]
            row = {"dataset": dataset, "system": system, "n_queries": len(sel), "n_docs": len(set(docs))}
            for name, values in (("rating", [r["rating"] for r in sel]),
                                 ("share_3", [float(r["rating"] == 3) for r in sel]),
                                 ("share_1", [float(r["rating"] == 1) for r in sel]),
                                 ("r_unique", [r["r_unique"] for r in sel]),
                                 ("p_unique", [r["p_unique"] for r in sel])):
                mean, low, high = mean_stats(values, docs, n_boot, rng)
                row.update({f"mean_{name}" if name in ("rating", "r_unique", "p_unique") else name: round(mean, 4),
                            f"{name}_ci_low": round(low, 4), f"{name}_ci_high": round(high, 4)})
            out.append(row)
    return out


def comparisons(rows: Sequence[dict], n_boot: int, n_perm: int, rng: np.random.Generator,
                order: dict | None = None) -> list[dict]:
    """Paired differences (variant - baseline) between the systems of each dataset; Holm over the pairs of a
    dataset. When every dataset has the same system names, the pairs are also tested over all datasets, as
    a family of their own."""
    from src.eval.stats import holm

    out = []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    same_names = len({tuple(sorted({r["system"] for r in rows if r["dataset"] == d})) for d in datasets}) == 1
    for dataset in datasets + ([ALL] if len(datasets) > 1 and same_names else []):
        by_query: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
        for r in rows:
            if dataset in (ALL, r["dataset"]):
                by_query[(r["dataset"], r["query_id"])][r["system"]] = r
        block = []
        for a, b in combinations(systems_of(rows, dataset, order), 2):
            pairs = [(q[a], q[b]) for q in by_query.values() if a in q and b in q]
            if not pairs:
                continue
            docs = [(x["dataset"], x["doc_id"]) for x, _ in pairs]
            test = paired_test([y["rating"] - x["rating"] for x, y in pairs], docs, n_boot, n_perm, rng)
            metric = paired_test([y["r_unique"] - x["r_unique"] for x, y in pairs], docs, n_boot, 1, rng)
            block.append({
                "dataset": dataset, "baseline": a, "variant": b, "n_queries": len(pairs), "n_docs": test["n_docs"],
                "n_same_set": sum(x["rating_id"] == y["rating_id"] for x, y in pairs),
                "n_higher": sum(y["rating"] > x["rating"] for x, y in pairs),
                "n_lower": sum(y["rating"] < x["rating"] for x, y in pairs),
                "diff_rating": round(test["diff"], 4), "ci_low": round(test["ci_low"], 4),
                "ci_high": round(test["ci_high"], 4), "p_value": test["p_value"], "exact": test["exact"],
                "diff_r_unique": round(metric["diff"], 4), "r_unique_ci_low": round(metric["ci_low"], 4),
                "r_unique_ci_high": round(metric["ci_high"], 4),
            })
        for row, adjusted in zip(block, holm([r["p_value"] for r in block]) if block else []):
            row.update({"p_holm": float(adjusted), "holm_m": len(block), "significant": bool(adjusted < ALPHA)})
        out += block
    return out


def correlations(rows: Sequence[dict], n_boot: int, rng: np.random.Generator, order: dict | None = None) -> list[dict]:
    """Spearman between the rating and the metric: over all pairs, within each system, and for differences."""
    out = []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    for dataset in datasets + ([ALL] if len(datasets) > 1 else []):
        scope_rows = [r for r in rows if dataset in (ALL, r["dataset"])]
        groups: list[tuple[str, list[tuple[float, dict]]]] = [("all pairs", [(float(r["rating"]), r) for r in scope_rows])]
        for system in systems_of(rows, dataset, order):
            groups.append((f"system {system}", [(float(r["rating"]), r) for r in scope_rows if r["system"] == system]))
        by_query: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in scope_rows:
            by_query[(r["dataset"], r["query_id"])].append(r)
        for metric in ("r_unique", "p_unique"):
            for name, items in groups:
                x = [rating for rating, _ in items]
                y = [r[metric] for _, r in items]
                docs = [(r["dataset"], r["doc_id"]) for _, r in items]
                rho, low, high, valid = boot_spearman(x, y, docs, n_boot, rng)
                out.append({"dataset": dataset, "scope": name, "metric": metric, "n": len(x), "n_docs": len(set(docs)),
                            "rho": rho, "ci_low": low, "ci_high": high, "n_boot_valid": valid})
            dx, dy, docs = [], [], []
            rank = {name: i for i, name in enumerate(systems_of(rows, dataset, order))}
            for (ds, _), items in by_query.items():
                for a, b in combinations(sorted(items, key=lambda r: rank[r["system"]]), 2):
                    if a["rating_id"] == b["rating_id"]:
                        continue  # the same set shown once: both differences are zero by construction
                    dx.append(float(b["rating"] - a["rating"]))
                    dy.append(b[metric] - a[metric])
                    docs.append((ds, a["doc_id"]))
            rho, low, high, valid = boot_spearman(dx, dy, docs, n_boot, rng)
            out.append({"dataset": dataset, "scope": "differences within a query", "metric": metric, "n": len(dx),
                        "n_docs": len(set(docs)), "rho": rho, "ci_low": low, "ci_high": high, "n_boot_valid": valid})
    for row in out:
        for field in ("rho", "ci_low", "ci_high"):
            row[field] = "" if np.isnan(row[field]) else round(row[field], 4)
    return out


def by_rating(rows: Sequence[dict]) -> list[dict]:
    out = []
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    for dataset in datasets + ([ALL] if len(datasets) > 1 else []):
        for value in SCALE:
            sel = [r for r in rows if dataset in (ALL, r["dataset"]) and r["rating"] == value]
            out.append({"dataset": dataset, "rating": value, "n": len(sel),
                        "mean_r_unique": round(float(np.mean([r["r_unique"] for r in sel])), 4) if sel else "",
                        "mean_p_unique": round(float(np.mean([r["p_unique"] for r in sel])), 4) if sel else "",
                        "share_r_unique_zero": round(float(np.mean([r["r_unique"] == 0 for r in sel])), 4) if sel else ""})
    return out


# --- commands -----------------------------------------------------------------


def cmd_sample(args) -> int:
    log = st.Log(args.log)
    try:
        design = read_design(args.design)
        out = Path(args.out)
        existing = [out / f for f in (KEY_FILE, RATINGS_FILE, BOOKLET_FILE, GUIDE_FILE) if (out / f).exists()]
        if existing and not args.force:
            log(f"usability: {existing[0]} exists; the expert may already be rating these sets (use --force to redraw)")
            return 1
        pool_path = Path(design["pool"])
        _, pool_rows = st.read_table(pool_path)
        documents = None
        if design.get("documents"):
            documents = json.loads(Path(design["documents"]).read_text(encoding="utf-8"))["documents"]
        log(f"usability: design {args.design}: seed {design.get('seed', DEFAULT_SEED)}, k {design.get('k', K)}, "
            f"pool {pool_path} ({len(pool_rows)} rows)")
        texts = st.load_texts(design["datasets"])
        key, blocks = build(design, pool_rows, texts, documents, log=log)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / KEY_FILE, key, KEY_FIELDS)
        write_csv(out / RATINGS_FILE, rating_rows(blocks), RATING_FIELDS)
        (out / BOOKLET_FILE).write_text(booklet_html(blocks), encoding="utf-8")
        (out / GUIDE_FILE).write_text(guide_html(blocks, int(design.get("k", K))), encoding="utf-8")
        merged = sum(int(r["n_systems"]) > 1 for r in key)
        settings = {
            "design": design, "design_file": str(args.design), "design_sha256": st.sha256(args.design),
            "pool_sha256": st.sha256(pool_path),
            "documents_sha256": st.sha256(design["documents"]) if design.get("documents") else None,
            "n_queries": len(blocks), "n_sets": len(key), "n_sets_shared_by_systems": merged,
            "n_passages_other_document": sum(int(r["n_other_doc"]) for r in key),
            "estimated_minutes": round(reading_minutes(blocks), 1), "git": git_record(),
        }
        (out / SETTINGS_FILE).write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for dataset in design["datasets"]:
            rows = [r for r in key if r["dataset"] == dataset]
            log(f"usability: {dataset}: {len({r['query_id'] for r in rows})} queries, {len(rows)} sets, "
                f"{sum(int(r['n_systems']) > 1 for r in rows)} shared by several systems, "
                f"{sum(int(r['n_other_doc']) for r in rows)} passages from another document")
        log(f"usability: wrote {KEY_FILE} (team only), {RATINGS_FILE}, {BOOKLET_FILE}, {GUIDE_FILE}, {SETTINGS_FILE} to {out}; "
            f"estimated reading and rating time {reading_minutes(blocks):.0f} min")
        return 0
    finally:
        log.close()


def cmd_package(args) -> int:
    from src.annotation import to_xlsx

    log = st.Log(args.log)
    try:
        out, target = Path(args.out), Path(args.zip)
        if target.exists() and not args.force:
            log(f"usability: {target} exists; not overwriting (use --force)")
            return 1
        build_dir = out / "paket"
        if build_dir.exists():
            shutil.rmtree(build_dir)
        build_dir.mkdir(parents=True)
        n = to_xlsx.convert(out / RATINGS_FILE, build_dir / "ocene.xlsx", choices={"ocena": ["1", "2", "3"]}, wide=["pitanje"])
        log(f"usability: {out / RATINGS_FILE} -> {build_dir / 'ocene.xlsx'} ({n} rows)")
        files = [build_dir / "ocene.xlsx", to_pdf(out / BOOKLET_FILE, build_dir, log), to_pdf(out / GUIDE_FILE, build_dir, log)]
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(files, key=lambda p: p.name):
                z.write(f, f"{ZIP_FOLDER}/{f.name}")
        log(f"usability: wrote {target} ({target.stat().st_size} bytes): {', '.join(sorted(f.name for f in files))}; "
            f"the key {out / KEY_FILE} is not in it")
        return 0
    finally:
        log.close()


def cmd_analyze(args) -> int:
    log = st.Log(args.log)
    try:
        key = read_csv(args.key)
        ratings, problems = read_ratings(args.ratings, key)
        log(f"usability: {args.ratings}: {len(ratings)} of {len(key)} sets rated, {len(problems)} problems")
        for p in problems[:20]:
            log(f"usability: problem: {p}")
        if problems and not args.partial:
            log("usability: not analysed; fix the file or pass --partial to analyse the rated sets only")
            return 1
        rows = system_rows(key, ratings)
        settings_path = Path(args.settings) if args.settings else Path(args.key).parent / SETTINGS_FILE
        order = design_order(json.loads(settings_path.read_text(encoding="utf-8")).get("design")) if settings_path.exists() else {}
        log(f"usability: order of systems from {settings_path}: {order}" if order else
            f"usability: {settings_path} not found; systems in alphabetical order")
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(args.seed)
        tables = {
            "ratings.csv": rows,
            "by_system.csv": by_system(rows, args.n_boot, rng, order),
            "comparisons.csv": comparisons(rows, args.n_boot, args.n_perm, rng, order),
            "correlation.csv": correlations(rows, args.n_boot, rng, order),
            "by_rating.csv": by_rating(rows),
        }
        for name, table in tables.items():
            if table:
                write_csv(out / name, table, list(table[0].keys()))
            log(f"usability: wrote {out / name} ({len(table)} rows)")
        for row in tables["by_system.csv"]:
            log(f"usability: {row['dataset']}/{row['system']}: mean rating {row['mean_rating']} "
                f"[{row['rating_ci_low']}, {row['rating_ci_high']}], n = {row['n_queries']}")
        for row in tables["correlation.csv"]:
            if row["scope"] == "all pairs":
                log(f"usability: Spearman rating ~ {row['metric']} ({row['dataset']}): {row['rho']} "
                    f"[{row['ci_low']}, {row['ci_high']}], n = {row['n']}")
        settings = {"ratings": str(args.ratings), "ratings_sha256": st.sha256(args.ratings), "key": str(args.key),
                    "key_sha256": st.sha256(args.key), "n_rated": len(ratings), "n_sets": len(key),
                    "partial": bool(problems), "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed,
                    "alpha": ALPHA, "git": git_record()}
        (out / SETTINGS_FILE).write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    finally:
        log.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample", help="draw the queries and write the booklet, the rating table and the key")
    p.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--force", action="store_true", help="redraw even if the files exist")
    p.add_argument("--log", type=Path, default=Path("runs/a4-usability-sample.log"))
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("package", help="PDF and .xlsx for the expert, zipped; the key stays out")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    p.add_argument("--force", action="store_true")
    p.add_argument("--log", type=Path, default=Path("runs/a4-usability-sample.log"))
    p.set_defaults(func=cmd_package)

    p = sub.add_parser("analyze", help="mean ratings, comparisons and correlation with R_unique")
    p.add_argument("ratings", type=Path)
    p.add_argument("--key", type=Path, default=DEFAULT_OUT / KEY_FILE)
    p.add_argument("--settings", type=Path, default=None,
                   help="settings.json written by sample (default: next to the key); gives the order of the systems")
    p.add_argument("--out-dir", type=Path, default=Path("runs/a4-usability"))
    p.add_argument("--partial", action="store_true", help="analyse the rated sets even if some are missing or invalid")
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--log", type=Path, default=Path("runs/a4-usability.log"))
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
