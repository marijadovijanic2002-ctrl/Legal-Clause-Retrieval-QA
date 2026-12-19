"""Manual check of definition extraction and of the preamble boundary (plan step A3.4).

    python -m src.annotation.definitions_check export --out annotations/a3/provera_definicija --zip ../A3_provera_definicija.zip
    python -m src.annotation.definitions_check score --key annotations/a3/provera_definicija --returned <folder> --out-dir runs/a3-definitions-check

``export`` takes the 20 standalone CUAD contracts of the O8.3 boundary review
(``--o83-index``; without it, or when it lists no CUAD contract, 20 CUAD
contracts drawn with ``--seed``), runs ``definitions.extract`` on each exactly
as the second A3 run does (stop-list ``configs/a3_stoplist.yaml``, preamble
rule ``definitions.preamble_end``) and writes, for a reviewer:

- ``definicije.xlsx``: one row per extracted definition (the first definition
  of each term, the one the expansion adds), with ``tacno`` (da / ne /
  delimicno) and ``napomena``;
- ``propustene.xlsx``: empty rows for definitions the extractor missed;
- ``preambula.xlsx``: one row per contract with the detected preamble end,
  ``granica_tacna`` (da / ne) and ``prava_granica_pocetak_teksta``;
- ``ugovori/NN_<name>.html``: the contract with the extracted definitions
  highlighted, the preamble shaded and its end marked, and capitalized
  quoted strings that are not extracted terms underlined (search aid only);
- ``UPUTSTVO.md`` and ``UPUTSTVO.pdf`` (pandoc to .docx, LibreOffice to PDF).

The key (``index.jsonl``: offsets of every definition, the preamble end, text
hashes) and the plain texts (``tekst/``) stay in the export folder and are not
zipped. ``score`` needs only that folder and the returned spreadsheets:
precision of the extracted definitions (``tacno = da``; ``delimicno``
reported separately and in a lenient variant), recall = correct / (correct +
missed), the share of correct preamble boundaries, per contract and overall,
with percentile bootstrap intervals over contracts (seed 0).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from src.annotation.span_types import Log, read_table

DEFAULT_OUT = Path("annotations/a3/provera_definicija")
DEFAULT_O83_INDEX = Path("annotations/o83/odgovori/o8_3_provera_granica/boundaries/index.jsonl")
DEFAULT_ZIP = Path("../A3_provera_definicija.zip")
DEFAULT_LOG = Path("runs/a3-definitions-check.log")
ZIP_FOLDER = "A3_provera_definicija"
INDEX_FILE = "index.jsonl"
N_CONTRACTS = 20
SNIPPET = 300
CONTEXT = 200
EMPTY_MISSED_ROWS = 150
DEFAULT_N_BOOT = 10_000

LABELS = ("da", "ne", "delimicno")
YES_NO = ("da", "ne")
DEF_FIELDS = ["definicija_id", "ugovor", "dokument", "pojam", "vrsta", "u_preambuli", "na_stop_listi",
              "pocetak_pojma", "kraj_pojma", "pocetak_definicije", "kraj_definicije", "tekst_definicije",
              "tacno", "napomena"]
MISSED_FIELDS = ["red", "dokument", "pojam", "pocetak_teksta_definicije", "napomena"]
PREAMBLE_FIELDS = ["ugovor", "dokument", "kraj_preambule", "tekst_pre_granice", "tekst_posle_granice",
                   "granica_tacna", "prava_granica_pocetak_teksta", "napomena"]
WIDE = ["dokument", "pojam", "tekst_definicije", "tekst_pre_granice", "tekst_posle_granice",
        "prava_granica_pocetak_teksta", "pocetak_teksta_definicije", "napomena"]

# Workload: seconds per extracted definition and per underlined quote, minutes per contract (preamble + skim).
SEC_PER_DEFINITION = 8
SEC_PER_CANDIDATE = 3
MIN_PER_CONTRACT = 2


# --- contracts ------------------------------------------------------------------


def o83_contracts(index_path: Path) -> list[dict]:
    """Standalone CUAD contracts of the O8.3 review, in its order: doc_id, file stem, text hash."""
    out = []
    with open(index_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["source"] == "cuad":
                    out.append({"doc_id": r["doc_id"], "stem": Path(r["file"]).stem, "text_sha256": r["text_sha256"]})
    return out


def file_stem(doc_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in doc_id)


def sample_contracts(doc_ids: Sequence[str], n: int, seed: int) -> list[dict]:
    chosen = sorted(random.Random(seed).sample(sorted(doc_ids), n))
    return [{"doc_id": d, "stem": file_stem(d), "text_sha256": None} for d in chosen]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- one contract -----------------------------------------------------------------


def snippet(text: str, start: int, end: int, style: str, n: int = SNIPPET) -> str:
    """The definition span, cut to ``n`` characters: the first ones, or for a
    parenthetical definition the last ones (where the term is introduced)."""
    body = " ".join(text[start:end].split())
    if len(body) <= n:
        return body
    return "…" + body[-n:] if style == "paren" else body[:n] + "…"


def definition_records(text: str, extraction, stoplist: frozenset[str], first_id: int = 1) -> list[dict]:
    """The definitions the expansion uses (first definition of each term), in document order."""
    from src.chunking.definitions import stop_key

    found = sorted(extraction.definitions.values(), key=lambda d: (d.term_start, d.term))
    return [{"id": f"D{first_id + i:03d}", "term": d.term, "style": d.style, "term_start": d.term_start,
             "term_end": d.term_end, "start": d.start, "end": d.end,
             "in_preamble": d.term_start < extraction.preamble_end, "stoplist": stop_key(d.term) in stoplist}
            for i, d in enumerate(found)]


def candidate_quotes(text: str, records: Sequence[dict]) -> list[tuple[int, int]]:
    """Capitalized quoted strings whose term is not an extracted term (a search aid for missed definitions)."""
    from src.chunking.definitions import _QUOTED, _is_term, _norm

    terms = {r["term"] for r in records}
    spans = [(r["term_start"], r["term_end"]) for r in records]
    out = []
    for m in _QUOTED.finditer(text):
        term = _norm(m.group(1))
        if not _is_term(term) or term in terms:
            continue
        if any(s < m.end() and m.start() < e for s, e in spans):
            continue
        out.append((m.start(), m.end()))
    return out


CSS = """body{font-family:Georgia,serif;margin:2em;max-width:60em}
pre{white-space:pre-wrap;font-family:'DejaVu Sans Mono',monospace;font-size:13px;line-height:1.5}
.def{background:#fff3b0}.term{background:#ffb347;font-weight:bold}.pre{color:#555;background:#eeeeee}
.def.pre{background:#e8e0a8}.cand{text-decoration:underline wavy #c00}
.lab{font-size:10px;color:#fff;background:#06c;padding:0 2px;border-radius:2px;font-family:sans-serif}
.lab.ex{background:#888}
.end{display:block;margin:6px 0;padding:4px;background:#c00;color:#fff;font-family:sans-serif;font-weight:bold}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:2px 6px;text-align:left}
"""


def render_html(number: str, doc_id: str, text: str, records: Sequence[dict], preamble: int,
                candidates: Sequence[tuple[int, int]]) -> str:
    points = {0, len(text), preamble}
    for r in records:
        points.update((r["start"], r["end"], r["term_start"], r["term_end"]))
    for s, e in candidates:
        points.update((s, e))
    points = sorted(p for p in points if 0 <= p <= len(text))
    labels: dict[int, list[dict]] = {}
    for r in records:
        labels.setdefault(r["term_start"], []).append(r)
    parts = []
    for a, b in zip(points, points[1:] + [len(text)]):
        if a == preamble:
            parts.append('<span class="end" id="preambula">▼ KRAJ PREAMBULE (kako ga je program odredio) ▼</span>')
        for r in labels.get(a, []):
            excluded = r["in_preamble"] or r["stoplist"]
            parts.append(f'<a id="{r["id"]}"></a><span class="lab{" ex" if excluded else ""}">{r["id"]}</span>')
        if b <= a:
            continue
        classes = []
        if any(r["start"] <= a and b <= r["end"] for r in records):
            classes.append("def")
        if any(r["term_start"] <= a and b <= r["term_end"] for r in records):
            classes.append("term")
        if any(s <= a and b <= e for s, e in candidates):
            classes.append("cand")
        if b <= preamble:
            classes.append("pre")
        chunk = html.escape(text[a:b])
        parts.append(f'<span class="{" ".join(classes)}">{chunk}</span>' if classes else chunk)
    rows = "".join(f'<tr><td><a href="#{r["id"]}">{r["id"]}</a></td><td>{html.escape(r["term"])}</td>'
                   f'<td>{"da" if r["in_preamble"] else ""}</td><td>{"da" if r["stoplist"] else ""}</td></tr>'
                   for r in records)
    head = (f"<h2>{number}: {html.escape(doc_id)}</h2>"
            f"<p>Definicija: {len(records)}. Podvučenih navoda: {len(candidates)}. "
            f'<a href="#preambula">Skok na kraj preambule</a>.</p>'
            '<p><span class="term">pojam</span> <span class="def">tekst definicije</span> '
            '<span class="pre">preambula (sivo)</span> <span class="cand">podvučen navod koji nije prepoznat kao '
            'definicija</span> <span class="lab">D001</span> oznaka reda u definicije.xlsx '
            '(<span class="lab ex">siva</span>: u preambuli ili na stop-listi)</p>'
            f"<details><summary>Spisak definicija</summary><table><tr><th>id</th><th>pojam</th><th>u preambuli</th>"
            f"<th>stop-lista</th></tr>{rows}</table></details><hr>")
    return (f'<!DOCTYPE html><html lang="sr"><head><meta charset="utf-8"><title>{number}</title>'
            f"<style>{CSS}</style></head><body>{head}<pre>{''.join(parts)}</pre></body></html>")


# --- workbooks and instructions --------------------------------------------------


def write_xlsx(rows: Sequence[dict], fields: Sequence[str], dst: Path, choices: dict[str, list[str]]) -> int:
    from src.annotation import to_xlsx

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / (dst.stem + ".csv")
        with open(src, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows([{k: row.get(k, "") for k in fields} for row in rows])
        return to_xlsx.convert(src, dst, choices=choices, wide=[c for c in WIDE if c in fields])


def workload_minutes(n_definitions: int, n_candidates: int, n_contracts: int) -> float:
    return (n_definitions * SEC_PER_DEFINITION + n_candidates * SEC_PER_CANDIDATE) / 60 + n_contracts * MIN_PER_CONTRACT


def hours_text(minutes: float) -> str:
    q = max(1, round(minutes / 15)) * 15
    h, m = divmod(q, 60)
    return f"oko {h} h {m} min" if h and m else (f"oko {h} h" if h else f"oko {m} min")


def guide_md(contracts: Sequence[dict], n_definitions: int, n_candidates: int) -> str:
    rows = "\n".join(f"- **{c['number']}** {c['doc_id']}: {c['n_definitions']} definicija, ≈ {c['n_chars'] // 3000 + 1} str."
                     for c in contracts)
    pages = sum(c["n_chars"] for c in contracts) // 3000
    return f"""# A3.4: ručna provera definicija i granice preambule

Program u koraku A3 pronalazi definisane pojmove u ugovoru i, kad pasus koji je sistem vratio koristi takav pojam, uz pasus dodaje njegovu definiciju. Definicije iz preambule i pojmovi sa stop-liste (Agreement, Party, Effective Date …) se ne dodaju. Ovom proverom merimo koliko je ono što program nalazi tačno (preciznost), koliko definicija propušta (odziv) i da li dobro određuje gde se preambula završava.

Ugovori su istih {len(contracts)} CUAD ugovora kao u proveri granica (O8.3), pa su vam tekstovi poznati.

## Šta je u zipu

| Fajl | Sadržaj |
| --- | --- |
| `ugovori/NN_….html` | {len(contracts)} ugovora sa obeleženim definicijama i krajem preambule; otvoriti u pregledaču (Firefox, Chrome) |
| `definicije.xlsx` | {n_definitions} definicija koje je program našao, jedna po redu |
| `propustene.xlsx` | prazni redovi za definicije koje program nije našao |
| `preambula.xlsx` | jedan red po ugovoru: gde je program stavio kraj preambule |

Ugovori (broj je i početak imena HTML fajla):

{rows}

Ukupno {n_definitions} definicija i oko {pages} strana teksta (strana = 3.000 znakova).

## Šta je definicija

Definicija je mesto na kom ugovor pojmu (obično pisanom velikim početnim slovom i pod navodnicima) daje značenje koje važi za ceo ugovor. Tipični oblici:

- `"Affiliate" means …`, `"Territory" shall mean …`, `"Products" shall have the meaning set forth in …`, `"X" refers to …`;
- pojam uveden u zagradi posle opisa: `ABC Inc., a Delaware corporation (the "Company")`, `(hereinafter "Distributor")`, `(each a "Party" and together the "Parties")`; tada je definicija opis ispred zagrade.

Nije definicija:

- tekst pod navodnicima koji pojmu ne daje značenje: naslov, citat, izraz poput `"AS IS"`, naziv dokumenta na koji se ugovor samo poziva;
- upotreba pojma koji je definisan na drugom mestu (`the Products shall be …`);
- ponovljena definicija istog pojma: program uzima samo prvu. Ako se pojam definiše ponovo kasnije, to se ne upisuje kao propušteno.

## Šta je preambula

Preambula je deo pre prvog numerisanog člana ili odeljka (`1.`, `ARTICLE I`, `Section 1`): naslov ugovora, podaci o stranama i uvodni stavovi (`WHEREAS …`, `NOW, THEREFORE … agree as follows:`). U nju spadaju i sadržaj (spisak članova sa brojevima strana) i zaglavlje `Exhibit 10.x` iz EDGAR-a. Prvi numerisani član, makar to bio član „Definitions“, više nije preambula. Ako ugovor nema numerisane članove, preambula se završava tamo gde počinje prva odredba posle uvodnog dela. Ako ugovor nema ni uvodni deo (npr. kratak aneks ili pismo), granica je tačna ako je na početku prve odredbe.

## Kako se radi

Za svaki ugovor otvorite njegov HTML i paralelno tri tabele. U HTML-u je:

- **pojam** narandžast i ispred njega plava oznaka reda (`D012`), koja je ista kao `definicija_id` u `definicije.xlsx`; siva oznaka znači da je definicija u preambuli ili na stop-listi (i nju ocenjujete);
- **tekst definicije** žut;
- **preambula** siva, a njen kraj označen crvenom trakom „KRAJ PREAMBULE“;
- **podvučeni navodi** (talasasta crvena linija): tekst pod navodnicima sa velikim početnim slovom koji program nije prepoznao kao definiciju. To je samo pomoć za traženje propuštenih definicija; većina podvučenih nisu definicije.

### 1. `definicije.xlsx`

U koloni `tacno` izaberite:

- **da**: označeni pojam je zaista definisan na tom mestu, a žuti tekst sadrži njegovo značenje (može da bude duži ili kraći za deo rečenice);
- **delimicno**: pojam jeste definisan tu, ali je izdvajanje pogrešno: pojam je pogrešno isečen (npr. `Effective` umesto `Effective Date`) ili žuti tekst ne sadrži značenje (presečen pre značenja ili obuhvata pogrešnu rečenicu);
- **ne**: nije definicija (vidi gore).

U `napomena` ukratko napišite šta nije u redu kod „delimicno“ i „ne“, i sve što vam je sporno. Kolona `tekst_definicije` prikazuje do {SNIPPET} znakova; ceo tekst je u HTML-u. Ne ocenjuje se da li je pojam trebalo staviti na stop-listu niti da li je u preambuli; to su odluke tima.

### 2. `propustene.xlsx`

Svaku definiciju koju program nije našao upišite u jedan red: `dokument` (broj ugovora sa liste, npr. `07`), `pojam` (tačno kako piše, bez navodnika), `pocetak_teksta_definicije` (prvih desetak reči definicije, kopirano iz HTML-a) i, po potrebi, `napomena`. Kako tražiti:

- odeljak „Definitions“ (ako postoji) pročitajte ceo;
- prođite podvučene navode;
- u pregledaču pretražite (Ctrl+F) `mean`, `defined` i `referred to`; definicije bez navodnika (npr. pojam u posebnom redu, pa `means`) postoje kod ugovora kojima su navodnici izgubljeni.

Ceo ugovor ne treba čitati reč po reč. Ako redova ponestane, dodajte nove ispod istim redosledom kolona.

### 3. `preambula.xlsx`

Za svaki ugovor pogledajte crvenu traku u HTML-u (link „Skok na kraj preambule“ na vrhu) i kolone `tekst_pre_granice` i `tekst_posle_granice`. U `granica_tacna` izaberite **da** ako traka stoji na početku prvog numerisanog člana (ili, bez njega, prve odredbe), inače **ne**. Razmaci i prazni redovi oko trake nisu bitni. Kod „ne“ u `prava_granica_pocetak_teksta` kopirajte iz HTML-a prvih 40–60 znakova teksta na kom preambula stvarno prestaje (npr. `1. Defined Terms. 1.1 "Affiliate" means`), tačno kako piše, da bi se mesto moglo pronaći.

## Pravila

- Radite samostalno. Ne koristite ChatGPT, Claude ni druge alate veštačke inteligencije.
- U tabelama ne menjajte kolone osim `tacno`, `granica_tacna`, `prava_granica_pocetak_teksta`, `napomena` i redova u `propustene.xlsx`; ne brišite i ne premeštajte redove. Sačuvajte kao `.xlsx`, pod istim imenom.
- Kad niste sigurni, izaberite ono što vam se čini verovatnijim i objasnite u `napomena`.

## Procena vremena

{hours_text(workload_minutes(n_definitions, n_candidates, len(contracts)))} ({n_definitions} definicija po oko {SEC_PER_DEFINITION} s, {n_candidates} podvučenih navoda po oko {SEC_PER_CANDIDATE} s, oko {MIN_PER_CONTRACT} min po ugovoru za preambulu i odeljak definicija). Može u više navrata.

## Vraćanje

Vratite tri popunjena fajla (`definicije.xlsx`, `propustene.xlsx`, `preambula.xlsx`), zajedno u jednom folderu ili zipu.
"""


def to_pdf(md: Path, out_dir: Path, log: Callable = print) -> Path:
    """Markdown -> .docx (pandoc) -> PDF (LibreOffice), as the earlier instruction sheets."""
    pandoc, office = shutil.which("pandoc"), shutil.which("soffice") or shutil.which("libreoffice")
    if pandoc is None or office is None:
        raise RuntimeError("pandoc and LibreOffice (soffice) are needed for the PDF")
    docx = out_dir / (md.stem + ".docx")
    subprocess.run([pandoc, str(md), "-o", str(docx)], check=True, capture_output=True, timeout=300)
    result = subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(docx)],
                            capture_output=True, text=True, timeout=600)
    pdf = out_dir / (md.stem + ".pdf")
    if result.returncode != 0 or not pdf.exists():
        raise RuntimeError(f"LibreOffice failed on {docx}: {result.stdout.strip()} {result.stderr.strip()}")
    docx.unlink()
    log(f"definitions_check: {md} -> {pdf} ({pdf.stat().st_size} bytes)")
    return pdf


# --- export -----------------------------------------------------------------------


def cmd_export(args) -> int:
    from src.chunking import definitions as defs
    from src.chunking import stoplist as stoplist_module
    from src.data.cuad_loader import load_cuad

    log = Log(args.log)
    try:
        out, target = Path(args.out), Path(args.zip)
        if out.exists():
            log(f"definitions_check: {out} exists; not overwriting")
            return 1
        if target.exists():
            log(f"definitions_check: {target} exists; not overwriting")
            return 1
        stop_path = Path(args.stoplist)
        stop = stoplist_module.load(stop_path)
        log(f"definitions_check: stop-list {stop_path} ({len(stop)} terms), sha256 "
            f"{hashlib.sha256(stop_path.read_bytes()).hexdigest()}")
        documents, _ = load_cuad()
        log(f"definitions_check: {len(documents)} CUAD contracts loaded")
        contracts = o83_contracts(Path(args.o83_index)) if args.o83_index and Path(args.o83_index).exists() else []
        source = f"O8.3 review ({args.o83_index})"
        if not contracts:
            contracts = sample_contracts(list(documents), args.n, args.seed)
            source = f"random sample of {args.n} CUAD contracts, seed {args.seed} (O8.3 list not found)"
        log(f"definitions_check: contracts from {source}: {len(contracts)}")

        (out / "ugovori").mkdir(parents=True)
        (out / "tekst").mkdir()
        index, def_rows, pre_rows, summary = [], [], [], []
        n_candidates, next_id = 0, 1
        for i, c in enumerate(contracts, start=1):
            number = f"{i:02d}"
            doc = documents[c["doc_id"]]
            digest = sha256(doc.text)
            if c["text_sha256"] and c["text_sha256"] != digest:
                raise RuntimeError(f"{c['doc_id']}: text differs from the O8.3 export")
            extraction = defs.extract(doc)
            records = definition_records(doc.text, extraction, stop, next_id)
            next_id += len(records)
            cands = candidate_quotes(doc.text, records)
            n_candidates += len(cands)
            end = extraction.preamble_end
            name = f"{number}_{c['stem']}"
            (out / "ugovori" / f"{name}.html").write_text(
                render_html(number, doc.doc_id, doc.text, records, end, cands), encoding="utf-8")
            (out / "tekst" / f"{name}.txt").write_text(doc.text, encoding="utf-8")
            index.append({"number": number, "doc_id": doc.doc_id, "name": name, "text_sha256": digest,
                          "n_chars": len(doc.text), "preamble_end": end, "n_candidates": len(cands),
                          "definitions": records})
            for r in records:
                def_rows.append({"definicija_id": r["id"], "ugovor": number, "dokument": doc.doc_id, "pojam": r["term"],
                                 "vrsta": r["style"], "u_preambuli": "da" if r["in_preamble"] else "ne",
                                 "na_stop_listi": "da" if r["stoplist"] else "ne", "pocetak_pojma": r["term_start"],
                                 "kraj_pojma": r["term_end"], "pocetak_definicije": r["start"],
                                 "kraj_definicije": r["end"], "tekst_definicije": snippet(doc.text, r["start"], r["end"], r["style"])})
            pre_rows.append({"ugovor": number, "dokument": doc.doc_id, "kraj_preambule": end,
                             "tekst_pre_granice": " ".join(doc.text[max(0, end - CONTEXT):end].split()),
                             "tekst_posle_granice": " ".join(doc.text[end:end + CONTEXT].split())})
            summary.append({"number": number, "doc_id": doc.doc_id, "n_definitions": len(records), "n_chars": len(doc.text)})
            log(f"definitions_check: [{i}/{len(contracts)}] {number} {doc.doc_id}: {len(doc.text)} chars, "
                f"{len(records)} definitions ({sum(r['in_preamble'] for r in records)} in preamble, "
                f"{sum(r['stoplist'] for r in records)} on stop-list), preamble end {end}, {len(cands)} underlined quotes")

        with open(out / INDEX_FILE, "w", encoding="utf-8") as f:
            for row in index:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        numbers = [c["number"] for c in summary]
        n = write_xlsx(def_rows, DEF_FIELDS, out / "definicije.xlsx", {"tacno": list(LABELS)})
        log(f"definitions_check: definicije.xlsx ({n} rows)")
        missed = [{"red": k} for k in range(1, EMPTY_MISSED_ROWS + 1)]
        write_xlsx(missed, MISSED_FIELDS, out / "propustene.xlsx", {"dokument": numbers})
        write_xlsx(pre_rows, PREAMBLE_FIELDS, out / "preambula.xlsx", {"granica_tacna": list(YES_NO)})
        n_defs = len(def_rows)
        minutes = workload_minutes(n_defs, n_candidates, len(summary))
        (out / "UPUTSTVO.md").write_text(guide_md(summary, n_defs, n_candidates), encoding="utf-8")
        pdf = to_pdf(out / "UPUTSTVO.md", out, log)
        try:
            from src.eval.provenance import git_state

            git = git_state()
        except Exception:  # provenance is a record, not a requirement
            git = {}
        info = {"contracts_source": source, "n_contracts": len(summary), "n_definitions": n_defs,
                "n_candidates": n_candidates, "workload_minutes": round(minutes, 1), "stoplist": str(stop_path),
                "stoplist_sha256": hashlib.sha256(stop_path.read_bytes()).hexdigest(), "git": git}
        (out / "export_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        log(f"definitions_check: {n_defs} definitions, {n_candidates} underlined quotes, "
            f"{sum(c['n_chars'] for c in summary)} chars; estimated {minutes:.0f} min ({hours_text(minutes)})")

        files = [pdf, out / "definicije.xlsx", out / "propustene.xlsx", out / "preambula.xlsx",
                 *sorted((out / "ugovori").glob("*.html"))]
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f"{ZIP_FOLDER}/{f.relative_to(out).as_posix()}")
        log(f"definitions_check: wrote {target} ({target.stat().st_size} bytes, {len(files)} files); "
            f"the key {out / INDEX_FILE} and tekst/ are not in it")
        return 0
    finally:
        log.close()


# --- score ------------------------------------------------------------------------


def read_key(key_dir: Path) -> list[dict]:
    with open(Path(key_dir) / INDEX_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_number(value: str, numbers: Sequence[str], names: dict[str, str]) -> str | None:
    value = (value or "").strip()
    if value.isdigit() and f"{int(value):02d}" in numbers:
        return f"{int(value):02d}"
    return names.get(value)


def read_labels(key: Sequence[dict], def_rows: Sequence[dict], missed_rows: Sequence[dict],
                pre_rows: Sequence[dict]) -> tuple[dict[str, str], list[dict], dict[str, dict], list[str]]:
    """Validated labels: {definition id: da/ne/delimicno}, missed definitions, {contract: preamble row}, problems."""
    from src.chunking.definitions import _norm

    problems: list[str] = []
    ids = {r["id"]: k["number"] for k in key for r in k["definitions"]}
    numbers = [k["number"] for k in key]
    names = {k["doc_id"]: k["number"] for k in key}
    labels: dict[str, str] = {}
    for row in def_rows:
        did = (row.get("definicija_id") or "").strip()
        if not did:
            continue
        if did not in ids:
            problems.append(f"definicije: {did} is not in the key")
        elif did in labels:
            problems.append(f"definicije: {did} listed twice")
        else:
            value = (row.get("tacno") or "").strip().lower()
            if value not in LABELS:
                problems.append(f"definicije: {did}: " + ("no label" if not value else f"label {value!r}"))
            else:
                labels[did] = value
    problems += [f"definicije: {d} missing from the returned file" for d in ids if d not in labels
                 and not any(p.startswith(f"definicije: {d}:") for p in problems)]

    terms = {k["number"]: {_norm(r["term"]).casefold() for r in k["definitions"]} for k in key}
    missed = []
    for row in missed_rows:
        term = _norm(row.get("pojam") or "").strip("\"“” ")
        if not term:
            continue
        number = normalize_number(row.get("dokument") or "", numbers, names)
        if number is None:
            problems.append(f"propustene: {term!r}: unknown dokument {row.get('dokument')!r}")
            continue
        if term.casefold() in terms[number]:
            problems.append(f"propustene: {number} {term!r} is an extracted term (not counted)")
            continue
        missed.append({"number": number, "term": term, "start_text": (row.get("pocetak_teksta_definicije") or "").strip(),
                       "note": (row.get("napomena") or "").strip()})

    preamble: dict[str, dict] = {}
    for row in pre_rows:
        number = normalize_number(row.get("ugovor") or "", numbers, names)
        if number is None:
            continue
        value = (row.get("granica_tacna") or "").strip().lower()
        if value not in YES_NO:
            problems.append(f"preambula: {number}: " + ("no answer" if not value else f"answer {value!r}"))
            continue
        preamble[number] = {"correct": value == "da", "true_text": (row.get("prava_granica_pocetak_teksta") or "").strip(),
                            "note": (row.get("napomena") or "").strip()}
    problems += [f"preambula: {n} missing" for n in numbers if n not in preamble
                 and not any(p.startswith(f"preambula: {n}:") for p in problems)]
    return labels, missed, preamble, problems


def locate(text: str, snippet_text: str) -> tuple[int | None, int]:
    """Offset of the first occurrence of ``snippet_text`` in ``text``, whitespace-insensitive; and the number of occurrences."""
    import re

    words = snippet_text.split()
    if not words:
        return None, 0
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
    found = [m.start() for m in pattern.finditer(text)]
    return (found[0] if found else None), len(found)


def ratio_interval(num: np.ndarray, den: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """sum(num) / sum(den) with a percentile bootstrap interval over contracts (rows)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    point = num.sum() / den.sum() if den.sum() else float("nan")
    if len(num) == 0:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(num), size=(n_boot, len(num)))
    d = den[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(d > 0, num[draws].sum(axis=1) / np.where(d > 0, d, 1), np.nan)
    if np.isnan(values).all():
        return point, float("nan"), float("nan")
    return point, float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def contract_rows(key: Sequence[dict], labels: dict[str, str], missed: Sequence[dict], preamble: dict[str, dict],
                  texts: dict[str, str] | None = None) -> list[dict]:
    rows = []
    for k in key:
        counts = {lab: sum(labels.get(r["id"]) == lab for r in k["definitions"]) for lab in LABELS}
        n_missed = sum(m["number"] == k["number"] for m in missed)
        row = {"ugovor": k["number"], "doc_id": k["doc_id"], "n_extracted": len(k["definitions"]),
               "n_da": counts["da"], "n_delimicno": counts["delimicno"], "n_ne": counts["ne"], "n_missed": n_missed}
        rated = sum(counts.values())
        row["precision"] = counts["da"] / rated if rated else ""
        row["precision_lenient"] = (counts["da"] + counts["delimicno"]) / rated if rated else ""
        row["recall"] = counts["da"] / (counts["da"] + n_missed) if counts["da"] + n_missed else ""
        found = counts["da"] + counts["delimicno"]
        row["recall_lenient"] = found / (found + n_missed) if found + n_missed else ""
        p = preamble.get(k["number"])
        row["preamble_detected_end"] = k["preamble_end"]
        row["preamble_correct"] = "" if p is None else int(p["correct"])
        row.update(preamble_true_end="", preamble_true_matches="", preamble_shift="", preamble_status_changes="")
        if p is not None and not p["correct"] and p["true_text"] and texts and k["number"] in texts:
            true_end, matches = locate(texts[k["number"]], p["true_text"])
            row["preamble_true_matches"] = matches
            if true_end is not None:
                row["preamble_true_end"] = true_end
                row["preamble_shift"] = true_end - k["preamble_end"]
                row["preamble_status_changes"] = sum((r["term_start"] < k["preamble_end"]) != (r["term_start"] < true_end)
                                                     for r in k["definitions"])
        rows.append(row)
    return rows


def overall_rows(key: Sequence[dict], labels: dict[str, str], missed: Sequence[dict], per_contract: Sequence[dict],
                 n_boot: int, seed: int) -> list[dict]:
    """Pooled measures with bootstrap intervals over contracts, overall and by definition subset."""
    subsets = {
        "all": lambda r: True,
        "means": lambda r: r["style"] == "means",
        "paren": lambda r: r["style"] == "paren",
        "added_by_expansion": lambda r: not r["in_preamble"] and not r["stoplist"],
        "in_preamble": lambda r: r["in_preamble"],
        "stoplist": lambda r: r["stoplist"],
    }
    out = []

    def add(measure, subset, num, den):
        value, lo, hi = ratio_interval(num, den, n_boot, seed)
        out.append({"measure": measure, "subset": subset, "value": value, "ci_low": lo, "ci_high": hi,
                    "numerator": int(np.sum(num)), "denominator": int(np.sum(den)), "n_contracts": len(num)})

    for name, keep in subsets.items():
        c = np.array([[sum(labels.get(r["id"]) == lab for r in k["definitions"] if keep(r)) for lab in LABELS] for k in key])
        rated = c.sum(axis=1)
        add("precision", name, c[:, 0], rated)
        add("precision_lenient", name, c[:, 0] + c[:, 2], rated)
        add("share_delimicno", name, c[:, 2], rated)
        if name == "all":
            m = np.array([sum(x["number"] == k["number"] for x in missed) for k in key])
            add("recall", name, c[:, 0], c[:, 0] + m)
            add("recall_lenient", name, c[:, 0] + c[:, 2], c[:, 0] + c[:, 2] + m)
    rows = [r for r in per_contract if r["preamble_correct"] != ""]
    add("preamble_correct", "all", np.array([r["preamble_correct"] for r in rows]), np.ones(len(rows)))
    return out


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = list(rows[0]) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cmd_score(args) -> int:
    log = Log(args.log)
    try:
        key_dir, returned = Path(args.key), Path(args.returned)
        key = read_key(key_dir)
        texts = {}
        for k in key:
            path = key_dir / "tekst" / f"{k['name']}.txt"
            if path.exists():
                text = path.read_text(encoding="utf-8")
                if sha256(text) != k["text_sha256"]:
                    raise RuntimeError(f"{path}: text differs from the key")
                texts[k["number"]] = text
        _, def_rows = read_table(returned / "definicije.xlsx")
        _, missed_rows = read_table(returned / "propustene.xlsx")
        _, pre_rows = read_table(returned / "preambula.xlsx")
        labels, missed, preamble, problems = read_labels(key, def_rows, missed_rows, pre_rows)
        log(f"definitions_check: {returned}: {len(labels)} definitions labelled, {len(missed)} missed, "
            f"{len(preamble)} preamble answers, {len(problems)} problems")
        for p in problems:
            log(f"definitions_check: problem: {p}")
        blocking = [p for p in problems if "not counted" not in p]
        if blocking and not args.partial:
            log("definitions_check: stopping (use --partial to score what is there)")
            return 1
        per_contract = contract_rows(key, labels, missed, preamble, texts)
        for r in per_contract:
            if r["preamble_true_matches"] != "" and r["preamble_true_matches"] != 1:
                log(f"definitions_check: warning: {r['ugovor']}: the true preamble text occurs "
                    f"{r['preamble_true_matches']} times; " + ("the first is used" if r["preamble_true_matches"] else "not located"))
        overall = overall_rows(key, labels, missed, per_contract, args.n_boot, args.seed)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "per_contract.csv", per_contract)
        write_csv(out / "overall.csv", overall)
        write_csv(out / "definitions.csv", [{**r, "number": k["number"], "doc_id": k["doc_id"], "label": labels.get(r["id"], "")}
                                            for k in key for r in k["definitions"]])
        write_csv(out / "missed.csv", list(missed) or [{"number": "", "term": "", "start_text": "", "note": ""}])
        write_csv(out / "problems.csv", [{"problem": p} for p in problems] or [{"problem": ""}])
        for r in overall:
            log(f"definitions_check: {r['measure']} [{r['subset']}] = {r['value']:.3f} "
                f"[{r['ci_low']:.3f}; {r['ci_high']:.3f}] ({r['numerator']}/{r['denominator']}, {r['n_contracts']} contracts)")
        log(f"definitions_check: wrote {out}/per_contract.csv, overall.csv, definitions.csv, missed.csv, problems.csv")
        return 0
    finally:
        log.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export", help="package for the reviewer")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    p.add_argument("--o83-index", type=Path, default=DEFAULT_O83_INDEX)
    p.add_argument("--stoplist", type=Path, default=Path("configs/a3_stoplist.yaml"))
    p.add_argument("--n", type=int, default=N_CONTRACTS, help="contracts to sample when the O8.3 list is missing")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log", type=Path, default=DEFAULT_LOG)
    p.set_defaults(func=cmd_export)
    p = sub.add_parser("score", help="precision, recall and preamble accuracy from the returned files")
    p.add_argument("--key", type=Path, default=DEFAULT_OUT)
    p.add_argument("--returned", type=Path, required=True, help="folder with the three returned .xlsx files")
    p.add_argument("--out-dir", type=Path, default=Path("runs/a3-definitions-check"))
    p.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--log", type=Path, default=DEFAULT_LOG)
    p.set_defaults(func=cmd_score)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
