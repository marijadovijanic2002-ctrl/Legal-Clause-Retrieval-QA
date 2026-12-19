"""Defined terms and cross-references in contracts (plan step A3).

``extract(document)`` finds, with character offsets into the document text:

Definitions
    - ``"X" means ...`` and the variants the parser knows (``shall mean``,
      ``has the meaning``, ``refers to``, ``is defined`` ...), anywhere in
      the text. The definition span runs from the opening quote to the end
      of the parser unit when the match starts a unit (a definition unit
      with its enumerated items), else to the end of the sentence, never
      past the unit.
    - parentheticals that introduce terms: ``(the "X")``, ``(hereinafter
      "X")``, ``(each a "Party" and together the "Parties")``. Every quoted
      term in such a parenthetical is defined by the text before it, so the
      span runs from the start of the sentence to the closing parenthesis,
      within the unit.

    Quoted strings count as terms only when their first letter is a capital
    (defined terms are capitalized; ``"as is"`` is not one). When a term is
    defined more than once, the first definition in document order is kept.

Cross-references
    ``Section 5.2`` / ``Sections 5.2 and 5.3`` / ``§ 5.2(a)`` / ``clause
    5.2`` / ``paragraph 5.2``, ``Article IV`` / ``ARTICLE 4``, and ``Exhibit
    A`` / ``Schedule 1`` / ``Annex`` / ``Appendix`` / ``Attachment``. A
    match that starts a parser unit is that unit's own marker (a heading),
    not a reference, and is skipped. Enumeration suffixes (``(a)``) are kept
    in the text but the reference resolves to the numbered provision.

    A reference resolves to a parser unit (``structure.parse``):

    - section numbers to a ``section`` or ``numbered`` unit with the same
      number (``5.02`` equals ``5.2``); if none, ``Section 5`` falls back to
      ``Article 5``;
    - articles to an ``article`` unit with the same number (roman or arabic);
      if none, to a numbered unit with that number;
    - exhibits to an ``exhibit`` unit with the same kind word and label.

    When several units carry the same number (a table of contents lists
    "5.2" too), the one with the longest target span wins, the first on
    ties. The target span is the unit with everything below it: from its
    start to the end of the last unit before the next provision-kind unit
    of the same or a higher level (lower number), or of the document.
    Unresolved references are kept with ``target = None``.

Expansion (``expand``)
    For each retrieved passage in rank order: the passage itself, then the
    definitions of the defined terms used in it (in order of first use in
    the passage; uses inside the term's own definition span do not count),
    then the target spans of its resolved references (in order of
    occurrence). Each addition is cut to its first ``max_def_chars`` /
    ``max_ref_chars`` characters (a parenthetical definition keeps its last
    characters instead, so the parenthetical itself survives), and is
    skipped when the passages and additions already emitted cover all of its
    characters; otherwise it is emitted whole. Retrieved passages are never
    dropped or reordered. The expanded list is then cut to the budget with
    ``metrics.cut_to_budget``, exactly as the unexpanded one, so additions
    displace the lowest-ranked passages and every character, repeated or
    not, spends budget.

Preamble and stop-list (A3, second run; ``expand(..., stoplist=...,
exclude_preamble=True)``)
    The team decided (``annotations/a3/stop_lista_odluka.xlsx``) that the
    definitions of the terms on a stop-list (``configs/a3_stoplist.yaml``:
    the agreement itself, the parties, general dates) are never added, and
    that every definition located in the preamble is never added either,
    whatever its term (other names of the parties, the agreement or the
    product introduced there), because adding them pulls in the preamble,
    which is itself the gold text of some clause categories. The retrieved
    passage itself is never changed. Stop-list terms match case-insensitively,
    with whitespace normalized.

    The preamble, operationally (``preamble_end``): the text before the
    first parser unit of kind article, section, numbered, exhibit or
    definition that is not an entry of a table of contents. It includes the
    title, the parties paragraph and the recitals (WHEREAS ...). A unit is a
    table-of-contents entry when its first 200 characters contain a title
    followed by a page number (``Definitions .... 3``, ``CONFIDENTIALITY 46
    7.1 ...``): a letter or a closing bracket, whitespace or dot leaders, a
    number of at most three digits that is not a section number, and then a
    line end, the end of the unit or another marker; a number right after
    ``Article``, ``Section``, ``Exhibit``, ``Page`` and the like does not
    count. A document without such a unit (11 of 510 CUAD contracts) has
    only its first unit as preamble. A definition is in the preamble when
    its quoted term starts before ``preamble_end``. Privacy policies have no
    definitions at all.

``python -m src.chunking.definitions --dataset cuad`` writes per-document
extraction counts (and, with ``--export``, every term and reference with its
text) for review.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.chunking.naive import Chunk
from src.chunking.structure import PROVISION_KINDS, Unit, is_privacy_policy, parse
from src.data.schema import Document
from src.eval.metrics import cut_to_budget, intersection_length, merge_intervals

DEFAULT_MAX_DEF_CHARS = 1000
DEFAULT_MAX_REF_CHARS = 1000


@dataclass(frozen=True)
class Definition:
    term: str
    term_start: int  # the quoted term, without quotes
    term_end: int
    start: int  # the definition span
    end: int
    style: str  # "means" or "paren"


@dataclass(frozen=True)
class Reference:
    kind: str  # "section", "article" or "exhibit"
    label: str  # normalized: "5.2", "4", "EXHIBIT A"
    start: int  # the reference text in the document
    end: int
    target: int | None  # index of the resolved unit
    target_start: int | None
    target_end: int | None


@dataclass(frozen=True)
class Extraction:
    doc_id: str
    units: list[Unit]
    definitions: dict[str, Definition]  # term -> its first definition
    references: list[Reference]
    term_pattern: re.Pattern | None  # matches a use of any defined term
    term_of: dict[str, str]  # matched form ("Parties") -> term ("Party")
    preamble_end: int = 0  # definitions whose term starts before this offset are in the preamble

    def in_preamble(self, term: str) -> bool:
        return self.definitions[term].term_start < self.preamble_end

    def terms_in(self, start: int, end: int, text: str) -> list[str]:
        """Defined terms used in [start, end), in order of first use; a use
        inside the term's own definition span does not count."""
        if self.term_pattern is None:
            return []
        seen: list[str] = []
        for m in self.term_pattern.finditer(text, start, end):
            term = self.term_of[_norm(m.group(0))]
            d = self.definitions[term]
            if d.start <= m.start() and m.end() <= d.end:
                continue
            if term not in seen:
                seen.append(term)
        return seen

    def references_in(self, start: int, end: int) -> list[Reference]:
        return [r for r in self.references if start <= r.start and r.end <= end]


# --- definitions ----------------------------------------------------------------

_Q_OPEN, _Q_CLOSE = "\"“", "\"”"
_MEANS = re.compile(
    r"[\"“]([^\"”\n]{1,80})[\"”]\s*(?:\([^)]{0,40}\)\s*)?,?\s*"
    r"(?:means|shall mean|shall have the meaning|has the meaning|have the meaning|shall have the meanings"
    r"|refers to|shall refer to|is defined|are defined)\b"
)
_PAREN = re.compile(r"\(([^()\n]{0,200}?[\"“][^()\n]{0,200})\)")
_QUOTED = re.compile(r"[\"“]([^\"”\n]{1,80})[\"”]")
# Text allowed before the first quote inside a defining parenthetical.
_PAREN_LEAD = re.compile(
    r"\s*(?:(?:the|a|an|each|any|all|such|collectively|together|individually|jointly|severally|hereinafter"
    r"|herein|hereafter|referred|to|as|in|this|agreement|singly|respectively|being|also|known|called"
    r"|and|or|with|its|their|successors|assigns|affiliates|subsidiaries)[\s,;:]*)*",
    re.IGNORECASE,
)
# What may precede a definition at the start of its unit: nothing, or a marker ("1.1", "(a)", "Section 1.1").
_MARKER_ONLY = re.compile(
    r"(?:(?:Section|SECTION|§)\s*)?"
    r"(?:\d{1,2}(?:\.\d{1,3}){0,3}[.)]?|[A-Za-z][.)]|[ivxIVX]{1,4}[.)]|\([a-zA-Z0-9]{1,4}\))?\s*"
)
_SENTENCE_START = re.compile(r"(?:[.;!?][\"”')\]]*\s+(?=[A-Z\"“])|\n[ \t]*\n\s*)")
_SENTENCE_END = re.compile(r"[.!?][\"”')\]]*(?=\s+[A-Z\"“(\d]|\s*\Z)")


def _norm(term: str) -> str:
    return " ".join(term.split())


def _stripped(m: re.Match, group: int) -> tuple[int, int]:
    """Offsets of a match group without surrounding whitespace."""
    value = m.group(group)
    start = m.start(group) + len(value) - len(value.lstrip())
    return start, m.start(group) + len(value.rstrip())


def _is_term(term: str) -> bool:
    term = term.strip()
    letters = [c for c in term if c.isalpha()]
    return len(term) >= 2 and bool(letters) and letters[0].isupper() and len(term.split()) <= 8


def _unit_at(units: Sequence[Unit], starts: Sequence[int], pos: int) -> Unit | None:
    i = bisect.bisect_right(starts, pos) - 1
    return units[i] if i >= 0 else None


def _sentence_start(text: str, lo: int, pos: int) -> int:
    start = lo
    for m in _SENTENCE_START.finditer(text, lo, pos):
        start = m.end()
    return start


def _sentence_end(text: str, pos: int, hi: int) -> int:
    m = _SENTENCE_END.search(text, pos, hi)
    return m.end() if m else hi


def find_definitions(text: str, units: Sequence[Unit]) -> list[Definition]:
    """All definitions in document order (a term may appear more than once)."""
    starts = [u.start for u in units]
    out: list[Definition] = []
    for m in _MEANS.finditer(text):
        term = _norm(m.group(1))
        if not _is_term(term):
            continue
        unit = _unit_at(units, starts, m.start())
        lo, hi = (unit.start, unit.end) if unit else (0, len(text))
        at_unit_start = unit is not None and _MARKER_ONLY.fullmatch(text, unit.start, m.start()) is not None
        end = hi if at_unit_start else _sentence_end(text, m.end(), hi)
        out.append(Definition(term, *_stripped(m, 1), m.start(), end, "means"))
    for m in _PAREN.finditer(text):
        inner_start = m.start(1)
        first_quote = min(i for i in (text.find(q, inner_start, m.end(1)) for q in _Q_OPEN) if i >= 0)
        if _PAREN_LEAD.fullmatch(text, inner_start, first_quote) is None:
            continue
        unit = _unit_at(units, starts, m.start())
        lo = unit.start if unit else 0
        start = _sentence_start(text, lo, m.start())
        for q in _QUOTED.finditer(text, inner_start, m.end(1)):
            term = _norm(q.group(1))
            if _is_term(term):
                out.append(Definition(term, *_stripped(q, 1), start, m.end(), "paren"))
    out.sort(key=lambda d: (d.term_start, d.term))
    return out


def _plural_forms(term: str) -> list[str]:
    forms = [term, term + "s", term + "es", term + "'s", term + "’s"]
    if term.endswith("y") and len(term) > 1:
        forms.append(term[:-1] + "ies")
    return forms


def _term_pattern(terms: Sequence[str]) -> tuple[re.Pattern | None, dict[str, str]]:
    term_of: dict[str, str] = {}
    for term in terms:
        for form in _plural_forms(term):
            term_of.setdefault(form, term)
    if not term_of:
        return None, term_of
    forms = sorted(term_of, key=lambda f: (-len(f), f))  # longest first: "Party Affiliates" before "Party"
    alternatives = (r"\s+".join(map(re.escape, form.split())) for form in forms)  # CUAD wraps and pads terms
    return re.compile(r"(?<![\w])(?:" + "|".join(alternatives) + r")(?![\w])"), term_of


# --- cross-references ---------------------------------------------------------

_NUM = r"\d{1,2}(?:\.\d{1,3}){0,3}"
_SUFFIX = r"(?:\s?\([a-zA-Z0-9]{1,4}\))*"
_SECTION_REF = re.compile(
    rf"(?:Sections?|SECTIONS?|§§?|[Cc]lauses?|[Pp]aragraphs?)\s*({_NUM}){_SUFFIX}"
    rf"((?:\s*(?:,|and|or|through|to|and/or)\s*(?:{_NUM}){_SUFFIX})*)"
)
_LIST_NUM = re.compile(rf"(?<![\d.])({_NUM}){_SUFFIX}")
_ARTICLE_REF = re.compile(r"(?:Articles?|ARTICLES?)\s+([IVXLC]+|\d{1,2})\b")
_EXHIBIT_REF = re.compile(
    r"(EXHIBIT|Exhibit|SCHEDULE|Schedule|ANNEX|Annex|APPENDIX|Appendix|ATTACHMENT|Attachment)\s+"
    r"((?:[A-Z]{1,2}|\d{1,2})(?:[.\-]\d{1,2})?)(?![\w])"
)
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(token: str) -> int | None:
    token = token.upper()
    if not token or any(c not in _ROMAN for c in token):
        return None
    total = 0
    for i, c in enumerate(token):
        value = _ROMAN[c]
        total += -value if i + 1 < len(token) and _ROMAN[token[i + 1]] > value else value
    return total


def number_key(number: str) -> tuple[int, ...] | None:
    parts = number.strip().rstrip(".)").split(".")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    return tuple(int(p) for p in parts)


def _article_number(token: str) -> int | None:
    return int(token) if token.isdigit() else roman_to_int(token)


def _unit_keys(text: str, unit: Unit) -> list[tuple]:
    """The reference keys a unit answers to."""
    if unit.kind in ("section", "numbered"):
        m = re.search(_NUM, unit.marker)
        key = number_key(m.group(0)) if m else None
        return [("section", key)] if key else []
    if unit.kind == "article":
        m = re.match(r"\S+\s+(\S+)", unit.marker)
        n = _article_number(m.group(1)) if m else None
        return [("article", n)] if n is not None else []
    if unit.kind == "exhibit":
        m = _EXHIBIT_REF.match(text, unit.start)
        return [("exhibit", m.group(1).upper(), m.group(2).upper())] if m else []
    return []


def target_span(units: Sequence[Unit], index: int) -> tuple[int, int]:
    """The unit with everything below it, up to the next provision of the same or a higher level."""
    unit = units[index]
    last = index
    for j in range(index + 1, len(units)):
        if units[j].kind in PROVISION_KINDS and units[j].level <= unit.level:
            break
        last = j
    return unit.start, units[last].end  # units are trimmed, so the span ends at text, not whitespace


def _target_index(text: str, units: Sequence[Unit]) -> dict[tuple, int]:
    best: dict[tuple, tuple[int, int]] = {}  # key -> (span length, unit index)
    for i, unit in enumerate(units):
        for key in _unit_keys(text, unit):
            start, end = target_span(units, i)
            if key not in best or end - start > best[key][0]:
                best[key] = (end - start, i)
    return {key: i for key, (_, i) in best.items()}


def find_references(text: str, units: Sequence[Unit]) -> list[Reference]:
    unit_starts = {u.start for u in units}
    index = _target_index(text, units)

    def resolve(keys: Sequence[tuple]) -> int | None:
        for key in keys:
            if key in index:
                return index[key]
        return None

    raw: list[tuple[str, str, int, int, list[tuple]]] = []
    for m in _SECTION_REF.finditer(text):
        if m.start() in unit_starts:
            continue
        numbers = [(m.group(1), m.start(), m.end(1))]
        if m.group(2):
            numbers += [(n.group(1), n.start(1), n.end(1)) for n in _LIST_NUM.finditer(text, m.start(2), m.end(2))]
        for number, start, end in numbers:
            key = number_key(number)
            if key is None:
                continue
            keys = [("section", key)] + ([("article", key[0])] if len(key) == 1 else [])
            raw.append(("section", ".".join(map(str, key)), start, end, keys))
    for m in _ARTICLE_REF.finditer(text):
        n = _article_number(m.group(1))
        if m.start() in unit_starts or n is None:
            continue
        raw.append(("article", str(n), m.start(), m.end(), [("article", n), ("section", (n,))]))
    for m in _EXHIBIT_REF.finditer(text):
        if m.start() in unit_starts:
            continue
        kind, label = m.group(1).upper(), m.group(2).upper()
        raw.append(("exhibit", f"{kind} {label}", m.start(), m.end(), [("exhibit", kind, label)]))

    out = []
    for kind, label, start, end, keys in sorted(raw, key=lambda r: (r[2], r[3])):
        target = resolve(keys)
        span = target_span(units, target) if target is not None else (None, None)
        out.append(Reference(kind, label, start, end, target, span[0], span[1]))
    return out


# --- preamble --------------------------------------------------------------------

PREAMBLE_END_KINDS = frozenset({"article", "section", "numbered", "definition"})
TOC_HEAD_CHARS = 200
TOC_LOOKAHEAD = 5  # a table of contents ends where none of the next units is an entry with a page number
TOC_MIN_ENTRIES = 3  # fewer entries with a page number are page footers, not a table of contents
_TOC_MARKER = r"(?:ARTICLE|Article|SECTION|Section|EXHIBIT|Exhibit|SCHEDULE|Schedule|ANNEX|Annex|APPENDIX|Appendix)\s"
_TOC_PAGE = re.compile(
    r"(?<=[A-Za-z\]\)])(?:[ \t]*\.{2,}[ \t]*|[ \t]+)(?<![\d.])(\d{1,3})(?![\d.,%:/)\-])[ \t]*"
    rf"(?:\n|\Z|(?=\s*{_TOC_MARKER})|(?=\s*\d{{1,2}}(?:\.\d{{1,3}})*[.)]?\s))"
)
_TOC_NOT_PAGE = re.compile(
    r"(?:article|section|exhibit|schedule|annex|appendix|attachment|clause|paragraph|page|part|no|item|rule)\Z",
    re.IGNORECASE,
)


def toc_entries(text: str, unit: Unit) -> int:
    """Table-of-contents lines (a title followed by a page number) in the first characters of a unit."""
    head_end = min(unit.end, unit.start + TOC_HEAD_CHARS)
    window_end = min(unit.end, head_end + 60)  # room for the next marker after a page number
    n = 0
    for m in _TOC_PAGE.finditer(text, unit.start, window_end):
        if m.start() >= head_end:
            break
        if m.end() == window_end and window_end < unit.end:
            continue  # the window, not the unit, ends here
        word = re.search(r"([A-Za-z]+)\Z", text[max(unit.start, m.start() - 20) : m.start()])
        if word is None or _TOC_NOT_PAGE.match(word.group(1)) is None:
            n += 1
    return n


def is_toc_entry(text: str, unit: Unit) -> bool:
    return toc_entries(text, unit) > 0


def preamble_end(text: str, units: Sequence[Unit], definitions: Sequence[Definition] = ()) -> int:
    """End of the preamble (see the module docstring)."""
    candidates = [u for u in units if u.kind in PREAMBLE_END_KINDS]
    end = units[0].end if units else 0
    if candidates:
        flags = [toc_entries(text, u) for u in candidates]
        first = next((i for i, f in enumerate(flags[: TOC_LOOKAHEAD + 1]) if f), None)
        last, count = first, 0
        if first is not None:
            count = flags[first]
            for j in range(first + 1, len(flags)):
                if j - last > TOC_LOOKAHEAD:
                    break
                if flags[j]:
                    last, count = j, count + flags[j]
        if first is None or count < TOC_MIN_ENTRIES:
            end = candidates[0].start
        elif last + 1 < len(candidates):
            end = candidates[last + 1].start
    means = [d.start for d in definitions if d.style == "means"]
    return min([end, *means])


def extract(document: Document, units: Sequence[Unit] | None = None) -> Extraction:
    """Definitions and cross-references of a contract; privacy policies have neither."""
    if units is None:
        units = parse(document)
    units = list(units)
    if is_privacy_policy(document):
        return Extraction(document.doc_id, units, {}, [], None, {})
    definitions: dict[str, Definition] = {}
    found = find_definitions(document.text, units)
    for d in found:
        definitions.setdefault(d.term, d)
    pattern, term_of = _term_pattern(list(definitions))
    return Extraction(document.doc_id, units, definitions, find_references(document.text, units), pattern, term_of,
                      preamble_end(document.text, units, found))


# --- expansion ----------------------------------------------------------------


def _covered(start: int, end: int, merged: list[tuple[int, int]]) -> bool:
    return intersection_length(merged, [(start, end)]) >= end - start


def additions(
    passage: Chunk,
    extraction: Extraction,
    text: str,
    max_def_chars: int = DEFAULT_MAX_DEF_CHARS,
    max_ref_chars: int = DEFAULT_MAX_REF_CHARS,
    definitions: bool = True,
    references: bool = True,
    stoplist: frozenset[str] = frozenset(),
    exclude_preamble: bool = False,
) -> list[Chunk]:
    """The definition and reference spans a passage calls for, capped, in order.
    Definitions of stop-list terms (``stop_key``) and, with
    ``exclude_preamble``, definitions in the preamble are left out."""
    out: list[Chunk] = []
    doc_id = passage.doc_id
    if definitions:
        for term in extraction.terms_in(passage.start_char, passage.end_char, text):
            if is_excluded(extraction, term, stoplist, exclude_preamble):
                continue
            d = extraction.definitions[term]
            start, end = d.start, d.end
            if end - start > max_def_chars:
                start, end = (end - max_def_chars, end) if d.style == "paren" else (start, start + max_def_chars)
            out.append(Chunk(f"{doc_id}::def::{term}", doc_id, "", start, end))
    if references:
        for r in extraction.references_in(passage.start_char, passage.end_char):
            if r.target is None:
                continue
            end = min(r.target_end, r.target_start + max_ref_chars)
            out.append(Chunk(f"{doc_id}::ref::{r.kind}::{r.label}", doc_id, "", r.target_start, end))
    return out


def stop_key(term: str) -> str:
    """How stop-list terms are compared: case-insensitive, whitespace normalized."""
    return _norm(term).casefold()


def is_excluded(extraction: Extraction, term: str, stoplist: frozenset[str], exclude_preamble: bool) -> bool:
    """Whether the definition of ``term`` is never added (``stoplist`` holds ``stop_key`` values)."""
    return stop_key(term) in stoplist or (exclude_preamble and extraction.in_preamble(term))


def expand(
    ranked: Sequence[Chunk],
    extractions: dict[str, Extraction],
    texts: dict[str, str],
    max_def_chars: int = DEFAULT_MAX_DEF_CHARS,
    max_ref_chars: int = DEFAULT_MAX_REF_CHARS,
    definitions: bool = True,
    references: bool = True,
    stop_at: int | None = None,
    stoplist: frozenset[str] = frozenset(),
    exclude_preamble: bool = False,
) -> list[Chunk]:
    """The ranked passages with their additions interleaved (see the module
    docstring); not yet cut to a budget. A passage whose document has no
    extraction gets no additions. With ``stop_at``, passages after the point
    where the emitted lengths reach it are left out (they could not survive
    a cut to that budget)."""
    out: list[Chunk] = []
    covered: dict[str, list[tuple[int, int]]] = {}
    used = 0

    def emit(chunk: Chunk) -> None:
        nonlocal used
        out.append(chunk)
        used += chunk.end_char - chunk.start_char
        covered[chunk.doc_id] = merge_intervals(covered.get(chunk.doc_id, []) + [(chunk.start_char, chunk.end_char)])

    for passage in ranked:
        if stop_at is not None and used >= stop_at:
            break
        emit(passage)
        extraction = extractions.get(passage.doc_id)
        if extraction is None:
            continue
        for add in additions(passage, extraction, texts[passage.doc_id], max_def_chars, max_ref_chars,
                             definitions, references, stoplist, exclude_preamble):
            if add.end_char > add.start_char and not _covered(add.start_char, add.end_char, covered.get(add.doc_id, [])):
                emit(add)
    return out


def expand_to_budget(ranked: Sequence[Chunk], extractions: dict[str, Extraction], texts: dict[str, str],
                     budget: int, **kwargs) -> list[Chunk]:
    """Expansion, then ``metrics.cut_to_budget`` to ``budget`` characters."""
    return cut_to_budget(expand(ranked, extractions, texts, stop_at=budget, **kwargs), budget)


# --- extraction statistics and export -----------------------------------------

STATS_FIELDS = ["doc_id", "source", "chars", "n_units", "n_terms", "n_means", "n_paren",
                "n_references", "n_resolved", "n_section_refs", "n_article_refs", "n_exhibit_refs"]


def stats_row(document: Document, extraction: Extraction) -> dict:
    refs = extraction.references
    return {
        "doc_id": document.doc_id,
        "source": document.source,
        "chars": len(document.text),
        "n_units": len(extraction.units),
        "n_terms": len(extraction.definitions),
        "n_means": sum(d.style == "means" for d in extraction.definitions.values()),
        "n_paren": sum(d.style == "paren" for d in extraction.definitions.values()),
        "n_references": len(refs),
        "n_resolved": sum(r.target is not None for r in refs),
        "n_section_refs": sum(r.kind == "section" for r in refs),
        "n_article_refs": sum(r.kind == "article" for r in refs),
        "n_exhibit_refs": sum(r.kind == "exhibit" for r in refs),
    }


def export_records(document: Document, extraction: Extraction) -> list[dict]:
    text = document.text
    records = [
        {"doc_id": document.doc_id, "type": "definition", "term": d.term, "style": d.style,
         "start": d.start, "end": d.end, "text": text[d.start : d.end]}
        for d in extraction.definitions.values()
    ]
    for r in extraction.references:
        record = {"doc_id": document.doc_id, "type": "reference", "kind": r.kind, "label": r.label,
                  "start": r.start, "end": r.end, "text": text[r.start : r.end], "resolved": r.target is not None}
        if r.target is not None:
            record.update(target_start=r.target_start, target_end=r.target_end,
                          target_head=text[r.target_start : min(r.target_end, r.target_start + 120)])
        records.append(record)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["cuad", "legalbenchrag"], default="cuad")
    parser.add_argument("--out", type=Path, required=True, help="per-document CSV (must not exist)")
    parser.add_argument("--export", type=Path, help="JSONL of every term and reference, for review (must not exist)")
    args = parser.parse_args(argv)
    for path in (args.out, args.export):
        if path is not None and path.exists():
            parser.error(f"{path} exists; choose a new file")

    from src.eval.run_experiments import load_dataset

    log = lambda msg: print(msg, flush=True)  # noqa: E731
    documents, _ = load_dataset(args.dataset, None)
    log(f"definitions: {len(documents)} documents in {args.dataset}")
    rows, started = [], time.time()
    export = open(args.export, "w", encoding="utf-8") if args.export else None
    try:
        for i, document in enumerate(documents.values(), 1):
            extraction = extract(document)
            rows.append(stats_row(document, extraction))
            if export:
                for record in export_records(document, extraction):
                    export.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(documents):
                log(f"definitions: {i}/{len(documents)} ({time.time() - started:.0f} s)")
    finally:
        if export:
            export.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STATS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    by_source: dict[str, list[dict]] = {}
    for row in rows:
        by_source.setdefault(row["source"], []).append(row)
    for source, group in sorted(by_source.items()) + [("all", rows)]:
        n = len(group)
        terms = sorted(r["n_terms"] for r in group)
        refs = sum(r["n_references"] for r in group)
        resolved = sum(r["n_resolved"] for r in group)
        log(f"definitions: {source}: {n} documents; terms per document mean {sum(terms) / n:.1f}, "
            f"median {terms[n // 2]}, none in {sum(t == 0 for t in terms)}; references per document mean "
            f"{refs / n:.1f}; resolved {resolved}/{refs} ({100 * resolved / refs if refs else 0:.1f}%); "
            f"section/article/exhibit {sum(r['n_section_refs'] for r in group)}/"
            f"{sum(r['n_article_refs'] for r in group)}/{sum(r['n_exhibit_refs'] for r in group)}")
    log(f"definitions: wrote {args.out}" + (f" and {args.export}" if args.export else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
