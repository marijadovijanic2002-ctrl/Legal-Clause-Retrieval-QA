"""Document structure for structure-aware chunking (plan step O8).

``parse(document)`` returns the document's structural units in order: each
starts at a recognized marker and runs to the next one, so the units cover
the document without gaps (offsets are trimmed of surrounding whitespace).

Contracts (CUAD, MAUD, ContractNLI) start a unit at a block (text after a
blank line; in a document without any blank line, as in all of ContractNLI,
which puts one paragraph per line: text after a line break) that begins with:

- ``ARTICLE IV`` / ``Article 2``                     -> article, level 1
- ``EXHIBIT A``, ``Schedule 1``, ``Annex``, ...      -> exhibit, level 1
- an all-caps heading line (``INDEMNIFICATION``)     -> heading, level 1
- ``Section 5.2`` / ``SECTION 5``                    -> section, level = depth of the number
- ``5.`` / ``5.2`` / ``5.2.1`` (+ capitalized text)  -> numbered, level = depth
- ``"Term" means ...`` and similar                   -> definition, one level below its parent
- ``WHEREAS`` / ``NOW, THEREFORE``                   -> recital, level 2
- ``(a)``, ``(i)``, ``(A)``, ``(1)``, ``a.``         -> enumerated, below the last numbered unit;
  nested styles go one level deeper each

Below an ARTICLE, numbered and Section units are at least level 2. Numbered
and Section markers are also recognized mid-line after the end of a
sentence, for contracts whose line breaks were lost (``... Marketplace.
1.2 "Platform Rules" refers to ...``): ``x.y`` followed by a capital or a
quote, ``N.`` followed by a word in capitals, ``Section`` and ``ARTICLE``.

A block is not a boundary when it is page noise (``Page -3-``, a bare page
number, an EDGAR ``Source: ...`` footer, a redaction ``[***]``), starts with
a lowercase letter, or follows page noise without a marker: these continue
the clause a page break interrupted. Other unmarked paragraphs stay inside
the current unit; the chunkers split at them only when a unit is too long.

Privacy policies (PrivacyQA) start a unit at every non-empty line: a short
line in title case or capitals without final punctuation is a heading
(level 1), a bullet line is enumerated (level 3), any other line a
paragraph (level 2); a line starting lowercase continues the previous one.

Every unit records its ``section`` (the enclosing level-1 unit: an article,
exhibit or heading; units before the first one belong to the preamble) and
its ``provision``: the enclosing unit of a provision kind (article, exhibit,
heading, section, numbered, recital, preamble; paragraph in privacy
policies). Enumerated items and definitions belong to the provision that
contains them. Variant B of the chunker uses provisions, variant A units.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.data.schema import Document

PROVISION_KINDS = {"preamble", "article", "exhibit", "heading", "section", "numbered", "recital", "paragraph"}


@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    kind: str
    level: int
    marker: str
    section: int  # index of the enclosing level-1 unit (0 for the preamble)
    provision: int  # index of the enclosing provision-kind unit


@dataclass(frozen=True)
class _Boundary:
    pos: int
    kind: str
    level: int
    marker: str


# --- contracts ----------------------------------------------------------------

_BLOCK_START = re.compile(r"(?:\A|\n[ \t]*\n)[ \t\n]*(?=\S)")
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_LINE_BLOCK_START = re.compile(r"(?:\A|\n)[ \t]*(?=\S)")
_ARTICLE = re.compile(r"(?:ARTICLE|Article)\s+(?:[IVXLC]+|\d{1,2})\b")
_EXHIBIT = re.compile(
    r"(?:EXHIBIT|Exhibit|SCHEDULE|Schedule|ANNEX|Annex|APPENDIX|Appendix|ATTACHMENT|Attachment)\s+[A-Z0-9][\w.\-]*"
)
_SECTION = re.compile(r"(?:SECTION|Section|§)\s*(\d{1,2}(?:\.\d{1,3}){0,3})\.?(?=\s)")
# depth 1 needs a closing "." or ")" ("5." / "5)"), deeper numbers may omit it ("5.2" / "5.2." / "5.2)"); then a capital or quote.
_NUMBERED = re.compile(r"(\d{1,2}(?:[.)]|(?:\.\d{1,3}){1,3}[.)]?))[ \t]+(?=[A-Z\"“(\[])")
# Numbers in parentheses only up to 20: "(30) days" is the tail of "thirty (30) days" after a line break.
_ENUM_PAREN = re.compile(r"\(([a-z]{1,4}|[A-Z]{1,3}|1?\d|20)\)(?=\s)")
_ENUM_DOT = re.compile(r"([a-zA-Z]|[ivx]{2,4})\.(?=[ \t]+[A-Z])")
_DEFINITION = re.compile(
    r"[\"“][^\"”\n]{1,80}[\"”]\s*(?:\([^)]{0,40}\)\s*)?"
    r"(?:means|shall mean|shall have|has the meaning|have the meaning|refers to|shall refer to|includes|is defined)\b"
)
_RECITAL = re.compile(r"(?:WHEREAS|Whereas|NOW,?\s+THEREFORE|Now,?\s+[Tt]herefore)\b")
_INLINE = re.compile(
    r"(?<=[.;:])\s+(?="
    r"\d{1,2}(?:\.\d{1,3}){1,3}\.?[ \t]+[A-Z\"“]"  # 1.2 "Platform Rules" ... / 1.4. The term ...
    r"|\d{1,2}\.[ \t]+[A-Z]{3,}\b"  # 2. CONFIDENTIALITY
    r"|(?:Section|SECTION)\s+\d|ARTICLE\s)"
)
_PAGE_NOISE = re.compile(
    r"(?:(?:page|PAGE|Page)\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?(?:\s*(?:of|OF)\s*\d{1,4})?"
    r"|Source:.*"
    r"|[\[\]*\W_]*\*[\[\]*\W_]*"
)


def _first_line(text: str, pos: int) -> str:
    end = text.find("\n", pos)
    return text[pos : end if end >= 0 else len(text)].strip()


def _is_caps_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return 3 <= len(line) <= 80 and len(letters) >= 3 and not any(c.islower() for c in letters)


def _enum_style(token: str, last: dict[str, str]) -> str:
    """Enumeration style of a marker token; (i), (v), (x) are letters when
    they continue a letter sequence, roman numerals otherwise."""
    if token.isdigit():
        return "num"
    alpha, roman = ("alpha", "roman") if token.islower() else ("ALPHA", "ROMAN")
    is_roman = re.fullmatch(r"[ivxlc]+", token.lower()) is not None
    if not is_roman:
        return alpha
    if len(token) > 1:
        return roman
    previous = last.get(alpha)
    if previous is not None and len(previous) == 1 and ord(token.lower()) == ord(previous.lower()) + 1:
        return alpha
    if token.lower() == "i" or roman in last:
        return roman
    return alpha


class _ContractState:
    """Levels depend on what came before: articles push numbering down a
    level, enumerations nest below the last numbered unit."""

    def __init__(self) -> None:
        self.seen_article = False
        self.structural_level = 1  # level of the last article/section/numbered/heading/exhibit/recital
        self.base_level = 1  # parent level for enumerations: that unit, or a definition below it
        self.styles: list[str] = []
        self.last_token: dict[str, str] = {}

    def _set_base(self, level: int, structural: bool = True) -> None:
        if structural:
            self.structural_level = level
        self.base_level = level
        self.styles = []
        self.last_token = {}

    def classify(self, text: str, pos: int, at_block_start: bool, allow_heading: bool = True) -> _Boundary | None:
        head = text[pos : pos + 160]
        if m := _ARTICLE.match(head):
            self.seen_article = True
            self._set_base(1)
            return _Boundary(pos, "article", 1, m.group(0))
        if m := _SECTION.match(head):
            level = m.group(1).count(".") + 1
            level = max(level, 2) if self.seen_article else level
            self._set_base(level)
            return _Boundary(pos, "section", level, m.group(0))
        if m := _NUMBERED.match(head):
            number = m.group(1).rstrip(".)")
            level = number.count(".") + 1
            level = max(level, 2) if self.seen_article else level
            self._set_base(level)
            return _Boundary(pos, "numbered", level, m.group(1))
        if not at_block_start:
            return None
        if m := _EXHIBIT.match(head):
            self._set_base(1)
            return _Boundary(pos, "exhibit", 1, m.group(0))
        if m := _DEFINITION.match(head):
            level = self.structural_level + 1  # definitions are siblings, not nested in each other
            self._set_base(level, structural=False)
            return _Boundary(pos, "definition", level, m.group(0)[:40])
        if m := _RECITAL.match(head):
            self._set_base(2)
            return _Boundary(pos, "recital", 2, m.group(0))
        if m := (_ENUM_PAREN.match(head) or _ENUM_DOT.match(head)):
            token = m.group(1)
            style = _enum_style(token, self.last_token)
            if style in self.styles:
                del self.styles[self.styles.index(style) + 1 :]
            else:
                self.styles.append(style)
            self.last_token[style] = token
            return _Boundary(pos, "enumerated", self.base_level + len(self.styles), m.group(0))
        line = _first_line(text, pos)
        if allow_heading and _is_caps_heading(line):
            self._set_base(1)
            return _Boundary(pos, "heading", 1, line[:40])
        return None


def _contract_boundaries(text: str) -> list[_Boundary]:
    # Without a single blank line (all of ContractNLI) every paragraph is one
    # line, so a block starts at every line; else "1. Background." and its
    # siblings are never at a block start and the whole contract is one unit.
    block_start = _BLOCK_START if _BLANK_LINE.search(text) else _LINE_BLOCK_START
    block_starts = [m.end() for m in block_start.finditer(text)]
    taken = set(block_starts)
    candidates = [(pos, True) for pos in block_starts]
    candidates += [(m.end(), False) for m in _INLINE.finditer(text) if m.end() not in taken]
    candidates.sort()

    state = _ContractState()
    boundaries: list[_Boundary] = []
    after_noise = False
    for pos, at_block_start in candidates:
        follows_noise = False
        if at_block_start:
            line = _first_line(text, pos)
            if _PAGE_NOISE.fullmatch(line):
                after_noise = True
                continue
            follows_noise, after_noise = after_noise, False
            if text[pos].islower():
                continue  # a sentence carried over a page break
        # Capitalized lines right after page noise are running page headers, not headings.
        boundary = state.classify(text, pos, at_block_start, allow_heading=not follows_noise)
        if boundary is None:
            continue
        # A heading right after a bare article/exhibit marker is its title ("ARTICLE IV" / "SECURITY").
        if (
            boundary.kind == "heading"
            and boundaries
            and boundaries[-1].kind in ("article", "exhibit")
            and len(text[boundaries[-1].pos : pos].strip()) <= 40
        ):
            continue
        boundaries.append(boundary)
    return boundaries


# --- privacy policies ---------------------------------------------------------

_LINE_START = re.compile(r"(?:\A|\n)[ \t]*(?=\S)")
_SYMBOL_BULLET = re.compile(r"[•●◦▪\-–*·]\s+")
_NUMBER_BULLET = re.compile(r"\(?[a-zA-Z0-9]{1,2}[.)]\s+")
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with", "we", "our", "your", "you"}


def _is_title_line(line: str) -> bool:
    if not (3 <= len(line) <= 80) or line[-1] in ".,;" or not line[0].isupper():
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", line)
    if not words or len(words) > 12:
        return False
    content = [w for w in words if w.lower() not in _SMALL_WORDS]
    capitalized = [w for w in content if w[0].isupper()]
    return not content or len(capitalized) / len(content) >= 0.6


def _privacy_boundaries(text: str) -> list[_Boundary]:
    boundaries = []
    for m in _LINE_START.finditer(text):
        pos = m.end()
        line = _first_line(text, pos)
        if text[pos].islower() or _PAGE_NOISE.fullmatch(line):
            continue
        numbered = _NUMBER_BULLET.match(line)
        if _SYMBOL_BULLET.match(line):
            boundaries.append(_Boundary(pos, "enumerated", 3, line[:1]))
        elif _is_title_line(line[numbered.end() :] if numbered else line):
            boundaries.append(_Boundary(pos, "heading", 1, line[:40]))  # also "1. Information We Collect"
        elif numbered:
            boundaries.append(_Boundary(pos, "enumerated", 3, numbered.group(0).strip()))
        else:
            boundaries.append(_Boundary(pos, "paragraph", 2, ""))
    return boundaries


# --- units ----------------------------------------------------------------------


def is_privacy_policy(document: Document) -> bool:
    return "privacy" in document.source


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def parse(document: Document) -> list[Unit]:
    text = document.text
    boundaries = _privacy_boundaries(text) if is_privacy_policy(document) else _contract_boundaries(text)
    if not boundaries or boundaries[0].pos > 0:
        boundaries.insert(0, _Boundary(0, "preamble", 1, ""))

    units: list[Unit] = []
    section = provision = 0
    positions = [b.pos for b in boundaries] + [len(text)]
    for b, end in zip(boundaries, positions[1:]):
        start, stop = _trim(text, b.pos, end)
        if start == stop:
            continue
        index = len(units)
        if b.level == 1:
            section = index
        if b.kind in PROVISION_KINDS:
            provision = index
        units.append(Unit(start, stop, b.kind, b.level, b.marker, section, provision))
    return units
