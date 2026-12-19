"""Rule-based cause indicators for the error analysis (plan step O11.2).

    python -m src.eval.error_causes --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out runs/o11-causes

People label the 80 sampled cases in ``annotations/o11`` (the annotator
instructions forbid language models). This script labels nothing by hand.
For every case in the populations the sample was drawn from
(``error_sample``), it computes indicators of the O11.2 causes that can be
read from the run logs and the document text, and compares each indicator
with a control group. The manual labels then check the indicators, and the
indicators show how common the labelled patterns are in the population.

Each dataset is read from its main scope (LegalBench-RAG: corpus, CUAD:
document), with K = 5 and depth 10, exactly as in ``error_sample``. The log
prints the population sizes, which match the ``error_sample`` log.

Demoted passages (cases) and kept passages (controls)
    A passage of the gold document that overlaps the gold spans and is in the
    first-stage top K, for fixed windows or variant A and any retriever. It is
    a case if the reranked top K drops it and a control if the reranked top K
    keeps it.

    The mechanism of each demotion depends on the entrants: passages in the
    reranked top K that were not in the first-stage top K. The first
    mechanism that applies is recorded:

    - ``no_loss``: the reranked top K still covers every gold character of the
      demoted passage;
    - ``same_span``: an entrant overlaps a gold span that the demoted passage
      also overlaps. The reranker preferred another piece of the same
      evidence, cut by other boundaries (the second explanation in paper 1);
    - ``other_span``: an entrant overlaps a different gold span of the query;
    - ``other_doc``: no entrant is relevant, and at least one comes from
      another document (possible only in corpus scope);
    - ``same_doc``: every entrant is a non-relevant passage of the gold
      document.

    The first explanation in paper 1, a passage that answers in broad terms,
    falls under the last two. For those mechanisms, four measures describe
    the non-relevant entrants: ``entrant_generality`` (defined below),
    ``entrant_lawyer``, ``entrant_query_coverage`` and
    ``entrant_template_coverage``. ``entrant_lawyer`` marks a mention of
    attorneys, counsel, lawyers, legal fees, arbitration or injunctions,
    because the CUAD query template asks for clauses "that should be
    reviewed by a lawyer" (A2). Template coverage is the share of the
    question's template words that occur in the passage: the words of the
    question that are not content words of its core (in LegalBench-RAG, the
    document type and party names in "Consider the ...;"; in CUAD,
    "highlight", "parts", "related", "reviewed", "lawyer" and "details").
    ``entrant_position`` is the relative start of the passage in its
    document (0 = first character), which shows preambles and other
    front matter.

What the reranker lifts (``selection.csv``)
    This test uses every query and configuration with a demotion. Its pool
    is the non-relevant passages at first-stage ranks K+1 to 50, the
    passages the reranker could lift. The test compares pool passages that
    enter the reranked top K with those that do not, on generality,
    ``lawyer``, ``other_doc``, query coverage, template coverage, position
    and length. In corpus scope the test is repeated on the passages of the gold
    document alone (``pool = same_doc``), because template words such as
    party names also mark the right document.

Missed spans (cases) and found spans (controls)
    A gold span, merged per query, is a case if no configuration of the run
    returns any of its characters in the top 10, and a control if some
    configuration does.

Indicators (cases compared with controls)
    - ``fragment`` (passages): no gold span that the passage overlaps lies
      wholly inside it, so the passage boundary cuts the evidence (O11
      ``boundary_cut``). ``fragment_naive`` and ``fragment_struct_a`` (spans):
      no passage of that splitter contains the whole span.
    - ``ext_definition``: the text uses a defined term whose definition lies
      outside the text (``needs_definition``; ``src.chunking.definitions``).
      Terms defined in at least GENERIC_TERM_DF of the dataset's documents
      (such as "Agreement" and "Party") do not count, because almost every
      passage uses them.
    - ``ext_reference``: the text contains a cross-reference (Section,
      Article, Exhibit) that the parser cannot resolve, or whose target
      neither contains the reference nor lies inside the text
      (``needs_definition``).
    - ``lexical_zero``: no content word of the question occurs in the text
      (``lexical_mismatch``). ``query_coverage`` is the share of the
      question's content words that occur. Content words are the question's
      tokens without its template (the "Consider the ...;" prefix in
      LegalBench-RAG; in CUAD, everything except the category name and the
      Details text), without English stop words and the generic contract
      words in CONTRACT_STOP, compared after the light stemmer ``stem``.
    - ``generality_top5`` (spans): the mean generality of the query's top K
      passages, over the fixed-window and A rankings with and without
      reranking (``general_answer``).
    - ``doc_never`` (spans, corpus scope): no configuration returns a passage
      of the gold document in its top 10.
    - ``duplicate_found`` (spans): the text of a found span of the same query
      contains the span's text (letters and digits only, case ignored), so
      missing this one loses no wording; CUAD marks every mention of the
      parties and of the document name ("Electric City of Illinois L.L.C."
      repeats "Electric City of Illinois LLC"). ``sibling_found``: some other span of the query is found.
      ``query_spans``: the number of merged gold spans of the query.
    - Descriptive measures: passage or span length, and the passage's gold
      share.

Generality
    The generality of passage p for query q in a ranking (chunking,
    retriever and rerank setting) is the share of the other distinct
    questions about p's document for which the ranking puts p in the top K,
    although p overlaps none of their gold spans. Questions are compared
    without the document reference, as in ``question_clusters``, and q's
    own question is left out. A passage with high generality turns up for
    many questions it does not answer, which is how a general provision
    behaves. The measure uses no threshold. ``generality.csv`` compares the
    mean generality of the top K with and without reranking, paired by query.

Statistics
    Rates and means come with 95% percentile intervals from a bootstrap over
    documents: the cases and controls of a drawn document are drawn
    together. The analysis is exploratory, so there are no tests and no
    multiplicity correction.

For each dataset, the script writes ``demoted_cases.csv``,
``missed_spans.csv``, ``mechanisms.csv``, ``indicators.csv``,
``selection.csv``, ``generality.csv``, ``by_category.csv`` and
``sample_auto.csv`` to ``<out>/<dataset>/``. ``sample_auto.csv`` holds the
indicators of the sampled cases, for comparison with the manual labels; it
is not given to the annotators. Run files are only read.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np

from src.chunking import definitions as defs
from src.eval import runlog
from src.eval.error_sample import DEMOTED_CHUNKINGS, K, MAIN_SCOPE, MISS_DEPTH
from src.eval.fragmentation import _Containment, _trim_span
from src.eval.metrics import intersect_intervals, intersection_length, merge_intervals, total_length
from src.eval.miss_examples import category_of
from src.eval.question_clusters import PREFIX, question_key
from src.retrieval.bm25 import tokenize

GENERIC_TERM_DF = 0.2
SPAN_CHUNKINGS = ("naive", "struct_a")
MECHANISMS = ("no_loss", "same_span", "other_span", "other_doc", "same_doc")
NONGOLD = ("other_doc", "same_doc")
DEFAULT_N_BOOT = 10_000

CUAD_TEMPLATE = re.compile(
    r'Highlight the parts \(if any\) of this contract related to "(?P<category>[^"]+)" '
    r"that should be reviewed by a lawyer\. Details: (?P<details>.+)",
    re.S,
)
LAWYER = re.compile(r"\b(?:attorneys?|counsel|lawyers?|legal\s+fees|arbitrat\w*|injunct\w*)", re.I)
CONTRACT_STOP = {
    "agreement", "contract", "party", "parties", "provision", "clause", "section", "shall",
    "hereof", "herein", "hereunder", "thereof", "whether", "does", "include", "including",
}
# scikit-learn's English stop words, inlined so the module needs no scikit-learn.
ENGLISH_STOP = set("""
a about above across after afterwards again against all almost alone along already also although always am among
amongst amoungst amount an and another any anyhow anyone anything anyway anywhere are around as at back be became
because become becomes becoming been before beforehand behind being below beside besides between beyond bill both
bottom but by call can cannot cant co con could couldnt cry de describe detail do done down due during each eg
eight either eleven else elsewhere empty enough etc even ever every everyone everything everywhere except few
fifteen fifty fill find fire first five for former formerly forty found four from front full further get give go
had has hasnt have he hence her here hereafter hereby herein hereupon hers herself him himself his how however
hundred i ie if in inc indeed interest into is it its itself keep last latter latterly least less ltd made many
may me meanwhile might mill mine more moreover most mostly move much must my myself name namely neither never
nevertheless next nine no nobody none noone nor not nothing now nowhere of off often on once one only onto or
other others otherwise our ours ourselves out over own part per perhaps please put rather re same see seem seemed
seeming seems serious several she should show side since sincere six sixty so some somehow someone something
sometime sometimes somewhere still such system take ten than that the their them themselves then thence there
thereafter thereby therefore therein thereupon these they thick thin third this those though three through
throughout thru thus to together too top toward towards twelve twenty two un under until up upon us very via was
we well were what whatever when whence whenever where whereafter whereas whereby wherein whereupon wherever
whether which while whither who whoever whole whom whose why will with within without would yet you your yours
yourself yourselves
""".split())

CASE_FIELDS = [
    "dataset", "source", "category", "query_id", "doc_id", "chunking", "retriever", "start", "end", "first_rank",
    "rerank_rank", "demoted", "mechanism", "n_entrants", "n_gold_entrants", "entrant_generality", "entrant_lawyer",
    "entrant_query_coverage", "entrant_template_coverage", "entrant_position", "length", "gold_share", "fragment", "ext_definition", "ext_reference", "lexical_zero",
    "query_coverage",
]
SPAN_FIELDS = [
    "dataset", "source", "category", "query_id", "doc_id", "span_start", "span_end", "missed", "span_len",
    "fragment_naive", "fragment_struct_a", "ext_definition", "ext_reference", "lexical_zero", "query_coverage",
    "generality_top5", "doc_hit_share", "doc_never", "query_spans", "sibling_found", "duplicate_found",
]
PASSAGE_INDICATORS = ["fragment", "ext_definition", "ext_reference", "lexical_zero", "query_coverage", "gold_share", "length"]
SPAN_INDICATORS = ["fragment_naive", "fragment_struct_a", "ext_definition", "ext_reference", "lexical_zero",
                   "query_coverage", "generality_top5", "doc_never", "doc_hit_share", "duplicate_found",
                   "sibling_found", "query_spans", "span_len"]
ENTRANT_MEASURES = ["entrant_generality", "entrant_lawyer", "entrant_query_coverage", "entrant_template_coverage",
                    "entrant_position"]
POOL_COLUMNS = ["doc_id", "chunking", "entered", "generality", "lawyer", "other_doc", "query_coverage",
                "template_coverage", "position", "length"]
POOL_ATTRIBUTES = ["generality", "lawyer", "other_doc", "query_coverage", "template_coverage", "position", "length"]
STAT_FIELDS = ["n_cases", "n_controls", "case", "case_lo", "case_hi", "control", "control_lo", "control_hi",
               "diff", "diff_lo", "diff_hi"]
INDICATOR_FIELDS = ["dataset", "analysis", "chunking", "indicator"] + STAT_FIELDS
SELECTION_FIELDS = ["dataset", "chunking", "pool", "attribute"] + STAT_FIELDS
MECHANISM_FIELDS = ["dataset", "chunking", "retriever", "measure", "base", "n", "share", "lo", "hi"]
CATEGORY_FIELDS = ["dataset", "category", "analysis", "measure"] + STAT_FIELDS
GENERALITY_FIELDS = ["dataset", "chunking", "retriever", "n_queries", "first_stage", "reranked", "diff", "diff_lo", "diff_hi"]


# --- question words -----------------------------------------------------------


def stem(token: str) -> str:
    """Light stemmer: plural -s / -ies, then the first six letters
    ("assignment" and "assign" match; so do "licensee" and "license")."""
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token[:6]


_STOP_STEMS = {stem(w) for w in CONTRACT_STOP}


def content_words(text: str) -> set[str]:
    return {
        s for t in tokenize(text)
        if len(t) > 1 and not t.isdigit() and t not in ENGLISH_STOP and t not in CONTRACT_STOP
        and (s := stem(t)) not in _STOP_STEMS
    }


def question_core(question: str, source: str) -> str:
    """The question without its template: the document reference of
    LegalBench-RAG, the boilerplate of CUAD (category name and Details stay)."""
    if source.startswith("legalbenchrag"):
        return PREFIX.sub("", question, count=1)
    m = CUAD_TEMPLATE.fullmatch(question.strip())
    return f"{m.group('category')} {m.group('details')}" if m else question


def template_words(question: str, source: str) -> set[str]:
    """Content words of the question's template, not of its core."""
    return content_words(question) - content_words(question_core(question, source))


def query_coverage(query_words: set[str], text_words: set[str]) -> float | None:
    return len(query_words & text_words) / len(query_words) if query_words else None


# --- definitions and references -------------------------------------------------


def generic_terms(extractions: Iterable[defs.Extraction], min_df: float = GENERIC_TERM_DF) -> dict[str, float]:
    """Defined terms with their document frequency, for those defined in at least min_df of the documents."""
    extractions = list(extractions)
    df = Counter(t for e in extractions for t in e.definitions)
    n = max(1, len(extractions))
    return {t: c / n for t, c in df.items() if c / n >= min_df}


def external_definition(ext: defs.Extraction, text: str, start: int, end: int, generic: set[str]) -> bool:
    for term in ext.terms_in(start, end, text):
        d = ext.definitions[term]
        if term not in generic and not (start <= d.start and d.end <= end):
            return True
    return False


def external_reference(ext: defs.Extraction, start: int, end: int) -> bool:
    for r in ext.references_in(start, end):
        if r.target_start is None:
            return True
        self_ref = r.target_start <= r.start and r.end <= r.target_end
        inside = start <= r.target_start and r.target_end <= end
        if not (self_ref or inside):
            return True
    return False


class TextFeatures:
    """Indicators of a text range of a document, cached by range."""

    def __init__(self, texts: dict[str, str], extractions: dict[str, defs.Extraction], generic: set[str]):
        self.texts, self.extractions, self.generic = texts, extractions, generic
        self._words: dict[tuple[str, int, int], set[str]] = {}
        self._links: dict[tuple[str, int, int], tuple[bool, bool]] = {}
        self._lawyer: dict[tuple[str, int, int], bool] = {}

    def words(self, doc_id: str, start: int, end: int) -> set[str]:
        key = (doc_id, start, end)
        if key not in self._words:
            self._words[key] = content_words(self.texts[doc_id][start:end])
        return self._words[key]

    def lawyer(self, doc_id: str, start: int, end: int) -> bool:
        key = (doc_id, start, end)
        if key not in self._lawyer:
            self._lawyer[key] = LAWYER.search(self.texts[doc_id], start, end) is not None
        return self._lawyer[key]

    def position(self, doc_id: str, start: int) -> float:
        return start / max(1, len(self.texts[doc_id]))

    def coverage(self, doc_id: str, start: int, end: int, query_words: set[str]) -> float | None:
        return query_coverage(query_words, self.words(doc_id, start, end))

    def row(self, doc_id: str, start: int, end: int, query_words: set[str]) -> dict:
        key = (doc_id, start, end)
        if key not in self._links:
            text, ext = self.texts[doc_id], self.extractions[doc_id]
            self._links[key] = (external_definition(ext, text, start, end, self.generic),
                                external_reference(ext, start, end))
        ext_def, ext_ref = self._links[key]
        cov = self.coverage(doc_id, start, end, query_words)
        return {"ext_definition": int(ext_def), "ext_reference": int(ext_ref),
                "lexical_zero": "" if cov is None else int(cov == 0),
                "query_coverage": "" if cov is None else round(cov, 4)}


# --- generality ---------------------------------------------------------------


def _overlaps(c: runlog.Candidate, doc_id: str, intervals: Sequence[tuple[int, int]]) -> bool:
    return c.doc_id == doc_id and any(s < c.end and c.start < e for s, e in intervals)


def irrelevant_appearances(logs: Sequence[runlog.QueryLog], rerank: bool, qkey: dict[str, str],
                           spans: dict[str, list[tuple[int, int]]]) -> dict[tuple[str, str], set[str]]:
    """(doc_id, chunk_id) -> the distinct questions about its document for which the ranking
    puts the passage in the top K although it overlaps none of the query's gold spans."""
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    for log in logs:
        sp = spans[log.query_id]
        for c in runlog.ranking(log, rerank)[:K]:
            if c.doc_id == log.doc_id and not _overlaps(c, log.doc_id, sp):
                seen[(c.doc_id, c.chunk_id)].add(qkey[log.query_id])
    return seen


class Generality:
    """Share of the other questions about a passage's document for which the
    ranking returns the passage in its top K without it being relevant."""

    def __init__(self, seen: dict[tuple[str, str], set[str]], doc_questions: dict[str, set[str]],
                 qkey: dict[str, str], query_doc: dict[str, str]):
        self.seen, self.doc_questions, self.qkey, self.query_doc = seen, doc_questions, qkey, query_doc

    def __call__(self, c: runlog.Candidate, query_id: str) -> float:
        own = self.qkey[query_id] if c.doc_id == self.query_doc[query_id] else None
        others = len(self.doc_questions.get(c.doc_id, ())) - (own is not None)
        if others <= 0:
            return 0.0
        qs = self.seen.get((c.doc_id, c.chunk_id), set())
        return (len(qs) - (own in qs)) / others

    def top(self, ranked: Sequence[runlog.Candidate], query_id: str) -> float:
        top = ranked[:K]
        return sum(self(c, query_id) for c in top) / len(top) if top else 0.0


# --- demotions ----------------------------------------------------------------


def mechanism(p: runlog.Candidate, entrants: Sequence[runlog.Candidate], reranked: Sequence[runlog.Candidate],
              doc_id: str, spans: Sequence[tuple[int, int]]) -> str:
    """Why a relevant passage left the top K; ``spans`` are the query's merged gold spans."""
    gold_part = intersect_intervals([(p.start, p.end)], spans)
    after = merge_intervals((c.start, c.end) for c in reranked if c.doc_id == doc_id)
    if intersection_length(gold_part, after) >= total_length(gold_part):
        return "no_loss"
    own = [(s, e) for s, e in spans if s < p.end and p.start < e]
    if any(_overlaps(c, doc_id, own) for c in entrants):
        return "same_span"
    if any(_overlaps(c, doc_id, spans) for c in entrants):
        return "other_span"
    if any(c.doc_id != doc_id for c in entrants):
        return "other_doc"
    return "same_doc"


def mark_siblings(rows: Sequence[dict], text_of: Callable[[dict], str]) -> None:
    """Sets query_spans, sibling_found and duplicate_found on the span rows of one query."""
    norm = [re.sub(r"[^a-z0-9]", "", text_of(r).lower()) for r in rows]
    for i, r in enumerate(rows):
        found = [j for j, o in enumerate(rows) if j != i and not o["missed"]]
        r["query_spans"] = len(rows)
        r["sibling_found"] = int(bool(found))
        r["duplicate_found"] = int(bool(norm[i]) and any(norm[i] in norm[j] for j in found))


def is_fragment(start: int, end: int, trimmed_spans: Sequence[tuple[int, int]]) -> bool:
    """No gold span the passage overlaps lies whole in it."""
    own = [(s, e) for s, e in trimmed_spans if s < end and start < e]
    return bool(own) and not any(start <= s and e <= end for s, e in own)


def _mean(xs: Sequence[float]) -> float | str:
    return round(sum(xs) / len(xs), 4) if xs else ""


def passage_cases(logged: runlog.LoggedFile, spans: dict[str, list[tuple[int, int]]],
                  trimmed: dict[str, list[tuple[int, int]]], generality: Generality, feats: TextFeatures,
                  qwords: dict[str, set[str]], twords: dict[str, set[str]],
                  pool: dict[str, list] | None = None) -> list[dict]:
    """Every gold-overlapping passage of the first-stage top K: demoted (case) or kept (control).

    For queries with a demotion, the non-relevant passages at first-stage
    ranks K+1 to the rerank depth (the pool the reranker lifts from) are
    appended to the columns of ``pool``."""
    out = []
    for log in logged.logs:
        doc, sp, qid = log.doc_id, spans[log.query_id], log.query_id
        first = runlog.ranking(log, False)[:K]
        reranked = runlog.ranking(log, True)[:K]
        first_ids = {c.chunk_id for c in first}
        kept_ids = {c.chunk_id for c in reranked}
        entrants = [c for c in reranked if c.chunk_id not in first_ids]
        nongold = [c for c in entrants if not _overlaps(c, doc, sp)]
        any_demoted = False
        for c in first:
            if c.doc_id != doc:
                continue
            overlap = intersection_length([(c.start, c.end)], sp)
            if not overlap:
                continue
            demoted = c.chunk_id not in kept_ids
            any_demoted |= demoted
            row = {"query_id": qid, "doc_id": doc, "chunking": logged.chunking, "retriever": logged.retriever,
                   "start": c.start, "end": c.end, "first_rank": c.rank, "rerank_rank": c.rerank_rank,
                   "demoted": int(demoted), "length": c.end - c.start,
                   "gold_share": round(overlap / max(1, c.end - c.start), 4),
                   "fragment": int(is_fragment(c.start, c.end, trimmed[qid]))}
            if demoted:
                mech = mechanism(c, entrants, reranked, doc, sp)
                row.update({"mechanism": mech, "n_entrants": len(entrants),
                            "n_gold_entrants": len(entrants) - len(nongold)})
                if mech in NONGOLD:
                    covs = [x for e in nongold if (x := feats.coverage(e.doc_id, e.start, e.end, qwords[qid])) is not None]
                    tcovs = [x for e in nongold if (x := feats.coverage(e.doc_id, e.start, e.end, twords[qid])) is not None]
                    row.update({
                        "entrant_generality": _mean([generality(e, qid) for e in nongold]),
                        "entrant_lawyer": int(any(feats.lawyer(e.doc_id, e.start, e.end) for e in nongold)),
                        "entrant_query_coverage": _mean(covs), "entrant_template_coverage": _mean(tcovs),
                        "entrant_position": _mean([feats.position(e.doc_id, e.start) for e in nongold])})
            out.append(row)
        if pool is not None and any_demoted:
            for c in log.candidates:
                if c.rerank_rank is None or c.rank <= K or _overlaps(c, doc, sp):
                    continue
                cov = feats.coverage(c.doc_id, c.start, c.end, qwords[qid])
                tcov = feats.coverage(c.doc_id, c.start, c.end, twords[qid])
                for col, value in zip(POOL_COLUMNS, (
                        doc, logged.chunking, float(c.chunk_id in kept_ids), generality(c, qid),
                        float(feats.lawyer(c.doc_id, c.start, c.end)), float(c.doc_id != doc),
                        np.nan if cov is None else cov, np.nan if tcov is None else tcov,
                        feats.position(c.doc_id, c.start), float(c.end - c.start))):
                    pool[col].append(value)
    return out


# --- statistics ---------------------------------------------------------------


class DocBootstrap:
    """Percentile intervals for means of per-case values, resampling documents."""

    def __init__(self, doc_ids: Iterable[str], n_boot: int, seed: int):
        docs = sorted(set(doc_ids))
        self.index = {d: i for i, d in enumerate(docs)}
        n = len(docs)
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)

    def _draws(self, docs: Sequence[str], x: np.ndarray) -> np.ndarray:
        idx = np.fromiter((self.index[d] for d in docs), dtype=np.int64, count=len(docs))
        n_docs = len(self.index)
        sums = self.weights @ np.bincount(idx, weights=x, minlength=n_docs)
        counts = self.weights @ np.bincount(idx, minlength=n_docs).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, sums / counts, np.nan)

    @staticmethod
    def _interval(draws: np.ndarray) -> tuple[float, float]:
        if np.all(np.isnan(draws)):
            return float("nan"), float("nan")
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        return float(lo), float(hi)

    def compare(self, case_docs: Sequence[str], case_x: Sequence[float],
                control_docs: Sequence[str] = (), control_x: Sequence[float] = ()) -> dict:
        """Case mean, control mean (if any) and their difference, with intervals."""
        cx = np.asarray(case_x, dtype=float)
        row = {"n_cases": len(cx), "n_controls": len(control_x)}
        if not len(cx):
            return row
        cd = self._draws(case_docs, cx)
        row["case"] = float(cx.mean())
        row["case_lo"], row["case_hi"] = self._interval(cd)
        if len(control_x):
            kx = np.asarray(control_x, dtype=float)
            kd = self._draws(control_docs, kx)
            row["control"] = float(kx.mean())
            row["control_lo"], row["control_hi"] = self._interval(kd)
            row["diff"] = row["case"] - row["control"]
            row["diff_lo"], row["diff_hi"] = self._interval(cd - kd)
        return row


def _values(rows: Sequence[dict], field: str) -> tuple[list[str], list[float]]:
    pairs = [(r["doc_id"], float(r[field])) for r in rows if r.get(field, "") not in ("", None)]
    return [d for d, _ in pairs], [x for _, x in pairs]


def case_control(boot: DocBootstrap, cases: Sequence[dict], controls: Sequence[dict], field: str) -> dict:
    cd, cx = _values(cases, field)
    kd, kx = _values(controls, field)
    return boot.compare(cd, cx, kd, kx)


def _rounded(row: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def _span_indicators(dataset: str) -> list[str]:
    corpus = MAIN_SCOPE[dataset] == "corpus"
    return [i for i in SPAN_INDICATORS if corpus or i not in ("doc_never", "doc_hit_share")]


def indicator_rows(dataset: str, boot: DocBootstrap, passages: list[dict], spans: list[dict]) -> list[dict]:
    rows = []
    for chunking in ("all",) + DEMOTED_CHUNKINGS:
        sel = [r for r in passages if chunking in ("all", r["chunking"])]
        cases = [r for r in sel if r["demoted"]]
        controls = [r for r in sel if not r["demoted"]]
        for ind in PASSAGE_INDICATORS:
            rows.append({"dataset": dataset, "analysis": "demoted", "chunking": chunking, "indicator": ind,
                         **case_control(boot, cases, controls, ind)})
    cases = [r for r in spans if r["missed"]]
    controls = [r for r in spans if not r["missed"]]
    for ind in _span_indicators(dataset):
        rows.append({"dataset": dataset, "analysis": "missed", "chunking": "all", "indicator": ind,
                     **case_control(boot, cases, controls, ind)})
    return [_rounded(r) for r in rows]


def mechanism_rows(dataset: str, boot: DocBootstrap, passages: list[dict], retrievers: Sequence[str]) -> list[dict]:
    rows = []
    groups = [("all", "all")] + [(c, "all") for c in DEMOTED_CHUNKINGS] + [(c, r) for c in DEMOTED_CHUNKINGS for r in retrievers]
    for chunking, retriever in groups:
        demoted = [r for r in passages if r["demoted"] and chunking in ("all", r["chunking"])
                   and retriever in ("all", r["retriever"])]
        docs = [r["doc_id"] for r in demoted]
        for m in MECHANISMS:
            s = boot.compare(docs, [float(r["mechanism"] == m) for r in demoted])
            rows.append({"dataset": dataset, "chunking": chunking, "retriever": retriever, "measure": m,
                         "base": "demoted", "n": len(demoted), "share": s.get("case"),
                         "lo": s.get("case_lo"), "hi": s.get("case_hi")})
        nongold = [r for r in demoted if r["mechanism"] in NONGOLD]
        for measure in ENTRANT_MEASURES:
            d, x = _values(nongold, measure)
            s = boot.compare(d, x)
            rows.append({"dataset": dataset, "chunking": chunking, "retriever": retriever, "measure": measure,
                         "base": "nongold", "n": len(x), "share": s.get("case"),
                         "lo": s.get("case_lo"), "hi": s.get("case_hi")})
    return [_rounded(r) for r in rows]


def selection_rows(dataset: str, boot: DocBootstrap, pool: dict[str, list]) -> list[dict]:
    """Pool passages the reranker lifts into the top K against those it leaves."""
    if not pool.get("doc_id"):
        return []
    docs = np.asarray(pool["doc_id"], dtype=object)
    chunking = np.asarray(pool["chunking"], dtype=object)
    entered = np.asarray(pool["entered"]) == 1.0
    other = np.asarray(pool["other_doc"]) == 1.0
    corpus = MAIN_SCOPE[dataset] == "corpus"
    rows = []
    for subset in ("all", "same_doc") if corpus else ("all",):
        for ch in ("all",) + DEMOTED_CHUNKINGS:
            sel = np.ones(len(docs), bool) if ch == "all" else chunking == ch
            if subset == "same_doc":
                sel &= ~other
            for attr in POOL_ATTRIBUTES:
                if attr == "other_doc" and (not corpus or subset == "same_doc"):
                    continue
                x = np.asarray(pool[attr], dtype=float)
                ok = sel & ~np.isnan(x)
                a, b = ok & entered, ok & ~entered
                rows.append(_rounded({"dataset": dataset, "chunking": ch, "pool": subset, "attribute": attr,
                                      **boot.compare(docs[a], x[a], docs[b], x[b])}))
    return rows


def category_rows(dataset: str, boot: DocBootstrap, passages: list[dict], spans: list[dict]) -> list[dict]:
    rows = []
    for cat in sorted({r["category"] for r in passages} | {r["category"] for r in spans}):
        demoted = [r for r in passages if r["category"] == cat and r["demoted"]]
        kept = [r for r in passages if r["category"] == cat and not r["demoted"]]
        docs = [r["doc_id"] for r in demoted]
        for m in MECHANISMS:
            rows.append({"dataset": dataset, "category": cat, "analysis": "mechanism", "measure": m,
                         **boot.compare(docs, [float(r["mechanism"] == m) for r in demoted])})
        nongold = [r for r in demoted if r["mechanism"] in NONGOLD]
        for measure in ENTRANT_MEASURES:
            rows.append({"dataset": dataset, "category": cat, "analysis": "mechanism", "measure": measure,
                         **boot.compare(*_values(nongold, measure))})
        for ind in PASSAGE_INDICATORS[:5]:
            rows.append({"dataset": dataset, "category": cat, "analysis": "demoted", "measure": ind,
                         **case_control(boot, demoted, kept, ind)})
        in_cat = [r for r in spans if r["category"] == cat]
        rows.append({"dataset": dataset, "category": cat, "analysis": "missed", "measure": "miss_rate",
                     **boot.compare([r["doc_id"] for r in in_cat], [float(r["missed"]) for r in in_cat])})
        missed = [r for r in in_cat if r["missed"]]
        found = [r for r in in_cat if not r["missed"]]
        for ind in _span_indicators(dataset):
            rows.append({"dataset": dataset, "category": cat, "analysis": "missed", "measure": ind,
                         **case_control(boot, missed, found, ind)})
    return [_rounded(r) for r in rows]


# --- scan ---------------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_sample(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sample_rows(dataset: str, sample_dir: Path, passages: list[dict], spans: list[dict]) -> list[dict]:
    """The automatic indicators of the sampled cases (annotations/o11), matched by key."""
    by_passage = {(r["query_id"], r["chunking"], r["retriever"], r["first_rank"]): r for r in passages if r["demoted"]}
    by_span = {(r["query_id"], r["span_start"], r["span_end"]): r for r in spans}
    out = []
    for s in read_sample(sample_dir / "demoted.csv"):
        if s["dataset"] == dataset:
            r = by_passage.get((s["query_id"], s["chunking"], s["retriever"], int(s["first_rank"])))
            out.append({"sample_id": s["sample_id"], "kind": "demoted", **(r or {"matched": 0})})
    for s in read_sample(sample_dir / "missed.csv"):
        if s["dataset"] == dataset:
            r = by_span.get((s["query_id"], int(s["span_start"]), int(s["span_end"])))
            out.append({"sample_id": s["sample_id"], "kind": "missed", **(r or {"matched": 0})})
    return out


def analyse_dataset(dataset: str, run_dir: Path, out_dir: Path, sample_dir: Path, n_boot: int, seed: int,
                    log: Callable[[str], None]) -> None:
    from src.eval.run_experiments import load_dataset, passages as build_passages

    started = time.time()
    run_config = runlog.read_run_config(run_dir)
    config = run_config["config"]
    gold = {qid: q for (ds, qid), q in runlog.read_gold(run_dir / runlog.GOLD_FILE).items() if ds == dataset}
    documents, _ = load_dataset(dataset, run_config.get("subset"))
    texts = {d: doc.text for d, doc in documents.items()}
    gold_docs = sorted({q.doc_id for q in gold.values()})
    log(f"error_causes: {dataset}: {len(gold)} queries, {len(gold_docs)} gold documents, run {run_dir}")

    extractions = {}
    for i, d in enumerate(gold_docs, 1):
        extractions[d] = defs.extract(documents[d])
        if i % 100 == 0 or i == len(gold_docs):
            log(f"error_causes: {dataset}: definitions and references {i}/{len(gold_docs)} ({time.time() - started:.0f} s)")
    generic = generic_terms(extractions[d] for d in gold_docs)
    log(f"error_causes: {dataset}: {len(generic)} generic terms (defined in >= {GENERIC_TERM_DF:.0%} of documents): "
        + ", ".join(f"{t} {df:.2f}" for t, df in sorted(generic.items(), key=lambda kv: -kv[1])))
    feats = TextFeatures(texts, extractions, set(generic))

    spans = {qid: merge_intervals((g.start_char, g.end_char) for g in q.gold_spans) for qid, q in gold.items()}
    trimmed = {qid: [t for s, e in sp if (t := _trim_span(texts[gold[qid].doc_id], s, e))[0] < t[1]]
               for qid, sp in spans.items()}
    qkey = {qid: question_key(q.question, q.source) for qid, q in gold.items()}
    query_doc = {qid: q.doc_id for qid, q in gold.items()}
    doc_questions: dict[str, set[str]] = defaultdict(set)
    for qid, q in gold.items():
        doc_questions[q.doc_id].add(qkey[qid])
    qwords = {qid: content_words(question_core(q.question, q.source)) for qid, q in gold.items()}
    twords = {qid: template_words(q.question, q.source) for qid, q in gold.items()}
    n_doc_q = sorted(len(v) for v in doc_questions.values())
    log(f"error_causes: {dataset}: distinct questions per document: median {n_doc_q[len(n_doc_q) // 2]}, "
        f"min {n_doc_q[0]}, max {n_doc_q[-1]}; questions without content words: {sum(not w for w in qwords.values())}, "
        f"without template words: {sum(not w for w in twords.values())}")

    covered: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_hits, n_rankings = Counter(), Counter()
    gen_slots: dict[str, list[float]] = defaultdict(list)
    passages: list[dict] = []
    pool: dict[str, list] = defaultdict(list)
    gen_rows: list[dict] = []
    files = [f for f in runlog.logged_files(run_dir, config) if f.dataset == dataset]
    retrievers = list(dict.fromkeys(f.retriever for f in files))
    for i, logged in enumerate(files, 1):
        gen = {}
        for rerank in logged.rerank_settings:
            for qlog in logged.logs:
                top = runlog.ranking(qlog, rerank)[:MISS_DEPTH]
                covered[qlog.query_id] += [(c.start, c.end) for c in top if c.doc_id == qlog.doc_id]
                doc_hits[qlog.query_id] += any(c.doc_id == qlog.doc_id for c in top)
                n_rankings[qlog.query_id] += 1
            if logged.chunking in DEMOTED_CHUNKINGS:
                gen[rerank] = Generality(irrelevant_appearances(logged.logs, rerank, qkey, spans), doc_questions,
                                         qkey, query_doc)
                for qlog in logged.logs:
                    gen_slots[qlog.query_id].append(gen[rerank].top(runlog.ranking(qlog, rerank), qlog.query_id))
        if logged.chunking in DEMOTED_CHUNKINGS and {False, True} <= set(logged.rerank_settings):
            n_pool = len(pool["doc_id"])
            rows = passage_cases(logged, spans, trimmed, gen[True], feats, qwords, twords, pool)
            for r in rows:
                q = gold[r["query_id"]]
                r.update({"dataset": dataset, "source": q.source, "category": category_of(dataset, r["query_id"], q.source),
                          **feats.row(r["doc_id"], r["start"], r["end"], qwords[r["query_id"]])})
            passages += rows
            first = [gen[False].top(runlog.ranking(q, False), q.query_id) for q in logged.logs]
            after = [gen[True].top(runlog.ranking(q, True), q.query_id) for q in logged.logs]
            gen_rows.append({"chunking": logged.chunking, "retriever": logged.retriever,
                             "docs": [q.doc_id for q in logged.logs], "first": first, "after": after})
            n_dem = sum(r["demoted"] for r in rows)
            log(f"error_causes: {dataset} {logged.chunking} {logged.retriever}: {n_dem} demoted, {len(rows) - n_dem} kept, "
                f"{len(pool['doc_id']) - n_pool} pool passages; top-{K} generality {np.mean(first):.3f} first stage, "
                f"{np.mean(after):.3f} reranked")
        log(f"error_causes: {dataset}: file {i}/{len(files)} ({time.time() - started:.0f} s)")

    containment = {}
    for chunking in SPAN_CHUNKINGS:
        by_doc = defaultdict(list)
        for c in build_passages({d: documents[d] for d in gold_docs}, chunking, config):
            by_doc[c.doc_id].append(c)
        containment[chunking] = {d: _Containment(cs) for d, cs in by_doc.items()}
        log(f"error_causes: {dataset}: {chunking} passages built ({time.time() - started:.0f} s)")

    span_rows = []
    for qid, q in gold.items():
        query_rows = []
        merged_cov = merge_intervals(covered.get(qid, []))
        doc_share = doc_hits[qid] / n_rankings[qid] if n_rankings[qid] else 0.0
        for s, e in spans[qid]:
            ts, te = _trim_span(texts[q.doc_id], s, e)
            if te <= ts:
                continue
            row = {"dataset": dataset, "source": q.source, "category": category_of(dataset, qid, q.source),
                   "query_id": qid, "doc_id": q.doc_id, "span_start": s, "span_end": e,
                   "missed": int(intersection_length([(s, e)], merged_cov) == 0), "span_len": te - ts,
                   "generality_top5": _mean(gen_slots[qid]),
                   "doc_hit_share": round(doc_share, 4), "doc_never": int(doc_hits[qid] == 0),
                   **feats.row(q.doc_id, ts, te, qwords[qid])}
            for chunking in SPAN_CHUNKINGS:
                cont = containment[chunking].get(q.doc_id)
                row[f"fragment_{chunking}"] = int(not (cont and cont.contains(ts, te)))
            query_rows.append(row)
        mark_siblings(query_rows, lambda r: texts[r["doc_id"]][r["span_start"]:r["span_end"]])
        span_rows += query_rows

    n_dem = sum(r["demoted"] for r in passages)
    n_missed = sum(r["missed"] for r in span_rows)
    log(f"error_causes: {dataset}: {n_dem} demoted and {len(passages) - n_dem} kept passages; "
        f"{n_missed} missed of {len(span_rows)} spans; {len(pool['doc_id'])} pool passages")

    boot = DocBootstrap(gold_docs, n_boot, seed)
    out = out_dir / dataset
    write_csv(out / "demoted_cases.csv", passages, CASE_FIELDS)
    write_csv(out / "missed_spans.csv", span_rows, SPAN_FIELDS)
    write_csv(out / "indicators.csv", indicator_rows(dataset, boot, passages, span_rows), INDICATOR_FIELDS)
    write_csv(out / "selection.csv", selection_rows(dataset, boot, pool), SELECTION_FIELDS)
    log(f"error_causes: {dataset}: indicators and selection written ({time.time() - started:.0f} s)")
    mech = mechanism_rows(dataset, boot, passages, retrievers)
    write_csv(out / "mechanisms.csv", mech, MECHANISM_FIELDS)
    write_csv(out / "by_category.csv", category_rows(dataset, boot, passages, span_rows), CATEGORY_FIELDS)
    general = []
    for g in gen_rows:
        diff = boot.compare(g["docs"], np.subtract(g["after"], g["first"]))
        general.append(_rounded({"dataset": dataset, "chunking": g["chunking"], "retriever": g["retriever"],
                                 "n_queries": len(g["docs"]), "first_stage": float(np.mean(g["first"])),
                                 "reranked": float(np.mean(g["after"])), "diff": diff["case"],
                                 "diff_lo": diff["case_lo"], "diff_hi": diff["case_hi"]}))
    write_csv(out / "generality.csv", general, GENERALITY_FIELDS)
    sample = sample_rows(dataset, sample_dir, passages, span_rows)
    write_csv(out / "sample_auto.csv", sample, list(dict.fromkeys(["sample_id", "kind", "matched"] + CASE_FIELDS + SPAN_FIELDS)))
    unmatched = [r["sample_id"] for r in sample if r.get("matched") == 0]
    log(f"error_causes: {dataset}: {len(sample)} sampled cases, unmatched: {unmatched or 'none'}")

    for r in mech:
        if r["chunking"] == "all":
            log(f"error_causes: {dataset} {r['measure']:<22} ({r['base']}, n={r['n']}): {r['share']} [{r['lo']}, {r['hi']}]")
    log(f"error_causes: {dataset}: done in {time.time() - started:.0f} s; wrote {out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--doc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=list(MAIN_SCOPE), choices=list(MAIN_SCOPE))
    parser.add_argument("--samples", type=Path, default=Path("annotations/o11"))
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    log = lambda msg: print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)  # noqa: E731
    runs = {"corpus": args.corpus, "document": args.doc}
    for dataset in args.datasets:
        analyse_dataset(dataset, runs[MAIN_SCOPE[dataset]], args.out, args.samples, args.n_boot, args.seed, log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
