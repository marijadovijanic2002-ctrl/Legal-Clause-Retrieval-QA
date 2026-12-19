from collections import defaultdict

import numpy as np

from src.chunking import definitions as defs
from src.data.schema import Document
from src.eval import error_causes as ec
from src.eval.runlog import Candidate, LoggedFile, QueryLog

SPANS = [(100, 300), (900, 950)]


def cand(rank, start, rerank_rank, doc="d", length=100):
    return Candidate(rank=rank, chunk_id=f"{doc}:{start}", doc_id=doc, start=start, end=start + length, score=1.0,
                     rerank_rank=rerank_rank, rerank_score=None if rerank_rank is None else -float(rerank_rank))


def test_question_core_drops_templates():
    cuad = ('Highlight the parts (if any) of this contract related to "Anti-Assignment" that should be reviewed '
            'by a lawyer. Details: Is consent required if the contract is assigned?')
    assert ec.question_core(cuad, "cuad") == "Anti-Assignment Is consent required if the contract is assigned?"
    lbr = "Consider the Supply Agreement between A and B; Is there a cap on liability?"
    assert ec.question_core(lbr, "legalbenchrag_cuad") == "Is there a cap on liability?"
    assert ec.template_words(lbr, "legalbenchrag_cuad") == {"consid", "supply"}
    assert ec.template_words(cuad, "cuad") == {"highli", "part", "relate", "review", "lawyer", "detail"}


def test_content_words_stem_and_drop_stop_and_contract_words():
    words = ec.content_words("Is consent of the Party required for assignment of this Agreement?")
    assert words == {"consen", "requir", "assign"}
    assert ec.stem("liabilities") == ec.stem("liability") == "liabil"
    assert ec.query_coverage({"assign", "consen"}, ec.content_words("may not be assigned")) == 0.5
    assert ec.query_coverage(set(), {"x"}) is None


def test_mechanism_order():
    p = cand(1, 100, 7)  # demoted relevant passage, gold [100, 200)
    filler = [cand(r, 2000 + 100 * r, r) for r in range(2, 5)]
    # The reranked top K still covers p's gold characters: nothing is lost.
    cover = Candidate(9, "d:x", "d", 50, 250, 1.0, 1)
    assert ec.mechanism(p, [cover], [cover] + filler, "d", SPANS) == "no_loss"
    # Another piece of the same span enters.
    same = cand(8, 200, 1)
    assert ec.mechanism(p, [same], [same] + filler, "d", SPANS) == "same_span"
    other = cand(8, 880, 1)
    assert ec.mechanism(p, [other], [other] + filler, "d", SPANS) == "other_span"
    foreign = cand(8, 100, 1, doc="e")  # same offsets, other document: not relevant
    nongold = cand(9, 5000, 2)
    assert ec.mechanism(p, [foreign, nongold], [foreign, nongold] + filler, "d", SPANS) == "other_doc"
    assert ec.mechanism(p, [nongold], [nongold] + filler, "d", SPANS) == "same_doc"


def test_mark_siblings_finds_repeated_mentions():
    texts = ["Electric City of Illinois LLC (the Distributor)", "Electric City of Illinois L.L.C.", "Beta", "ACME"]
    rows = [{"i": i, "missed": int(i > 0)} for i in range(4)]
    ec.mark_siblings(rows, lambda r: texts[r["i"]])
    assert [(r["query_spans"], r["sibling_found"], r["duplicate_found"]) for r in rows] == [
        (4, 0, 0), (4, 1, 1), (4, 1, 0), (4, 1, 0)]


def test_fragment_when_no_overlapped_span_is_whole():
    assert ec.is_fragment(100, 200, [(150, 250)])
    assert not ec.is_fragment(100, 300, [(150, 250), (290, 400)])  # one whole span is enough
    assert not ec.is_fragment(0, 50, [(150, 250)])  # overlaps nothing


def test_generality_leaves_out_own_question_and_relevant_appearances():
    p = cand(1, 0, 1)
    logs = [QueryLog("cuad", f"q{i}", "cuad", "d", [p, cand(2, 1000 * (i + 1), 2)], 1.0, 1.0) for i in range(4)]
    qkey = {"q0": "a", "q1": "b", "q2": "c", "q3": "c"}
    spans = {"q0": [(0, 50)], "q1": [], "q2": [], "q3": []}  # p answers q0 only
    seen = ec.irrelevant_appearances(logs, True, qkey, spans)
    assert seen[("d", "d:0")] == {"b", "c"}
    gen = ec.Generality(seen, {"d": {"a", "b", "c"}, "e": {"x", "y"}}, qkey, {q: "d" for q in qkey})
    assert gen(p, "q1") == 0.5  # of the other questions (a, c), p is an irrelevant answer to c
    assert gen(p, "q0") == 1.0  # irrelevant for both b and c
    assert gen(cand(1, 0, 1, doc="e"), "q1") == 0.0
    assert gen.top([p], "q1") == 0.5


def test_passage_cases_split_demoted_and_kept():
    text = "x" * 6000
    lawyer_text = "The prevailing party shall recover reasonable attorneys' fees."
    text = text[:5500] + lawyer_text + text[5500 + len(lawyer_text):]
    first = [cand(1, 100, 7), cand(2, 200, 1)] + [cand(r, 1000 * r, r) for r in range(3, 6)]
    lawyer = cand(6, 5500, 2)
    log = QueryLog("cuad", "q", "cuad", "d", first + [lawyer] + [cand(7, 5800, 8), cand(8, 150, None)], 1.0, 1.0)
    feats = ec.TextFeatures({"d": text}, {}, set())
    gen = ec.Generality({}, {"d": {"k"}}, {"q": "k"}, {"q": "d"})
    pool = defaultdict(list)
    rows = ec.passage_cases(LoggedFile("cuad", "naive", "bm25", [log], [False, True]), {"q": SPANS},
                            {"q": SPANS}, gen, feats, {"q": {"fee", "cap"}}, {"q": {"prevai", "lawyer"}}, pool)
    by_start = {r["start"]: r for r in rows}
    assert set(by_start) == {100, 200}
    assert by_start[200]["demoted"] == 0 and "mechanism" not in by_start[200]
    demoted = by_start[100]
    assert demoted["demoted"] == 1 and demoted["first_rank"] == 1 and demoted["rerank_rank"] == 7
    # The entrant (rank 6) is not relevant and mentions attorneys' fees.
    assert demoted["mechanism"] == "same_doc"
    assert demoted["entrant_lawyer"] == 1 and demoted["entrant_query_coverage"] == 0.5
    assert demoted["entrant_generality"] == 0.0 and demoted["entrant_template_coverage"] == 0.5
    assert demoted["fragment"] == 1 and demoted["gold_share"] == 1.0
    # Pool: non-relevant passages at first-stage ranks 6..50 (rank 8 has no rerank score).
    assert pool["entered"] == [1.0, 0.0] and pool["lawyer"] == [1.0, 0.0]
    assert pool["length"] == [100.0, 100.0] and pool["template_coverage"] == [0.5, 0.0]
    assert pool["position"] == [5500 / 6000, 5800 / 6000] and demoted["entrant_position"] == round(5500 / 6000, 4)


def test_selection_rows_compare_entrants_with_the_rest():
    boot = ec.DocBootstrap(["a", "b"], n_boot=500, seed=0)
    pool = {"doc_id": ["a", "a", "b", "b"], "chunking": ["naive"] * 4, "entered": [1.0, 0.0, 1.0, 0.0],
            "generality": [0.5, 0.1, 0.3, 0.1], "lawyer": [1.0, 0.0, 0.0, 0.0], "other_doc": [0.0] * 4,
            "query_coverage": [0.5, float("nan"), 0.5, 0.0], "template_coverage": [0.0] * 4, "position": [0.0] * 4,
            "length": [100.0] * 4}
    rows = {(r["chunking"], r["attribute"]): r for r in ec.selection_rows("cuad", boot, pool)}
    assert {r["pool"] for r in ec.selection_rows("legalbenchrag", boot, pool)} == {"all", "same_doc"}
    assert ("all", "other_doc") not in rows  # document scope
    assert rows[("all", "generality")]["case"] == 0.4 and rows[("all", "generality")]["control"] == 0.1
    assert rows[("naive", "query_coverage")]["n_controls"] == 1  # NaN is left out
    assert rows[("struct_a", "lawyer")]["n_cases"] == 0


CONTRACT = ('1. Definitions.\n\n"Licensed Product" means the widget sold by Licensor.\n\n'
            '2. License.\n\nLicensor grants Licensee a license to the Licensed Product, subject to Section 3.\n\n'
            '3. Limits.\n\nLicensee may not sublicense.\n')


def test_external_definition_and_reference():
    ext = defs.extract(Document("d", CONTRACT, "cuad"))
    s, e = CONTRACT.index("Licensor grants"), CONTRACT.index("3. Limits")
    assert ec.external_definition(ext, CONTRACT, s, e, set())
    assert not ec.external_definition(ext, CONTRACT, s, e, {"Licensed Product"})  # generic terms do not count
    assert not ec.external_definition(ext, CONTRACT, 0, len(CONTRACT), set())  # the definition is inside
    assert ec.external_reference(ext, s, e)
    assert not ec.external_reference(ext, s, len(CONTRACT))  # the target is inside


def test_generic_terms_by_document_frequency():
    a = defs.extract(Document("a", '"Agreement" means this. "Term" means a year.', "cuad"))
    b = defs.extract(Document("b", '"Agreement" means this.', "cuad"))
    assert ec.generic_terms([a, b], min_df=0.6) == {"Agreement": 1.0}


def test_doc_bootstrap_means_and_difference():
    boot = ec.DocBootstrap(["a", "b", "c"], n_boot=2000, seed=0)
    row = boot.compare(["a", "a", "b"], [1, 0, 1], ["c", "c"], [0, 0])
    assert row["n_cases"] == 3 and row["n_controls"] == 2
    assert np.isclose(row["case"], 2 / 3) and row["control"] == 0
    assert np.isclose(row["diff"], 2 / 3)
    assert row["case_lo"] <= row["case"] <= row["case_hi"]
    assert boot.compare([], []) == {"n_cases": 0, "n_controls": 0}


def test_sample_rows_match_by_key(tmp_path):
    (tmp_path / "demoted.csv").write_text(
        "sample_id,dataset,query_id,chunking,retriever,first_rank\n"
        "demoted-001,cuad,q,naive,bm25,1\ndemoted-002,cuad,q,naive,bm25,4\ndemoted-003,legalbenchrag,r,naive,bm25,1\n",
        encoding="utf-8")
    (tmp_path / "missed.csv").write_text(
        "sample_id,dataset,query_id,span_start,span_end\nmissed-001,cuad,q,900,950\n", encoding="utf-8")
    passages = [{"query_id": "q", "chunking": "naive", "retriever": "bm25", "first_rank": 1, "demoted": 1, "mechanism": "same_doc"}]
    spans = [{"query_id": "q", "span_start": 900, "span_end": 950, "missed": 1}]
    rows = ec.sample_rows("cuad", tmp_path, passages, spans)
    assert [(r["sample_id"], r.get("mechanism"), r.get("matched")) for r in rows] == [
        ("demoted-001", "same_doc", None), ("demoted-002", None, 0), ("missed-001", None, None)]
    assert rows[2]["missed"] == 1
