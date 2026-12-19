from src.data.schema import Document, GoldSpan, Query
from src.eval import miss_examples as me
from src.eval.runlog import Candidate, LoggedFile, QueryLog

RULE = "Neither party may assign this Agreement or any rights hereunder to any third party without the prior written consent of the other party, "
QUAL = "except that either party may assign this Agreement to an Affiliate without such consent."
TEXT = "x" * 1000 + RULE + QUAL + " " + "y" * 3000
SPAN = (1000, 1000 + len(RULE) + len(QUAL))
QUAL_START = 1000 + len(RULE)


def test_qualifications_run_from_cue_to_clause_end():
    t = "Fees are due in 30 days, except for amounts disputed in good faith. Payment per Section 2.1 of Exhibit A applies; unless waived."
    quals = me.qualifications(t, 0, len(t))
    assert [(q["kind"], t[q["start"]:q["end"]]) for q in quals] == [
        ("exception", "except for amounts disputed in good faith."),
        ("cross_reference", "Section 2.1 of Exhibit A applies;"),
    ]  # "unless waived." is shorter than QUALIFIER_MIN_CHARS


def test_cue_inside_earlier_qualification_is_skipped():
    t = "The cap does not apply, except for claims under Section 9 (Indemnity) or for gross negligence of a party."
    quals = me.qualifications(t, 0, len(t))
    assert [q["kind"] for q in quals] == ["exception"]


def test_rule_found_and_qualification_missed():
    qual = (QUAL_START, SPAN[1])
    assert me.misses_qualification([(900, QUAL_START)], SPAN, qual) == (True, True)
    assert me.misses_qualification([(900, QUAL_START + 1)], SPAN, qual) == (True, False)
    assert me.misses_qualification([(1000, 1050)], SPAN, qual) == (False, False)  # too little of the rule


def make_log(cands, rerank):
    return QueryLog("cuad", "c1__Anti-Assignment", "cuad", "doc", cands, first_stage_ms=1.0,
                    rerank_ms=1.0 if rerank else None)


def test_scan_reports_configurations_that_miss_only_the_qualification():
    gold = {("cuad", "c1__Anti-Assignment"): Query("c1__Anti-Assignment", "doc", "?", [GoldSpan(*SPAN)], "cuad")}
    documents = {"doc": Document("doc", TEXT, "cuad")}
    # rank 1 covers the rule up to the qualification; rank 2 covers the qualification.
    cands = [Candidate(1, "a", "doc", 900, QUAL_START, 1.0, rerank_rank=1, rerank_score=2.0),
             Candidate(2, "b", "doc", QUAL_START, QUAL_START + 300, 0.5, rerank_rank=2, rerank_score=1.0)]
    files = [LoggedFile("cuad", "naive", "bm25", [make_log(cands, True)], [False, True])]
    rows = me.scan(gold, "cuad", documents, files, budget=QUAL_START - 900, log=lambda m: None)
    assert len(rows) == 1
    row = rows[0]
    assert row["category"] == "Anti-Assignment" and row["kind"] == "exception"
    assert row["n_missed"] == 2 and row["n_rule_found"] == 2 and row["fixed_rerank_missed"] == 1
    assert row["first_config"] == "fixed/BM25/rerank"
    assert row["position_pct"] == round(100 * QUAL_START / len(TEXT), 1)
    assert row["excerpt"].startswith("except that either party")
    # A larger budget reaches the qualification: nothing is missed.
    assert me.scan(gold, "cuad", documents, files, budget=5000, log=lambda m: None) == []


def test_select_one_per_slot_and_document():
    base = {"dataset": "cuad", "source": "cuad", "kind": "exception", "n_rule_found": 4, "a_plain_missed": 0}
    rows = [
        {**base, "doc_id": "d1", "category": "Anti-Assignment", "excerpt": "except to an Affiliate", "n_missed": 1,
         "fixed_rerank_missed": 1},
        {**base, "doc_id": "d2", "category": "Anti-Assignment", "excerpt": "except to an affiliate", "n_missed": 3,
         "fixed_rerank_missed": 1},
        {**base, "doc_id": "d2", "category": "Cap On Liability", "excerpt": "except for indemnity", "n_missed": 4,
         "fixed_rerank_missed": 0},
        {**base, "doc_id": "d3", "category": "Cap On Liability", "excerpt": "except for fraud", "n_missed": 1,
         "fixed_rerank_missed": 1},
    ]
    chosen = me.select(rows, seed=0)
    assert [(c["slot"], c["doc_id"]) for c in chosen] == [
        ("Exception for affiliates (anti-assignment)", "d2"),
        ("Carve-out from a limitation of liability", "d3"),
    ]


def test_excerpt_and_latex():
    assert me.excerpt("a  b\nc", 0, 6) == "a b c"
    long = "word " * 100
    ex = me.excerpt(long, 0, len(long), limit=20)
    assert ex.endswith(" ...") and len(ex) <= 24
    assert me.latex_escape('5% of "Fees" & costs ...') == r"5\% of `Fees' \& costs \ldots"
    row = {"slot": "Carve-out", "consequence": "Exposure understated.", "excerpt": "except for fraud", "dataset": "cuad",
           "category": "Cap On Liability", "source": "cuad", "position_pct": 41.26, "first_config": "fixed/BM25/rerank",
           "n_missed": 3, "n_rule_found": 8}
    tex = me.latex_table([row], 2500)
    assert r"\label{tab:disc-misses}" in tex and "41\\%" in tex and r"fixed/\allowbreak BM25/\allowbreak rerank (3 of 8)" in tex


def _expert_csv(tmp_path, rows):
    import csv

    path = tmp_path / "posledice_en.csv"
    fields = ["rb", "slot", "ugovor", "posledica_tacna", "verdict", "ispravka", "correction_en", "komentar", "comment_en"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def test_expert_verdicts_attach_and_replace_partly_correct_consequence(tmp_path):
    import pytest

    chosen = [{"slot": "S1", "doc_id": "d1", "consequence": "Authors' reading.", "excerpt": "except x", "dataset": "cuad",
               "category": "C", "source": "cuad", "position_pct": 10.0, "first_config": "fixed/BM25/rerank",
               "n_missed": 2, "n_rule_found": 3},
              {"slot": "S2", "doc_id": "d2", "consequence": "Second reading.", "excerpt": "unless y", "dataset": "cuad",
               "category": "C", "source": "cuad", "position_pct": 20.0, "first_config": "A/MPNet",
               "n_missed": 1, "n_rule_found": 1}]
    rows = [{"rb": "1", "slot": "S1", "ugovor": "d1", "posledica_tacna": "da", "verdict": "correct", "ispravka": "",
             "correction_en": "", "komentar": "k", "comment_en": "c"},
            {"rb": "2", "slot": "S2", "ugovor": "d2", "posledica_tacna": "delimično", "verdict": "partly correct",
             "ispravka": "i", "correction_en": "Fee & costs 10% missed.", "komentar": "k", "comment_en": "c"}]
    out = me.attach_expert(chosen, me.read_expert(_expert_csv(tmp_path, rows)))
    table = me.latex_table_expert(out, 2500)
    assert r"& \emph{yes:} Authors' reading." in table
    assert r"& \emph{partly:} Fee \& costs 10\% missed." in table and "Second reading." not in table
    with pytest.raises(ValueError, match="not selected example"):
        me.attach_expert(chosen[::-1], me.read_expert(_expert_csv(tmp_path, rows)))
    rows[0]["correction_en"] = "x"  # a correction without the verdict 'partly correct'
    with pytest.raises(ValueError, match="exactly when"):
        me.read_expert(_expert_csv(tmp_path, rows))
