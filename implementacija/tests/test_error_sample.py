from src.data.schema import GoldSpan, Query
from src.eval import error_sample
from src.eval.runlog import Candidate, LoggedFile, QueryLog

QUERY = Query("q", "d", "?", gold_spans=[GoldSpan(100, 150), GoldSpan(900, 950)], source="cuad")
GOLD = {("cuad", "q"): QUERY}


def cand(rank, start, rerank_rank, doc="d"):
    return Candidate(rank=rank, chunk_id=f"{doc}:{start}", doc_id=doc, start=start, end=start + 100, score=1.0,
                     rerank_rank=rerank_rank, rerank_score=-float(rerank_rank))


def test_demoted_is_gold_passage_pushed_out_of_top_k():
    # First stage: relevant passage at rank 1; reranker puts it at rank 7.
    cands = [cand(1, 100, 7)] + [cand(r, 1000 + 100 * r, r - 1) for r in range(2, 9)]
    log = QueryLog("cuad", "q", "cuad", "d", cands, first_stage_ms=1.0, rerank_ms=1.0)
    rows = error_sample.demoted_candidates(LoggedFile("cuad", "naive", "bm25", [log], [False, True]), GOLD)
    assert [(r["start"], r["first_rank"], r["rerank_rank"]) for r in rows] == [(100, 1, 7)]
    assert rows[0]["gold_share"] == 0.5


def test_missed_spans_are_those_with_no_covered_character():
    missed = error_sample.missed_spans(GOLD, "cuad", {"q": [(120, 130)]})
    assert [(m["start"], m["end"]) for m in missed] == [(900, 950)]
