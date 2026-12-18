from src.eval import rerank_lift
from src.eval.runlog import Candidate


def cand(rank, start, end, doc="d"):
    return Candidate(rank=rank, chunk_id=f"{doc}:{start}", doc_id=doc, start=start, end=end, score=0.0)


GOLD = [(0, 100)]


def test_deep_passage_alone_counts_as_lifted():
    recall, lifted = rerank_lift.lift([cand(30, 0, 50)], GOLD, "d")
    assert recall == 0.5 and lifted == 0.5


def test_overlap_with_shallow_passage_is_not_lifted():
    recall, lifted = rerank_lift.lift([cand(2, 0, 60), cand(30, 40, 80)], GOLD, "d")
    assert recall == 0.8 and abs(lifted - 0.2) < 1e-12


def test_other_document_and_empty_gold():
    assert rerank_lift.lift([cand(30, 0, 50, doc="e")], GOLD, "d") == (0.0, 0.0)
    assert rerank_lift.lift([cand(30, 0, 50)], [], "d") == (0.0, 0.0)


def test_budget_cut_keeps_first_stage_rank():
    ranked = [cand(25, 0, 400), cand(1, 1000, 1400)]
    cuts = {(c, d): x for c, d, x in rerank_lift.cuts(ranked)}
    assert [c.rank for c in cuts[("chars", 500)]] == [25, 1]
    assert cuts[("chars", 500)][1].end == 1100
