from src.chunking.naive import Chunk
from src.eval.parent_window import cut_parents, parents_with_hits


def c(cid, start, end):
    return Chunk(cid, "d", "", start, end)


P1, P2 = c("p1", 0, 1000), c("p2", 1000, 1400)
PARENT_OF = {"a": P1, "b": P1, "x": P2}


def test_parents_in_order_of_first_hit():
    ranked = parents_with_hits([c("b", 600, 700), c("x", 1000, 1100), c("a", 0, 100)], PARENT_OF)
    assert [(p.chunk_id, h.chunk_id) for p, h in ranked] == [("p1", "b"), ("p2", "x")]


def test_start_cut_keeps_first_characters():
    ranked = parents_with_hits([c("b", 600, 700)], PARENT_OF)
    [out] = cut_parents(ranked, 300, around_hit=False)
    assert (out.start_char, out.end_char) == (0, 300)


def test_window_is_centred_on_hit_and_stays_in_parent():
    ranked = parents_with_hits([c("b", 600, 700)], PARENT_OF)
    [out] = cut_parents(ranked, 300, around_hit=True)
    assert (out.start_char, out.end_char) == (500, 800)
    ranked = parents_with_hits([c("b", 950, 1000)], PARENT_OF)
    [out] = cut_parents(ranked, 300, around_hit=True)
    assert (out.start_char, out.end_char) == (700, 1000)


def test_window_shorter_than_hit_starts_at_hit():
    ranked = parents_with_hits([c("b", 600, 900)], PARENT_OF)
    [out] = cut_parents(ranked, 100, around_hit=True)
    assert (out.start_char, out.end_char) == (600, 700)


def test_whole_parents_fit_then_last_is_cut():
    ranked = parents_with_hits([c("x", 1300, 1400), c("b", 600, 700)], PARENT_OF)
    out = cut_parents(ranked, 700, around_hit=True)
    assert [(o.start_char, o.end_char) for o in out] == [(1000, 1400), (500, 800)]
    assert sum(o.end_char - o.start_char for o in out) == 700
