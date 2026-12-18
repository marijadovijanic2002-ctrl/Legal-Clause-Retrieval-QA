from src.eval.paper1_tables import DATASETS, RETRIEVERS, num, picture, sgn


def test_number_style_drops_leading_zero():
    assert num(0.2711) == ".271"
    assert num(-0.1523) == "$-$.152"
    assert num(1.5) == "1.500"
    assert num(-0.0001) == ".000"
    assert sgn(0.05) == "+.050" and sgn(-0.05) == "$-$.050"


def test_picture_has_one_bar_per_retriever_and_collection():
    values = {ds: {r: 0.1 for r in RETRIEVERS} for ds in DATASETS}
    text = picture(values, signed=True, scale=100)
    assert text.startswith(r"\begin{picture}") and text.rstrip().endswith(r"\end{picture}")
    assert text.count("{6pt}") == len(DATASETS) * len(RETRIEVERS)
