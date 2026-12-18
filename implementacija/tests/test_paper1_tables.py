from src.eval.paper1_tables import num, sgn


def test_number_style_drops_leading_zero():
    assert num(0.2711) == ".271"
    assert num(-0.1523) == "$-$.152"
    assert num(1.5) == "1.500"
    assert num(-0.0001) == ".000"
    assert sgn(0.05) == "+.050" and sgn(-0.05) == "$-$.050"

