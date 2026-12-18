import pytest

from src.eval.readme import fill, load_numbers, plain


def test_load_numbers_reads_generated_definitions(tmp_path):
    path = tmp_path / "numbers.tex"
    path.write_text("% Generated\n\\@namedef{res@q-lbr}{6,889}\n\\@namedef{res@d}{$-$.146}\n", encoding="utf-8")
    assert load_numbers(path) == {"q-lbr": "6,889", "d": "$-$.146"}


def test_plain_strips_latex():
    assert plain("$-$.146") == "\u2212.146"
    assert plain("83\\%") == "83%"
    assert plain("[$-$0.008, 0.015]") == "[\u22120.008, 0.015]"


def test_fill_replaces_numbers_and_tables(tmp_path):
    (tmp_path / "t.md").write_text("| a |\n|---|\n| 1 |\n", encoding="utf-8")
    numbers = {"1": {"p": ".073"}, "2": {"d": "+0.065"}}
    text = fill("P {{1:p}}, gain {{2:d}}\n\n{{table:t.md}}\n", numbers, tmp_path)
    assert text == "P .073, gain +0.065\n\n| a |\n|---|\n| 1 |\n"


def test_fill_rejects_unknown_key(tmp_path):
    with pytest.raises(KeyError):
        fill("{{1:missing}}", {"1": {}, "2": {}}, tmp_path)
