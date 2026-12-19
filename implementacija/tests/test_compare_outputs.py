"""Plan step O13.5: scripts/compare_outputs.py, the check of a reproduction."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("compare_outputs", ROOT / "scripts" / "compare_outputs.py")
co = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = co  # dataclasses look the module up
_spec.loader.exec_module(co)


def _pair(tmp_path, name, reference, reproduced):
    a, b = tmp_path / "ref" / name, tmp_path / "rep" / name
    a.parent.mkdir(exist_ok=True)
    b.parent.mkdir(exist_ok=True)
    for path, content in ((a, reference), (b, reproduced)):
        path.write_bytes(content) if isinstance(content, bytes) else path.write_text(content, encoding="utf-8")
    return a, b


def test_number_formatting_and_real_differences(tmp_path):
    a, b = _pair(tmp_path, "t.csv", "x,0.5\n", "x,0.50000\n")
    assert co.compare_file(a, b, co.Options())[0] == "same-numbers"
    a, b = _pair(tmp_path, "u.csv", "x,0.5\n", "x,0.6\n")
    assert co.compare_file(a, b, 1e-9)[0] == "different"  # the earlier signature still works
    assert co.compare_file(a, tmp_path / "rep" / "none.csv", co.Options())[0] == "missing"


def test_alias_reads_reproduction_paths_as_the_reference_ones(tmp_path):
    a, b = _pair(tmp_path, "s.json", '{"run_dir": "runs/paper2-corpus"}', '{"run_dir": "runs/repro-1/paper2-corpus"}')
    assert co.compare_file(a, b, co.Options())[0] == "different"
    status, _ = co.compare_file(a, b, co.Options(aliases=[co.parse_alias("runs/repro-1/=runs/")]))
    assert status == "same-content"


def test_ignored_json_keys_at_any_depth(tmp_path):
    a, b = _pair(tmp_path, "c.json", json.dumps({"n": 1, "meta": {"git": "a", "seed": 4}}),
                 json.dumps({"n": 1, "meta": {"git": "b", "seed": 4}}))
    assert co.compare_file(a, b, co.Options())[0] == "different"
    assert co.compare_file(a, b, co.Options(ignore_keys=frozenset({"git"})))[0] == "same-content"
    a, b = _pair(tmp_path, "d.json", json.dumps({"n": 1, "git": "a"}), json.dumps({"n": 2, "git": "b"}))
    assert co.compare_file(a, b, co.Options(ignore_keys=frozenset({"git"})))[0] == "different"


MACROS = "% header\n\\makeatletter\n\\@namedef{res@a}{0.25}\n\\@namedef{res@b}{12\\%}\n\\makeatother\n"


def test_macro_files_are_compared_key_by_key(tmp_path):
    reordered = "% header\n\\makeatletter\n\\@namedef{res@b}{12\\%}\n\\@namedef{res@a}{0.25}\n\\makeatother\n"
    a, b = _pair(tmp_path, "numbers.tex", MACROS, reordered)
    assert co.compare_file(a, b, co.Options())[0] == "same-content"
    a, b = _pair(tmp_path, "n2.tex", MACROS, MACROS.replace("{0.25}", "{0.250}"))
    assert co.compare_file(a, b, co.Options())[0] == "same-numbers"
    a, b = _pair(tmp_path, "n3.tex", MACROS, MACROS.replace("res@b}{12", "res@c}{12").replace("{0.25}", "{0.26}"))
    status, detail = co.compare_file(a, b, co.Options())
    assert status == "different"
    assert "1 only in reference (first: b)" in detail and "1 only reproduced (first: c)" in detail
    assert "1 values differ (first: a:" in detail


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="needs pdftoppm (poppler-utils)")
def test_pdfs_that_render_to_the_same_pixels(tmp_path):
    from PIL import Image

    image = Image.new("RGB", (40, 30), "white")
    image.putpixel((5, 5), (0, 0, 0))
    a, b, c = tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "c.pdf"
    image.save(a, "PDF", title="first")
    image.save(b, "PDF", title="second, longer")  # other bytes, same page
    image.putpixel((20, 20), (0, 0, 0))
    image.save(c, "PDF", title="first")
    assert co.compare_file(a, b, co.Options())[0] == "same-pixels"
    assert co.compare_file(a, c, co.Options())[0] == "different"


def test_main_reports_and_fails_on_a_difference(tmp_path, capsys):
    _pair(tmp_path, "x.json", '{"p": "runs/a", "created_at": 1}', '{"p": "runs/r/a", "created_at": 2}')
    args = [str(tmp_path / "ref"), str(tmp_path / "rep")]
    assert co.main(args) == 1
    assert co.main(args + ["--alias", "runs/r/=runs/", "--ignore-keys", "created_at"]) == 0
    assert "same-content" in capsys.readouterr().out


def test_png_with_the_same_pixels(tmp_path):
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    image = Image.new("RGB", (8, 8), "white")
    a, b, c = tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png"
    image.save(a)
    info = PngInfo()
    info.add_text("Software", "another version")
    image.save(b, pnginfo=info)  # other bytes, same pixels
    image.putpixel((1, 1), (0, 0, 0))
    image.save(c)
    assert co.compare_file(a, b, co.Options())[0] == "same-pixels"
    assert co.compare_file(a, c, co.Options())[0] == "different"


def test_two_files_instead_of_two_folders(tmp_path, capsys):
    a, b = _pair(tmp_path, "x.log", "wrote runs/a\n", "wrote runs/r/a\n")
    assert co.main([str(a), str(b)]) == 1
    assert co.main([str(a), str(b), "--alias", "runs/r/=runs/"]) == 0
    assert co.main([str(a), str(tmp_path / "rep" / "none.log")]) == 1
    assert "missing" in capsys.readouterr().out


def test_stale_reference_files_are_not_missing(tmp_path, capsys):
    a, _ = _pair(tmp_path, "new.tex", "x 1\n", "x 1\n")
    (a.parent / "old_name.pdf").write_bytes(b"%PDF old")
    ref, rep = str(a.parent), str(tmp_path / "rep")
    assert co.main([ref, rep]) == 1
    assert co.main([ref, rep, "--stale", "old_name.*"]) == 0
    assert "stale        old_name.pdf" in capsys.readouterr().out
    (tmp_path / "rep" / "old_name.pdf").write_bytes(b"%PDF new")  # reproduced after all: compared as usual
    assert co.main([ref, rep, "--stale", "old_name.*"]) == 1
