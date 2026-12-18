import json
import unicodedata

import pytest

from src.data import legalbenchrag_loader as loader
from src.data.fetch_legalbenchrag import safe_member_path


@pytest.mark.parametrize(
    "name",
    [
        "TickTick: To Do List with Reminder, Day Planner.txt",
        "Cantel Medical Corp._STERIS plc.pdf||Cantel Amendment No. 1.txt",
        "Standard%20NDA%20by%20Axial.txt",
        "plain.txt",
    ],
)
def test_disk_name_round_trip(name):
    on_disk = loader.to_disk_name(name)
    assert not any(c in loader.WINDOWS_RESERVED for c in on_disk)
    assert loader.from_disk_name(on_disk) == name


def test_percent_sequences_are_left_alone():
    assert loader.to_disk_name("A%20B.txt") == "A%20B.txt"
    assert loader.from_disk_name("A%20B.txt") == "A%20B.txt"


@pytest.fixture
def package(tmp_path, monkeypatch):
    corpus, benchmarks = tmp_path / "corpus", tmp_path / "benchmarks"
    monkeypatch.setattr(loader, "CORPUS_DIR", corpus)
    monkeypatch.setattr(loader, "BENCHMARKS_DIR", benchmarks)
    for source in loader.SOURCES:
        (corpus / source).mkdir(parents=True)
    benchmarks.mkdir()
    return corpus, benchmarks


def write_benchmark(benchmarks, source, tests):
    (benchmarks / f"{source}.json").write_text(json.dumps({"tests": tests}), encoding="utf-8")


def test_escaped_file_names_load_under_their_original_id(package):
    corpus, benchmarks = package
    name = "VEREIT.pdf||VEREIT Amendment No.1.txt"
    (corpus / "maud" / loader.to_disk_name(name)).write_text("Merger terms.", encoding="utf-8")
    write_benchmark(benchmarks, "maud", [{"query": "q", "snippets": [{"file_path": f"maud/{name}", "span": [0, 6]}]}])

    documents = loader.load_documents(["maud"])
    queries = loader.load_queries(["maud"])

    assert list(documents) == [f"maud/{name}"]
    assert queries[0].doc_id in documents


def test_nfd_snippet_path_matches_nfc_file(package):
    corpus, benchmarks = package
    nfc = unicodedata.normalize("NFC", "LECLANCHÉ S.A. AGREEMENT.txt")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    (corpus / "cuad" / nfc).write_text("Joint development.", encoding="utf-8")
    write_benchmark(benchmarks, "cuad", [{"query": "q", "snippets": [{"file_path": f"cuad/{nfd}", "span": [0, 5]}]}])

    documents = loader.load_documents(["cuad"])
    (query,) = loader.load_queries(["cuad"])

    assert query.doc_id in documents


def test_crlf_text_is_read_with_lf_offsets(package):
    corpus, benchmarks = package
    (corpus / "maud" / "deal.txt").write_bytes(b"Line one\r\nLine two\r\n")
    write_benchmark(
        benchmarks, "maud", [{"query": "q", "snippets": [{"file_path": "maud/deal.txt", "span": [9, 17], "answer": "Line two"}]}]
    )

    document = loader.load_documents(["maud"])["maud/deal.txt"]
    (query,) = loader.load_queries(["maud"])
    span = query.gold_spans[0]

    assert document.text[span.start_char : span.end_char] == "Line two"


def test_safe_member_path():
    assert safe_member_path("/") is None
    assert safe_member_path("corpus/maud/") is None
    assert safe_member_path("corpus/privacy_qa/A: B.txt").parts == ("corpus", "privacy_qa", loader.to_disk_name("A: B.txt"))
    for bad in ["../evil.txt", "corpus/../../evil.txt", "other/file.txt"]:
        with pytest.raises(ValueError):
            safe_member_path(bad)
