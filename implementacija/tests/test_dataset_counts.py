from src.data.schema import Query
from src.eval import dataset_counts


def test_counts_per_source_and_total():
    gold = {
        ("lbr", "q1"): Query("q1", "d1", "?", source="legalbenchrag_maud"),
        ("lbr", "q2"): Query("q2", "d1", "?", source="legalbenchrag_maud"),
        ("lbr", "q3"): Query("q3", "d3", "?", source="legalbenchrag_cuad"),
    }
    docs = {"lbr": {"d1": "legalbenchrag_maud", "d2": "legalbenchrag_maud", "d3": "legalbenchrag_cuad"}}
    rows = {r["source"]: r for r in dataset_counts.counts(gold, docs)}
    assert rows["legalbenchrag_maud"]["n_queries"] == 2
    assert rows["legalbenchrag_maud"]["n_gold_documents"] == 1
    assert rows["legalbenchrag_maud"]["n_documents"] == 2
    assert rows["all"]["n_queries"] == 3 and rows["all"]["corpus_distractors"] == 2


def test_counts_with_lengths():
    from src.data.schema import GoldSpan

    gold = {
        ("lbr", "q1"): Query("q1", "d1", "?", [GoldSpan(0, 10), GoldSpan(5, 25)], source="legalbenchrag_maud"),
        ("lbr", "q2"): Query("q2", "d3", "?", [GoldSpan(0, 30)], source="legalbenchrag_cuad"),
    }
    docs = {"lbr": {"d1": "legalbenchrag_maud", "d2": "legalbenchrag_maud", "d3": "legalbenchrag_cuad"}}
    chars = {"lbr": {"d1": 100, "d2": 300, "d3": 50}}
    rows = {r["source"]: r for r in dataset_counts.counts(gold, docs, chars)}
    assert rows["legalbenchrag_maud"]["mean_doc_chars"] == 200
    assert rows["legalbenchrag_maud"]["n_spans"] == 2 and rows["legalbenchrag_maud"]["mean_span_chars"] == 15
    assert rows["all"]["mean_doc_chars"] == 150 and rows["all"]["mean_span_chars"] == 20
    assert "mean_doc_chars" not in dataset_counts.counts(gold, docs)[0]
