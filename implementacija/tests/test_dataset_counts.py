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
