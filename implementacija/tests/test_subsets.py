import pandas as pd

from src.eval import subsets


def _rows():
    rows = []
    for source, docs in (("legalbenchrag_maud", ["m1", "m2", "m3"]), ("legalbenchrag_cuad", ["c1", "c2"])):
        for d in docs:
            for q in range(2):
                qid = f"{d}_{q}"
                for chunking, base in (("naive", 0.2), ("struct_a", 0.3)):
                    for rerank in (False, True):
                        rows.append({"source": source, "query_id": qid, "doc_id": d, "chunking": chunking,
                                     "retriever": "bm25", "rerank": rerank,
                                     "recall_unique": base + (0.1 if rerank else 0.0)})
    return pd.DataFrame(rows)


def test_comparisons_per_source_and_family():
    items = subsets.comparisons(_rows())
    kinds = {(d["source"], d["family"], d["chunking"], d["variant"]) for d, _, _ in items}
    assert ("legalbenchrag_maud", "chunking", "", "struct_a") in kinds
    assert ("legalbenchrag_cuad", "rerank", "naive", True) in kinds
    assert ("legalbenchrag_cuad", "rerank", "struct_a", True) in kinds
    for desc, diff, docs in items:
        expected = 0.1 if desc["family"] == "chunking" else 0.1
        assert abs(diff.mean() - expected) < 1e-12
        assert len(diff) == len(docs)


def test_test_reports_documents_and_holm():
    rows = subsets.test(subsets.comparisons(_rows()), n_boot=200, n_perm=200, seed=0)
    maud = [r for r in rows if r["source"] == "legalbenchrag_maud"]
    assert all(r["n_docs"] == 3 and r["n_queries"] == 6 for r in maud)
    assert all(r["p_exact"] for r in rows)  # few documents: exact enumeration
    assert all(r["holm_m"] == sum(x["family"] == r["family"] for x in rows) for r in rows)
    assert all(abs(r["mean_diff"] - 0.1) < 1e-12 for r in rows)


def test_levels_mean_per_configuration():
    lv = subsets.levels(_rows())
    row = lv[(lv["source"] == "legalbenchrag_maud") & (lv["chunking"] == "struct_a") & (~lv["rerank"])]
    assert row["recall_unique"].item() == 0.3 and row["n_docs"].item() == 3
