import pandas as pd

from src.eval import cuad_categories as cc


def rows(values):
    """values: {(chunking, rerank): [recall per query]} for one retriever and category."""
    out = []
    for (chunking, rerank), recalls in values.items():
        for i, r in enumerate(recalls):
            out.append({"chunking": chunking, "retriever": "bm25", "rerank": rerank, "query_id": f"c{i}__Parties",
                        "doc_id": f"c{i}", "recall_unique": r, "precision_unique": r / 2})
    return pd.DataFrame(out)


def test_category_is_suffix_of_query_id():
    assert cc.category("LIMEENERGYCO-EX-10__Anti-Assignment") == "Anti-Assignment"


def test_effects_pair_by_query_and_flag_small_categories():
    df = rows({("naive", False): [0.1, 0.2, 0.3], ("naive", True): [0.2, 0.4, 0.6],
               ("struct_a", False): [0.1, 0.2, 0.3], ("struct_a", True): [0.1, 0.2, 0.3],
               ("rcts", False): [0.0, 0.0, 0.0]})
    effects = cc.category_effects("Parties", df, cc.effect_pairs(["bm25"]), n_boot=200, n_perm=200, seed=0)
    cc.apply_holm(effects)
    rerank_naive = next(e for e in effects if e["effect"] == "rerank" and e["chunking"] == "naive"
                        and e["metric"] == "recall_unique")
    assert abs(rerank_naive["mean_diff"] - 0.2) < 1e-12
    assert rerank_naive["n_better"] == 3 and rerank_naive["few_queries"]
    # Three contracts: the exact sign-flip test cannot go below 2/8.
    assert rerank_naive["p_value"] == 0.25
    splitter_rcts = next(e for e in effects if e["effect"] == "splitter" and e["variant"] == "rcts/False"
                         and e["metric"] == "recall_unique")
    assert splitter_rcts["mean_diff"] < 0
