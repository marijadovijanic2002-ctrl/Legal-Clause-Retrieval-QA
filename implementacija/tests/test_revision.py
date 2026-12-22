"""Checks of the revision analyses on small constructed inputs."""

import numpy as np
import pytest

from src.data.schema import Document
from src.eval import revision, revision_tables


def test_tester_keeps_mean_and_interval_sign():
    docs = [f"d{i // 3}" for i in range(60)]
    row = revision.Tester(docs, n_perm=2000)(np.full(60, 0.2) + np.tile([0.01, 0.0, -0.01], 20))
    assert row["diff"] == pytest.approx(0.2)
    assert 0.19 < row["ci_low"] <= row["ci_high"] < 0.21
    assert row["p_value"] < 0.01 and row["n_docs"] == 20


def test_holm_flags_only_adjusted_values():
    rows = [{"p_value": 0.02}, {"p_value": 0.04}, {"p_value": 0.9}]
    revision.add_holm(rows)
    assert not any(r["significant"] for r in rows)  # 0.02 x 3 > 0.05


def test_interaction_is_difference_of_header_effects():
    c = revision.CONTRASTS
    states = {"orig": 0.1, "orig_header": 0.3, "short": 0.2, "short_header": 0.5, "none": 0.4}
    value = {k: sum(w * states[s] for s, w in weights.items()) for k, weights in c.items()}
    assert value["interaction"] == pytest.approx(value["header_short"] - value["header_orig"])


def test_cut_origins_separates_units_from_divisions():
    long = "The supplier shall deliver the goods on time and in good order. " * 12
    text = f"2.1 Delivery. {long}\n\n2.2 Payment. {long}"
    counts = revision.cut_origins(Document(doc_id="d", text=text, source="cuad"))
    assert sum(v for k, v in counts.items() if k.startswith("unit:")) == 1
    assert counts["fallback:sentence"] >= 2


def test_table_numbers():
    assert revision_tables.num(-0.0001) == "0.000"
    assert revision_tables.num(-0.0126, 3, True) == "$-$0.013"
    assert revision_tables.num(0.5, 2, True) == "+0.50"
