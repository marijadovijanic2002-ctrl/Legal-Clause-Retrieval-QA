import csv
import json

import numpy as np
import pytest

from src.annotation import usability as us
from src.data.schema import GoldSpan, Query
from src.eval import runlog
from src.eval.runlog import Candidate, QueryLog

DOC_TEXT = {("lbr", "d1"): "A" * 400 + "B" * 400, ("lbr", "d2"): "C" * 800, ("lbr", "other"): "X" * 800}


def cand(doc, start, rank, rerank_rank=None, length=100):
    return Candidate(rank=rank, chunk_id=f"{doc}:{start}", doc_id=doc, start=start, end=start + length, score=1.0,
                     rerank_rank=rerank_rank, rerank_score=None if rerank_rank is None else -float(rerank_rank))


def make_run(run_dir, logs_by_file, queries):
    """A run folder with gold and candidates files, written with the run's own writers."""
    run_dir.mkdir(parents=True)
    runlog.write_gold(run_dir / runlog.GOLD_FILE, {"lbr": queries})
    for (chunking, retriever), logs in logs_by_file.items():
        path = runlog.candidates_path(run_dir, "lbr", chunking, retriever)
        path.parent.mkdir(parents=True, exist_ok=True)
        runlog.write_query_logs(path, logs)


def two_query_run(tmp_path):
    """q1: fixed and A differ, reranking reorders A. q2: A and A+rerank return the same list."""
    queries = [Query("q1", "d1", "Question one?", gold_spans=[GoldSpan(100, 200)], source="s1"),
               Query("q2", "d2", "Question two?", gold_spans=[GoldSpan(0, 50)], source="s2")]
    naive = [QueryLog("lbr", "q1", "s1", "d1", [cand("d1", 0, 1), cand("other", 0, 2), cand("d1", 500, 3)], 1.0),
             QueryLog("lbr", "q2", "s2", "d2", [cand("d2", 300, 1), cand("d2", 400, 2)], 1.0)]
    struct = [QueryLog("lbr", "q1", "s1", "d1", [cand("d1", 300, 1, 2), cand("d1", 100, 2, 1), cand("d1", 600, 3, 3)], 1.0, 1.0),
              QueryLog("lbr", "q2", "s2", "d2", [cand("d2", 0, 1, 1), cand("d2", 100, 2, 2)], 1.0, 1.0)]
    make_run(tmp_path / "run", {("naive", "dense"): naive, ("struct_a", "dense"): struct}, queries)
    design = {"seed": 3, "k": 2, "pool": "pool.csv", "datasets": {"lbr": {
        "scope": "corpus", "run": str(tmp_path / "run"), "n_queries": 2, "systems": [
            {"name": "fixed", "chunking": "naive", "retriever": "dense", "rerank": False},
            {"name": "a", "chunking": "struct_a", "retriever": "dense", "rerank": False},
            {"name": "a_rerank", "chunking": "struct_a", "retriever": "dense", "rerank": True}]}}}
    pool = [{"span_id": "a1-001", "dataset": "lbr", "query_id": "q1", "source": "s1", "category": "", "doc_id": "d1"},
            {"span_id": "a1-002", "dataset": "lbr", "query_id": "q2", "source": "s2", "category": "", "doc_id": "d2"},
            {"span_id": "a1-003", "dataset": "cuad", "query_id": "q9", "source": "cuad", "category": "Parties", "doc_id": "z"}]
    return design, pool


def test_design_problems_are_named():
    assert us.design_problems({"datasets": {}}) == ["no datasets"]
    problems = us.design_problems({"datasets": {"lbr": {"scope": "page", "n_queries": 0, "systems": [
        {"name": "a", "chunking": "naive", "retriever": "bm25"}]}}})
    text = "; ".join(problems)
    assert "no pool file" in text and "scope must be" in text and "n_queries must be positive" in text
    assert "at least two systems" in text and "missing rerank" in text and "no run" in text


def test_equal_allocation_respects_capacity_and_spreads_the_rest_at_random():
    rng = np.random.default_rng(0)
    assert us.equal_allocation({"a": 5, "b": 5, "c": 5}, 6, rng) == {"a": 2, "b": 2, "c": 2}
    alloc = us.equal_allocation({"a": 1, "b": 9, "c": 9}, 7, rng)
    assert alloc["a"] == 1 and alloc["b"] + alloc["c"] == 6 and abs(alloc["b"] - alloc["c"]) == 0
    picks = [us.equal_allocation({k: 3 for k in "abcdefgh"}, 3, np.random.default_rng(seed)) for seed in range(20)]
    assert all(sum(p.values()) == 3 and max(p.values()) == 1 for p in picks)
    assert len({tuple(sorted(k for k, v in p.items() if v)) for p in picks}) > 1  # not always the first keys
    with pytest.raises(ValueError, match="the pool has 2"):
        us.equal_allocation({"a": 1, "b": 1}, 3, rng)


def test_pool_is_one_row_per_query_and_can_be_limited_to_documents():
    rows = [{"dataset": "lbr", "query_id": "q1", "doc_id": "d1", "source": "s", "span_id": "2"},
            {"dataset": "lbr", "query_id": "q1", "doc_id": "d1", "source": "s", "span_id": "1"},
            {"dataset": "lbr", "query_id": "q2", "doc_id": "d2", "source": "s", "span_id": "3"},
            {"dataset": "cuad", "query_id": "q3", "doc_id": "d3", "source": "cuad", "span_id": "4"}]
    assert [(r["query_id"], r["span_id"]) for r in us.pool_queries(rows, "lbr")] == [("q1", "1"), ("q2", "3")]
    assert [r["query_id"] for r in us.pool_queries(rows, "lbr", {"d2"})] == ["q2"]


def test_build_blinds_sets_merges_identical_lists_and_scores_what_is_shown(tmp_path):
    design, pool = two_query_run(tmp_path)
    key, blocks = us.build(design, pool, DOC_TEXT, log=lambda m: None)
    by_query = {}
    for row in key:
        by_query.setdefault(row["query_id"], []).append(row)

    # q1: three different lists, each its own set; q2: A and A+rerank are the same list, shown once
    assert sorted(r["systems"] for r in by_query["q1"]) == ["a", "a_rerank", "fixed"]
    assert sorted(r["systems"] for r in by_query["q2"]) == ["a;a_rerank", "fixed"]
    assert [r["set_no"] for r in by_query["q2"]] == [1, 2]
    assert len({r["rating_id"] for r in key}) == len(key) == 5

    rows = {r["systems"]: r for r in by_query["q1"]}
    # fixed: [0,100) of d1 and a passage of another document; gold [100,200) is not covered
    assert rows["fixed"]["r_unique"] == 0 and rows["fixed"]["n_other_doc"] == 1 and rows["fixed"]["shown_chars"] == 200
    # A without reranking: [300,400) and [100,200): the gold span is covered, half of the text is gold
    assert rows["a"]["r_unique"] == 1 and rows["a"]["p_unique"] == 0.5
    # reranking puts [100,200) first; the top two are the same passages in another order, so a set of its own
    assert json.loads(rows["a_rerank"]["passages"]) == [["d1", 100, 200], ["d1", 300, 400]]
    assert rows["a_rerank"]["r_unique"] == 1

    # the files for the expert name no system and carry no metric
    ratings = us.rating_rows(blocks)
    assert list(ratings[0]) == us.RATING_FIELDS and all(r["ocena"] == "" for r in ratings)
    booklet, guide = us.booklet_html(blocks), us.guide_html(blocks, 2)
    for text in (booklet, guide, json.dumps(ratings)):
        assert "a_rerank" not in text and "fixed" not in text and "struct_a" not in text and "r_unique" not in text
    assert "IZ DRUGOG DOKUMENTA: other" in booklet and "Question one?" in booklet
    assert booklet.count("<h3>") == 5

    # same design and pool: same draw, same set numbers
    again, _ = us.build(design, pool, DOC_TEXT, log=lambda m: None)
    assert again == key


def test_repeated_passages_are_marked_and_read_once():
    block = {"query_no": 1, "dataset": "lbr", "scope": "document", "question": "Q?", "doc_id": "d", "sets": [
        {"set_no": 1, "rating_id": "u001-s1", "passages": [{"doc_id": "d", "start": 0, "end": 10, "text": "abcdefghij"},
                                                         {"doc_id": "d", "start": 20, "end": 30, "text": "klmnopqrst"}]},
        {"set_no": 2, "rating_id": "u001-s2", "passages": [{"doc_id": "d", "start": 20, "end": 30, "text": "klmnopqrst"},
                                                         {"doc_id": "d", "start": 40, "end": 50, "text": "uvwxyzabcd"}]}]}
    assert us.repeats(block) == {(2, 1): (1, 2)}
    assert "isti tekst kao skup 1, odlomak 2" in us.booklet_html([block])
    expected = (len("Q?") + 30) / us.READ_CHARS_PER_MIN + 2 * us.MINUTES_PER_RATING
    assert us.reading_minutes([block]) == pytest.approx(expected)
    assert us.hours_text(20) == "1–2 sati" and us.hours_text(421) == "7,5–8,5 sati"


def test_gold_must_agree_between_the_runs_of_a_dataset(tmp_path):
    design, pool = two_query_run(tmp_path)
    queries = [Query("q1", "d1", "Question one?", gold_spans=[GoldSpan(100, 250)], source="s1"),
               Query("q2", "d2", "Question two?", gold_spans=[GoldSpan(0, 50)], source="s2")]
    make_run(tmp_path / "other", {("struct_a", "dense"): [
        QueryLog("lbr", "q1", "s1", "d1", [cand("d1", 0, 1, 1)], 1.0, 1.0),
        QueryLog("lbr", "q2", "s2", "d2", [cand("d2", 0, 1, 1)], 1.0, 1.0)]}, queries)
    design["datasets"]["lbr"]["systems"][2]["run"] = str(tmp_path / "other")
    with pytest.raises(ValueError, match="gold of q1 differs"):
        us.build(design, pool, DOC_TEXT, log=lambda m: None)


def test_spearman_handles_ties_and_constants():
    assert us.spearman([1, 2, 3, 3], [0.1, 0.2, 0.9, 0.9]) == pytest.approx(1.0)
    assert us.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    # ranks (1, 2.5, 2.5, 4) against (1, 2, 3, 4): Pearson of the ranks
    expected = np.corrcoef([1, 2.5, 2.5, 4], [1, 2, 3, 4])[0, 1]
    assert us.spearman([1, 2, 2, 3], [0.1, 0.2, 0.3, 0.4]) == pytest.approx(expected)
    assert np.isnan(us.spearman([2, 2, 2], [0.1, 0.2, 0.3]))
    assert np.isnan(us.spearman([1, 2], [1, 2]))


def write_key(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=us.KEY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def key_row(query_no, set_no, systems, r_unique, doc=None, dataset="lbr"):
    return {"rating_id": f"u{query_no:03d}-s{set_no}", "query_no": query_no, "set_no": set_no, "dataset": dataset,
            "scope": "corpus", "source": "s", "category": "", "query_id": f"q{query_no}", "doc_id": doc or f"d{query_no}",
            "span_id": "", "systems": systems, "n_systems": len(systems.split(";")), "n_passages": 5, "n_other_doc": 0,
            "shown_chars": 500, "r_unique": r_unique, "p_unique": r_unique / 2, "passages": "[]"}


def ratings_file(path, ratings):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=us.RATING_FIELDS)
        writer.writeheader()
        for rating_id, (value, comment) in ratings.items():
            writer.writerow({"rating_id": rating_id, "upit": "", "skup": "", "pitanje": "", "ocena": value, "komentar": comment})


def test_ratings_are_checked_against_the_key(tmp_path):
    key = [key_row(1, 1, "fixed", 0.0), key_row(1, 2, "a", 1.0), key_row(2, 1, "fixed;a", 0.5)]
    ratings_file(tmp_path / "r.csv", {"u001-s1": ("1", "nema odredbe"), "u001-s2": ("4", ""), "u009-s1": ("2", ""),
                                      "u002-s1": ("", "")})
    ratings, problems = us.read_ratings(tmp_path / "r.csv", key)
    assert ratings == {"u001-s1": {"rating": 1, "comment": "nema odredbe"}}
    assert sorted(problems) == ["u001-s2: rating '4' is not 1, 2 or 3", "u002-s1: no rating", "u009-s1: not in the key"]
    # a set that is not in the returned file at all is reported too
    ratings_file(tmp_path / "short.csv", {"u001-s1": ("3", "")})
    _, problems = us.read_ratings(tmp_path / "short.csv", key)
    assert sorted(problems) == ["u001-s2: not in the returned file", "u002-s1: not in the returned file"]


def test_analysis_counts_a_shared_set_for_each_system_and_follows_the_ratings(tmp_path):
    # four queries in four documents; "a" is rated one higher than "fixed" in three and shares the set in one
    key, ratings = [], {}
    for q, (low, high) in enumerate([(1, 2), (1, 2), (2, 3)], 1):
        key += [key_row(q, 1, "fixed", (low - 1) / 2), key_row(q, 2, "a", (high - 1) / 2)]
        ratings[f"u{q:03d}-s1"], ratings[f"u{q:03d}-s2"] = (str(low), ""), (str(high), "")
    key.append(key_row(4, 1, "fixed;a", 1.0))
    ratings["u004-s1"] = ("3", "sve je tu")
    rows = us.system_rows(key, {k: {"rating": int(v), "comment": c} for k, (v, c) in ratings.items()})
    assert len(rows) == 8 and [r["system"] for r in rows if r["rating_id"] == "u004-s1"] == ["fixed", "a"]
    assert [r["shared_with"] for r in rows if r["rating_id"] == "u004-s1"] == ["a", "fixed"]

    rng = np.random.default_rng(0)
    table = {(r["dataset"], r["system"]): r for r in us.by_system(rows, 200, rng)}
    assert table[("lbr", "fixed")]["mean_rating"] == pytest.approx((1 + 1 + 2 + 3) / 4)
    assert table[("lbr", "a")]["mean_rating"] == pytest.approx((2 + 2 + 3 + 3) / 4)
    assert table[("lbr", "a")]["share_3"] == 0.5 and table[("lbr", "fixed")]["share_1"] == 0.5
    assert table[("lbr", "a")]["n_queries"] == 4 and table[("lbr", "a")]["n_docs"] == 4
    assert table[("lbr", "a")]["rating_ci_low"] <= table[("lbr", "a")]["mean_rating"] <= table[("lbr", "a")]["rating_ci_high"]
    assert ("all", "a") in table  # one dataset only: the pooled row equals it
    assert table[("all", "a")]["mean_rating"] == table[("lbr", "a")]["mean_rating"]

    # without a design the systems come in alphabetical order; the design puts the baseline first
    assert us.systems_of(rows, "lbr", None) == ["a", "fixed"]
    order = us.design_order({"datasets": {"lbr": {"systems": [{"name": "fixed"}, {"name": "a"}, {"name": "unused"}]}}})
    assert order == {"lbr": ["fixed", "a", "unused"]} and us.systems_of(rows, "lbr", order) == ["fixed", "a"]
    assert us.systems_of(rows, us.ALL, order) == ["fixed", "a"]
    assert [r["system"] for r in us.by_system(rows, 50, rng, order) if r["dataset"] == "lbr"] == ["fixed", "a"]

    (comparison,) = us.comparisons(rows, 200, 500, rng, order)
    assert (comparison["baseline"], comparison["variant"]) == ("fixed", "a")
    assert comparison["diff_rating"] == pytest.approx(0.75) and comparison["n_same_set"] == 1
    assert comparison["n_higher"] == 3 and comparison["n_lower"] == 0 and comparison["holm_m"] == 1
    # four documents, differences 1, 1, 1, 0: exact sign-flip test; the three non-zero documents share a sign
    # in 2 of 8 patterns, whatever the sign of the fourth, so 4 of 16 patterns are as extreme
    assert comparison["exact"] and comparison["p_value"] == pytest.approx(4 / 16)
    assert comparison["diff_r_unique"] == pytest.approx(0.375)

    corr = {(r["scope"], r["metric"]): r for r in us.correlations(rows, 200, rng, order)}
    # the rating is a monotone function of R_unique in this file
    assert corr[("all pairs", "r_unique")]["rho"] == pytest.approx(1.0) and corr[("all pairs", "r_unique")]["n"] == 8
    # the shared set is not a difference: three pairs remain, all with the same difference, so rho is undefined
    assert corr[("differences within a query", "r_unique")]["n"] == 3
    assert corr[("differences within a query", "r_unique")]["rho"] == ""

    levels = {r["rating"]: r for r in us.by_rating(rows)}
    assert [levels[v]["n"] for v in (1, 2, 3)] == [2, 3, 3]
    assert levels[1]["mean_r_unique"] == 0 and levels[3]["mean_r_unique"] == 1


def test_analyze_refuses_an_incomplete_file_unless_partial(tmp_path):
    key = [key_row(q, s, name, r) for q in (1, 2, 3) for s, name, r in ((1, "fixed", 0.0), (2, "a", 1.0))]
    write_key(tmp_path / "kljuc.csv", key)
    ratings = {r["rating_id"]: ("1" if r["systems"] == "fixed" else "3", "") for r in key}
    del ratings["u003-s2"]
    ratings_file(tmp_path / "ocene.csv", ratings)
    base = [str(tmp_path / "ocene.csv"), "--key", str(tmp_path / "kljuc.csv"), "--out-dir", str(tmp_path / "out"),
            "--n-boot", "50", "--n-perm", "50", "--log", str(tmp_path / "log.txt")]
    assert us.main(["analyze", *base]) == 1 and not (tmp_path / "out").exists()
    assert us.main(["analyze", *base, "--partial"]) == 0
    assert json.loads((tmp_path / "out" / "settings.json").read_text())["partial"] is True
    with open(tmp_path / "out" / "ratings.csv", newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 5
    assert "5 of 6 sets rated" in (tmp_path / "log.txt").read_text(encoding="utf-8")


def test_sample_refuses_to_redraw_over_existing_files(tmp_path, monkeypatch):
    design, pool = two_query_run(tmp_path)
    pool_path = tmp_path / "pool.csv"
    with open(pool_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pool[0]))
        writer.writeheader()
        writer.writerows(pool)
    design["pool"] = str(pool_path)
    (tmp_path / "design.json").write_text(json.dumps(design), encoding="utf-8")
    monkeypatch.setattr(us.st, "load_texts", lambda datasets: DOC_TEXT)
    args = ["sample", "--design", str(tmp_path / "design.json"), "--out", str(tmp_path / "a4"), "--log", str(tmp_path / "log.txt")]
    assert us.main(args) == 0
    first = (tmp_path / "a4" / us.KEY_FILE).read_text(encoding="utf-8")
    settings = json.loads((tmp_path / "a4" / us.SETTINGS_FILE).read_text(encoding="utf-8"))
    assert settings["n_queries"] == 2 and settings["n_sets"] == 5 and settings["n_sets_shared_by_systems"] == 1
    assert us.main(args) == 1  # the expert may already be rating these sets
    assert (tmp_path / "a4" / us.KEY_FILE).read_text(encoding="utf-8") == first
    assert us.main([*args, "--force"]) == 0
    assert (tmp_path / "a4" / us.KEY_FILE).read_text(encoding="utf-8") == first  # same seed, same draw


def test_comparisons_over_all_datasets_only_when_the_systems_match():
    def rows_for(dataset, names):
        out = []
        for q in range(1, 5):
            for i, name in enumerate(names):
                out.append({"rating_id": f"{dataset}-{q}-{i}", "dataset": dataset, "source": "s", "category": "",
                            "query_id": f"q{q}", "doc_id": f"d{q}", "system": name, "rating": 1 + (i + q) % 3,
                            "r_unique": i / 2, "p_unique": 0.0, "n_other_doc": 0, "shared_with": "", "comment": ""})
        return out

    rng = np.random.default_rng(0)
    order = {"x": ["fixed", "a"], "y": ["fixed", "a"]}
    both = us.comparisons(rows_for("x", ["fixed", "a"]) + rows_for("y", ["fixed", "a"]), 50, 50, rng, order)
    assert [(r["dataset"], r["baseline"], r["variant"], r["n_queries"], r["n_docs"]) for r in both] == [
        ("x", "fixed", "a", 4, 4), ("y", "fixed", "a", 4, 4), (us.ALL, "fixed", "a", 8, 8)]
    # the same document id in two datasets is two documents
    assert both[2]["holm_m"] == 1
    mixed = us.comparisons(rows_for("x", ["fixed", "a"]) + rows_for("y", ["fixed", "b"]), 50, 50, rng)
    assert [r["dataset"] for r in mixed] == ["x", "y"]
