import csv

from src.annotation import usability_comments as uc


def test_themes_follow_the_first_matching_rule():
    assert uc.theme("Svi odlomci su iz drugih dokumenata. Nedostaje definicija pojma.") == "other_document"
    assert uc.theme("Definicija se prekida pre praga.") == "cut_off"
    assert uc.theme("Prekinut je kriterijum.") == "cut_off"
    assert uc.theme("Nedostaje definicija „Representatives“.") == "outside_text"
    assert uc.theme("Nema klauzule o merodavnom pravu.") == "absent"
    assert uc.theme("Opis deljenja podataka ne daje odgovor na pitanje.") == "not_answering"
    assert uc.theme("Vidi se obaveza, ali nije jasno da li polisa pokriva drugu stranu.") == "incomplete"


def write_ratings(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rating_id", "dataset", "system", "rating", "r_unique", "comment"])
        w.writeheader()
        w.writerows(rows)


def test_selection_rule_and_counts(tmp_path):
    rows = [
        {"rating_id": "u1-s1", "dataset": "cuad", "system": "fixed", "rating": 1, "r_unique": 0.0, "comment": "Nema X."},
        {"rating_id": "u1-s2", "dataset": "cuad", "system": "a", "rating": 1, "r_unique": 0.0, "comment": "Nema X."},
        {"rating_id": "u2-s1", "dataset": "cuad", "system": "a", "rating": 1, "r_unique": 0.0, "comment": "Nema Y."},
        {"rating_id": "u3-s1", "dataset": "legalbenchrag", "system": "a", "rating": 1, "r_unique": 0.0,
         "comment": "Svi odlomci su iz drugih dokumenata."},
        {"rating_id": "u4-s1", "dataset": "cuad", "system": "fixed", "rating": 2, "r_unique": 1.0,
         "comment": "Nedostaje definicija Z."},
        {"rating_id": "u4-s2", "dataset": "cuad", "system": "a", "rating": 3, "r_unique": 1.0, "comment": ""},
    ]
    write_ratings(tmp_path / "ratings.csv", rows)
    sets = uc.read_sets(tmp_path / "ratings.csv")
    themed = uc.themed(sets)
    assert len(sets) == 6 and len(themed) == 5
    sel = uc.selection(themed, {"u1-s1": "Q1"})
    # rating 1: theme "absent" (3 sets), the text given for most sets; rating 2: the only comment, which is also
    # the comment chosen for full coverage, so it is listed once
    assert [(r["rule"], r["rating_id"], r["n_sets_same_text"]) for r in sel] == [("rating 1", "u1-s1", 2), ("rating 2", "u4-s1", 1)]
    assert sel[0]["question"] == "Q1"
    full = {r["dataset"]: r for r in uc.full_coverage(sets)}
    assert (full["cuad"]["n_full"], full["cuad"]["rating_2"], full["cuad"]["rating_3"]) == (2, 1, 1)
    counts = {(r["dataset"], r["rating"], r["theme"]): r for r in uc.counts(sets, themed)}
    assert counts[("all", 1, "absent")]["count"] == 3 and counts[("all", 1, "absent")]["n_comments"] == 4
    assert counts[("all", 3, "absent")]["n_sets"] == 1 and counts[("all", 3, "absent")]["share_of_comments"] == ""
    assert uc.main([str(tmp_path), "--questions", str(tmp_path / "none.csv"), "--log", str(tmp_path / "l.log")]) == 0
    assert (tmp_path / "comments" / "selection.csv").exists()
