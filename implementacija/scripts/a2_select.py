"""A2.3: pick CUAD categories for legal interpretation and pull examples.

    python scripts/a2_select.py [--examples] 2>&1 | tee runs/a2-select.log

Reads runs/paper2-doc-fixed/cuad_categories/effects.csv (src.eval.cuad_categories,
budget B = 2500, document scope). Selection rule, on R_unique of the rerank
effect (on minus off):

- a category is eligible if it has at least MIN_QUERIES queries and, for both
  fixed windows and variant A, at least MIN_SIG of the 5 retrievers show a
  significant (Holm) effect with the same sign as the category's mean effect;
- the mean effect is averaged over the 10 cells (5 retrievers x 2 chunkings);
- the TOP_N eligible categories with the most negative and the TOP_N with the
  most positive mean effect are selected.

Writes ../docs/a2/selected_categories.md. With --examples also writes
../docs/a2/primeri.md: for each selected category, the EXAMPLES queries of
the struct_a + dense_generic configuration whose R_unique changed most in the
category's direction under reranking (gold text <= MAX_GOLD chars, distinct
contracts), with the gold clause and the top reranked passages outside gold.
Run files are only read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUN = ROOT / "runs" / "paper2-doc-fixed"
OUT = ROOT.parent / "docs" / "a2"
METRIC = "recall_unique"
CHUNKINGS = ["naive", "struct_a"]
MIN_QUERIES = 15
MIN_SIG = 3
TOP_N = 3
BUDGET = 2500
EXAMPLES = 2
MAX_GOLD = 1200
SHOW_PASSAGES = 2


def log(msg: str) -> None:
    print(msg, flush=True)


def select() -> tuple[pd.DataFrame, pd.DataFrame]:
    eff = pd.read_csv(RUN / "cuad_categories" / "effects.csv")
    rr = eff[(eff.effect == "rerank") & (eff.metric == METRIC)]
    rows = []
    for cat, d in rr.groupby("category"):
        mean = d.mean_diff.mean()
        sign = 1 if mean > 0 else -1
        row = {"category": cat, "n_queries": int(d.n_queries.iloc[0]), "mean_effect": mean,
               "precision_effect": eff[(eff.effect == "rerank") & (eff.metric == "precision_unique")
                                       & (eff.category == cat)].mean_diff.mean()}
        for ch in CHUNKINGS:
            c = d[d.chunking == ch]
            row[f"mean_{ch}"] = c.mean_diff.mean()
            row[f"sig_{ch}"] = int((c.significant & (sign * c.mean_diff > 0)).sum())
            row[f"sig_opposite_{ch}"] = int((c.significant & (sign * c.mean_diff < 0)).sum())
        row["eligible"] = row["n_queries"] >= MIN_QUERIES and all(row[f"sig_{ch}"] >= MIN_SIG for ch in CHUNKINGS)
        rows.append(row)
    table = pd.DataFrame(rows)
    el = table[table.eligible]
    neg = el[el.mean_effect < 0].nsmallest(TOP_N, "mean_effect")
    pos = el[el.mean_effect > 0].nlargest(TOP_N, "mean_effect")
    table["selected"] = table.category.isin(set(neg.category) | set(pos.category))
    split = eff[(eff.effect == "splitter") & (eff.metric == METRIC)]
    return table, split


def fmt(x: float) -> str:
    return f"{x:+.3f}"


def write_table(table: pd.DataFrame, split: pd.DataFrame) -> None:
    t = table.sort_values("mean_effect")
    log(f"categories: {len(t)}, eligible: {int(t.eligible.sum())}, selected: {int(t.selected.sum())}")
    lines = [
        "# A2.3: izabrane CUAD kategorije (NACRT)",
        "",
        "Generisano skriptom `implementacija/scripts/a2_select.py` iz "
        "`runs/paper2-doc-fixed/cuad_categories/effects.csv` (samostalni CUAD, opseg dokumenta, "
        f"budžet B = {BUDGET} znakova). Ne menjati ručno.",
        "",
        f"Efekat reranka = R_unique sa rerankom minus bez njega. Prosek je preko 10 ćelija "
        f"(5 retrievera × fiksni prozori i `struct_a`). Pravilo izbora: najmanje {MIN_QUERIES} upita i, "
        f"i za fiksne prozore i za `struct_a`, najmanje {MIN_SIG} od 5 retrievera sa značajnim efektom "
        f"(Holm, p < 0,05) istog znaka kao prosek; od takvih po {TOP_N} sa najvećim padom i najvećim rastom.",
        "",
        "Kolone „sig.“: broj retrievera (od 5) sa značajnim efektom istog znaka kao prosek; "
        "u zagradi broj značajnih suprotnog znaka, ako ih ima. ΔP: prosečan efekat na preciznost bez duplikata.",
        "",
        "## Izabrane",
        "",
    ]

    def rows(sub: pd.DataFrame) -> list[str]:
        out = ["| Kategorija | Upita | ΔR_unique (prosek) | ΔR fiksni | ΔR `struct_a` | sig. fiksni | sig. `struct_a` | ΔP |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, r in sub.iterrows():
            sig = []
            for ch in CHUNKINGS:
                s = str(r[f"sig_{ch}"])
                if r[f"sig_opposite_{ch}"]:
                    s += f" ({r[f'sig_opposite_{ch}']})"
                sig.append(s)
            out.append(f"| {r.category} | {r.n_queries} | {fmt(r.mean_effect)} | {fmt(r.mean_naive)} | "
                       f"{fmt(r.mean_struct_a)} | {sig[0]} | {sig[1]} | {fmt(r.precision_effect)} |")
        return out

    lines += rows(t[t.selected])
    lines += ["", "## Sve kategorije (radi provere izbora)", "",
              "„Uslov“ = ispunjava pravilo izbora.", ""]
    full = rows(t)
    full[0] = full[0][:-1] + " Uslov |"
    full[1] = full[1] + " --- |"
    for i, (_, r) in enumerate(t.iterrows()):
        full[i + 2] += f" {'da' if r.eligible else ''} |"
    lines += full
    n_neg = int((split.significant & (split.mean_diff < 0)).sum())
    n_pos = int((split.significant & (split.mean_diff > 0)).sum())
    lines += ["", "## Efekat splittera (bez reranka, RCTS i `struct_a` minus fiksni prozori)", "",
              f"Od {len(split)} poređenja (kategorija × retriever × varijanta) za R_unique, značajan pad: "
              f"{n_neg}, značajan rast: {n_pos}."]
    log(f"splitter effects on {METRIC}: {len(split)}, significant negative {n_neg}, significant positive {n_pos}")
    for line in rows(t[t.selected]):
        log(line)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selected_categories.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {OUT / 'selected_categories.md'}")


def examples(table: pd.DataFrame) -> None:
    from src.eval import metrics, runlog
    from src.eval.run_experiments import load_dataset

    selected = table[table.selected].sort_values("mean_effect")
    cats = set(selected.category)
    gold = {k[1]: q for k, q in runlog.read_gold(RUN / "gold.jsonl").items() if k[0] == "cuad"}
    log("loading CUAD documents")
    docs, _ = load_dataset("cuad", None)
    path = runlog.candidates_path(RUN, "cuad", "struct_a", "dense_generic")
    per_cat: dict[str, list] = {c: [] for c in cats}
    for i, ql in enumerate(runlog.read_query_logs(path), 1):
        cat = ql.query_id.split("__", 1)[1]
        if cat not in cats:
            continue
        q = gold[ql.query_id]
        r = {}
        for rerank in (False, True):
            cut = metrics.cut_to_budget(runlog.as_chunks(runlog.ranking(ql, rerank)), BUDGET)
            r[rerank] = metrics.unique_precision_recall(cut, q.gold_spans, q.doc_id)[1]
        per_cat[cat].append((r[True] - r[False], r[False], r[True], ql, q))
        if i % 1000 == 0:
            log(f"candidates: {i} queries read")
    lines = ["# A2.3: primeri iz CUAD-a (NACRT)", "",
             "Generisano skriptom `implementacija/scripts/a2_select.py --examples`. Konfiguracija: `struct_a` + MPNet "
             f"(`dense_generic`), budžet B = {BUDGET}. Za svaku kategoriju upiti sa najvećom promenom R_unique u smeru "
             f"efekta kategorije (gold do {MAX_GOLD} znakova, različiti ugovori). Za kategorije gde rerank škodi "
             f"prikazana su i prva {SHOW_PASSAGES} pasusa posle reranka koji ne dotiču gold.", ""]
    for _, row in selected.iterrows():
        cat = row.category
        sign = 1 if row.mean_effect > 0 else -1
        items = sorted(per_cat[cat], key=lambda t: -sign * t[0])
        lines += [f"## {cat} (prosečan ΔR_unique {fmt(row.mean_effect)})", ""]
        used_docs, shown = set(), 0
        for delta, before, after, ql, q in items:
            if shown >= EXAMPLES or sign * delta <= 0:
                break
            text = docs[q.doc_id].text
            spans = metrics.merge_intervals((g.start_char, g.end_char) for g in q.gold_spans)
            gold_text = " [...] ".join(text[s:e].strip() for s, e in spans)
            if q.doc_id in used_docs or len(gold_text) > MAX_GOLD:
                continue
            used_docs.add(q.doc_id)
            shown += 1
            log(f"{cat}: {q.doc_id} R_unique {before:.3f} -> {after:.3f}")
            lines += [f"### Ugovor `{q.doc_id}`", "",
                      f"Pitanje: {q.question}", "",
                      f"R_unique bez reranka {before:.3f}, sa rerankom {after:.3f}.", "",
                      "Gold:", "", "> " + " ".join(gold_text.split()), ""]
            if sign < 0:
                outside = [c for c in runlog.ranking(ql, True)
                           if metrics.intersection_length([(c.start, c.end)], spans) == 0][:SHOW_PASSAGES]
                for c in outside:
                    passage = " ".join(text[c.start:c.end].split())
                    lines += [f"Posle reranka na mestu {c.rerank_rank} (prvi stepen {c.rank}), van gold-a:", "",
                              "> " + passage, ""]
    (OUT / "primeri.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {OUT / 'primeri.md'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    table, split = select()
    write_table(table, split)
    if args.examples:
        examples(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
