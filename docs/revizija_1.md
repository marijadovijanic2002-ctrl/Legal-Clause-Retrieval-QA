# Revizija 1 časopisa: dokle se stiglo (22. 12. 2026)

Recenzija (preporuka: major revision) odnosi se na `journal_short/`. **Tekst rada još nije menjan.** GPU runovi su prekinuti na zahtev Matije, pre kraja; ništa nije obrisano. Sam izveštaj recenzenta nije u repozitorijumu.

## Odluke koje čekaju Matiju

1. Da li se puštaju GPU kontrole za primedbe 1 i 3 (predlog: da; bez treninga).
2. Da li se za primedbe 2 i 4 samo sužavaju tvrdnje, bez novog označavanja i treninga (predlog: da).
3. Da li izmene koda ostaju.

Dok ovo nije odlučeno, ne pokretati runove i ne menjati tekst.

## Primedbe i stanje

| Primedba | Šta treba | Stanje |
| --- | --- | --- |
| 1. Granice, preklop, dužina | A prema fiksnim i RCTS sa i bez preklopa i prema `matched` (dužine pasusa iz A, nasumični rezovi); A − RCTS sa intervalima za svih 11 prvih stepena; isporučeni jedinstveni znakovi i broj pasusa | kod napisan, runovi nedovršeni |
| 2. Kvalifikacije | Suziti RQ2 i apstrakt na relativne promene pokrivenosti spanova; intervali u tabeli 8 (ključevi `a1q-delta-*-ci`, `a1q-con-*-ci` postoje); udeo spanova vraćenih delimično kao gornja granica | izračunato, tekst nije pisan |
| 3. Gubitak posle reranka | Isti top-50, pitanje (celo/skraćeno) × zaglavlje dokumenta (bez/sa); udeo budžeta iz pravog dokumenta; koliko često top-50 ima gold | kod napisan, runovi nedovršeni |
| 4. Pravni trening | Fiksna lista pitanja u apstraktu; ublažiti „barely does“; interakcija sa intervalom (`o9-*-dense-norr-inter`, `-ci`); reći da nema kontrole sa opštim parovima | samo tekst |
| 5. Dodati kontekst | Reći da pada pokrivenost gold teksta; uticaj na pravnu dovoljnost ostaviti otvorenim; istaći 9 od 31 | samo tekst |
| 6. Ocene pravnika | Navesti da su ocenjeni celi prvih pet pasusa, bez sečenja; poređenje sa običnim recall-om i pokazateljem pogotka | izračunato, tekst nije pisan |
| Manje 1 | Upiti bez gold spana su izostavljeni; rad ne meri prepoznavanje odsutnih klauzula | podaci ispod |
| Manje 2 | Klauzula duža od 500: pasus, rečenica, `;`/`:`, razmak, pa tvrdi rez; C vraća odeljak jednom; šta model vidi od dugih odredbi | podaci ispod |
| Manje 3 | Koordinate su po dokumentu (`metrics._merged_by_doc`); rezultat je prosek po upitu | samo tekst |
| Manje 4 | 20.923 tripleta, svaki sa jednim pozitivnim i dva negativna; batch nikad nema isto pitanje dvaput, ali različita pitanja sa istim odgovorom nisu isključena | samo tekst |
| Manje 5 | Holm familije i tačkasti intervali u opisima tabela | samo tekst |
| Manje 6 | BGE reranker na istim held-out upitima u tabelama 5 i 7 | izračunato za A |
| Manje 7 | Udeo rezova iz strukture prema rezervnim pravilima | izračunato |
| Manje 8 | „every retriever“ i slično vezati za ispitani skup | samo tekst |
| Manje 9 | Commit-i runova (`run_config.json`), sha256 za `splits/o9_test.json`, mapa tabela → skripte | samo tekst |

Na kraju: odgovor recenzentu tačku po tačku, brojevi preko `\res`.

## Izračunato (`runs/revision/`, van gita)

Analize su dodate posle glavnih rezultata, kao odgovor recenzentu; tako ih navesti.

- **Ocene pravnika (180 skupova), Spearman ρ:** R_unique 0,785, običan recall 0,786, „ima li pogotka“ 0,767; razlike u istom upitu 0,619, 0,611 i 0,667. Nijedan interval razlike ne isključuje nulu. Samo kad ima pogotka (93 skupa): R_unique 0,382 [0,078; 0,632]. **Ocene ne izdvajaju R_unique**, pa rečenicu „This supports R_unique as the measure“ i red u vodiču treba ublažiti.
- **Rezovi u A:** iz prepoznate strukture 43% na CUAD-u i 30% na LBR-u; ostalo su rezervna pravila. Na MAUD-u 22% iz strukture.
- **Pravni MiniLM − BGE reranker, A, B = 2500, held-out:** CUAD značajno bolji u sva tri seeda za 10 od 11 prvih stepena (LEGAL-BERT samo u jednom). LBR bolji za 7, lošiji za 2 (LEGAL-BERT i BM25+LEGAL-BERT), bez razlike za BM25 i MPNet.
- **Spanovi sa pravilom i kvalifikacijom, vraćeni samo delimično (A, bez reranka):** LBR posle MPNet-a 20% [13; 27], CUAD posle BM25+MPNet 19% [10; 29].
- **Upiti bez odgovora:** CUAD ima 20.910 pitanja, od toga 6.702 sa odgovorom; LegalBench-RAG nema pitanja bez gold-a.
- **Dugi pasusi B (uzorak od 20.000 po skupu, MPNet tokenizer):** preko 384 tokena 19% na LBR-u i 10% na CUAD-u; preko 512 tokena 15% i 7%. Ovo je bila jednokratna provera, bez skripte; pre upisa u rad napraviti skriptu.

## Kod

- `src/eval/revision.py`: podkomande `usability`, `heldout`, `splits`, `partial` (rade, ispod minuta, CPU), `splitters` i `header` (nisu probane, čekaju runove). `numbers` ne radi: modul `src/eval/revision_tables.py` još ne postoji. Testova za `revision.py` nema.
- `src/chunking/matched.py` i `tests/test_matched.py`: kontrola sa dužinama iz A.
- `src/eval/run_experiments.py`: splitteri `naive0`, `rcts0`, `matched`; `configs/revision_splitters.yaml`.
- `src/eval/rerank_compare.py`: opcija `--passage-header`.
- Svih 737 testova prolazi.

## Nastavak

Iz `implementacija/`, na mašini sa RTX 5090, tek posle odluke 1:

```bash
tmux new-session -d -s revision "bash scripts/revision_runs.sh"
tail -f runs/revision-runs.log              # kraj: REVISION_RUNS_DONE, svi koraci exit 0
python -m src.eval.revision splitters       # primedba 1
python -m src.eval.revision header          # primedba 3
```

Skripta nastavlja `runs/rev-splitters-corpus` i `runs/rev-splitters-doc` (`--resume`). `runs/rev-header-orig` je prekinut i ne koristi se; novi run ide u `runs/rev-header-orig-v2`. Trajanje celog lanca nije izmereno; bodovanje fiksnih prozora za jednu ćeliju (962.599 parova) traje oko 3 minuta.

Zatim:

1. `revision_tables.py`: ključevi i tabele u `journal_short/tables/`. `build_journal_short.py` prepisuje `numbers.tex` iz `journal/tables`, pa novi ključevi moraju u poseban fajl, uključen u `main.tex`, `supplement.tex` i `title_page.tex`; `journal/` se ne menja.
2. Izmene teksta i dodatka; apstrakt najviše 250 reči.
3. Prevod: `python scripts/build_journal_short.py revizija1`.
4. Odgovor recenzentu.

Ako A izgubi prednost nad kontrolama, to se prijavljuje i sužava se objašnjenje, a ne analiza.
