# Napredak po planu

Lista pod-koraka iz [updated_plan.pdf](updated_plan.pdf), sa stanjem. Posle svakog završenog pod-koraka štiklirati ga i dopisati gde je izlaz (fajl, run, tabela). Odluke i odstupanja od plana idu u odeljak „Odluke“ u [CLAUDE.md](../CLAUDE.md), a ovde samo kratka napomena.

Oznake: `[x]` gotovo, `[ ]` nije počelo, `[~]` u toku ili delimično, `[-]` izostavljeno (sa razlogom).

Poslednja provera: 19. 12. 2026. Isto stanje je na grafu na strani 3 plana i u [graf_stanje.png](graf_stanje.png): sivo sa kvačicom je gotovo, plavo je u toku, bez oznake nije počelo.

## Pregled

| Korak | Šta | Radi | Stanje |
| --- | --- | --- | --- |
| O1 | Logovanje po upitu i ponovno pokretanje | Janko i Matija | Gotovo |
| O2 | R_unique i budžet karaktera | Janko i Matija | Gotovo |
| O3 | Statistika | Janko i Matija | Gotovo |
| O4 | Candidate recall pre reranka | Janko i Matija | Gotovo |
| O8 | Chunking po strukturi | Matija | Gotovo: korak 3 (ručna provera granica) urađen za časopis 19. 12. 2026 |
| I2 | Rad 2 za ICIST 2027 | Janko, Matija i Dražen | Napisan: `icist_2/` (`paper2.pdf`); nije poslat |
| O5 | Veći uzorak i pod-skupovi | Janko i Matija | Gotovo |
| O6 | Standardne IR metrike | Janko i Matija | Gotovo |
| O7 | Moderni modeli | Janko i Matija | U toku: prvi stepen gotov (`o7-corpus`, `o7-doc`); rerank sa `bge-reranker-v2-m3` u toku; korak 4 nije počeo |
| O9 | Legal SBERT, 2×2 | Marija | Gotovo: evaluacija na test dokumentima i analiza 2×2 u časopisu (odeljak 6.3, `tab:res-2x2`, prilog `app:o9`) |
| O10 | Pravni reranker | Janko i Matija | Gotovo: trening, pet sistema, O9 enkoderi i modeli iz O7; u časopisu odeljak `sec:res-reranker` (`tab:res-legal-reranker`) i prilog `app:legal-reranker` |
| A3 | Definicije i upućivanja | Janko i Matija | Koraci 1–3 i 5 gotovi; drugi run sa stop-listom i bez preambule (19. 12. 2026): definicije ne podižu R_unique ni na jednom skupu, hipoteza nije potvrđena; korak 4 (ručna provera) čeka |
| A1 | Pravna tipologija spanova | Janko i Matija | Gotovo: glavna anotacija, pokrivenost po tipu i test za kvalifikacije (hipoteza nije potvrđena na nivou spana); pravnikov podskup vraćen, konačne oznake u `annotations/span_types.csv`; slaganje sa pravnikom je u A4 |
| A2 | Analiza po CUAD kategorijama | Janko i Matija | Izračunato; čeka pravno tumačenje |
| O11 | Analiza grešaka | Janko i Matija | Automatski pokazatelji uzroka (`runs/o11-causes/`), veza sa tipovima iz A1 (`runs/o11-types/`) i ručne oznake 80 primera (`runs/o11-manual/`, 19. 12. 2026) gotovi i uneti u časopis (`sec:res-errors`, prilog `app:errors`); čeka se ablacija šablona na LBR-u |
| A4 | Pravnik i ocena upotrebljivosti | Janko i Matija (pravnik: Janko i Dražen) | U toku: pravnik označio 100 spanova, slaganje sa timom izmereno (κ po tipu 0,83, za uslov 0,54; grupe testa 0,67) i uneto u časopis; 40 neslaganja nije rešeno; ocena upotrebljivosti (60 upita × 3 sistema) vraćena, analizirana i uneta u časopis 19. 12. 2026 (`runs/a4-usability/`, `sec:expert`) |
| O12 | Novi srodni radovi | Janko i Dražen | Nacrt gotov; tim proverava |
| A5 | Pozicioniranje u AI and Law | Janko i Dražen | Skoro gotovo: 1–3 urađeni, 4 čeka konačne rezultate |
| A6 | Vodič za praksu | Matija i Dražen | Nacrt iz gotovih rezultata (tabela `tab:disc-guide`); redovi za O7, O9, A4 čekaju |
| A7 | Šta propust znači pravno | Janko i Dražen | Nacrt tabele (7 primera) u časopisu; čeka pravnika (A4) i O11 |
| A8 | Ograničenja i etika | Matija i Dražen | U toku: odeljak napisan (`journal/sections/limitations.tex`); 4 mesta `\todo` čekaju A4.2, O7, O10 i O13 |
| O13 | Reproduktivnost | Janko i Matija | Korak 5 gotov; objava čeka kraj |
| A9 | Format i izjave | Matija i Dražen | U toku: šablon i provera uputstava gotovi, sažetak i ključne reči u nacrtu; izjave i ostalo na kraju |
| A10 | Propratno pismo i slanje | Janko, Matija i Dražen | Čeka A5–A9, O13 |

Kritični put: O1 → O2 → O3 → O9 → O10 → A4 → M → A6 → A10.

## Rad 2 (ICIST 2027)

### O1 · Logovanje po upitu i ponovno pokretanje
- [x] 1. Log po upitu za svaku konfiguraciju: `runs/<id>/candidates/*.jsonl` (`src/eval/runlog.py`).
- [x] 2. Čuva se top-100 prvog stepena, ne top-50 (Odluke).
- [x] 3. Gold spanovi: `runs/<id>/gold.jsonl` (Odluke: ne `data/gold.jsonl`).
- [x] 4. Seed, revizije modela i verzije biblioteka u `run_config.json` (`src/eval/provenance.py`).
- [x] 5. Ponovno računanje i poređenje sa radom 1: `src/eval/recompute.py`, `reference/paper1_reported.csv`.
- [x] 6. `paper1-repro` se poklapa sa radom 1: 36 vrednosti, najveća razlika 0,00005.

### O2 · Jedinstveni recall i budžet karaktera
- [x] 1. R_unique po jednačini 3 (`src/eval/metrics.py`).
- [x] 2. Preciznost bez duplikata.
- [x] 3. Jedinični testovi, uključujući primer R_k = 2, R_unique = 1.
- [x] 4. Budžeti B ∈ {500, 2500, 5000}; pravilo sečenja u Odlukama i u radu 2.
- [x] 5. R_k i R_unique u tabelama; mesta gde se zaključak menja u radu 2 (RQ1).

### O3 · Statistika
- [x] 1. Familije poređenja: rerank, splitter, retriever (`src/eval/stats.py`).
- [x] 2. Razlike po upitu uz istu kolekciju, splitter i dubinu.
- [x] 3. Upareni bootstrap, 10.000 ponavljanja, po dokumentu.
- [x] 4. Permutacioni test po dokumentu (100.000 permutacija), Holm po familiji: `runs/<id>/tables-perm100k/`.
- [x] 5. Srednja razlika, interval, broj boljih i lošijih upita.
- [x] 6. Provera zaključaka rada 1 (Odluke, „Provera zaključaka rada 1 na celom skupu“).

### O4 · Candidate recall pre reranka
- [x] 1. R_unique u top-20, top-50 i top-100 (`src/eval/tables.py`, dubina `candidates`).
- [x] 2. Razlaganje na gained/lost i missed_candidates/missed_order (preformulisano, Odluke) (`src/eval/rerank_effect.py`).
- [x] 3. Dokaz koji reranker podiže sa ranga 11–50: `src/eval/rerank_lift.py`, `runs/rerank-lift/per_setting.csv`, tabela `runs/journal-tables/appendix_rerank_lift`.
- [x] 4. Po splitteru, sa strukturnim varijantama: tabele 4a i 4b rada 2.

### O8 · Chunking po strukturi dokumenta
- [x] 1. Parser za ugovore (`src/chunking/structure.py`).
- [x] 2. Parser za politike privatnosti.
- [x] 3. Ručna provera granica (za časopis): 87 dokumenata vraćeno (`implementacija/annotations/o83/odgovori/o8_3_provera_granica/`, dnevnik odluka `O8_3_ODGOVORI.xlsx`), jedan recenzent. Ocena: `python -m src.chunking.boundary_review score --out annotations/o83/odgovori/o8_3_provera_granica/boundaries --csv-dir runs/o83-score --log runs/o83-score-tables.log` (log i `runs/o83-score.log`); CSV u `runs/o83-score/` (summary sa bootstrap intervalima po dokumentima, per_document, parser_kinds, missed_kinds). Preciznost 0,953 [0,923; 0,977], odziv 0,453 [0,398; 0,502]; MAUD 0,924 / 0,317. U časopisu: `sec:splitters` (Boundary check), `sec:limitations` (Parser), prilog `app:boundaries` (`tab:app-o83`), ključevi `o83-*` (`runs/journal-tables-v19`).
- [x] 4. Varijanta A (`struct_a`).
- [x] 5. Varijanta B (`struct_b`).
- [x] 6. Varijanta C (`struct_c`, `src/chunking/parent_child.py`).
- [x] 7. Fragmentacija (`src/eval/fragmentation.py`).
- [x] 8. Sve varijante u glavnim tabelama i poređenjima: runovi `paper2-corpus` i `paper2-doc-fixed`.

## Časopis (AI and Law)

### O5 · Veći uzorak i rezultati po pod-skupu
- [x] 1. LegalBench-RAG: ceo skup (6.889 upita, 714 dokumenata) umesto uzorka.
- [x] 2. Samostalni CUAD: ceo skup (6.702 upita, 510 ugovora).
- [x] 3. Rezultati po pod-skupu: tabela 6 rada 2 (`src/eval/subsets.py`). Makro prosek preko četiri izvora LBR-a pored proseka po upitima (B = 500, 2500, 5000; bootstrap dokumenata unutar izvora, sign-flip po dokumentu, 10.000, Holm po budžetu i vrsti poređenja): `python -m src.eval.macro_sources runs/paper2-corpus --out runs/macro-sources --log runs/macro-sources.log`; ključevi `macro-*` i tabela `appendix_macro_sources` (`runs/journal-tables-v8`), tekst u `results.tex` (Macro average over sources). Zaključci se ne menjaju (najbolja A + MPNet, A > fiksni za MPNet i BM25+MPNet, smer reranka isti); dobitak reranka posle LEGAL-BERT-a slabi, posle BM25+LEGAL-BERT-a ostaje (nosi ga i PrivacyQA, 7 dokumenata).
- [x] 4. Broj upita, dokumenata i distraktora po pod-skupu: `runs/paper2-corpus/dataset_counts.csv` (`src/eval/dataset_counts.py`).
- [x] 5. Provera nalaza rada 1 na novom uzorku (O3.6).

### O6 · Standardne IR metrike
- [x] 1. Binarna i stepenovana relevantnost pasusa (`src/eval/ir_metrics.py`; idealni DCG iz svih pasusa gold dokumenta).
- [x] 2. nDCG@10, MRR@10 i recall dokumenta @1/5/10: `runs/paper2-corpus/ir_metrics/`, `runs/paper2-doc-fixed/ir_metrics/`.
- [x] 3. Tabela u prilogu: `runs/journal-tables/appendix_ir_metrics` (`src/eval/journal_tables.py`).

### O7 · Moderni modeli
- [x] 1. 2–3 embeddera iz porodica BGE, E5 i GTE (licenca, dužina ulaza, prefiksi): `bge-base-en-v1.5`, `e5-base-v2`, `gte-base` (MIT, 768 dimenzija, 512 tokena, prefiksi po model card-u; `configs/o7.yaml`), sami i u hibridu sa BM25. Runovi `runs/o7-corpus` i `runs/o7-doc` završeni 19. 12. 2026 u 04:49 i 06:05, bez grešaka (logovi `runs/o7-corpus.log`, `runs/o7-doc.log`, pregled `runs/o7-overview.log`); retrieveri rada 2 hard-linkovani iz `paper2-corpus` i `paper2-doc-fixed`.
- [~] 2. Noviji cross-encoder: `BAAI/bge-reranker-v2-m3` (`configs/o7_rerank.yaml`) ponovo ocenjuje logovani top-50; runovi `runs/o7-corpus-rerank` i `runs/o7-doc-rerank` u toku (tmux `o7corpus`, `o7doc`), oko 7 min po fajlu kandidata, 110 fajlova po runu. Posle njih `reranker_compare` (MiniLM prema BGE, 100.000 permutacija) → `runs/o7-*-rerank/tables-rerankers/`.
- [~] 3. Iste konfiguracije i poređenja iz O3: statistika prvog stepena (MiniLM rerank) sa 100.000 permutacija gotova 19. 12. 2026 (`runs/o7-corpus/tables-perm100k/`, `runs/o7-doc/tables-perm100k/`, logovi `runs/o7-*-stats100k.log`, exit 0); `tables/` iz runa ima samo 10.000. Za BGE reranker čeka rerank runove.
- [ ] 4. Veličina modela, dimenzija vektora, vreme po upitu.

### O9 · Legal SBERT, dizajn 2×2
- [x] 1. Podela po grupi ugovora, opcija b (Odluke): test u `implementacija/splits/o9_test.json`.
- [x] 2. Pozitivni pasusi iz varijante A, po pokrivenosti spana (`src/training/pairs.py`).
- [x] 3. Teški negativi iz BM25 top-10.
- [x] 4. Modeli (a)–(d) u `configs/legal_sbert.yaml`; (b) i (d) istrenirani 18. 12. 2026 (`scripts/o9_train.sh`, `models/legal_sbert/split/`, logovi `runs/o9-train-*.log`).
- [x] 5. Trening završen 18. 12. 2026 u 19:14 (9 modela, bez grešaka); parovi `data/processed/legal_sbert/split/` (20.923 trening para).
- [x] 6. (e) MPNet sa treningom: tri seeda istrenirana.
- [x] 7. Evaluacija kao dense i u hibridu, sa i bez reranka, na test dokumentima (18. 12. 2026): `configs/o9_eval.yaml`, `scripts/o9_eval.sh`; runovi `runs/o9-eval-corpus` (LegalBench-RAG, corpus) i `runs/o9-eval-doc` (CUAD, document), statistika sa 100.000 permutacija u `tables-perm100k/`, log `runs/o9-eval.log`, arhive `runs/archives/o9-eval-*-tables.tgz`.
- [x] 8. Analiza 2×2 sa intervalima: `src/eval/o9_tables.py` → `runs/o9-tables/`; osetljivost na ponovljena pitanja `src/eval/o9_question_clusters.py` → `runs/o9-question-clusters-v2/` (log `runs/o9-question-clusters.log`); u časopisu `journal/sections/results.tex` (`sec:res-2x2`, tabela `tables/results_o9_2x2.tex`), prilog `app:o9` u `journal/main.tex` (`appendix_o9_*`), ključevi `o9-*` i `o9qc-*` iz `runs/journal-tables-v10`.
- [x] 9. Tri seeda (42, 43, 44) za (b), (d) i (e). Dev R_unique@5 je u metodama časopisa; na test dokumentima srednja vrednost preko seedova i raspon pojedinačnih seedova u `tab:res-2x2` i `tab:app-o9-seeds` (`runs/journal-tables-v10`).

### O10 · Pravno prilagođen reranker
- [x] 1. Isti parovi i podela kao O9 (47.295 parova, `src/training/rerank_train.py`).
- [x] 2. Fino podešavanje ms-marco-MiniLM-L-6-v2, seedovi 42–44 (`models/legal_reranker/split/`); dev R_unique@5 0,41 → 0,556.
- [x] 3. Isti top-50 kandidata: svih pet sistema gotovo (`runs/o10-minilm-seed*`). O9 deo gotov (18. 12. 2026): `scripts/o10_o9.sh`, `configs/legal_reranker_o9.yaml`, runovi `runs/o10-o9-minilm-seed{42,43,44}` (logovani top-50 iz `runs/o9-eval-corpus` i `runs/o9-eval-doc`, struct_a, svi O9 prvi stepeni); ključevi `o10o9-*` i tabela `appendix_o10_o9` (`runs/journal-tables-v11`), tekst u `results.tex` (`sec:res-2x2`), `discussion.tex`, `limitations.tex`, `methods.tex`, zaključak i prilog u `main.tex`. Modeli iz O7 gotovi (19. 12. 2026, 11:10–11:57, tri seeda bez grešaka): `scripts/o10_o7.sh` (tmux `o10o7`, pregled `runs/o10-o7.log`, po seedu `runs/o10-o7-compare-seed<s>.log`) → `runs/o10-o7-minilm-seed{42,43,44}`; šest retrievera iz O7 (BGE, E5, GTE, sami i u hibridu sa BM25), svih pet splittera, logovani top-50 iz `runs/o7-corpus` (LegalBench-RAG) i `runs/o7-doc` (CUAD), samo test dokumenti (212 dokumenata sa 2.103 upita i 153 ugovora sa 2.055 upita), 100.000 permutacija; provera reprodukuje logovane MS MARCO skorove (razlika do 7,9e-6). Sažetak preko tri seeda: `runs/o10_o7_summary.py` → `runs/o10-o7-summary/` (log `runs/o10-o7-summary.log`). U časopisu: ključevi `o10o7-*` i `o10o7pu-*` i tabela `appendix_o10_o7` (`journal_tables --o10-o7-runs`, `runs/journal-tables-v12`, log `runs/journal-tables-v12.log`; nijedan ključ ni tabela iz v11 se nisu promenili), tekst u `results.tex` (pasus „Legal reranker“), `discussion.tex` (`sec:disc-legal-reranker`), `methods.tex` (`sec:legal-reranker`) i prilog `tab:app-o10-o7` u `main.tex`. Rezultat je u Odlukama (CLAUDE.md).
- [x] 4. Poređenje tri stanja (none/msmarco/legal) sa intervalima i Holm-om, po seedu; u časopisu tabela `results_legal_reranker` i prilog.
- [x] 4a. Isto poređenje za P_unique pri B = 2500 (iz `stats_comparisons.csv` O10 runova, bez novog računanja): ključevi `o10pu-*`, tabela `appendix_legal_reranker_punique` (`runs/journal-tables-v8`), tekst u `results.tex`. Isti obrazac kao R_unique.

Napomena: u tekstu časopisa ostaju tri mesta `\todo` koja pominju O10. Plan ih ne traži za ovaj korak; prva dva čekaju O7, treće je po izboru: `bge-reranker-v2-m3` kao četvrto stanje (`results.tex`), čitanje po CUAD kategorijama za pravni reranker i `bge-reranker-v2-m3` (`results.tex`) i ponavljanje ablacije šablona sa oba rerankera (`limitations.tex`).

### A3 · Definisani pojmovi i unakrsna upućivanja
- [x] 1. Ekstrakcija definisanih pojmova (`src/chunking/definitions.py`): CUAD 13.292 pojma, medijana 15 po ugovoru (`runs/a3-extraction/cuad_stats_v2.csv`).
- [x] 2. Upućivanja: 79% razrešeno na unit parsera (Section 83%, Article 87%, Exhibit 60%).
- [x] 3. Proširenje (`src/eval/expansion.py`): prvi run na oba skupa (`runs/<id>/expansion/`), statistika `src/eval/expansion_stats.py` (`effects.csv`, `category_effects.csv`). Dobitak na CUAD-u dolazio je samo iz 4 kategorije preambule. **Drugi run (19. 12. 2026), po odluci tima** (`annotations/a3/stop_lista_odluka.xlsx`): stop-lista od 7 pojmova u `configs/a3_stoplist.yaml` (`python -m src.chunking.stoplist`), bez definicija iz preambule (`definitions.preamble_end`), samo definicije, granica 1000 znakova. Način `defs_stoplist` (i ablacije `defs_stop_only`, `defs_preamble_only`) u `runs/paper2-doc-fixed/expansion-v2/` i `runs/paper2-corpus/expansion-v2/` (logovi `runs/a3-expansion-v2-{cuad,legalbenchrag}.log`, `runs/a3-expansion-stats-v2-*.log`, sažetak `runs/a3-v2-summary.log`). Stari načini `none` i `defs` u novom folderu su identični prvom runu (svih 2,45 mil. redova, `runs/a3-v2-old-modes-check.log`). Isključeno: CUAD 2.515 od 13.292 definicije (preambula 2.339, stop-lista 804), LBR 4.227 od 37.410. **Rezultat pri B = 2500: hipoteza A3 nije potvrđena.** CUAD: R_unique značajno niži u 30/30 podešavanja (−0,022 do −0,008); 4 kategorije preambule više ne dobijaju (−0,001), ostalih 37 kategorija −0,020 (prvi run −0,043). LBR: značajno niži u 11/30, nigde viši (−0,027 do +0,000). Sama stop-lista ne uklanja artefakt (+0,30 u kategorijama preambule), uklanja ga pravilo o preambuli. Upućivanja ostaju poseban način `refs` (prvi run). **U časopisu (19. 12. 2026, `runs/journal-tables-v20`):** metode `sec:expansion` (pasus „Generic terms and the preamble“: stop-lista, operativno pravilo o preambuli i njegova ograničenja, broj isključenih definicija), rezultati u `sec:res-types` (pasusi „Definitions and cross-references“ i „The first run: an artefact that looked like a gain“, tabela `tab:res-expansion` = `results_expansion`), prilog `app:expansion` (`tab:app-expansion-v2-cuad`, `-lbr`, `-categories`; tabele prvog runa ostaju, označene kao prvi run), diskusija `sec:disc-structure`, `tab:disc-guide`, korak 5 liste u `sec:disc-guide`, zaključak (RQ3), uvod (glavni nalazi) i ograničenja (pasus „Context expansion“). Ključevi `a3v2-*` i `a3v2cat-*` (`journal_tables --expansion-v2 expansion-v2 --a3-stoplist configs/a3_stoplist.yaml --a3-stoplist-xlsx annotations/a3/stop_lista_odluka.xlsx`); svih 53.775 ključeva v19 ima istu vrednost. Oznake „preliminary“ i `\todo` za stop-listu su uklonjeni; ostaje samo `\todo` za korak 4 u `sec:expansion`.
- [~] 4. Ručna provera na 20 ugovora. Vraćena O8.3 provera pokriva samo granice parsera, ne definicije i upućivanja. **Paket za proveru definicija i granice preambule (19. 12. 2026):** `A3_provera_definicija.zip` u korenu (nije u gitu dok se ne vrati), napravljen sa `python -m src.annotation.definitions_check export` (log `runs/a3-definitions-check.log`). Isti 20 samostalnih CUAD ugovora kao u O8.3 (spisak iz `annotations/o83/odgovori/o8_3_provera_granica/boundaries/index.jsonl`, tekstovi provereni po sha256); ekstrakcija kao u drugom runu (`definitions.extract`, `configs/a3_stoplist.yaml`, `preamble_end`): 449 definicija (prva po pojmu, ona koju proširenje dodaje; 69 u preambuli, 30 na stop-listi), 0 do 116 po ugovoru, 106 podvučenih navoda kao pomoć za traženje propuštenih; procena oko 1 h 45 min. U zipu: `UPUTSTVO.pdf`, `definicije.xlsx` (`tacno` da/ne/delimicno), `propustene.xlsx`, `preambula.xlsx` (`granica_tacna`, `prava_granica_pocetak_teksta`) i `ugovori/NN_*.html`. Ključ (`index.jsonl`, `tekst/`, `export_info.json`) je u `annotations/a3/provera_definicija/` i ne ide u zip. Ocena kad se fajlovi vrate: `python -m src.annotation.definitions_check score --returned <folder sa tri .xlsx> --out-dir runs/a3-definitions-check` (preciznost, odziv = tačne / (tačne + propuštene), udeo tačnih granica preambule, po ugovoru i ukupno, bootstrap po ugovorima, seed 0). Upućivanja ovaj paket ne proverava.
- [x] 5. Promena R_unique ukupno i po tipu spana iz A1. Urađeno na sadašnjem (privremenom) runu: `python -m src.eval.expansion_types --types annotations/span_types.csv --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out runs/a3-expansion-types` (log `runs/a3-expansion-types.log`; 58 s na CPU-u). Prošireni skupovi se ponovo grade za upite 500 označenih spanova i daju tačno sačuvani run (180.000 vrednosti, 0 različitih). Definicije ne menjaju pokrivenost spanova tipa definicija (LBR +0,009, CUAD −0,012, nije značajno), a upućivanja ne podižu spanove tipa upućivanje (−0,008 i −0,023); definicije značajno spuštaju 6 od 8 tipova na LBR-u i 5 na CUAD-u, a dižu samo „ostalo“ na CUAD-u (preambula). U časopisu: pasus „Expansion and span types (preliminary)“ u `results.tex`, metode `sec:expansion`, `tab:app-expansion-types`, ključevi `a3t-*` i `a3tp-*`. Posle odluke o stop-listi i novog runa (korak 3) ponoviti istom komandom nad novim folderom. **Ponovljeno nad drugim runom (19. 12. 2026):** `python -m src.eval.expansion_types --types annotations/span_types.csv --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --stored-corpus runs/paper2-corpus/expansion-v2 --stored-doc runs/paper2-doc-fixed/expansion-v2 --out runs/a3-expansion-types-v2` (log `runs/a3-expansion-types-v2.log`; reprodukcija 225.000 vrednosti, 0 različitih). Sa `defs_stoplist`, B = 2500, zbirno po podešavanjima: spanovi tipa definicija bez značajne promene (CUAD −0,017 [−0,031; +0,002], LBR +0,014 [−0,004; +0,034]); svi ostali tipovi osim „ostalo“ značajno niži na oba skupa (CUAD −0,023 do −0,049, LBR −0,010 do −0,016); „ostalo“ (preambula) na CUAD-u više ne raste (+0,580 u `defs` → −0,023). Svi spanovi: CUAD −0,031 [−0,044; −0,021], LBR −0,009 [−0,015; −0,003]. U časopisu (v20): pasus „Expansion and span types“ u `results.tex` (bez „preliminary“) i `tab:app-expansion-v2-types` (`appendix_expansion_v2_types`), ključevi `a3v2t-*` i `a3v2tp-*` (`journal_tables --a3-types-v2 runs/a3-expansion-types-v2`); upućivanja po tipu i dalje iz prvog runa (`a3t-*`, `tab:app-expansion-types`).

### A1 · Pravna tipologija ciljnih spanova
- [x] 1. Šema tipova sa definicijama i primerima: `annotations/a1/smernice.md` (verzija 0.2 posle pilota). U časopisu: smernice v0.2 na engleskom u Prilogu `app:typology` (`journal/main.tex`), sa po jednim primerom po tipu iz pilota, izabranim pravilom, ne ručno (`python -m src.annotation.guideline_examples` → `journal/tables/appendix_a1_examples.tex`, log `runs/a1-guideline-examples.log`).
- [x] 2. Uzorak 500 spanova (`annotations/a1/sample.csv`, `src/annotation/span_types.py sample`, seed 2027): samostalni CUAD 5 × 41 kategorija, LBR pod-skupovi bar 40, ostatak po korenu broja upita.
- [x] 3. Pilot (18. 12. 2026): dva anotatora nezavisno, prosečna kappa 0,956 (po tipu 0,878–1,000), tačno poklapanje 84% (`annotations/a1/kappa_pilot.csv`). 8 neslaganja rešeno dogovorom (`annotations/a1/neslaganja_pilot_odluke.xlsx`); konačne oznake `annotations/a1/pilot_konacno.csv`; smernice v0.2 sa pravilima 14–21. Izmene v0.1 → v0.2 i koje neslaganje je dalo koje pravilo opisane u `journal/sections/data.tex` (paragraf „Changes to the guidelines after the pilot“). Podela tipova na opšta pravila i kvalifikacije još nije fiksirana (predlog u `neslaganja_pilot_odluke.xlsx`, list „Predlozi za v0.2“; TODO u `data.tex` ostaje).
- [x] 4. Glavna anotacija (450) vraćena 18. 12. 2026: `annotations/a1/odgovori/glavna_anotacija.xlsx`. Pravnikov podskup (100) vraćen 19. 12. 2026: `annotations/a1/odgovori/pravnik.xlsx` (kopija fajla `pravnik_popunjen.xlsx` iz korena; svih 100 spanova označeno, bez grešaka u oznakama, tekst spanova nepromenjen); slaganje je u A4, korak 2. Konačne oznake spojene: `python -m src.annotation.span_types merge annotations/a1/pilot_konacno.csv annotations/a1/odgovori/glavna_anotacija.xlsx` → `annotations/span_types.csv` (500 spanova, log `runs/a1-merge.log`), iste kao u analizama A1.6 i A1.7. Pravnikov fajl služi samo za slaganje i ne ulazi u konačne oznake; ako tim posle razgovora sa pravnikom promeni oznake, ponoviti `merge`, A1.6 i A1.7.
- [-] 5. Predanotacija: ne radi se, sve oznake rade ljudi (odluka 18. 12. 2026).
- [x] 6. Pokrivenost po tipu spana (18. 12. 2026): `python -m src.annotation.type_coverage` → `implementacija/runs/a1-span-types/` (log `runs/a1-span-types.log`): R_unique spana i P_unique upita po svakom od 8 tipova (višestruke oznake), ponderisano i sa jednakim težinama, svi splitteri, retrieveri, rerank i dubine, bootstrap po dokumentima; dodatno (nije utvrđeno unapred) efekti reranka i A − fiksni po tipu pri B = 2500, Holm preko 8 tipova × 5 retrievera (`type_effects.csv`). Pokrivenost se malo razlikuje po tipu; rerank posle MPNet-a na LBR-u gubi sve tipove (značajno 6 od 8 tipova sa fiksnim prozorima). U časopisu: slika `figure_span_types`, tabela `tab:app-a1-types`, ključevi `a1t-*` (`journal_tables`, v9).
- [x] 7. Test hipoteze o izuzecima i uslovima: utvrđen unapred (odluka tima 18. 12. 2026, `implementacija/annotations/a1/grupisanje_odluke.xlsx`, smernice v0.3 odeljak „Analiza“, `journal/sections/methods.tex` „Test for qualifications“). Pokrenut na glavnoj anotaciji (`python -m src.annotation.qualification_test analyze` → `runs/a1-qualification/`): nijedan od 30 kontrasta nije značajan posle Holma (ni sa jednakim težinama; u tercilima dužine 1 od 180), najveći kontrasti su pozitivni (rerank posle MPNet-a više gubi opšta pravila). Hipoteza nije potvrđena na nivou spana; ograničenje: većina kvalifikacija je u istom spanu kao pravilo (CUAD 113 od 121). Pouzdanost: drugo nezavisno označavanje 50 spanova pre usaglašavanja, kappa za 4 grupe 0,871 (94% slaganja), prosečna kappa po tipu 0,899 (`runs/a1-qualification/reliability*.csv`, `annotations/a1/kappa_glavna_50.csv`). U časopisu: `results.tex` (`sec:res-types`, tabela `tab:res-a1-test`), prilog `app:a1`, `data.tex`, diskusija, zaključak i uvod; ključevi `a1q-*`, `a1-kappa-main-*`, `a1-main-*` (`journal_tables` v9).

### A2 · Analiza po CUAD kategorijama
- [x] 1. Rezultati po 41 kategoriji: `runs/paper2-doc-fixed/cuad_categories/` (`src/eval/cuad_categories.py`), B = 2500, Holm po kategorijama.
- [x] 2. Kategorije sa malo upita: nijedna nema manje od 5 (najmanja Source Code Escrow, 13).
- [~] 3. Pravno tumačenje 8 kategorija u časopisu (`journal/sections/results.tex`, „What the categories mean legally“, tabela `tab:res-category-examples`): Price Restrictions, Most Favored Nation, Change Of Control (gube i bez šablona), Minimum Commitment, Rofr/Rofo/Rofn, Covenant Not To Sue (gubitak postaje dobitak), Governing Law, Agreement Date (formulaične). Primeri i opisni brojevi: `python -m src.eval.category_examples --template-effects runs/journal-tables-v7/template_category_effects.csv --latex-out ../journal/tables/results_category_examples.tex --numbers-out ../journal/tables/category_examples_numbers.tex` (ključevi `cex-*`, log `runs/category-examples.log`, izlaz `runs/category-examples/`). Nacrt na srpskom `docs/a2/tumacenja.md`; čeka pravnika (A4).
- [x] 4. Puna tabela u prilogu: `runs/journal-tables/appendix_cuad_categories`.

### O11 · Analiza grešaka
- [-] Za rad 2: 10–15 primera gde strukturni chunking pomaže ili šteti; nije ušlo u gotov rad 2, primeri idu u časopis.
- [x] 1. Uzorak: 40 potisnutih pasusa i 40 nenađenih spanova, pola po skupu (`annotations/o11/`, `src/eval/error_sample.py`, seed 0). Ukupno potisnutih iz top-5: 8.644 (LBR) i 13.936 (CUAD); spanova bez ijednog pogođenog znaka u top-10 svih konfiguracija: 1.898 i 1.299.
- [~] 2. Uzroci po kategorijama. Automatski deo gotov: `python -m src.eval.error_causes --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out runs/o11-causes` (log `runs/o11-causes-<skup>.log`) → `runs/o11-causes/<skup>/` (`mechanisms.csv`, `indicators.csv`, `selection.csv`, `generality.csv`, `by_category.csv`). Pokazatelji su definisani pravilima, bez modela, i računaju se nad celom populacijom (8.644 i 13.936 potisnutih pasusa, 1.898 i 1.299 promašenih spanova), uz kontrolnu grupu; rezultati su u CLAUDE.md (Odluke). Ručne oznake 80 primera vraćene 19. 12. 2026 (`annotations/o11/odgovori/potisnuti.xlsx`, `promaseni.xlsx`) i analizirane: `python -m src.eval.error_labels` (log `runs/o11-manual.log`) → `runs/o11-manual/` (`labels.csv`, `causes.csv`, `agreement.csv`, `flags.csv`, `examples.csv`); u časopisu ključevi `o11m-*` (`runs/journal-tables-v18`, opcija `--o11-manual`), tabele `tab:res-err-manual`, `tab:res-err-examples`, prilog `tab:app-err-manual`, pasus „Hand labels“ u metodama i „Causes labelled by hand“ u rezultatima; rezultat je u Odlukama. Ablacija šablona na LBR-u (pitanje bez „Consider the …;“, kao A2 za CUAD) zakazana posle O7: `scripts/o11_template_ablation.sh` → `runs/o11-lbr-template-ablation-{doc,corpus}/`. U časopisu (19. 12. 2026): automatski pokazatelji su u `sec:res-errors` (tabele `tab:res-err-mechanisms`, `tab:res-err-demoted`, `tab:res-err-missed`), u metodama `sec:protocol-errors`, u prilogu `app:errors` (`tab:app-err-selection`, `tab:app-err-generality`), uz pasus u diskusiji (`sec:disc-rerank`), ograničenjima i zaključku; ključevi `o11-*` iz `journal_tables --o11-causes` (`runs/journal-tables-v16`; ključevi isti kao u v15). Za ručne oznake i ablaciju stoje `\todo`.
- [x] 3. Veza sa tipovima iz A1: `python -m src.eval.error_types --types annotations/span_types.csv --causes runs/o11-causes --out runs/o11-types` (log `runs/o11-types.log`) → `span_links.csv`, `by_type.csv`, `passages_by_type.csv`, `sample_overlap.csv`. Veza ide preko automatskih pokazatelja za svih 500 označenih spanova, jer se samo 3 od 80 ručno označavanih primera poklapaju sa spanom iz A1 (odstupanje od plana, u Odlukama). Kvalifikacije su duže i A ih češće seče (CUAD +16,1 p.p., LBR +16,7) i češće upućuju van spana (+12,2 i +17,5), ali nisu češće promašene niti ih reranker češće potiskuje; istraživački, bez testova. U časopisu: `tab:res-err-types`, `tab:app-err-types`, ključevi `o11t-*`.
- [x] 4. 2–3 primera za rad (19. 12. 2026): `runs/o11-manual/examples.csv`, tabela `tab:res-err-examples`. Pravilo: za svaki od tri najčešća imenovana uzroka (bez `other`) primer sa najkraćim tekstom od bar 80 znakova među onima gde se pokazatelj slaže sa oznakom: demoted-010 (presek granicom), missed-021 (leksičko neslaganje), missed-012 (definicija drugde); prevodi komentara u `annotations/o11/komentari_en.csv`.

### A4 · Pravnik u timu i ocena upotrebljivosti
- [ ] 1. Naći pravnika i dogovoriti ulogu (Janko i Dražen; može odmah).
- [~] 2. Slaganje na 100 spanova iz A1 (Cohenova kappa): izračunato 19. 12. 2026; neslaganja još nisu rešena.
  - Slaganje pravnika i glavne anotacije: `python -m src.annotation.span_types kappa annotations/a1/odgovori/pravnik.xlsx annotations/a1/odgovori/glavna_anotacija.xlsx --out annotations/a1/kappa_pravnik.csv` (log `runs/a1-kappa.log`) i `python -m src.annotation.qualification_test reliability <isti fajlovi> --out-dir runs/a1-expert` (log `runs/a1-reliability.log`; poseban folder, da se `runs/a1-qualification/reliability*.csv` drugog anotatora ne prepiše).
  - Tabela neslaganja za tim i pravnika: `python -m src.annotation.qualification_test disagreements <isti fajlovi> --names pravnik tim --out annotations/a1/neslaganja_pravnik.xlsx` (40 spanova; kolone `odluka` i `napomena` su prazne).
  - Test A1.7 ponovljen sa pravnikovim oznakama na tih 100 spanova (provera osetljivosti, nije utvrđena unapred): `python -m src.annotation.qualification_test analyze --labels annotations/a1/pilot_konacno.csv annotations/a1/odgovori/glavna_anotacija.xlsx --override annotations/a1/odgovori/pravnik.xlsx --out-dir runs/a1-qualification-expert` (log `runs/a1-qualification-expert.log`). Ista komanda bez `--override` reprodukuje `runs/a1-qualification` bajt po bajt.
  - U časopisu: ključevi `a1-kappa-expert*`, `a1-expert-*` i `a1qx-*` (`journal_tables`, `runs/journal-tables-v13`), tabela `appendix_a1_kappa` sa kolonama za pravnika; tekst u `data.tex` (pasus „Agreement with the legal expert“), `results.tex` (pasus „The test with the expert's labels“), `main.tex` (`sec:expert`, zaključak RQ2, prilog `app:a1`), `limitations.tex` i `discussion.tex`. Rezultat je u Odlukama.
  - Paket `Pravnik_2.zip` u korenu (19. 12. 2026): 40 neslaganja (zajedno sa timom), provera posledica iz A7 (`A7_posledice.xlsx`) i ponovo pregled tumačenja (A2.3, 8 kategorija).
- Ostaje: tim i pravnik rešavaju 40 neslaganja (plan: „rešiti neslaganja“); posle toga dopuniti dva mesta `\todo` sa oznakom A4.2 (`data.tex`, `main.tex`) i jedno u `limitations.tex`. Mesto `\todo{A4.1}` u `data.tex` čeka podatak ko je pravnik (kvalifikacija, koautor ili učesnik) i potvrdu da je označavao bez uvida u oznake tima; od toga zavise rečenice koje ga navode kao nezavisnog pravnog stručnjaka. Zadatak 2 iz paketa `Pravnik.zip` (pregled tumačenja šest vrsta klauzula, A2 korak 3) nije vraćen uz ovaj fajl.
- [x] 3. Ocena upotrebljivosti 50–100 upita, slepo. Ocene vraćene 19. 12. 2026: `annotations/a4/odgovori/ocene.xlsx` (180 skupova, sve ocene u {1, 2, 3}, id-jevi i ostale kolone nepromenjeni). Alat gotov 19. 12. 2026: `python -m src.annotation.usability sample|package|analyze` (`src/annotation/usability.py`, testovi `tests/test_usability.py`).
  - `sample` vuče upite iz A1 uzorka (jednak broj po stratumu: CUAD kategorija, odnosno izvor u LegalBench-RAG-u), čita top-5 pasusa svakog sistema iz logova i piše knjižicu sa pitanjima i skupovima odlomaka (`odlomci.html`), tabelu za ocene (`ocene.csv`), uputstvo (`UPUTSTVO.html`) i ključ samo za tim (`kljuc.csv`: koji skup je koji sistem, R_unique i P_unique baš prikazanih pasusa).
  - Slepo: skup nosi broj, ne ime sistema; brojevi su slučajna permutacija po upitu; sistemi sa istim pasusima istim redom prikazuju se jednom. Odlomak iz drugog dokumenta je označen, kao i odlomak koji je već bio u ranijem skupu istog upita.
  - `package` pravi `odlomci.pdf`, `UPUTSTVO.pdf` (LibreOffice) i `ocene.xlsx` i pakuje ih u zip; ključ ne ulazi u zip.
  - Predlog dizajna je `implementacija/annotations/a4/design.json`: 30 + 30 upita, top-5, tri sistema po skupu (fiksni prozori, A, A + MS MARCO rerank; prvi stepen MPNet na LegalBench-RAG-u, BM25+MPNet na CUAD-u), svi dokumenti. Nacrt po tom predlogu je u `implementacija/runs/a4-usability-draft/` (van gita; log `runs/a4-usability-draft.log`): 60 upita, 180 skupova, knjižica od 195 strana, procena 7,5–8,5 sati. **Čeka potvrdu dizajna** (broj upita, sistemi, da li samo dokumenti iz `splits/o9_test.json` da bi mogao da uđe pravni reranker); posle toga `sample --out annotations/a4` i zip `A4_ocena_upotrebljivosti.zip` u korenu. **Dizajn potvrđen 19. 12. 2026 (Matija: 60 upita, 3 sistema):** `annotations/a4/` (ključ `kljuc.csv` samo za tim), zip `A4_ocena_upotrebljivosti.zip` u korenu (log `runs/a4-usability.log`); čekaju se ocene.
- [x] 4. Skala 1–3 sa komentarom: u uputstvu i u tabeli (`ocena` sa padajuće liste 1, 2, 3; `komentar` šta nedostaje); 123 komentara, svi uz ocene 1 i 2.
- [~] 5. Prosečna ocena sa intervalom, Spearman sa R_unique: analiza je napisana i utvrđena pre ocena (opis na vrhu `src/annotation/usability.py`): prosečna ocena i udeo ocena 3 i 1 po sistemu; uparene razlike sistema (test zamene znaka po dokumentu, Holm po parovima skupa); Spearman ocene i R_unique prikazanih pasusa preko svih parova (upit, sistem), po sistemu, za P_unique i za razlike unutar upita; intervali iz bootstrapa po dokumentu. Proverena na simuliranim ocenama (samo da kod radi; nisu rezultat). **Urađeno 19. 12. 2026:** `python -m src.annotation.usability analyze annotations/a4/odgovori/ocene.xlsx --key annotations/a4/kljuc.csv --out-dir runs/a4-usability --log runs/a4-usability-analyze.log` → `runs/a4-usability/` (`by_system.csv`, `comparisons.csv`, `correlation.csv`, `by_rating.csv`, `ratings.csv`). U časopisu: ključevi `a4u-*` (`runs/journal-tables-v18`, opcija `--a4-usability`), tabele `tab:expert-usability`, `tab:expert-comments` i prilog `app:a4` (`tab:app-a4-comparisons`, `tab:app-a4-correlation`, `tab:app-a4-themes`); tekst u `main.tex` (`sec:expert`, zaključak RQ2, budući rad), `discussion.tex` (pasus o kvalifikacijama, red „Evaluation measure“ u `tab:disc-guide`), `introduction.tex`, `limitations.tex`. Rezultat je u Odlukama.
- [x] 6. 2–3 komentara za rad (19. 12. 2026): `python -m src.annotation.usability_comments runs/a4-usability` (log `runs/a4-usability-comments.log`) → `runs/a4-usability/comments/` (teme po pravilima sa ključnim rečima, `theme_counts.csv`, `full_coverage.csv`, `selection.csv`). Pravilo izbora: za svaku ocenu sa komentarima najčešća tema i u njoj komentar dat za najviše skupova; isto za skupove sa R_unique = 1 i ocenom ispod 3. Izabrani: u005-s1, u054-s1, u033-s1; prevod na engleski u `annotations/a4/komentari_en.csv` (skripta proverava da srpski tekst odgovara analiziranom). Teme i izbor nisu utvrđeni unapred (navedeno u radu).

### O12 · Novi srodni radovi
- [x] 1. Pretraga radova 2025–2026: 25 proverenih radova u `docs/o12_srodni_radovi.md`, BibTeX u `docs/o12_refs.bib`.
- [x] 2. Obavezni radovi: svih pet pronađeno; za NORA 2026 izabran jedini rad o ugovorima u zborniku (Biswas i Anish), proveriti da li je to traženi.
- [x] 3. Beleška za svaki rad (šta radi, po čemu se razlikujemo).

### A5 · Pozicioniranje u AI and Law literaturi
- [x] 1. Radovi iz samog časopisa 2024–2026: 12 radova iz AI and Law 2024–2026 (7 novih u drugoj rundi, uz klasične Bench-Capon i Coenen 1992 i Prakken i Sartor 1996) u `journal/sections/related_work.tex`; provera u `docs/journal_refs_verification.md` (odeljak A5).
- [x] 2. COLIEE, JURIX, ICAIL: COLIEE 2023 i 2025, ICAIL 2017–2025 (8 radova, `mori2025` prebačen sa arXiv-a na ICAIL 2025) i JURIX 2024–2026 (9 radova); isti fajlovi.
- [x] 3. Veza sa pravnim zaključivanjem: novi pododeljak „Rules, exceptions and qualifications in legal reasoning“ (`sec:related-reasoning`): pravilo i izuzetak, prioriteti, teret dokazivanja, defeasible i deontički opis ugovora, anotacija definicija, upućivanja i izuzetaka.
- [~] 4. Tri doprinosa na kraju odeljka 2: „What is new“ sada imenuje najbliže radove i razliku za svaki doprinos; uskladiti sa konačnim rezultatima (TODO u tekstu), uvod nije menjan jer se doprinosi poklapaju.

### A6 · Vodič za praksu
- [~] 1. Tabela preporuka: nacrt `journal/sections/discussion.tex` (`tab:disc-guide`), samo iz gotovih rezultata; red za O9 („First-stage encoder“) dodat 18. 12. 2026; redovi za O7, A1, A4 i tip dokumenta pri tri budžeta su TODO.
- [~] 2. Pravila kada ne uključivati reranker: isti odeljak (uključuje O10).
- [~] 3. Redosled evaluacije: isti odeljak; O9 dopisan (korak 2); koraci za O7 i A3 su TODO.

### A7 · Šta propust znači pravno
- [~] 1. Tabela 5–8 propusta i posledica: `python -m src.eval.miss_examples --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out runs/a7-miss-examples --latex-out ../journal/tables/discussion_misses.tex` (log `runs/a7-miss-examples.log`); 7 primera (izbor po leksičkim znacima, ilustracija, ne A1 tipologija) u `journal/tables/discussion_misses.tex`, uvod u `journal/sections/discussion.tex` (odeljak 8.1). Kolona posledica je čitanje autora; čeka pravnika (A4, korak 2).
- [ ] 2. Provera sa pravnikom.

### A8 · Ograničenja i etika
- [x] 1. Ograničenja (jezik, uzorak, poverljivost, lažna sigurnost): `journal/sections/limitations.tex`. Udeo upita sa R_unique = 0 kod preporučene konfiguracije: `python -m src.eval.zero_coverage` → `runs/zero-coverage/` (log `runs/zero-coverage.log`). Osetljivost na ponovljena pitanja: `python -m src.eval.question_clusters` → `runs/question-clusters/` (log `runs/question-clusters.log`), u `methods.tex` i prilogu `app:question-clusters`; na CUAD-u rerank posle MPNet i BM25+MPNet više nije značajan (CLAUDE.md, Odluke). Distraktori i dužine: `python -m src.eval.dataset_counts --out ...` → `runs/paper2-corpus/dataset_counts_lengths.csv`. Po izvoru pri B ∈ {500, 2500, 5000}: `runs/paper2-corpus/tables-perm100k-subsets-budgets/`, prilog `app:subsets-budgets`. Tabele i ključevi: `runs/journal-tables-v7`.
- [x] 2. Sistem nije pravni savet; ne meri se tačnost odgovora: `journal/sections/limitations.tex` (Not legal advice, What is not measured).
- [~] Otvoreno u odeljku: 4 mesta `\todo` u `limitations.tex` (19. 12. 2026), koja čekaju druge korake: A4.2 (dopuna posle rešavanja neslaganja sa pravnikom), O7 (hardver i vreme po upitu), O7 i O10 (ponavljanje ablacije šablona), O13 (licence). O8.3 je upisan; identitet i broj stručnjaka i anotatora se ne navode (odluka 19. 12. 2026). Zato je korak na grafu u toku.

### O13 · Reproduktivnost
- [ ] 1. Javni repozitorijum sa runovima i skriptama.
- [ ] 2. Objava anotacija iz A1 ako licence dozvoljavaju.
- [ ] 3. Modeli iz O9 i O10 na Hugging Face-u.
- [ ] 4. Anonimna kopija ako treba.
- [x] 5. Jedna komanda za glavne tabele: `bash scripts/reproduce.sh tables` (oko 35 min, CPU); proba `runs/repro-20261218/` daje identične tabele i `numbers.tex`, slike se razlikuju samo po datumu. Dodati `journal_tables` kad tekst bude konačan.

### A9 · Format i izjave
- [x] 1. Springer Nature šablon, provera Submission guidelines (`journal/`, `journal/submission_checklist.md`).
- [~] 2. Sažetak (233 reči bez TODO, samo gotovi rezultati), 6 ključnih reči i predlog naslova u `journal/main.tex`; rečenica za O9 dodata 18. 12. 2026 (250 reči bez TODO); dopuniti posle A1, A4, O7; dužina nije proverena (prevod ne radi lokalno).
- [ ] 3. Izjave (finansiranje, sukob interesa, podaci i kod, doprinos autora).
- [ ] 4. Izjava o upotrebi LLM-ova.
- [ ] 5. Anonimizacija ako je recenzija slepa.
- [ ] 6. Vektorske slike, tabele kao tekst.

### A10 · Propratno pismo i slanje
- [ ] 1. Propratno pismo.
- [-] 2. Navesti oba ICIST rada i obim proširenja. Ne radi se: časopis je odvojen rad i ne pominje ICIST radove (Odluke u CLAUDE.md, 18. 12. 2026); uklonjeno iz `journal/` i `refs.bib`.
- [ ] 3. Predlog recenzenata.
- [ ] 4. Interna recenzija i odobrenje koautora.
- [ ] 5. Slanje i tabela odgovora recenzentima.

- [x] A2, ablacija šablona CUAD upita: `runs/a2-template-ablation/` (vidi Odluke u CLAUDE.md).
