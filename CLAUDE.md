# Legal Clause Retrieval: rad 2 za ICIST 2027 i časopis AI and Law

Studija pronalaženja pravnih dokaza na nivou karaktera (chunking, retrieveri, reranking) na LegalBench-RAG i CUAD. Autori: Janko Tufegdžić, Matija Dodović, Marija Dovijanić, Dražen Drašković (ETF Beograd).

- **Plan istraživanja:** [docs/plan_istrazivanja.pdf](docs/plan_istrazivanja.pdf). Za svaki korak navodi cilj, korake, izlaz i uslov „Gotovo kada“; korake za rad 2 (O1–O4, O8) opisuju strane 13–15, a korake za časopis strane 16–24. Pročitaj opis koraka pre nego što ga počneš.
- **Rad 1** („When Does Reranking Help?“, gotov, ide na ICIST 2027): `rad.pdf` na grani `icist2027`. Jednačina 2 (P_k, R_k), jednačina 3 (R_unique) i tabele 1–5 su referenca za ovaj kod.
- **Rok za rad 2:** 1. 2. 2027, strog. Word šablon, 8–16 strana.

## Pravila rada

- Odgovaraj na srpskom; kod, komentari i commit poruke na engleskom.
- Do 1. 2. 2027 prioritet su koraci za rad 2 (O1–O4, O8). Korake za časopis ne počinji pre toga, osim ako se izričito traži.
- Pre početka koraka proveri da su njegove zavisnosti gotove (tabela ispod).
- Ne menjaj gold spanove, evaluacioni uzorak ni definicije metrika bez izričitog odobrenja.
- Dokumenti iz evaluacionih kolekcija nikad ne ulaze u trening ni u izbor hiperparametara. Samostalni CUAD i CUAD deo LegalBench-RAG-a dele izvorne ugovore, pa se iz treninga isključuju oba.
- Postojeće runove u `runs/` ne briši i ne prepisuj (runner to i odbija bez `--resume`).
- Brojevi u tabelama i tekstu rada dolaze iz skripti nad `runs/`; nikad ih ne unosi ručno.
- Pre svakog novog eksperimenta pokreni testove.
- Pre dugog treninga ili velikog pokretanja napiši kratak plan (šta, koliko konfiguracija, koji hardver) i sačekaj potvrdu.
- Ako rezultat protivreči zaključku iz rada 1, prijavi ga. Ne prilagođavaj analizu da bi se zaključak održao.
- Odluku ili odstupanje od plana upiši u odeljak „Odluke“ ispod, sa razlogom.

## Kod

Sav kod je u `implementacija/`; komande se pokreću iz tog foldera. Detalji su u [implementacija/README.md](implementacija/README.md).

```bash
python -m src.eval.run_experiments --max-docs 15 --max-queries-per-source 15 --run-id <id>   # glavni run rada 1 (60 + 15 upita)
python -m src.eval.recompute runs/<id> --compare reference/paper1_reported.csv --partial      # O1: poređenje sa radom 1
python -m src.eval.tables runs/<id>      # O2: tabele R_k / R_unique, po k i po budžetu
python -m src.eval.stats runs/<id>       # O3: intervali, p-vrednosti, Holm
python -m src.eval.rerank_effect runs/<id>   # O4: dobijeno/izgubljeno, promašaj kandidata/redosleda
python -m pytest                         # testovi; ne traže modele ni podatke
```

| Modul | Uloga |
| --- | --- |
| `src/eval/runlog.py` | Format runa: `runs/<id>/{run_config.json, gold.jsonl, candidates/*.jsonl, results.csv}`; top-100 prvog stepena po upitu i skor rerankera za top-50 |
| `src/eval/provenance.py` | Verzije, revizije modela, git commit, otisci korpusa i gold fajla |
| `src/eval/metrics.py` | P_k i R_k (jednačina 2, nepromenjeno), R_unique, preciznost bez duplikata, sečenje na budžet |
| `src/eval/tables.py` | `runs/<id>/tables/`: per_query, summary, comparisons, contrasts, best; dubine `k`, `chars` (budžet) i `candidates` (top-n prvog stepena, O4) |
| `src/eval/stats.py` | Upareni bootstrap i permutacioni test po dokumentu, Holm |
| `src/eval/rerank_effect.py` | Razlaganje efekta reranka po upitu (O4) |
| `reference/paper1_reported.csv` | 21 konfiguracija iz rada 1 (tabele 4–5, odeljci 4.3–5), na 4 decimale |

Nazivi iz rada u kodu: fiksni prozori = `naive`, RCTS = `rcts`; MPNet = `dense_generic`, LEGAL-BERT = `dense_legalbert`, BM25 + MPNet = `hybrid_generic`, BM25 + LEGAL-BERT = `hybrid_legalbert`; kolekcije `legalbenchrag` i `cuad`.

Okruženje: pravi runovi traže `requirements.txt` (venv u WSL-u, prema README-u) i podatke u `implementacija/data/raw/`. Lokalni Windows Python nema sentence-transformers, faiss, rank_bm25 ni langchain; bez njih testovi prolaze, a test celog runnera se preskače.

## Koraci i stanje

| Korak | Šta | Radi | Zavisi od | Stanje |
| --- | --- | --- | --- | --- |
| O1 | Logovanje po upitu, ponovno pokretanje | Janko i Matija | — | Kod gotov; čeka pravi run i poređenje sa radom 1 |
| O2 | R_unique i budžet karaktera | Janko i Matija | O1 | Kod gotov; čeka run |
| O3 | Statistika | Janko i Matija | O1, O2 | Kod gotov; čeka run, pa provera zaključaka rada 1 (O3.6) |
| O4 | Candidate recall pre reranka | Janko i Matija | O1 | Kod gotov; čeka run (za strukturne varijante čeka O8) |
| O8 | Chunking po strukturi (A obavezno, B i C ako stigne) | Matija | O1, O2 | — |
| O5 | Veći uzorak; za rad 2 samo rezultati po pod-skupu | Janko i Matija | O1 | — |
| O9 | Legal SBERT, 2×2 (časopis) | Marija | O1, O3 | — |

Ostali koraci za časopis (O6, O7, O10–O13, A1–A10) su u planu. Kritični put: O1 → O2 → O3 → O9 → O10 → A4.

Rad 2, „Do Clause Boundaries Help? Structure-Aware Chunking and Distinct Evidence Coverage in Legal Retrieval“:

- **RQ1:** Koliko dupli kredit u R_k menja poređenja splittera i retrievera, i da li zaključci važe pri istom budžetu karaktera?
- **RQ2:** Da li chunking po strukturi dokumenta povećava jedinstvenu pokrivenost dokaza, i za koje retrievere?
- **RQ3:** Kako granice pasusa menjaju ono što reranker dobija: candidate recall u top-50 i smer promene posle reranka?
- **Minimalna verzija:** fiksni, RCTS i strukturna varijanta A; R_unique, budžet, upareni bootstrap i candidate recall. Obim određuje Dražen.

## Odluke

- **Gold je u `runs/<id>/gold.jsonl`**, a ne u `data/gold.jsonl` kako plan kaže, jer zavisi od uzorka, koji se u O5 menja.
- **Čuva se top-100 prvog stepena**, a ne top-50, jer O4 traži i candidate recall u top-100. Reranker ocenjuje top-50, kao u radu 1.
- **Revizije modela se beleže** u `run_config.json`, ali nisu zaključane u konfiguraciji.
- **`runs/` je van gita** (desetine MB po runu); objavljivanje je deo O13.
- **Budžet karaktera:** pasusi po rangu dok zbir dužina ne dostigne B; preklop troši budžet; poslednji pasus se seče i zadržava prve znakove. Tim još treba da potvrdi ovo pravilo, jer alternativa broji samo jedinstvene znakove.
- **O3 testira na dva nivoa:** po podešavanju i zbirno po retrieveru preko 12 podešavanja, kao tabela 3 rada 1, sa jednakim težinama podešavanja.
  - Bootstrap i test zamene znaka rade po dokumentu; test je tačan kada obuhvata najviše 12 dokumenata.
  - Holm familija: vrsta poređenja × metrika × vrsta dubine.
- **O4.2 iz plana je preformulisan.** Plan kaže da se za upite čiji recall padne posle reranka razvrsta uzrok na (a) nije bio u top-50 i (b) reranker ga je spustio. Reranker preuređuje top-50 istog prvog stepena, pa je pad uvek (b). Podela kandidat/redosled se zato primenjuje na ono što posle reranka nedostaje (`missed_candidates` + `missed_order`), a promena se razlaže na `gained` − `lost`.
- **Za proveru (O1/O3):** samostalni CUAD uzorak (prvih 15 ugovora, pa prvih 15 upita) verovatno dolazi iz samo 1–2 ugovora. Potvrdi preko `n_query_docs` u `run_config.json`. Ako je tako, intervali po dokumentu za CUAD su degenerisani i uzorak treba popraviti u O5.
