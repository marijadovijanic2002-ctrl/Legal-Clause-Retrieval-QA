# Legal Clause Retrieval: rad 2 za ICIST 2027 i časopis AI and Law

Studija pronalaženja pravnih dokaza na nivou karaktera (chunking, retrieveri, reranking) na LegalBench-RAG i CUAD. Autori: Janko Tufegdžić, Matija Dodović, Marija Dovijanić, Dražen Drašković (ETF Beograd).

- **Plan istraživanja:** [docs/updated_plan.pdf](docs/updated_plan.pdf) je važeća verzija: original [docs/plan_istrazivanja.pdf](docs/plan_istrazivanja.pdf) sa istim stranama, bez rokova u tekstu i sa kasnijim odlukama (O8.3 u časopisu). Za svaki korak navodi cilj, korake, izlaz i uslov „Gotovo kada“; korake za rad 2 (O1–O4, O8) opisuju strane 13–15, a korake za časopis strane 16–24. Pročitaj opis koraka pre nego što ga počneš.
- **Rad 1** („When Does Reranking Help?“, gotov, ide na ICIST 2027): `icist_1/paper1.pdf`. Jednačina 2 (P_k, R_k), jednačina 3 (R_unique) i tabele 1–5 su referenca za ovaj kod.
- **Rok za rad 2:** 1. 2. 2027, strog. Springer LNCS šablon (`icist_2/`), 8–16 strana.

## Pravila rada

- Odgovaraj na srpskom; kod, komentari i commit poruke na engleskom.
- Sve se radi na `main` (odluka 18. 12. 2026); grane `clause-and-effect` (ranije `icist2027`) i `research/o9-legal-sbert` su spojene u `main` i više se ne koriste.
- Šta je od plana urađeno vodi se u [docs/napredak.md](docs/napredak.md): posle svakog završenog pod-koraka štiklirati ga i dopisati gde je izlaz.
- Do 1. 2. 2027 prioritet su koraci za rad 2 (O1–O4, O8). Korake za časopis ne počinji pre toga, osim ako se izričito traži.
- Pre početka koraka proveri da su njegove zavisnosti gotove (tabela ispod).
- Ne menjaj gold spanove, evaluacioni uzorak ni definicije metrika bez izričitog odobrenja.
- Test dokumenti iz `splits/o9_test.json` nikad ne ulaze u trening ni u izbor hiperparametara. Samostalni CUAD i CUAD deo LegalBench-RAG-a dele izvorne ugovore, pa kopije istog ugovora uvek idu u isti deo podele.
- Postojeće runove u `runs/` ne briši i ne prepisuj (runner to i odbija bez `--resume`).
- Brojevi u tabelama i tekstu rada dolaze iz skripti nad `runs/`; nikad ih ne unosi ručno.
- Samo lokalni modeli. Ne pokreći ništa što zove OpenAI ili drugi API sa modelima u oblaku (`src/generation`, `src/extraction`, `run_generation_eval`, QA u demo aplikaciji), niti koristi `OPENAI_API_KEY`. Retrieval i reranking već rade lokalno. Embedderi, rerankeri i trening koriste otvorene modele sa Hugging Face-a, skinute i pokrenute lokalno; Ollama (lokalno) samo za zadatke sa LLM-om, npr. predanotaciju u A1 (odlučeno 18. 12. 2026: Ollama ne može da trenira, nema cross-encoder rerankere, a kvantizovani embedderi ne bi bili uporedivi sa radovima 1 i 2).
- Sve što se pokreće (runovi, provere, skripte, preuzimanja) piše log u fajl dok radi, ne samo na kraju: napredak (koliko je urađeno od ukupno), međurezultati i greške, sa `flush` posle svakog reda. Log ide u `runs/<ime>.log` i ne briše se. Dug posao se pokreće u tmux-u, a log se prati sa `tail -f`.
- Pre svakog novog eksperimenta pokreni testove.
- Pre dugog treninga ili velikog pokretanja napiši kratak plan (šta, koliko konfiguracija, koji hardver) i sačekaj potvrdu.
- Ako rezultat protivreči zaključku iz rada 1, prijavi ga. Ne prilagođavaj analizu da bi se zaključak održao.
- Odluku ili odstupanje od plana upiši u odeljak „Odluke“ ispod, sa razlogom.

## Kod

Sav kod je u `implementacija/`; komande se pokreću iz tog foldera. Detalji su u [implementacija/README.md](implementacija/README.md).

```bash
python -m src.eval.run_experiments --config configs/paper1.yaml --max-docs 15 --max-queries-per-source 15 --run-id <id>   # mreža i uzorak rada 1 (O1)
python -m src.eval.run_experiments --config configs/experiments.yaml --run-id <id>   # mreža rada 2: + struct_a, struct_b, struct_c
python -m src.eval.recompute runs/<id> --compare reference/paper1_reported.csv --partial      # O1: poređenje sa radom 1
python -m src.eval.tables runs/<id>      # O2: tabele R_k / R_unique, po k i po budžetu
python -m src.eval.stats runs/<id>       # O3: intervali, p-vrednosti, Holm
python -m src.eval.rerank_effect runs/<id>   # O4: dobijeno/izgubljeno, promašaj kandidata/redosleda
python -m src.eval.fragmentation --datasets cuad --chunking naive struct_a struct_b   # O8.7, radi i bez runa
python -m src.chunking.boundary_review export|score --out annotations/boundaries     # O8.3 ručna provera granica
python -m src.eval.paper1_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --sample runs/paper1-repro --n-perm 100000 --out runs/paper1-tables --latex-out ../icist_1/tables   # rad 1 na celom skupu
python -m src.eval.readme                # README.md iz docs/README.template.md; brojevi iz numbers.tex oba rada
python -m src.training.pairs             # O9: podela i parovi
python -m src.training.train --model d --seed 42   # O9: trening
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
| `src/chunking/structure.py` | Parser strukture: ugovori (članovi, odeljci, nabrajanja, definicije) i politike privatnosti (O8) |
| `src/chunking/structural.py` | Chunkeri `struct_a` (do 500 znakova) i `struct_b` (cela odredba) |
| `src/chunking/parent_child.py` | `struct_c`: logovi izvedeni iz `struct_a` logova, vraća roditeljsku odredbu (`struct_b`) |
| `src/eval/fragmentation.py` | Udeo gold spanova koji ceo staje u jedan pasus, po splitteru i pod-skupu |
| `src/chunking/boundary_review.py` | Izvoz uzorka za ručnu proveru granica i računanje preciznosti i odziva |
| `reference/paper1_reported.csv` | 21 konfiguracija iz rada 1 (tabele 4–5, odeljci 4.3–5), na 4 decimale |

Nazivi iz rada u kodu: fiksni prozori = `naive`, RCTS = `rcts`; MPNet = `dense_generic`, LEGAL-BERT = `dense_legalbert`, BM25 + MPNet = `hybrid_generic`, BM25 + LEGAL-BERT = `hybrid_legalbert`; kolekcije `legalbenchrag` i `cuad`.

Okruženje: pravi runovi idu na Linux mašini sa RTX 5090, koju pokreće tim po skripti `implementacija/scripts/run_linux.sh` (`setup`, `data`, `test`, `o1`, `paper2`). Od 17. 12. 2026 Claude radi i direktno na toj mašini; venv je u `~/.venvs/legal-clause-rag`. Za svaki run se pravi `runs/archives/<run_id>-tables.tgz` (van gita). Ovaj Windows računar (RTX 3060) nema Ubuntu u WSL-u. Lokalni Windows Python nema sentence-transformers, faiss, rank_bm25 ni langchain; svi testovi ipak prolaze. Oba skupa su skinuta: CUAD u `data/raw/cuad/` (md5 kao na Zenodu), LegalBench-RAG u `data/raw/legalbenchrag/{corpus,benchmarks}` komandom `python -m src.data.fetch_legalbenchrag` (17. 12. 2026). Lokalni pytest traži `--basetemp` van `%TEMP%\pytest-of-*`, jer mu sandbox ne dozvoljava taj folder.

## Koraci i stanje

| Korak | Šta | Radi | Zavisi od | Stanje |
| --- | --- | --- | --- | --- |
| O1 | Logovanje po upitu, ponovno pokretanje | Janko i Matija | — | Gotovo: `paper1-repro` reprodukuje rad 1 (Odluke) |
| O2 | R_unique i budžet karaktera | Janko i Matija | O1 | Gotovo: tabele za oba runa, u radu tabela 2 i slika 1 |
| O3 | Statistika | Janko i Matija | O1, O2 | Gotovo: 100.000 permutacija za oba runa; provera zaključaka rada 1 u Odlukama (O3.6) |
| O4 | Candidate recall pre reranka | Janko i Matija | O1 | Gotovo: tabele 4a i 4b rada 2 |
| O8 | Chunking po strukturi (A obavezno, B i C ako stigne) | Matija | O1, O2 | A, B i C gotovi; parser ispravljen za ContractNLI i proveren na LegalBench-RAG-u; O8.3 (ručna provera granica) prebačen u časopis, uz A3; runovi gotovi, rezultati u tabeli 3 rada 2 |
| O5 | Veći uzorak; za rad 2 samo rezultati po pod-skupu | Janko i Matija | O1 | Gotovo za rad 2: ceo skup, runovi `paper2-corpus` i `paper2-doc-fixed`; rezultati po pod-skupu u tabeli 6 rada (`src/eval/subsets.py`) |
| O9 | Legal SBERT, 2×2 (časopis) | Marija | O1, O3 | Podela (opcija b), parovi i trening gotovi i probani; splitter A; čeka trening na GPU-u i evaluaciju (O9.7) |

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
- **Budžet karaktera:** pasusi po rangu dok zbir dužina ne dostigne B; preklop troši budžet; poslednji pasus se seče i zadržava prve znakove. Potvrđeno 17. 12. 2026: LLM dobija i duplirani tekst, a RQ1 meri upravo dupli kredit; alternativa (samo jedinstveni znakovi) se ne koristi.
- **O3 testira na dva nivoa:** po podešavanju i zbirno po retrieveru preko 12 podešavanja, kao tabela 3 rada 1, sa jednakim težinama podešavanja.
  - Bootstrap i test zamene znaka rade po dokumentu; test je tačan kada obuhvata najviše 12 dokumenata.
  - Holm familija: vrsta poređenja × metrika × vrsta dubine.
- **O4.2 iz plana je preformulisan.** Plan kaže da se za upite čiji recall padne posle reranka razvrsta uzrok na (a) nije bio u top-50 i (b) reranker ga je spustio. Reranker preuređuje top-50 istog prvog stepena, pa je pad uvek (b). Podela kandidat/redosled se zato primenjuje na ono što posle reranka nedostaje (`missed_candidates` + `missed_order`), a promena se razlaže na `gained` − `lost`.
- **Potvrđeno: CUAD uzorak rada 1 je jedan ugovor.** Svih 15 upita samostalnog CUAD-a (prvih 15 ugovora, pa prvih 15 upita) dolazi iz `LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT`; to su kategorije redom od Document Name do License Grant. Intervali po dokumentu za CUAD su zato degenerisani (p ≥ 0,5). Rad 1 to treba da navede, a uzorak za rad 2 treba popraviti (O5).
- **O8, parser:** granica odredbe je blok posle praznog reda koji počinje oznakom. Kod spljoštenih ugovora granica je i oznaka usred reda posle kraja rečenice. Neoznačeni pasusi ostaju u jedinici, a `struct_a` deli po njima tek kada je jedinica duža od 500 znakova. Brojevi u zagradi priznaju se kao nabrajanje samo do 20, jer je „(30) days“ ostatak preloma.
- **O8, prvi rezultat (svih 12.391 CUAD gold spanova):** ceo span staje u jedan pasus u 62,3% slučajeva kod fiksnih prozora, 84,7% kod `struct_a` (srednja dužina 319 znakova) i 99,5% kod `struct_b` (932). RCTS još nije izmeren, jer lokalno nema langchain-a.
- **Nazivi u parseru prema planu:** „član“ je u kodu `Unit.section` (nivo 1); „odeljak“ je `provision`, odnosno odredba poput 2.1 ili Section 4.1 sa svojim nabrajanjima, i to je pasus `struct_b`; „klauzula“ je jedinica, odnosno pasus `struct_a`.
- **O8, varijanta C:**
  - Indeks i reranker rade nad `struct_a` klauzulama. Svaki pogodak vraća svoj odeljak (pasus `struct_b` koji ga najviše preklapa). Odeljci idu redom prvog pogođenog deteta i seku se na budžet od početka.
  - Logovi se izvode iz `struct_a` logova, bez sopstvenog indeksa.
  - Na CUAD-u 97,3% pasusa A leži ceo u svom odeljku. Medijana je jedno dete po odeljku, pa se C razlikuje od A samo kod dugih odredbi.
  - Rez od početka odeljka, doslovno po planu; potvrđeno 17. 12. 2026. Rez oko pogođene klauzule može se kasnije izvesti iz istih logova, bez novog pretraživanja.
- **LegalBench-RAG podaci (17. 12. 2026):** Dropbox folder se ipak skida automatski (`dl=1` vraća zip). Stavke u zipu nose datum 31. 10. 2025. Ne zna se da li je to ista verzija na kojoj je rađen rad 1. Ako O1 ne reprodukuje rad 1, proveri prvo `corpus_sha256` u `run_config.json`; za ceo korpus on je `3064f05d…bcef05`.
  - Loader je dopunjen bez izmene gold spanova, da bi svaki doc_id bio isti kao `file_path` u benchmarku.
    - 17 imena sa `:` ili `||` čuva se na disku kodirano: U+F000 + kod znaka, kao u WSL-u. Na njih se odnosi 266 MAUD i 25 privacy_qa snippeta.
    - Procentno kodiranje nije korišćeno, jer 16 ContractNLI imena već sadrži `%20`.
    - doc_id se normalizuje u NFC, jer 8 upita CUAD dela (indeksi 3759 i dalje) navodi `LECLANCHÉ` u NFD obliku. Bez toga ti upiti ne bi našli dokument.
  - Tekst se čita sa CRLF pretvorenim u LF, kao i ranije. Spanovi 148 MAUD fajlova sa CRLF važe samo za taj tekst, i svih 10.928 snippeta tada daje tačno svoj `answer`.
  - Uzorak rada 1 (prvih 15 upita po izvoru) ne dotiče nijednu od ovih izmena.
- **Run za rad 2 (odlučeno 17. 12. 2026):**
  - Rezultati rada 2 se računaju na celom skupu: 6.889 LegalBench-RAG upita (714 dokumenata) i 6.702 CUAD upita (510 ugovora). Uzorak rada 1 služi samo za O1.
  - Mreža je fiksni, RCTS, A, B i C × 5 retrievera × rerank (`configs/experiments.yaml`). Run se pokreće na Linux mašini sa RTX 5090.
- **BM25 i hibrid na celom korpusu (ispravka 17. 12. 2026).** Ranija stavka „Otvoreno“ bila je netačna: evaluacija ne ograničava pretragu na dokument upita. `runlog.collect_query_log` zove `retriever.query(question, candidate_depth)` bez `doc_id`, pa svaki retriever, i gusti, vraća top-100 iz svih učitanih dokumenata skupa: u radu 1 iz 15, na celom skupu iz 714 (LegalBench-RAG) i 510 (CUAD). Spor je bio samo BM25, a hibrid zbog njega: `rank_bm25.get_scores` za svaki token prolazi Python petljom kroz sve pasuse (0,87 s po upitu na 177.381 pasusa, i5-13400).
- **BM25 ubrzan bez promene rezultata (17. 12. 2026).**
  - `src/retrieval/bm25.py` pravi posting liste iz statistika samog `BM25Okapi`, istim izrazom kao `get_scores`. Doprinose sabira po tokenima upita, istim redom i sa ponavljanjima, a rangira sa `np.argsort(-scores, kind="stable")`.
  - Provera (`scripts/verify_bm25.py`, log `runs/verify_bm25.log`): 300 nasumičnih upita po skupu, fiksni prozori, ceo korpus i sa `doc_id`. Top-100 id-jevi i skorovi jednaki su starom kodu sa `==` u svih 1.200 poziva.
  - Vreme po upitu na RTX 5090 mašini: LegalBench-RAG 687 → 7,4 ms, CUAD 356 → 2,9 ms.
  - Stari kod ostaje kao `reference_query`, samo za proveru.
- **Rad 2 ima dva runa koji se porede (odlučeno 17. 12. 2026):**
  - `paper2-corpus`: rangira ceo korpus skupa, kao rad 1.
  - `paper2-doc` (`--retrieval-scope document`): svaki retriever rangira samo pasuse dokumenta upita, nad istim indeksom (IDF i prosečna dužina i dalje iz celog korpusa).
    - Gusti retriever filtrira FAISS rangiranje celog korpusa vektorski, istim redosledom kao ranije.
    - Hibrid spaja RRF-om dva rangiranja ograničena na dokument (svi njegovi pasusi), a ne globalne rangove pa filter.
  - Izbor se upisuje u `run_config.json` (`retrieval_scope`), ne u yaml. `--resume` odbija drugačiji izbor; runovi napravljeni pre ove opcije važe kao `corpus`.
  - O1 ostaje sa definicijom iz rada 1 (`corpus`).
- **O1 (17. 12. 2026):** `paper1-repro` na RTX 5090 mašini, kod iz `298b6a1`, reprodukuje rad 1: 36 vrednosti u 21 konfiguraciji, najveća razlika 0,00005 (zaokruživanje na 4 decimale). `paper1-repro-tables.tgz` je u `implementacija/runs/archives/`.
- **Samostalni CUAD se ne može pretraživati nad celim korpusom (17. 12. 2026).** 6.702 CUAD upita imaju samo 41 različit tekst pitanja (jedan po kategoriji klauzule), a nijedan ne imenuje ugovor. Nad 510 ugovora svi upiti iste kategorije dobijaju isto rangiranje, pa se pravi ugovor pogađa slučajno: u `paper2-corpus` CUAD R_unique za MPNet pri k=10 je 0,009. LegalBench-RAG pitanja imenuju ugovor, pa tamo pretraga nad korpusom ima smisla.
  - **Ovo ograničava rad 1:** CUAD rezultati rada 1 (korpus od 15 ugovora, svih 15 upita iz jednog) zavise od broja ugovora u korpusu, a ne samo od retrievera.
  - **Odluka (potvrđena 17. 12. 2026):** u radu 2 glavni rezultati za CUAD dolaze iz `doc` runa, a za LegalBench-RAG iz `corpus` runa. Drugi run za svaki skup ide kao dodatna analiza.
- **`paper2-doc`: hibridi su neispravni (17. 12. 2026).** `build_base_retrievers` ne zove `HybridRetriever.index()`, pa je u `doc` režimu hibrid tražio 0 kandidata i svih 20 hibridnih fajlova je prazno. BM25 i dense fajlovi su ispravni. Ispravljeno u `7ec3310`. `paper2-doc` se ne briše; ispravljen run je `paper2-doc-fixed`: kopija BM25 i dense logova iz `paper2-doc`, a hibridi se računaju ponovo sa `--resume`. `paper2-corpus` nije pogođen (hibrid tamo uzima fiksnih 100). `paper2-doc-fixed` je završen 18. 12. 2026 u 00:03: 50 fajlova kandidata, hibridi puni (6.889 i 6.702 reda), bez grešaka; `paper2-doc-fixed-tables.tgz` je u `implementacija/runs/archives/`. Trajanje runova na RTX 5090: `paper2-corpus` oko 3 h 10 min, `paper2-doc` oko 2,5 h, hibridi za `paper2-doc-fixed` oko 2 h; statistika sa 100.000 permutacija oko 4 min po runu.
- **Statistika za rad 2 sa 100.000 permutacija (potvrđeno 17. 12. 2026).** Holm familija poređenja po podešavanju ima 600 članova. Sa 10.000 permutacija najmanji p je 1/10.001, pa je najmanji Holm p 0,06 i nijedno poređenje po podešavanju ne može biti značajno; na tom podu je 47% poređenja u `paper2-corpus`. Sa 100.000 permutacija najmanji Holm p je 0,006. Intervali se ne menjaju. Nova statistika ide u `runs/<id>/tables-perm100k/` (`python -m src.eval.stats runs/<id> --n-perm 100000 --out-dir runs/<id>/tables-perm100k`), da se postojeći `tables/` ne prepiše; `paper_tables` čita `stats_*` odatle.
- **Rad 2 se piše u Springer LNCS šablonu**, LaTeX, a ne u Wordu. `icist_2/` sadrži samo ono što ide u Overleaf i ceo se prevlači tamo: `main.tex`, `refs.bib`, `llncs.cls`, `splncs04.bst` i `tables/` (samo tabele, makroi i slika koje rad uključuje). Ostali fajlovi šablona su obrisani 18. 12. 2026. `python -m src.eval.paper_tables --out runs/paper-tables/main --latex-out ../icist_2/tables` piše sve tabele (CSV, MD, TeX, slike) u `runs/paper-tables/` i kopira u `icist_2/tables/` samo fajlove sa liste `PAPER_FILES`; druga scope ide u `runs/paper-tables/other`. Folder je preimenovan iz `paper/` u `icist_2/` 18. 12. 2026, po želji autora, da se ime poklapa sa radom za ICIST. Redosled autora u radu 2: Dodović, Tufegdžić, Dovijanić, Drašković.
  - Brojevi u tekstu rada idu kroz `\res{kljuc}` iz `icist_2/tables/numbers.tex`, koji piše `paper_tables`; tekst nema ručno unetih rezultata. Nepoznat ključ se štampa crveno kao `??kljuc??`.
  - U `icist_2/tables/` fajlovi nose broj iz rada (`figure1_fragmentation` … `figure4_rerank`, `table1_double_credit` … `table4_subsets`); preslikavanje sa internih imena je `PAPER_FILES`. Pune tabele su u `runs/paper-tables/`.
  - Prevod traži `newtxtext` i `booktabs` (`sudo apt install texlive-latex-recommended texlive-latex-extra texlive-fonts-extra`), kojih na RTX 5090 mašini nema. Probni prevod bez newtx (Computer Modern, zamena za booktabs) daje 10 strana bez grešaka; tabele 2 i 4a su u CM-u šire za oko 18 pt, što treba proveriti u Times fontu.
  - Srodni radovi su provereni na arXiv-u i ACL Anthology (18. 12. 2026). Najbliži je StrucChunk (arXiv:2610.26313, oktobar 2026): granice klauzula plus hijerarhijski kontekst, BM25 + BGE-M3, evaluiran i na LegalBench-RAG-u (Char-Recall@8). Naša varijanta A je bliska njegovoj segmentaciji bez dodatog konteksta; razlikujemo se merom (R_unique, budžet) i testovima po dokumentu.
- **Provera zaključaka rada 1 na celom skupu (O3.6, 18. 12. 2026).** LegalBench-RAG iz `paper2-corpus`, CUAD iz `paper2-doc-fixed`, oba sa 100.000 permutacija.
  - **Važi na LegalBench-RAG-u:** smer efekta reranka je isti kao u radu 1 za svih pet retrievera (MPNet i BM25+MPNet gube, BM25, LEGAL-BERT i BM25+LEGAL-BERT dobijaju); nijedna rerankovana konfiguracija nije najbolja ni na jednoj dubini.
  - **Ne važi na CUAD-u:** rad 1 je za CUAD imao pad recall-a posle reranka za četiri od pet retrievera; na svih 510 ugovora u `document` scope-u rerank podiže recall za svih pet (R_unique pri k: +0,033 do +0,137), a najbolja konfiguracija je rerankovana na svih 6 dubina (k i budžet). Uzorak rada 1 za CUAD (15 upita iz jednog ugovora, korpus od 15 ugovora) je preuzak za zaključak o reranku. U radu 2 je ovo navedeno u Discussion.
  - **Delimično:** „RCTS smanjuje recall za LEGAL-BERT“ važi po smeru pri fiksnom k (LBR −0,002, CUAD −0,020 u R_k), ali ne pri jednakom budžetu (+0,002 i +0,006, nije značajno).
  - **Dupli kredit nije zanemarljiv za strukturne varijante:** fiksni prozori i RCTS se preklapaju, A, B i C ne. Od 600 poređenja splittera R_k i R_unique imaju suprotan znak u 7 (LBR) i 36 (CUAD) podešavanja, i u svim R_k daje prednost splitteru sa preklopom. Za poređenja iz rada 1 (rerank, RCTS prema fiksnim) razlike su u trećoj decimali, a rerank nikad ne menja znak.
- **Rezultati po pod-skupu LegalBench-RAG-a (O5, 18. 12. 2026).** `python -m src.eval.subsets runs/paper2-corpus --n-perm 100000 --out-dir runs/paper2-corpus/tables-perm100k` piše `subsets_levels.csv` i `subsets_comparisons.csv` (log `runs/subsets-paper2-corpus.log`). Budžet 2.500, bez reranka za splittere; intervali i test po dokumentima pod-skupa; Holm po vrsti poređenja preko svih pod-skupova i retrievera. Samo za LegalBench-RAG u `corpus` scope-u, jer samostalni CUAD nema pod-skupove.
  - A je bolja od fiksnih prozora za MPNet u sva četiri pod-skupa (značajno u tri; PrivacyQA ima 7 dokumenata i ne može da dostigne značajnost).
  - Rerank smanjuje recall MPNet-a u svakom pod-skupu. Dobitak reranka za BM25, LEGAL-BERT i BM25+LEGAL-BERT značajan je samo na CUAD delu (4.042 od 6.889 upita); na ContractNLI i MAUD je blizu nule. Zaključak rada 1 da rerank pomaže tim retrieverima na LegalBench-RAG-u dolazi, dakle, od CUAD dela.
- **Candidate recall po budžetu karaktera (18. 12. 2026).** Candidate recall u top-n pasusa daje prednost dugim pasusima. `python -m src.eval.candidate_budget runs/<id> --dataset <ds> --n-perm 100000 --out-dir runs/<id>/tables-perm100k` seče logovani top-100 prvog stepena na 5.000, 10.000 i 25.000 znakova (25.000 = 50 fiksnih prozora koje reranker ocenjuje) i poredi svaki splitter sa fiksnim prozorima (log `runs/candidate-budget.log`). Pri 10.000 znakova A daje više gold teksta od fiksnih prozora za svih 5 retrievera na CUAD-u (značajno) i za MPNet i BM25+MPNet na LBR-u, a manje za BM25 na LBR-u; B gubi prednost koju ima kad se broje pasusi. U radu 2 je to u RQ3; rečenica iz Limitations je uklonjena.
- **Varijanta C sa rezom oko pogođene klauzule (18. 12. 2026), dodatna analiza.** Glavni C ostaje rez od početka odeljka. `python -m src.eval.parent_window runs/<id> --dataset <ds> --n-perm 100000 --out-dir runs/<id>/tables-perm100k` izvodi C iz `struct_a` logova i, kad odeljak ne staje u budžet, zadržava prozor centriran na pogođenoj klauzuli (log `runs/parent-window.log`). Rez od početka reprodukuje logovani `struct_c` tačno. Prozor podiže C pri B = 2.500 u 8 od 10 podešavanja na CUAD-u i 2 na LBR-u (MPNet +0,031), ali C ostaje ispod A u 10/10 (CUAD) i 9/10 (LBR) podešavanja. Zaključak „C ispod A“ važi.
- **Rad 1 prebačen na ceo skup (18. 12. 2026, odobrio Matija: „ma sve može samo radi“).**
  - Mreža i metrike rada 1 ostaju: fiksni prozori i RCTS × 5 retrievera × rerank, k = 1, 5, 10, P_k i R_k (jednačina 2). Brojevi dolaze iz `paper2-corpus` (LegalBench-RAG, corpus scope) i `paper2-doc-fixed` (CUAD, document scope), kao u radu 2. Uzorak od 75 upita (`paper1-repro`) ostaje samo kao poređenje u tabeli 1.
  - `python -m src.eval.paper1_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --sample runs/paper1-repro --n-perm 100000 --out runs/paper1-tables --latex-out ../icist_1/tables` piše `icist_1/tables/` (numbers.tex, četiri tabele, pet slika u stilu rada 2; `--reuse-stats` preskače statistiku); log `runs/paper1_tables.log`. Tekst rada 1 ide kroz `\res`; `plots.py`, `results.csv` i stari `recall.tex`/`reranking.tex` su uklonjeni. `icist_1/rad.pdf` je stara verzija.
  - Statistika po dokumentu (bootstrap, 100.000 zamena znaka, Holm) računa se samo nad ovom mrežom.
  - Šta se promenilo u odnosu na uzorak: MPNet i dalje vodi ukupno, ali na CUAD-u vodi BM25+MPNet; rerank pomaže BM25, LEGAL-BERT i BM25+LEGAL-BERT na obe kolekcije, a oba MPNet sistema gube na LBR-u i dobijaju na CUAD-u; za CUAD recall najbolja konfiguracija je rerankovana na sve tri dubine; nema obrta između k = 5 i k = 10 na CUAD-u. RCTS i dalje smanjuje recall LEGAL-BERT-a (značajno) i podiže preciznost svim retrieverima.
  - `reference/paper1_reported.csv` i O1 i dalje važe za originalni uzorak. Rad 2 je usklađen: više ne kaže da rad 1 radi na uzorku. Dražen je saglasan (odluka ispod).
- **Radovi se međusobno ne citiraju (18. 12. 2026, po želji Matije).** Rad 2 više ne citira rad 1 (`paper1` je izbačen iz `refs.bib`, „earlier study“ je preformulisano), a rad 1 ne pominje rad 2. Oba rada stoje samostalno.
- **Dražen je saglasan sa oba rada (18. 12. 2026, preneo Matija).** U rad 1 i rad 2 se ništa više ne dodaje; novi rezultati i provere idu u časopis.
- **O8.3 prebačen u časopis (18. 12. 2026, odlučio Matija).** Ručna provera granica na 20 dokumenata po pod-skupu ne radi se za rad 2, nego uz A3, koji radi na istom parseru i već ima ručnu proveru na 20 ugovora.
  - Razlog: rezultati rada 2 mere se prema gold spanovima, pa greške parsera samo smanjuju rezultat strukturnih varijanti; stopa fragmentacije već meri granice automatski na svim spanovima; uslov „Gotovo kada“ za O8 ne traži ručnu proveru.
  - Rad 2 u Limitations kaže da granice nisu ručno proverene i da je to ostavljeno za dalji rad. `icist_2/paper2.pdf` treba ponovo prevesti u Overleaf-u.
  - U planu su izmenjeni struktura rada 2, tabela rizika rada 2, korak 3 u O8 i korak 4 u A3.
- **`docs/updated_plan.pdf` se pravi izmenom originalnog PDF-a (18. 12. 2026),** da izgled ostane isti: tekst se menja u samim stranama, fontovima iz dokumenta. Skripte i slika grafa su u `implementacija/runs/updated_plan_tools/` (van gita; traže PyMuPDF), log je `runs/updated_plan.log`. Original `docs/plan_istrazivanja.pdf` se ne menja.
  - Na grafu (strana 3) su zasenčeni urađeni koraci, stanje 18. 12. 2026: 0, O1, O2, O3, O4, O8 i O5. O5 je zasenčen jer je njegov uslov „Gotovo kada“ ispunjen runovima na celom skupu. I2 nije zasenčen, jer rad 2 nije poslat. Ista slika je i u `docs/graf_stanje.png`; pravi je `shade.py` iz istog foldera sa skriptama.
- **README u korenu repozitorijuma (18. 12. 2026).** `README.md` se ne piše ručno: tekst je u `docs/README.template.md`, a `python -m src.eval.readme` upisuje brojeve iz `numbers.tex` oba rada (`{{1:kljuc}}`, `{{2:kljuc}}`), tabele iz `runs/paper-tables/main/` (`{{table:ime.md}}`) i kopira slike iz `runs/` u `docs/figures/`. Nepoznat ključ prekida skriptu. Log je `runs/readme.log`. Posle svake izmene brojeva u radovima pokrenuti ponovo.
- **O8, parser na LegalBench-RAG-u (17. 12. 2026):**
  - Svih 95 ContractNLI ugovora pišu odredbu po redu, bez praznih redova. Granica posle praznog reda tu ne postoji, pa 66 od 95 dokumenata nije imalo nijednu granicu i `struct_b` je vraćao ceo NDA.
  - Ispravka: dokument bez ijednog praznog reda počinje blok na svakom redu; višeslojni brojevi smeju da se završe zagradom („1.1)“). Menja se samo 92 ContractNLI dokumenta; CUAD i MAUD su identični, pa brojevi za CUAD iznad važe.
  - Fragmentacija na LegalBench-RAG-u (9.691 span), udeo spanova koji ceo staje u jedan pasus:

    | Splitter | Ceo LBR | ContractNLI | CUAD deo | MAUD | PrivacyQA |
    | --- | ---: | ---: | ---: | ---: | ---: |
    | Fiksni prozori | 41,7% | 52,6% | 42,5% | 35,5% | 41,5% |
    | `struct_a` | 65,6% | 78,2% | 74,2% | 44,1% | 49,8% |
    | `struct_b` | 98,4% | 98,7% | 99,5% | 99,7% | 55,5% |

  - Kod MAUD-a A pomaže malo, jer su njegovi spanovi dugi; kod PrivacyQA ni B ne pomaže, jer spanovi prelaze više pasusa.
- **O8.3, ručna provera granica:**
  - Zip je `O8_3_provera_granica.zip` u korenu repozitorijuma: 87 dokumenata (20 po pod-skupu, PrivacyQA svih 7), uputstvo na srpskom, `pregled.xlsx` za raspodelu i podešavanja za VS Code. Izvoz je napravljen sa `--seed 0` iz commita `0416f6d`.
  - Obim je oko 3.270 strana, od čega MAUD oko 2.290, a parser je postavio 12.146 oznaka. Ko radi proveru još nije određeno; radi se za časopis, ne za rad 2 (odluka iznad).
  - Vraćeni folder se ocenjuje sa `python -m src.chunking.boundary_review score --out <folder>/boundaries`, kada su svi fajlovi u `pregled.xlsx` označeni kao gotovi.
- **O9, podaci za trening (odlučeno 18. 12. 2026, opcija b):** LegalBench-CUAD (462) je ceo podskup CUAD-a (510), pa pravilo „evaluacioni ugovori van treninga“ za cele kolekcije ne ostavlja ništa. Zato se kolekcije dele po grupi ugovora: 30% grupa je test za O9, zaključan u `splits/o9_test.json`; ostatak i ContractNLI idu u trening i dev.
  - O9 modeli se evaluiraju samo na tim dokumentima (`--documents splits/o9_test.json`), pa se porede međusobno, ne sa tabelama rada 2.
  - `splits/o9_test.json` se ne menja posle prvog treninga.
- **O9, pozitivni pasusi iz varijante A** (tim, 18. 12. 2026), po pokrivenosti spana: daje par za 96% upita; pravilo „bar 50% pasusa je relevantno" samo za 82%, jer gubi kratke spanove.
- **O9, pitanja se ponavljaju:** 41 CUAD pitanje i 17 ContractNLI hipoteza isti su u svim ugovorima. Podela po dokumentu sprečava curenje teksta, ne i pitanja; navesti u ograničenjima.
- **Koraci za časopis počeli 18. 12. 2026, na izričit zahtev**, posle završenog rada 2. Stanje se vodi u `docs/napredak.md`.
- **O6, standardne IR metrike (18. 12. 2026):** `python -m src.eval.ir_metrics runs/<id>` piše `runs/<id>/ir_metrics/`. Binarna relevantnost: pasus preklapa gold span; stepenovana: udeo pasusa pokriven gold znakovima. Idealni DCG se računa iz svih pasusa gold dokumenta (pasusi ponovo napravljeni istim kodom; provereno da se svi kandidati iz logova nalaze među njima), a za C iz pasusa B. nDCG i MRR nemaju korekciju za preklop i, kao R_k pri fiksnom k, nagrađuju duge pasuse (B i C vode); zaključak pri budžetu se zato i dalje oslanja na R_unique. Recall dokumenta na LegalBench-RAG-u (corpus): BM25 pogađa pravi ugovor u top-10 u oko 91% upita uz R_unique 0,04, a LEGAL-BERT u 39–47%.
- **A2, po CUAD kategorijama (18. 12. 2026):** `python -m src.eval.cuad_categories runs/paper2-doc-fixed` (B = 2500, 10.000 bootstrap i permutacija, Holm preko 41 kategorije po efektu). Rerank je u proseku koristan na CUAD-u, ali po kategoriji ne: značajno šteti kod sadržajnih komercijalnih klauzula (npr. Minimum Commitment, Most Favored Nation, Rofr/Rofo/Rofn, Post-Termination Services, Price Restrictions) i jako pomaže kod formulaičnih (datumi, Governing Law, Notice Period To Terminate Renewal). A prema fiksnim prozorima nigde nije značajno lošiji.
- **O9, trening pokrenut (18. 12. 2026, potvrđeno):** (b), (d) i (e) × seedovi 42, 43, 44, jedan za drugim (`scripts/o9_train.sh`, tmux `o9train`, logovi `runs/o9-train-<model>-seed<s>.log`, pregled `runs/o9-train.log`). Pun ContractNLI skinut u `data/raw/contractnli/` (zip sha256 počinje sa `e03fc77bbf8b53e2`); venv dopunjen paketima `datasets` i `accelerate`. Proba od 50 koraka: oko 1,1 korak/s uz dev evaluaciju; procena 30–40 min po modelu.
- **O11, uzorak (18. 12. 2026):** `python -m src.eval.error_sample --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out annotations/o11`; potisnut = relevantan pasus u top-5 prvog stepena koji posle reranka nije u top-5 (fiksni prozori i A, svi retrieveri); promašen = gold span bez ijednog znaka u top-10 bilo koje konfiguracije runa.
- **A1, uzorak i šema (18. 12. 2026):** `python -m src.annotation.span_types sample|export|kappa|merge|span-recall`. Uzorak 500 spanova iz gold-a, seed 2027: samostalni CUAD 5 po kategoriji (205), LegalBench-RAG 295 (svaki pod-skup bar 40, ostatak po korenu broja upita); jedan span po upitu, ponovljeni tekst se preskače (CUAD deli ugovore sa LBR). Pilot (50) i pravnikov podskup (100) su disjunktni; `weight` služi za procene nad celom kolekcijom. Smernice `annotations/a1/smernice.md` v0.1; otvoreno za tim: obim tipa „zabrana ili pravilo“, izjave i garancije kao obaveza, „Subject to Section X“ kao upućivanje + izuzetak, i podela „opšte pravilo“ prema „kvalifikacija“ (izuzetak ili uslov) za test u A1.7, koju treba fiksirati pre analize.
- **A3, proširenje (18. 12. 2026, privremeno, čeka potvrdu tima):** uz svaki pasus po rangu idu definicije pojmova koje koristi i ciljevi njegovih upućivanja; svaki dodatak je skraćen na 1000 znakova (plan ovo ne navodi; bez toga jedan Article ili Exhibit pojede ceo budžet); dodatak koji je već ceo pokriven se preskače; zatim nepromenjeni `cut_to_budget`. Nema stop-liste za česte pojmove („Agreement“, „Party“). Na smoke uzorku (200 CUAD upita) definicije podižu R_unique, a upućivanja ne.
  - **Pun run i statistika (18. 12. 2026):** `python -m src.eval.expansion_stats runs/<id>` piše `expansion/effects.csv` (svaki način prema bez proširenja, po podešavanju, test po dokumentu, Holm po načinu i metrici) i za CUAD `category_effects.csv` (B = 2500). Logovi `runs/a3-expansion-stats-*.log`.
  - CUAD (doc): definicije podižu R_unique pri B = 2500 značajno u 30/30 podešavanja (+0,044 do +0,107), upućivanja ga značajno spuštaju u 28/30.
  - **Ali dobitak je artefakt:** ceo dolazi iz četiri kategorije čiji je gold preambula (Agreement Date, Document Name, Parties, Effective Date; +0,32 do +0,40), jer definicija „Agreement“/„Party“ dovlači preambulu. Bez njih je prosečna promena −0,045; nijedna druga kategorija nije značajno bolja, a 31 je značajno lošija u bar jednom podešavanju (npr. Anti-Assignment, Cap On Liability, Audit Rights u 30/30).
  - LegalBench-RAG (corpus): definicije nigde ne pomažu, značajno smanjuju R_unique u 18/30 podešavanja (do −0,048).
  - Zaključak za sada: proširenje kakvo je ne podržava hipotezu A3. Pre tumačenja tim treba da odluči o stop-listi za opšte pojmove (Agreement, Party, Effective Date) i o granici od 1000 znakova; posle toga novi run, a ovaj ostaje kao zapis.
- **O4.3 (18. 12. 2026):** `python -m src.eval.rerank_lift --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed` → `runs/rerank-lift/`. „Podignuto“ je deo gold teksta u rerankovanom preseku koji pokrivaju samo pasusi sa rangom prvog stepena 11–50. Kod LEGAL-BERT-a je to oko polovine recall-a posle reranka (49–64% po skupu, splitteru i preseku), kod MPNet-a 23–30%.
- **Tabele za prilog časopisa:** `python -m src.eval.journal_tables --corpus runs/paper2-corpus --doc runs/paper2-doc-fixed --out runs/journal-tables` (O6, A2, O4.3).
- **A2, hipoteza o šablonu CUAD upita (18. 12. 2026, potvrđena istog dana, vidi ispod):** svaki CUAD upit sadrži „...that should be reviewed by a lawyer“. Posle reranka udeo pasusa sa rečima attorney/counsel/lawyer/legal fees/arbitrat/injunct u top-5 raste sa 3–8% na 8–15% (`runs/a2-lawyer-word-check.log`, CUAD, fiksni prozori i A, BM25/MPNet/LEGAL-BERT). To je u skladu sa padom reranka kod sadržajnih kategorija, ali nije dokaz uzroka. Provera: rerank istih top-50 sa upitom bez te rečenice (samo „Details“), kad bude gotov alat iz O10 za ponovno rangiranje logova. Ako se potvrdi, to menja tumačenje zaključka o reranku na CUAD-u iz rada 2 i mora se prijaviti.
- **O7 i O10 pokrenuti (18. 12. 2026, potvrdio Matija: „pokreni O10 sad i O7 posle O9“).**
  - O7: dense `BAAI/bge-base-en-v1.5` (instrukcija za upit, CLS), `intfloat/e5-base-v2` (`query:`/`passage:`), `thenlper/gte-base`, i njihovi hibridi sa BM25; reranker `BAAI/bge-reranker-v2-m3` u fp16, sirovi logiti (izjednačeni skorovi zadržavaju redosled prvog stepena, 1,7% skorova). Retrieveri rada 2 se ne računaju ponovo nego se hard-linkuju iz `paper2-corpus` i `paper2-doc-fixed` (`--first-stage-from`; probni run je bit-identičan `paper1-repro`). Runovi `o7-corpus`, `o7-doc` i rerank runovi `o7-corpus-rerank`, `o7-doc-rerank`; poređenje rerankera `reranker_compare` sa 100.000 permutacija. Dva scope-a idu paralelno (`scripts/o7_scope.sh`, tmux `o7corpus` i `o7doc`, pregled `runs/o7-overview.log`), posle O9 treninga.
  - O10: `cross-encoder/ms-marco-MiniLM-L-6-v2` dotreniran na O9 parovima (struct_a, oznake 1/0, BCE), izbor checkpointa po dev R_unique@5 posle reranka BM25 top-50; seedovi 42–44; ponovno ocenjivanje logovanih top-50 samo na dokumentima iz `splits/o9_test.json`, faktor `none`/`msmarco`/`legal`, 100.000 permutacija (tmux `o10`, pregled `runs/o10.log`). Reranker trenira samo na `struct_a`, a ocenjuje se na svim splitterima; to navesti u radu.
- **A2, ablacija šablona CUAD upita: hipoteza potvrđena (18. 12. 2026).** `python -m src.eval.rerank_compare --model cross-encoder/ms-marco-MiniLM-L-6-v2 --datasets cuad --chunkings naive struct_a --all-queries --query-rewrite cuad_details --label msmarco_details --n-perm 100000 --out runs/a2-template-ablation` (log `runs/a2-template-ablation.log`, sažetak `runs/a2-template-ablation-summary.log`). Isti logovani top-50 iz `paper2-doc-fixed`, isti MiniLM reranker, upit samo deo posle „Details:“.
  - Bez šablona rerank daje R_unique pri B = 2500 veći za +0,084 do +0,112 nego sa šablonom, značajno u 10/10 podešavanja (svih 6.702 upita, 510 ugovora). Ukupan dobitak reranka prema prvom stepenu raste sa +0,023…+0,158 na +0,125…+0,249.
  - Kategorije u kojima rerank šteti: 18 od 41 sa šablonom, 8 bez njega. Minimum Commitment (−0,190 → +0,096), Rofr/Rofo/Rofn (−0,167 → +0,076), Covenant Not To Sue (−0,154 → +0,160) se okreću; Price Restrictions, MFN, Change Of Control, Revenue/Profit Sharing i Volume Restriction ostaju negativni.
  - **Tumačenje:** gubici reranka na sadržajnim CUAD kategorijama (A2) uglavnom dolaze od šablonske rečenice („…that should be reviewed by a lawyer“), koja vuče MS MARCO reranker ka pasusima o advokatima, arbitraži i troškovima. Zaključak rada 2 da rerank na CUAD-u pomaže važi i jači je bez šablona; zaključak rada 1 o padu reranka na CUAD-u ovo dodatno ne podržava. U časopisu navesti da su rezultati reranka na CUAD-u osetljivi na formulaciju upita; glavni brojevi ostaju sa originalnim upitima (gold i upiti se ne menjaju).
  - „Details“ nije svuda bolji: značajno lošiji od originalnog upita kod License Grant (−0,091, 10/10 podešavanja) i Non-Transferable License (−0,224, 9/10); tu je izbačeni deo šablona (ime kategorije) nosio korisnu informaciju. Tabele i makroi za časopis: `python -m src.eval.journal_tables ... --out runs/journal-tables-v2 --latex-out ../journal/tables` (ključevi u `runs/journal-tables-v2/keys.md`).
- **Gusti retrieveri vide zaglavlje sa imenom dokumenta (otkriveno 18. 12. 2026).** `build_base_retrievers` daje `DenseRetriever`-u `embed_fn` = `build_embedding_text`, pa svaki pasus ulazi u embedder kao „Document: <ime fajla> | Type: <tip ugovora>“ + tekst; BM25 i rerankeri vide samo tekst pasusa. Važi za sve guste modele u časopisu (O7, O9 trening i evaluacija). U corpus scope-u na LegalBench-RAG-u, gde pitanje imenuje ugovor, to verovatno pomaže gustim modelima da pogode pravi dokument. Za časopis: opisati u metodama i, po mogućstvu, ablacija bez zaglavlja.
- **Radovi 1 i 2 se više ne diraju (18. 12. 2026, Matija):** rad se odnosi samo na časopis; ICIST radove ne menjati i ne predlagati izmene u njima.
- **GPU se oslobađa posle svakog posla (18. 12. 2026, Matija):** posao na GPU-u se pokreće kao poseban proces koji se završi; posle Ollama posla `ollama stop <model>` (ili `keep_alive: 0`); posle svakog završenog posla proveriti `nvidia-smi` da ne ostaje zaostao proces.
- **A1 bez predanotacije (18. 12. 2026, odlučio Matija):** sve A1 oznake (pilot, glavna anotacija, pravnik) rade ljudi, bez LLM-a. Kod `src/annotation/preannotate.py` ostaje u repozitorijumu, ali se ne koristi.- **Fajlovi za anotatore su `.xlsx` (18. 12. 2026, Matija).** Zipovi u korenu nose Excel tabele (padajuće liste za tipove i uzroke), napravljene iz CSV-ova u `annotations/` sa `python -m src.annotation.to_xlsx`; `span_types.read_annotations` čita i `.xlsx` i CSV.
- **Zakazano za 19. 12. 2026 (Matija):** O9 evaluacija (`scripts/o9_eval.sh`) i O7 (`scripts/o7_scope.sh corpus|document`) se ne pokreću 18. 12.; pokreću se sutra, posle potvrde.
- **O10 rezultat (18. 12. 2026), held-out dokumenti, R_unique pri B = 2500, prosek tri seeda:** na CUAD-u pravni reranker je bolji od MS MARCO u 25/25 podešavanja (+0,078 do +0,231, značajno u sva tri seeda); na LegalBench-RAG-u mešovito (bolji u 18/25, značajno u svim seedovima u 11; za LEGAL-BERT nije bolji), a pri k = 10 lošiji u 12/25. Gubitak reranka za MPNet na LBR-u se smanjuje, ali ostaje. Svih 41 CUAD pitanje javlja se i u treningu (na drugim ugovorima), pa deo dobitka može biti učenje kategorija pitanja. Tabele: `runs/journal-tables-v4/`, `journal/tables/results_legal_reranker.tex`.
- **Osetljivost na ponovljena pitanja (18. 12. 2026, `src/eval/question_clusters.py`, `runs/question-clusters/`):** intervali koji resampluju tekst pitanja (CUAD 41 grupa, LBR 262), pored dokumenata, pri B = 2500. Nijedan znak se ne menja; od 32 značajna poređenja 25 ostaje značajno. Na LBR-u svi zaključci važe. **Na CUAD-u dobitak reranka za MPNet i BM25+MPNet nije značajan kad se resampluju pitanja** (npr. A + BM25+MPNet: +0,026, interval po dokumentima [0,014; 0,037], po pitanjima [−0,053; 0,098]); ostaje za LEGAL-BERT i BM25+LEGAL-BERT. To pogađa preporuku za CUAD (BM25+MPNet + rerank) u discussion i tab:disc-guide; odlučeno 18. 12. 2026 (Matija): glavna statistika ostaje po ugovorima, a zaključci o reranku na CUAD-u važe za fiksnu listu od 41 pitanja (kao due diligence checklist); u rezultatima, diskusiji, tab:disc-guide i ograničenjima dopisano je da se dobitak posle MPNet sistema ne prenosi na nova pitanja, a posle LEGAL-BERT sistema prenosi.
- **A1.7, test utvrđen unapred (18. 12. 2026, odlučio tim, `annotations/a1/grupisanje_odluke.xlsx`, smernice v0.3, odeljak „Analiza“):** kvalifikacija = `izuzetak` ili `uslov` (prednost nad svim oznakama; mešoviti spanovi u njoj i kao podgrupa); opšte pravilo = `obaveza`/`zabrana_pravilo` bez kvalifikacije; definicija i upućivanje bez toga su treća grupa van glavnog poređenja; samo rok i/ili ostalo se izostavlja. Mera R_unique po spanu pri B = 2500, po skupu; Δ = kvalifikacije − opšta pravila (ponderisano sa `weight`, provera sa jednakim težinama); kontrasti Δ(konfiguracija) − Δ(A bez reranka) za fiksne prozore i rerank, bootstrap po dokumentima, Holm preko 5 retrievera; isto po tercilima dužine spana. Pouzdanost: kappa pilota se navodi samo kao pilot; 50 nasumičnih spanova glavnog uzorka označava nezavisno drugi anotator, kappa za grupe pre usaglašavanja. U radu „qualification“ znači izuzetak ili uslov; apstrakt i uvod usklađeni.
