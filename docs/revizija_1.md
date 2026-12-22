# Revizija 1 časopisa (22. 12. 2026): završeno

Odnosi se na `journal_short/`; `journal/` nije menjan. Odgovor recenzentima se ne piše (Matija). Primedbe 2 i 4 rešene su sužavanjem tvrdnji, bez novog označavanja i treninga.

## Rezultati (R_unique, B = 2500; analize dodate posle glavnih rezultata)

- **1. Splitteri.** A prema kontrolama (BM25, MPNet, E5; 30 poređenja): ni preklop ni dužina pasusa ne objašnjavaju prednost A. Prema istim dužinama sa nasumičnim rezovima A je bolja +0,051 do +0,073 na CUAD-u i +0,066 do +0,073 na LBR-u (MPNet, E5); BM25 na LBR-u bez razlike. **RCTS dobija veći deo prednosti nad fiksnim prozorima:** A − RCTS je značajno pozitivno za 9 od 11 prvih stepena na CUAD-u (najviše +0,040) i 7 od 11 na LBR-u (najviše +0,033), nigde značajno negativno; uz BM25 izjednačeno. Tvrdnja je u radu sužena.
- **3. Zaglavlje dokumenta i pitanje (LBR, corpus, MiniLM).** Zaglavlje uz originalno pitanje pomaže u 10/10 podešavanja. A + MPNet: gubitak −0,182 → −0,059 (i dalje značajan); A + BM25+MPNet: −0,068 → +0,074. Uz skraćeno pitanje zaglavlje ne menja skoro ništa. Ni u jednoj od četiri kombinacije MiniLM ne stiže MPNet sam. Nije rađeno sa BGE ni pravnim rerankerom.
- **2.** Spanovi sa pravilom i kvalifikacijom vraćeni samo delimično: LBR (A, MPNet) 20% [13; 27], CUAD (A, BM25+MPNet) 19% [10; 29].
- **6.** Ocene pravnika ne izdvajaju R_unique: ρ 0,785, običan recall 0,786, pokazatelj pogotka 0,767.
- **Manje:** pravni MiniLM − BGE reranker (A, held-out) bolji u sva tri seeda za 10/11 prvih stepena na CUAD-u i 7/11 na LBR-u (lošiji za 2); rezovi A iz strukture 43% (CUAD), 30% (LBR), 22% (MAUD); CUAD ima 20.910 pitanja, 6.702 sa odgovorom.

## Kod i runovi

- `python -m src.eval.revision <usability|heldout|splits|partial|inputs|splitters|header>` → `runs/revision/`; `numbers` → `journal_short/tables/rev_*.tex` (`src/eval/revision_tables.py`). `build_journal_short.py` te fajlove ne prepisuje. Testovi: `tests/test_revision.py`, `tests/test_matched.py`.
- Runovi: `rev-header-orig-v2`, `rev-header-core`, `rev-controls-lbr`, `rev-controls-cuad` (`scripts/revision_runs.sh`). Kontrole računaju samo `naive0`, `rcts0` i `matched`; fiksni, RCTS i A čitaju se iz `o7-corpus` i `o7-doc`.
- Prekinuti i neupotrebljeni, nisu obrisani: `rev-header-orig`, `rev-splitters-corpus`, `rev-splitters-doc`, `rev-splitters-lbr`, `rev-splitters-cuad`.

## Druga recenzija (minor revision, 22. 12. 2026)

Sve četiri primedbe su rešene u tekstu, bez novih runova.

1. Apstrakt: pri fiksnom broju pasusa pobeđuje C (traži klauzule, vraća njihove odredbe), pri istom budžetu A.
2. Kontrole važe za tri prva stepena bez reranka; `matched` ima jedan nasumičan redosled po dokumentu (seed 42 + doc_id, u konfiguraciji runa) i nije ponovljen sa drugim seedovima.
3. Top-50 posle MPNet-a sa A ima gold tekst za 75% upita, a svih 50 pasusa zajedno drži u proseku 0,605 gold teksta (ključ `cand-lbr-mpnet-a-50`). Tvrdnja da kandidati nisu ograničenje je uklonjena.
4. Preporuka: krenuti od jakog gustog enkodera; reranker sa zaglavljem porediti i sa njegovim prvim stepenom i sa tim enkoderom. BM25+MPNet + MiniLM sa zaglavljem je 0,236, a MPNet sam 0,332 (nivoi, bez testa).
