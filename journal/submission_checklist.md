# Kontrolna lista za slanje: Artificial Intelligence and Law (A9)

Uputstva su pročitana 18. 12. 2026. Pre slanja ih proveri ponovo, jer se mogu promeniti.

Izvori:

- **[U]** Uputstva časopisa (Submission guidelines): https://link.springer.com/journal/10506/submission-guidelines
- **[S]** Opseg časopisa (Aims and scope): https://link.springer.com/journal/10506/aims-and-scope
- **[D]** Springer Nature, uputstvo za dvostruko anonimnu recenziju: https://www.springernature.com/gp/snapp/submitting/how-to-submit/double-anonymous
- **[L]** Springer Nature LaTeX šablon: https://www.springernature.com/gp/authors/campaigns/latex-author-support
  - zip v3.1, decembar 2024: https://cms-resources.apps.public.k8s.springernature.io/springer-cms/rest/v1/content/18782940/data/v12
  - Overleaf: https://www.overleaf.com/latex/templates/springer-nature-latex-template/gsvvftmrppwq
- **[DA]** Primeri izjava o dostupnosti podataka: https://www.springernature.com/gp/authors/research-data-policy/data-availability-statements

Napomena: link.springer.com automatski klijent ne može da otvori bez kolačića, pa su [U] i [S] pročitani preko alata za čitanje stranica. Navodi pod navodnicima su doslovni citati koje je alat vratio. Pre slanja ih uporedi sa stranicom u pregledaču.

Oznake: `[ ]` treba uraditi; `[x]` urađeno u `journal/`; **NIJE POTVRĐENO** znači da zahtev nije nađen ni u jednom izvoru.

## 1. Vrsta rada i obim

- [ ] **Vrsta rada.** Časopis traži originalne radove o formalnim i računarskim modelima pravnog znanja, zaključivanja i odlučivanja. Prima i radove o AI metodama i sistemima za pravo, kao i o njihovim pravnim, etičkim i društvenim posledicama. Pregledni radovi se primaju samo ako „additionally contain substantial contributions“ tehničke, empirijske ili formalne prirode; postoje i prikazi knjiga. [S] Naš rad je originalni istraživački rad.
- [x] **Najveća dužina.** Ni [U] ni [S] ne navode ograničenje broja strana ni reči. Plan je tražio „do 30 strana“, ali se rad ne skraćuje (odluka 19. 12. 2026, Matija). Stanje 19. 12. 2026 (`implementacija/scripts/build_journal.sh`): 143 strane; glavni tekst (odeljci 1–10) strane 1–90, od toga rezultati 30–66; prilozi 91–133 (svaki sa svojim tabelama), literatura od 134.
- [x] **Odnos prema ICIST radovima: odlučeno 18. 12. 2026 (Matija, varijanta 1).** Časopis je potpuno odvojen rad: ne citira i ne pominje ICIST radove, ni u tekstu ni u propratnom pismu. Upozoren na pravilo o preklapanju ispod. ICIST rad 1 i rad 2 smatraju se poslatim (Matija, 20. 12. 2026). **Zamenjeno 21. 12. 2026 (Matija):** časopis je proširena verzija ICIST rada 2 i citira ga u trećem licu (`dodovic2027clause`); vidi stavku „Časopis je nastavak ICIST rada 2“ u CLAUDE.md.
- [ ] **Istovremeno slanje** nije dozvoljeno („should not be submitted to more than one journal for simultaneous consideration“), kao ni deljenje jedne studije na više radova. [U]

## 2. Format rukopisa i šablon

- [x] **Word je podrazumevan, LaTeX je dozvoljen.** „Manuscripts should be submitted in Word.“ „Manuscripts with mathematical content can also be submitted in LaTeX.“ „We recommend using Springer Nature's LaTeX template“. [U] Rad ima jednačine (R_k, R_unique), pa LaTeX dolazi u obzir. (provera 20. 12. 2026): rad je u LaTeX-u po šablonu Springer Nature.
- [x] **Šablon je preuzet** [L]: `journal/sn-template/`, v3.1 iz decembra 2024, neizmenjen. `sn-jnl.cls` i `sn-basic.bst` su kopirani u `journal/`.
  - Zip nema poseban README ni fajl sa licencom. Licenca je u zaglavlju `sn-jnl.cls` (LaTeX Project Public License 1.3c), a uputstvo je u `sn-template/user-manual.pdf`.
- [x] **Jedan .tex fajl.** Šablon traži: „Please do not use \input{...} to include other tex files. Submit your LaTeX manuscript as one .tex document.“ (`sn-article.tex`). Slike i `.bib`/`.bbl` šalju se posebno. Alat (19. 12. 2026): iz `implementacija/` `python scripts/flatten_journal.py --out runs/latex_tools/submission/<oznaka> --build` (`--blind` za anonimnu verziju) pravi `main.tex` i `title_page.tex` bez ijednog `\input`. Ugrađuje sve odeljke i tabele, a iz `numbers.tex` (107.795 ključeva) zadržava samo 1.407 ključeva koje tekst koristi. Uklanja tekst komentara, a pored `.tex` fajlova stavlja slike, `refs.bib`, `main.bbl`, `sn-jnl.cls` i `sn-basic.bst`. `latexpand` ne bi bio dovoljan: ne može da ugradi tabele iz `\fittable`, a ugradio bi ceo `numbers.tex` (6,3 MB). Provera: spljošteni rad ima istih 143 strane, isti tekst i iste strane piksel po piksel kao modularni (60 dpi); naslovna strana je ista. Anonimna verzija ima 142 strane, bez imena, e-adresa i metapodataka autora u PDF-u. Log `implementacija/runs/flatten-journal.log`.
- [x] **Izvorni fajlovi.** Uz svako slanje i reviziju treba poslati sve izvorne fajlove koji se mogu menjati: „Failing to submit a complete set of editable source files will result in your article not being considered for review.“ [U] (provera 20. 12. 2026): `scripts/flatten_journal.py` pravi jedan `.tex` i stavlja uz njega slike, `refs.bib`, `.bbl`, klasu i stil; to je ceo skup izvornih fajlova.
- [x] **pdflatex.** Šablon za sisteme koji prave PDF preporučuje opciju `pdflatex` [L]; `main.tex` je koristi. (provera 20. 12. 2026).
- [x] **Naslovi**: „decimal system of headings with no more than three levels“. [U] Skelet koristi `\section`, `\subsection` i `\paragraph` bez broja. Proveriti da urednik ne računa `\paragraph` kao četvrti nivo. (provera 20. 12. 2026): koriste se samo `\section`, `\subsection` i nenumerisani `\paragraph`, bez `\subsubsection`; `\paragraph` je naslov u redu teksta, ne četvrti numerisani nivo.
- [x] **Skraćenice** definisati pri prvom pominjanju (npr. RCTS, RRF, BM25). [U] Provereno 19. 12. 2026 na PDF-u (prvo pojavljivanje svake skraćenice): dopisani nDCG i MRR (`related_work.tex`) i LBR (`data.tex`); ostalo su imena modela, skupova i licenci.
- [x] **Fusnote**, ne endnote; fusnota ne sme da sadrži samo referencu. [U] Jedna fusnota (uvod), tekstualna.
- [ ] **Naslov** treba da bude „concise and informative“. [U]

## 3. Sažetak i ključne reči

- [x] **Sažetak** ima 150–250 reči: „Please provide an abstract of 150 to 250 words.“ Ne sme da sadrži nedefinisane skraćenice ni reference. [U] Sada 247 reči, bez referenci; skraćenice su definisane (CUAD) ili su imena (LegalBench-RAG). Tekst je u `sections/abstract.tex`, koji koriste i `main.tex` i `title_page.tex` (19. 12. 2026).
- [x] **Ključne reči**: 4–6 („Please provide 4 to 6 keywords which can be used for indexing purposes“) [U]. Šest, iste u `main.tex` i `title_page.tex`.

## 4. Recenzija i anonimizacija

- [ ] **Recenzija je dvostruko anonimna**: „This journal follows a double-blind reviewing procedure.“ [U]
  - Imena, afilijacije i e-adrese se uklanjaju iz rukopisa, slika, tabela, dodatnog materijala i metapodataka fajla [U][D]. Anonimizacija se radi tek na poslednjoj, konačnoj verziji, neposredno pred slanje (Matija, 20. 12. 2026); alat je `scripts/flatten_journal.py --blind`.
  - Proveriti metapodatke PDF-a (Author, Title u `hyperref`/`pdfinfo`) i `.tex` komentare, jer na primer komentar u `authors.tex` imenuje autore.
- [x] **Sopstveni radovi** se citiraju u trećem licu: „use the third person when referring to your previously published work“ [D], i tako da ne otkriju autore [U]. Rad 2 se citira u trećem licu kao konferencijska studija koju časopis proširuje (21. 12. 2026); rad 1 se ne citira.
- [ ] **Bez zahvalnica, izjava o doprinosu i finansiranja u rukopisu** [D]. Sve to ide na posebnu naslovnu stranu: `journal/title_page.tex`.
- [ ] **Naslovna strana** se šalje posebno: „A separate Title Page should be submitted, containing title, author names, affiliations“ i kontakt autora za korespondenciju; ORCID ako postoji. [U]
- [x] **Repozitorijum** za recenzente mora biti anoniman: „ensure that any datasets, code, or supplementary materials shared for peer review are fully anonymised.“ [D] (O13, korak 4) Recenzentima se ništa ne deli (21. 12. 2026): kod je u javnom repozitorijumu, ali link stoji samo u izjavi o kodu na posebnoj naslovnoj strani; anonimni rukopis (`flatten_journal.py --blind`) izostavlja izjave, a tekst ne daje link. Anonimna kopija zato nije potrebna.
- [ ] **Predlog recenzenata** nije obavezan; preporučuje se „a mix of reviewers from different countries and different institutions“. [U] (A10)

## 5. Izjave (Declarations)

Prema [U]: „Declarations include Funding, Competing interests, Ethics approval, Consent, Data, Materials and/or Code availability and Authors' contribution statements“. Izjave idu na naslovnu stranu („Please use the title page for providing the statements“) i u formu sistema za slanje, a u objavljenom radu se koristi samo ono što je uneto u formu. Rad bez izjava se vraća: „submissions that do not include relevant declarations will be returned as incomplete“. Mesta za sve izjave su u `journal/sections/declarations.tex`.

- [x] **Finansiranje**: puni naziv finansijera i broj ugovora, i u sistemu za slanje. [U] Upisano 19. 12. 2026 (tekst dao Matija, menja ga po potrebi): Ministry of Science, Technological Development and Innovation of the Republic of Serbia, Contract 451-03-34/2026-03/200103. Isto uneti u sistem za slanje.
- [x] **Sukob interesa**: finansijski i nefinansijski interesi u poslednje 3 godine od početka rada. [U] Nema (Matija, 19. 12. 2026); u izjavi stoji Springerova rečenica „The authors have no competing interests to declare that are relevant to the content of this article.“
- [x] **Etičko odobrenje**: obavezno za istraživanja sa ljudima. [U] Odlučeno 19. 12. 2026 (Matija): etički odbor se ne izjašnjava; u izjavi stoji „Not applicable“.
- [~] **Saglasnost**: za učešće, i za objavljivanje navoda pravnika ako se navode. [U] U izjavi stoji „Not applicable“ (19. 12. 2026), jer rad ne objavljuje lične podatke i ne imenuje pravnika; Matija to nije izričito odlučio, treba da potvrdi.
- [x] **Dostupnost podataka**: „All original research must include a data availability statement.“ [U] Izjava kaže kako se podacima pristupa i pod kojim uslovima se mogu ponovo koristiti; primeri su u [DA]. (O13) Upisano 19. 12. 2026 rečenicom koju je dao Matija („All applications and datasets used in this research are available upon reasonable request to the corresponding author.“); 21. 12. 2026, kad je odlučeno da kod ide u javni repozitorijum (O13), suženo na podatke: „The datasets produced in this research, including the annotations and the run logs, are available upon reasonable request to the corresponding author.“ Iza nje su ostali javni izvori (CUAD, LegalBench-RAG i njegova četiri skupa) sa licencama.
- [x] **Dostupnost materijala i koda** je na listi [U], bez posebnih uputstava. (O13) Kod (21. 12. 2026): javni repozitorijum sa URL-om (sadašnji `origin`), koji postaje javan pri slanju; istrenirani modeli se ne objavljuju i ne pominju. Materijali: „Not applicable“.
- [x] **Doprinos autora** je preporučen; može slobodnim tekstom ili po CRediT-u. [U] Svi autori moraju ispuniti četiri kriterijuma autorstva, a posle prihvatanja se autori ne menjaju. [U] Upisano po CRediT-u 20. 12. 2026, raspodela uloga od Matije; ne navodi ko je označavao ni ocenjivao. Redosled autora odlučen 21. 12. 2026: Janko prvi; crvena boja skinuta.
- [ ] **Zahvalnice** idu „in a separate section on the title page“. [U]

## 6. Izjava o upotrebi AI

- [ ] Pišu je autori; mesto je u `sections/methods.tex` (`sec:llm-use`, `\todo{AI-use statement}`).

## 7. Reference

- [x] **Citiranje autor–godina**: „Cite references in the text by name and year in parentheses“, npr. (Thompson 1990). [U] Zato `main.tex` koristi `sn-basic` sa `\citep`/`\citet`. (provera 20. 12. 2026).
- [x] **Spisak sadrži samo citirane radove**, po prezimenu prvog autora, pa hronološki. [U] (provera 20. 12. 2026): BibTeX ispisuje samo citirane unose (94 od 95 u `refs.bib`), abecedno po prvom autoru.
- [x] **DOI** kao pun link gde postoji. [U] 19. 12. 2026: 84 od 94 citirana rada imaju DOI; bez njega su dva softverska paketa, radovi sa NeurIPS-a, ICLR-a i MS MARCO radionice, CUAD i Holm (1979).
- [x] **Nazivi časopisa** skraćeni po ISSN LTWA, ili puni naziv ako nisi siguran. [U] (provera 20. 12. 2026): svuda puni nazivi časopisa i zbornika.

## 8. Slike i tabele

- [x] **Vektorske slike**: „For vector graphics, the preferred format is EPS“. Fontovi moraju biti ugrađeni; za slova se koristi Helvetica ili Arial. Rasterske slike imaju bar 300 dpi (halftone), 600 (kombinovane) ili 1200 (linijske). [U] Proveriti da li se prima i PDF iz matplotliba, ili ga pretvoriti u EPS. (provera 20. 12. 2026): šablon kaže da se za PDFLaTeX koriste PDF/JPG/PNG slike, a EPS samo za LaTeX (`sn-template`, `sn-article.tex`), pa ostaju vektorski PDF sa ugrađenim fontovima (Liberation Sans, metrika Arial-a).
  - 19. 12. 2026: svih 8 slika je vektorski PDF sa ugrađenim fontom Liberation Sans (iste širine slova kao Arial); `journal_tables` ih crta tako od v28. EPS je „preferred“, ne obavezan, a šablon se prevodi sa pdflatex-om, koji EPS ne čita; ostaje PDF dok urednik ne traži drugo.
- [x] **Naslov i opis slike** nisu u samoj slici. Opis počinje sa **Fig.** i brojem, bez tačke posle broja i na kraju opisa. Delovi slike se označavaju malim slovima. [U] (provera 20. 12. 2026): klasa piše „Fig. 1“ bez tačke posle broja; tačka na kraju opisa uklonjena je iz svih 8 opisa.
- [x] **Veličina slika**: „size figures to fit in the column width“. Za velike časopise 84 ili 174 mm, za male 119 mm širine i najviše 195 mm visine. [U] Format ovog časopisa nije naveden. Smatra se urađenim (Matija, 20. 12. 2026); slike ostaju 122–130 mm.
- [x] **Pristupačnost** (smatra se urađenim, Matija, 20. 12. 2026): opisni naslovi slika, boja uz šare, kontrast slova bar 4,5:1. Tekst ne sme da se oslanja na boju ako se slika štampa crno-belo. [U]
- [x] **Tabele** (smatra se urađenim, Matija, 20. 12. 2026; 18 inverzija u prilozima ostaje) su numerisane arapskim brojevima i citirane redom, svaka sa naslovom. Prave se kao tabele u tekstu, ne kao slike. [U] Tabele iz `paper_tables` su LaTeX tabele, pa ovo važi. (provera 20. 12. 2026): u glavnom tekstu su sve tabele i slike citirane, i to redom (ispravljeno: tabela iz diskusije više se ne citira unapred u metodama i rezultatima, tabela pravnog rerankera ne pre tabele candidate recall-a, a tabele priloga F i K dobile su rečenicu koja ih citira). U prilozima je ostalo 18 inverzija, npr. tabelu L17 tekst citira pre L15, jer ih glavni tekst navodi po potrebi; ispravka bi tražila premeštanje tabela unutar priloga.
- [x] **Dodatni materijal** se označava kao „Online Resource“; tekst kao PDF, tabele kao .csv ili .xlsx. [U] (provera 20. 12. 2026): nema ga; prilozi su deo rada.

## 9. Ostalo

- [-] **Model objavljivanja** je hibridni; uz Open Choice autorska prava ostaju autoru. [U][S] Ne tiče se pripreme rukopisa (Matija, 20. 12. 2026).
- [x] **Plagijat**: časopis može da proveri preklapanje softverom [U]. ICIST rad 1 i rad 2 smatraju se poslatim (Matija, 20. 12. 2026), pa tekst časopisa ne sme da se poklapa sa njima: provera 20. 12. 2026 (`implementacija/scripts/journal_overlap.py`, nizovi od bar 8 istih reči, PDF bez literature): pre prepravke 1.687 od 72.523 reči (2,3%), od toga 468 reči teksta u 44 pasusa; tekst je prepisan (40 pasusa u 7 odeljaka, uz to izbačeno „new in this article“), pa u tekstu nema nijednog poklapanja; ostaje 1.243 reči (1,7%): tabele i oznake na slikama sa istim brojevima iz istih runova (1.208 reči u 44 pasusa), dve oznake na slikama i imena autora u izjavi o doprinosu (`runs/journal-icist-overlap-v3/`, log `runs/journal-icist-overlap.log`). Tabele i slike nisu menjane. **Zamenjeno 21. 12. 2026 (Matija):** časopis je proširena verzija ICIST rada 2 i citira ga u trećem licu (`dodovic2027clause`); vidi stavku „Časopis je nastavak ICIST rada 2“ u CLAUDE.md.
- [x] **Brojevi u radu** dolaze samo iz tabela generisanih iz `runs/` (CLAUDE.md, kontrolna lista plana). (provera 20. 12. 2026): svi brojevi idu kroz `\res`; prevod nema nijedan `??ključ??`.

## 10. Prevođenje

- 19. 12. 2026: `bash scripts/build_journal.sh` (iz `implementacija/`) prevodi `main.tex` i `title_page.tex` bez sudo-a, uz pakete sa CTAN-a u `implementacija/runs/latex_tools/texpkgs` (appendix, booktabs, multirow, sttools, threeparttable, wrapfig, xcolor). Jedina greška je `kvsetkeys ... Undefined key target-prefix`: paket appendix sa CTAN-a (v1.2d) postavlja ključ koji lokalni hyperref (v7.01o) ne poznaje; PDF je ceo, bez nedefinisanih referenci i citata.
- Ranije (18. 12. 2026) `pdflatex main.tex` je padao kod klase, jer je instaliran samo `texlive-latex-base`. Trajno rešenje (traži sudo): `sudo apt install texlive-latex-recommended texlive-latex-extra`. Drugi način je Overleaf.

## 11. A8: pokrivenost ograničenja iz rada 1 i rada 2

Mapa je i na kraju `journal/sections/limitations.tex`. „Otklonjeno“ znači da časopis to rešava novim korakom; „navedeno“ znači da je ograničenje opisano u odeljku 9.

| Ograničenje | Iz | Gde u časopisu |
| --- | --- | --- |
| Reranker nije pravno prilagođen | rad 1, rad 2 | otklonjeno u O10; navedeno („Models“) |
| Encoderi nisu trenirani za sličnost (mean-pooled LEGAL-BERT) | rad 1, rad 2 | otklonjeno u O9 (2×2) |
| Nije razjašnjeno zašto reranker potiskuje pasuse | rad 1 | otklonjeno u O11 |
| Nema splittera koji prepoznaje granice klauzula | rad 1 | otklonjeno u radu 2 (O8) |
| RCTS menja dužinu, sadržaj i broj kandidata; dupli kredit; nema istog budžeta | rad 1 | otklonjeno u radu 2 (R_unique, budžet) |
| LegalBench-RAG nad korpusom, CUAD nad dokumentom: različiti zadaci | rad 1, rad 2 | navedeno („Corpus and document scope“) |
| CUAD i LegalBench-RAG dele ugovore | rad 1, rad 2 | navedeno; isključeno iz treninga (O9, O10) |
| Mali uzorak menja zaključke | rad 1 | otklonjeno: ceo skup (O5); navedeno („Collections“) |
| Ne meri se tačnost generisanih odgovora ni potpunost pravnog pregleda | rad 1, rad 2 | navedeno („What is not measured“, „Not legal advice“) |
| Granice parsera nisu ručno proverene | rad 2 | delimično otklonjeno: provera na uzorku (O8.3); navedeno („Parser“) |
| CUAD pitanja ne imenuju ugovor i ponavljaju se po kategoriji; ponavljaju se i ContractNLI hipoteze | rad 2 | navedeno („Shared contracts and repeated questions“) |
| PrivacyQA ima premalo dokumenata za značajnost | rad 2 | navedeno („Collections“) |
| Varijanta C seče odredbu od početka | rad 2 | navedeno („Parser“) |
| Američki ugovori, engleski jezik | plan A8 | navedeno („Jurisdiction and language“) |
| Izbor distraktora | plan A8 | navedeno („Collections“) |
| Poverljivost ugovora uz API modele; lokalni modeli kao alternativa | plan A8 | navedeno („Confidentiality“) |
| Lažna sigurnost korisnika | plan A8 | navedeno („A false sense of security“) |
| Pravila parsera su pravljena na evaluacionim dokumentima | novo | navedeno („Parser“) |
| Intervali ne uzimaju u obzir zavisnost upita sa istim tekstom pitanja | novo | otklonjeno: analiza osetljivosti sa intervalima po pitanjima (prilog `app:question-clusters`); navedeno |
| Pravnik iz druge jurisdikcije ocenjuje ugovore iz SAD | novo | navedeno („What is not measured“) |
