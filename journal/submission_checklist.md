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
- **[AI]** Springerova politika o veštačkoj inteligenciji (na nju upućuje [U]): https://www.springer.com/us/editorial-policies/artificial-intelligence--ai-/25428500
  - preusmerava na https://link.springer.com/brands/springer/journal-policies; tu stranicu nisam otvorio.

Napomena: link.springer.com automatski klijent ne može da otvori bez kolačića, pa su [U] i [S] pročitani preko alata za čitanje stranica. Navodi pod navodnicima su doslovni citati koje je alat vratio. Pre slanja ih uporedi sa stranicom u pregledaču.

Oznake: `[ ]` treba uraditi; `[x]` urađeno u `journal/`; **NIJE POTVRĐENO** znači da zahtev nije nađen ni u jednom izvoru.

## 1. Vrsta rada i obim

- [ ] **Vrsta rada.** Časopis traži originalne radove o formalnim i računarskim modelima pravnog znanja, zaključivanja i odlučivanja. Prima i radove o AI metodama i sistemima za pravo, kao i o njihovim pravnim, etičkim i društvenim posledicama. Pregledni radovi se primaju samo ako „additionally contain substantial contributions“ tehničke, empirijske ili formalne prirode; postoje i prikazi knjiga. [S] Naš rad je originalni istraživački rad.
- [ ] **Najveća dužina: NIJE POTVRĐENO.** Ni [U] ni [S] ne navode ograničenje broja strana ni reči. Plan kaže „do 30 strana“, ali za to nema izvora. Do odgovora urednika držati se predloga iz plana (oko 26 strana).
  - Stanje 19. 12. 2026 (`implementacija/scripts/build_journal.sh`): 137 strana; glavni tekst (odeljci 1–10) strane 1–86, od toga rezultati 30–66; prilozi i literatura ostatak. Odluka o ciljnoj dužini i o dodatnom materijalu (Online Resource) čeka tim.
- [x] **Odnos prema ICIST radovima: odlučeno 18. 12. 2026 (Matija, varijanta 1).** Časopis je potpuno odvojen rad: ne citira i ne pominje ICIST radove, ni u tekstu ni u propratnom pismu. Upozoren na pravilo o preklapanju ispod. Ranije beleška: [U] ne pominje konferencijske radove ni preprinte. Traži samo da rad „has not been published before“ i da ne bude „published elsewhere in any form or language (partially or in full)“, kao i „transparency on the re-use of material to avoid the concerns about text-recycling“. Zato u propratnom pismu (A10) treba navesti oba ICIST rada i šta je novo, a odnos prema objavljenim radovima proveriti sa urednikom. Proveriti i uslove Springerovog zbornika ICIST-a (LNNS).
- [ ] **Istovremeno slanje** nije dozvoljeno („should not be submitted to more than one journal for simultaneous consideration“), kao ni deljenje jedne studije na više radova. [U]

## 2. Format rukopisa i šablon

- [ ] **Word je podrazumevan, LaTeX je dozvoljen.** „Manuscripts should be submitted in Word.“ „Manuscripts with mathematical content can also be submitted in LaTeX.“ „We recommend using Springer Nature's LaTeX template“. [U] Rad ima jednačine (R_k, R_unique), pa LaTeX dolazi u obzir.
- [x] **Šablon je preuzet** [L]: `journal/sn-template/`, v3.1 iz decembra 2024, neizmenjen. `sn-jnl.cls` i `sn-basic.bst` su kopirani u `journal/`.
  - Zip nema poseban README ni fajl sa licencom. Licenca je u zaglavlju `sn-jnl.cls` (LaTeX Project Public License 1.3c), a uputstvo je u `sn-template/user-manual.pdf`.
- [ ] **Jedan .tex fajl.** Šablon traži: „Please do not use \input{...} to include other tex files. Submit your LaTeX manuscript as one .tex document.“ (`sn-article.tex`). Pre slanja `main.tex` spojiti u jedan fajl, npr. alatom `latexpand`. Slike i `.bib`/`.bbl` šalju se posebno.
- [ ] **Izvorni fajlovi.** Uz svako slanje i reviziju treba poslati sve izvorne fajlove koji se mogu menjati: „Failing to submit a complete set of editable source files will result in your article not being considered for review.“ [U]
- [ ] **pdflatex.** Šablon za sisteme koji prave PDF preporučuje opciju `pdflatex` [L]; `main.tex` je koristi.
- [ ] **Naslovi**: „decimal system of headings with no more than three levels“. [U] Skelet koristi `\section`, `\subsection` i `\paragraph` bez broja. Proveriti da urednik ne računa `\paragraph` kao četvrti nivo.
- [ ] **Skraćenice** definisati pri prvom pominjanju (npr. RCTS, RRF, BM25). [U]
- [ ] **Fusnote**, ne endnote; fusnota ne sme da sadrži samo referencu. [U]
- [ ] **Naslov** treba da bude „concise and informative“. [U]

## 3. Sažetak i ključne reči

- [x] **Sažetak** ima 150–250 reči: „Please provide an abstract of 150 to 250 words.“ Ne sme da sadrži nedefinisane skraćenice ni reference. [U] Sada 247 reči, bez referenci; skraćenice su definisane (CUAD) ili su imena (LegalBench-RAG). Tekst je u `sections/abstract.tex`, koji koriste i `main.tex` i `title_page.tex` (19. 12. 2026).
- [x] **Ključne reči**: 4–6 („Please provide 4 to 6 keywords which can be used for indexing purposes“) [U]. Šest, iste u `main.tex` i `title_page.tex`.

## 4. Recenzija i anonimizacija

- [ ] **Recenzija je dvostruko anonimna**: „This journal follows a double-blind reviewing procedure.“ [U]
  - Imena, afilijacije i e-adrese se uklanjaju iz rukopisa, slika, tabela, dodatnog materijala i metapodataka fajla [U][D]. `main.tex` ima autore i izjave. Posebna anonimna verzija se ne koristi (Matija, 18. 12. 2026).
  - Proveriti metapodatke PDF-a (Author, Title u `hyperref`/`pdfinfo`) i `.tex` komentare, jer na primer komentar u `authors.tex` imenuje autore.
- [ ] **Sopstveni radovi** se citiraju u trećem licu: „use the third person when referring to your previously published work“ [D], i tako da ne otkriju autore [U]. ICIST radovi se ne citiraju (odluka iznad).
- [ ] **Bez zahvalnica, izjava o doprinosu i finansiranja u rukopisu** [D]. Sve to ide na posebnu naslovnu stranu: `journal/title_page.tex`.
- [ ] **Naslovna strana** se šalje posebno: „A separate Title Page should be submitted, containing title, author names, affiliations“ i kontakt autora za korespondenciju; ORCID ako postoji. [U]
- [ ] **Repozitorijum** za recenzente mora biti anoniman: „ensure that any datasets, code, or supplementary materials shared for peer review are fully anonymised.“ [D] (O13, korak 4)
- [ ] **Predlog recenzenata** nije obavezan; preporučuje se „a mix of reviewers from different countries and different institutions“. [U] (A10)

## 5. Izjave (Declarations)

Prema [U]: „Declarations include Funding, Competing interests, Ethics approval, Consent, Data, Materials and/or Code availability and Authors' contribution statements“. Izjave idu na naslovnu stranu („Please use the title page for providing the statements“) i u formu sistema za slanje, a u objavljenom radu se koristi samo ono što je uneto u formu. Rad bez izjava se vraća: „submissions that do not include relevant declarations will be returned as incomplete“. Mesta za sve izjave su u `journal/sections/declarations.tex`.

- [ ] **Finansiranje**: puni naziv finansijera i broj ugovora, i u sistemu za slanje. [U]
- [ ] **Sukob interesa**: finansijski i nefinansijski interesi u poslednje 3 godine od početka rada. [U]
- [ ] **Etičko odobrenje**: obavezno za istraživanja sa ljudima. Proveriti da li ocena pravnika (A4) i anotacija (A1) traže odobrenje ili izuzeće etičkog odbora ETF-a. [U]
- [ ] **Saglasnost**: za učešće, i za objavljivanje navoda pravnika ako se navode. [U]
- [ ] **Dostupnost podataka**: „All original research must include a data availability statement.“ [U] Izjava kaže kako se podacima pristupa i pod kojim uslovima se mogu ponovo koristiti; primeri su u [DA]. (O13)
- [ ] **Dostupnost materijala i koda** je na listi [U], bez posebnih uputstava. (O13)
- [ ] **Doprinos autora** je preporučen; može slobodnim tekstom ili po CRediT-u. [U] Svi autori moraju ispuniti četiri kriterijuma autorstva, a posle prihvatanja se autori ne menjaju. [U]
- [ ] **Zahvalnice** idu „in a separate section on the title page“. [U]

## 6. Upotreba LLM-ova

- [ ] LLM ne može biti autor: „Large Language Models (LLMs), such as ChatGPT, do not currently satisfy our authorship criteria.“ [U]
- [ ] **Upotrebu LLM-a opisati u metodama**: „Use of an LLM should be properly documented in the Methods section“. [U] Predanotacija u A1 se ne koristi (odluka 18. 12. 2026), a LLM rerankera nema; `methods.tex` to već kaže. Otvoreno je šta autori prijavljuju za generativnu pomoć pri pisanju teksta i koda: ona nije lektura, pa se po [U] prijavljuje (`\todo` u `methods.tex`, pasus „No large language model …“). Odluka autora.
- [ ] **AI lektura se ne prijavljuje**: „The use of an LLM (or other AI-tool) for “AI assisted copy editing” purposes does not need to be declared.“ To ne obuhvata generativni urednički rad. Za konačan tekst uvek odgovaraju ljudi. [U]
- [ ] **AI generisane slike**: pratiti Springerovu politiku [AI]. Mi ih ne koristimo.

## 7. Reference

- [ ] **Citiranje autor–godina**: „Cite references in the text by name and year in parentheses“, npr. (Thompson 1990). [U] Zato `main.tex` koristi `sn-basic` sa `\citep`/`\citet`.
- [ ] **Spisak sadrži samo citirane radove**, po prezimenu prvog autora, pa hronološki. [U]
- [ ] **DOI** kao pun link gde postoji. [U] Dopuniti `refs.bib`, jer većina unosa nema DOI.
- [ ] **Nazivi časopisa** skraćeni po ISSN LTWA, ili puni naziv ako nisi siguran. [U]

## 8. Slike i tabele

- [ ] **Vektorske slike**: „For vector graphics, the preferred format is EPS“. Fontovi moraju biti ugrađeni; za slova se koristi Helvetica ili Arial. Rasterske slike imaju bar 300 dpi (halftone), 600 (kombinovane) ili 1200 (linijske). [U] Proveriti da li se prima i PDF iz matplotliba, ili ga pretvoriti u EPS.
  - 19. 12. 2026: svih 8 slika je vektorski PDF sa ugrađenim fontom Liberation Sans (iste širine slova kao Arial); `journal_tables` ih crta tako od v28. EPS je „preferred“, ne obavezan, a šablon se prevodi sa pdflatex-om, koji EPS ne čita; ostaje PDF dok urednik ne traži drugo.
- [ ] **Naslov i opis slike** nisu u samoj slici. Opis počinje sa **Fig.** i brojem, bez tačke posle broja i na kraju opisa. Delovi slike se označavaju malim slovima. [U]
- [ ] **Veličina slika**: „size figures to fit in the column width“. Za velike časopise 84 ili 174 mm, za male 119 mm širine i najviše 195 mm visine. [U] Format ovog časopisa nije naveden: **NIJE POTVRĐENO**.
- [ ] **Pristupačnost**: opisni naslovi slika, boja uz šare, kontrast slova bar 4,5:1. Tekst ne sme da se oslanja na boju ako se slika štampa crno-belo. [U]
- [ ] **Tabele** su numerisane arapskim brojevima i citirane redom, svaka sa naslovom. Prave se kao tabele u tekstu, ne kao slike. [U] Tabele iz `paper_tables` su LaTeX tabele, pa ovo važi.
- [ ] **Dodatni materijal** se označava kao „Online Resource“; tekst kao PDF, tabele kao .csv ili .xlsx. [U]

## 9. Ostalo

- [ ] **Model objavljivanja** je hibridni; uz Open Choice autorska prava ostaju autoru. [U][S]
- [ ] **Plagijat**: časopis može da proveri preklapanje softverom [U]. Pazi na tekst preuzet iz ICIST radova.
- [ ] **Brojevi u radu** dolaze samo iz tabela generisanih iz `runs/` (CLAUDE.md, kontrolna lista plana).

## 10. Prevođenje

- 19. 12. 2026: `bash scripts/build_journal.sh` (iz `implementacija/`) prevodi `main.tex` i `title_page.tex` bez sudo-a, uz pakete sa CTAN-a u `implementacija/runs/latex_tools/texpkgs` (appendix, booktabs, multirow, sttools, threeparttable, wrapfig, xcolor). Jedina greška je `kvsetkeys ... Undefined key target-prefix` (klasa i hyperref); PDF nastaje, bez nedefinisanih referenci i citata.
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
