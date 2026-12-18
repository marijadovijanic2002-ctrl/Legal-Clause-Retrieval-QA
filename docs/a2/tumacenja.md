# A2.3: pravno tumačenje efekta reranka po CUAD kategorijama

> **NACRT za pregled pravnika tima (A4).** Ovo su hipoteze, ne nalazi. Objašnjenja zašto reranker (MS MARCO cross-encoder) diže ili spušta neku vrstu klauzule nisu proverena eksperimentom; ona predlažu šta treba proveriti. Pravna objašnjenja su opšta (američka ugovorna praksa, na kojoj je CUAD) i pravnik ih treba potvrditi ili ispraviti.

## Izvor i izbor

- Brojevi: [selected_categories.md](selected_categories.md), generisano sa `implementacija/scripts/a2_select.py` (log `implementacija/runs/a2-select.log`) iz `runs/paper2-doc-fixed/cuad_categories/effects.csv`. Samostalni CUAD, opseg dokumenta (svaki upit rangira samo pasuse svog ugovora), budžet B = 2500 znakova, metrika R_unique. Ovde se brojevi ne ponavljaju; vidi tabelu.
- Pravilo izbora: kategorija ima bar 15 upita, a i za fiksne prozore i za `struct_a` bar 3 od 5 retrievera imaju značajan efekat reranka (Holm) istog znaka kao prosek preko 10 ćelija. Od takvih su uzete po 3 sa najvećim padom i najvećim rastom. Uslov ispunjava 15 od 41 kategorije.
- Van izbora, iako imaju veliki prosečan pad: Most Favored Nation i Price Restrictions (malo upita, značajnost samo u 0–1 retrievera) i Covenant Not To Sue (značajan pad samo u 2 retrievera kod fiksnih prozora). Prvi sledeći kandidati su Revenue/Profit Sharing (pad) i Notice Period To Terminate Renewal (rast).
- Splitter: kod efekta splittera (RCTS i `struct_a` minus fiksni prozori, bez reranka) nijedno od 410 poređenja nema značajan pad (vidi kraj tabele).
- Primeri: [primeri.md](primeri.md), ista skripta sa `--examples`, konfiguracija `struct_a` + MPNet. Za svaku kategoriju uzeti su upiti sa **najvećom** promenom u smeru efekta, pa su to ekstremni slučajevi (R_unique 1 → 0 ili 0 → 1), a ne tipični. Služe da se vidi mehanizam, ne da se proceni koliko je čest.

## Zajednička napomena o upitu

Svi CUAD upiti imaju isti šablon: „Highlight the parts (if any) of this contract related to "<kategorija>" that should be reviewed by a lawyer. Details: <opis kategorije>“. U svim primerima gde rerank škodi, pasusi koje je reranker stavio na prvo mesto govore o advokatskim troškovima, zastupanju („counsel of its own selection“), arbitraži, sudskoj zabrani ili ograničenju odgovornosti. **Hipoteza H0:** deo šablona „should be reviewed by a lawyer“ vuče opšti cross-encoder ka „pravničkim“ pasusima (sporovi, advokati, odgovornost), nezavisno od kategorije. Kod kratkih, formulaičnih kategorija (datumi, merodavno pravo) opis u „Details“ je dovoljno specifičan da to nadjača; kod komercijalnih klauzula nije. **Provereno 18. 12. 2026 i potvrđeno** (`runs/a2-template-ablation/`, Odluke u CLAUDE.md): bez šablona rerank daje +0,08 do +0,11 R_unique više, a broj kategorija u kojima rerank šteti pada sa 18 na 8. Prvobitni predlog provere: ponoviti rerank samo sa delom „Details“, ili brojati koliko pasusa na vrhu posle reranka sadrži reči tipa *attorney, counsel, arbitration, court* u odnosu na prvi stepen.

---

## 1. Minimum Commitment (minimalna obaveza kupovine ili plaćanja) — rerank škodi

**Šta klauzula radi.** Jedna strana se obavezuje da kupi, naruči ili plati najmanje određenu količinu ili iznos u nekom periodu („take-or-pay“, minimalna godišnja garancija, minimalna mesečna naknada). Za stranu koja prodaje ili licencira to je garantovan prihod; za drugu stranu rizik da plati i kada nema potražnje.

**Zašto bi je opšti reranker mogao potceniti (hipoteze).**
- Opis kategorije je uokviren kao kupovina („minimum order size … must buy from the counterparty“), a stvarne klauzule su često obaveza plaćanja naknade ili garancije, bez reči *order* ili *buy*.
- Iznosi su u objavljenim ugovorima često zacrnjeni („[XXXX]“), pa tekst klauzule ima malo sadržaja koji model može da poveže sa pitanjem.
- Obaveza je često izražena definisanim pojmom („Annual Minimum Guarantee“) ili rasporedom plaćanja (lista datuma i iznosa), što liči na tehnički prilog, a ne na odgovor.

**Primeri** (iz [primeri.md](primeri.md)):
- `CYBERIANOUTPOSTINC_07_09_1998-EX-10.13-PROMOTION AGREEMENT`: „For each month during the Term, the Company will pay CNET a minimum of [XXXX] in cash, plus [XXX] of CNET Sales.“ Posle reranka na prvom mestu je klauzula o isključenju posrednih šteta („LIMITATION OF DAMAGES“), a na drugom pravo indemnifikovane strane na sopstvenog advokata.
- `AlliedEsportsEntertainmentInc_…_Content License Agreement`: „Zynga will pay WPT three million U.S. dollars ($3,000,000) per year according to the following schedule … (the "Annual Minimum Guarantee")“, sa rasporedom isplata. Reranker na vrh stavlja upućivanje na raniji ugovor o poverljivosti i klauzulu o tome koji odeljci važe posle raskida.

**Šta pravnik treba da proveri.**
- Da li je „minimalna naknada za licencu ili promociju“ zaista ista vrsta obaveze kao „minimalna kupovina“ iz opisa kategorije, ili CUAD ovde spaja dve različite stvari.
- Da li zacrnjen iznos menja to da li je odredba minimalna obaveza.
- Da li neki pasus koji je reranker podigao ipak sadrži minimalnu obavezu koju anotatori nisu označili.

## 2. Rofr/Rofo/Rofn (pravo preče kupovine, prve ponude, prvih pregovora) — rerank škodi

**Šta klauzula radi.** Jedna strana dobija prednost pre trećih lica: pravo da izjednači ponudu treće strane (ROFR), da prva dobije ponudu (ROFO) ili da prva pregovara (ROFN), za udele, imovinu, tehnologiju ili prava distribucije. Pravno je važno jer ograničava slobodu druge strane da proda ili licencira.

**Zašto bi je opšti reranker mogao potceniti (hipoteze).**
- Klauzula je obično kratka i ugrađena u širu odredbu o prodaji ili ekskluzivnosti; njena važnost zavisi od toga na šta se odnosi (koji proizvodi, „Schedule A“, „projects developed in relationship with this alliance“), a to je u drugom delu ugovora.
- Sinonimi i obrnut red reči („first right of refusal“ umesto „right of first refusal“) mogu oslabiti podudaranje, mada su ovde reči gotovo iste kao u pitanju. Ako je gold i pored toga spušten, to više govori u prilog hipotezi H0 (šablon upita) nego leksičkom neslaganju.
- Pasusi koje reranker podiže (zabrana prodaje bez saglasnosti, arbitraža, deljivost odredbi) liče na „ograničenja i prava“, ali nisu pravo prvenstva.

**Primeri:**
- `AgapeAtpCorp_…_Supply Agreement`: „The Manufacturer agrees to offer the Customer the first right of refusal to purchase the intellectual property for the products listed in Schedule A of this agreement based upon agreed terms.“ Na prvom mestu posle reranka je „3.6 Sale of Product“ (zabrana prodaje proizvoda drugima bez saglasnosti), na drugom klauzula o arbitraži.
- `TURNKEYCAPITAL,INC_07_20_2017-EX-1.1-Strategic Alliance Agreement`: „TKCI will have First Right of Refusal with regard to any sale or disposition of any part or the whole of companies or projects developed in relationship with this alliance.“ Na vrhu su deljivost odredbi i naknada advokatskih troškova.

**Šta pravnik treba da proveri.**
- Da li je „3.6 Sale of Product“ (zabrana prodaje bez saglasnosti) srodna kategorija (npr. Exclusivity) ili delimično i pravo prvenstva; ako jeste srodna, reranker greši „blizu“, a ne nasumično.
- Da li „based upon agreed terms“ u prvom primeru čini pravo neodređenim ili neprimenljivim (to ne menja relevantnost za pretragu, ali je važno za tumačenje).

## 3. Post-Termination Services (obaveze posle raskida ili isteka) — rerank škodi

**Šta klauzula radi.** Određuje šta strane duguju posle prestanka ugovora: prelaznu pomoć, prenos posla na novog izvršioca, otkup zaliha, poslednju kupovinu, isplate, vraćanje ili prenos intelektualne svojine.

**Zašto bi je opšti reranker mogao potceniti (hipoteze).**
- Relevantnost zavisi od uslova i upućivanja („If the Manufacturer terminates … for cause pursuant to Section 8.2“, „In the event that the Servicer resigns or is terminated hereunder“), a sama obaveza je opisana opštim rečima (cooperate, assist, purchase remaining inventory).
- U ugovoru obično ima mnogo pasusa koji pominju raskid (razlozi raskida, odredbe koje važe posle raskida, naknade do dana raskida). Svi oni leksički liče na pitanje, pa reranker teško razlikuje „obavezu posle raskida“ od „pominjanja raskida“.
- Granica kategorije je mutna, pa deo „grešaka“ može biti nepotpuna anotacija.

**Primeri:**
- `Zounds Hearing, Inc. - MANUFACTURING DESIGN MARKETING AGREEMENT`: „If the Manufacturer terminates this Agreement or cancels any purchase order for cause pursuant to Section 8.2 Manufacturer shall not be liable for any termination or cancellation charges but Subcontractor may, at Subcontractor's sole discretion, purchase all or part of any remaining inventory.“ Na vrhu posle reranka su sudska zabrana i advokatski troškovi.
- `CUROGROUPHOLDINGSCORP_05_04_2020-EX-10.3-SERVICING AGREEMENT`: „In the event that the Servicer resigns or is terminated hereunder, the Servicer shall use its commercially reasonable efforts to and shall cooperate with the Owner … to assist in the orderly and efficient transfer of the administration of the Serviced Assets to the successor Servicer.“ Reranker na vrh stavlja „Section 8. Action upon Termination …“ (pravo izvršioca na naknade do dana raskida) i odredbu da obaveze naknade štete važe i posle raskida.

**Šta pravnik treba da proveri.**
- Najvažnije: da li su pasusi koje je reranker podigao u drugom primeru (isplata naknada po raskidu, opstanak obaveze naknade štete) i sami obaveze posle raskida u smislu CUAD opisa („any post-termination … payment“). Ako jesu, deo pada R_unique je posledica nepotpunog gold-a, a ne greške reranka; to bi trebalo navesti u radu.
- Da li klauzula o opstanku („survival“) spada u ovu kategoriju ili ne.

## 4. Agreement Date (datum zaključenja ugovora) — rerank pomaže

**Šta klauzula radi.** Datum kada je ugovor zaključen, obično u uvodnom pasusu, uz imena strana (tipično „made and entered into as of …“). Važan je za računanje rokova, ali nije klauzula sa pravnim uslovima.

**Zašto ga opšti reranker može dobro rangirati (hipoteze).**
- Pitanje je kratko i jednoznačno („The date of the contract“), a odgovor je očekivanog tipa (datum). Cross-encoder obučen na MS MARCO pitanjima tipa „kada“ verovatno dobro prepoznaje pasus sa datumom kao odgovor.
- Gold je obično samo datum (nekoliko desetina znakova) u uvodnom pasusu. Prvi stepen (MPNet) taj uvodni pasus vidi kao „imena strana i adrese“ i može ga rangirati nisko; čim ga reranker podigne, R_unique skače sa 0 na 1. Zato je efekat po upitu gotovo binaran.

**Primeri:**
- `CENTRACKINTERNATIONALINC_10_29_1999-EX-10.3-WEB SITE HOSTING AGREEMENT`: „6th day of April, 1999“.
- `VEONEER,INC_02_21_2020-EX-10.11-JOINT VENTURE AGREEMENT`: „October 30, 2019“.

**Šta pravnik treba da proveri.**
- Kako CUAD razlikuje Agreement Date od Effective Date kada se u ugovoru pojavljuje više datuma (datum potpisivanja, „as of“ datum, datum stupanja na snagu); ako se kategorije preklapaju, dve kategorije ne treba tumačiti kao dva nezavisna nalaza.

## 5. Governing Law (merodavno pravo) — rerank pomaže

**Šta klauzula radi.** Određuje pravo koje se primenjuje na tumačenje ugovora (pravo neke države SAD ili druge zemlje), često zajedno sa nadležnošću suda. Gotovo svaki ugovor je ima, i formulacija je standardna („shall be governed by and construed in accordance with the laws of the State of …“).

**Zašto je opšti reranker može dobro rangirati (hipoteze).**
- Formulacija je stalna i doslovno odgovara pitanju („Which state/country's law governs …“ ↔ „governed … by the laws of the State of Kansas“). Relevantnost ne zavisi od uslova ni upućivanja.
- Klauzula je obično u odeljku „Miscellaneous“ sa mnogo sličnih standardnih odredbi (obaveštenja, deljivost, ceo ugovor); prvi stepen ih teško razlikuje, a cross-encoder koji čita pitanje i pasus zajedno vidi da samo jedna odgovara na „koje pravo“.

**Primeri:**
- `WHITESMOKE,INC_11_08_2011-EX-10.26-PROMOTION AND DISTRIBUTION AGREEMENT`: „This Agreement is governed by English law and the parties submit to the exclusive jurisdiction of the English courts … save that either party may apply to any court for an injunction or other relief to protect its Intellectual Property Rights.“
- `ADAMSGOLFINC_03_21_2005-EX-10.17-ENDORSEMENT AGREEMENT`: „This Agreement shall be governed and construed according to the laws of the State of Kansas.“

**Šta pravnik treba da proveri.**
- Da li gold za ovu kategoriju sme da uključi i klauzulu o nadležnosti suda (prvi primer ih spaja u jednu rečenicu); ako anotatori to rade nedosledno, deo razlike može biti od granica spana.
- Zanimljivo za H0: ovde se reči „court“ i „injunction“ pojavljuju u samom gold-u, pa se privlačenje ka „pravničkim“ pasusima i tačan odgovor poklapaju.

## 6. Effective Date (datum stupanja na snagu) — rerank pomaže

**Šta klauzula radi.** Određuje od kada ugovor proizvodi dejstvo. To može biti datum („effective as of July 1, 2018“) ili uslov (potpisivanje i razmena primeraka, zatvaranje transakcije, odobrenje).

**Zašto je opšti reranker može dobro rangirati (hipoteze).**
- Kao kod Agreement Date: kratko pitanje, odgovor tipa datum, kratak gold.
- Drugi primer pokazuje da reranker pomaže i kada odgovor nije datum nego uslov: rečenica sadrži „shall become effective when …“, što gotovo doslovno odgovara pitanju („The date when the contract is effective“). Hipoteza: presudno je leksičko poklapanje sa ključnom reči *effective*, a ne razumevanje datuma.

**Primeri:**
- `KIROMICBIOPHARMA,INC_05_11_2020-EX-10.23-CONSULTING AGREEMENT`: „This letter agreement will be effective as of July 1, 2018.“
- `CerenceInc_…_Intellectual Property Agreement`: „This Agreement may be executed in one or more counterparts … and shall become effective when one or more counterparts have been signed by each Party and delivered to the other Party.“

**Šta pravnik treba da proveri.**
- Da li je drugi primer zaista „Effective Date“ u pravnom smislu, ili je klauzula o primercima („counterparts“) koja uzgred pominje stupanje na snagu, dok je pravi datum negde drugde (npr. definisan pojam „Effective Date“ u uvodu ili u povezanom ugovoru o razdvajanju). Ako je ovo drugo, primer pokazuje da reranker nagrađuje reč *effective*, a ne pravni sadržaj.

---

## Moguća poruka za rad (za raspravu, ne za tekst)

Rerank pomaže tamo gde je klauzula formulaična i gde pitanje i odgovor dele ključne reči (datumi, merodavno pravo), a škodi kod komercijalnih klauzula čije značenje zavisi od uslova, upućivanja, definisanih pojmova i zacrnjenih iznosa. Pre nego što se to tvrdi, treba proveriti: (1) hipotezu H0 o šablonu upita, (2) koliki deo pada kod Post-Termination Services i sličnih kategorija potiče od nepotpunog gold-a, (3) da li obrazac važi i za druge rerankere (O7), a ne samo za MS MARCO cross-encoder.

---

## Dopuna 18. 12. 2026: verzija u časopisu (8 kategorija)

U časopisu (`journal/sections/results.tex`, „What the categories mean legally“) tumači se 8 kategorija u tri grupe, prema ablaciji šablona (`runs/a2-template-ablation/`), a ne prema pravilu izbora iz `a2_select.py`:

- **gube i bez šablona:** Price Restrictions, Most Favored Nation, Change Of Control;
- **gubitak sa šablonom postaje dobitak bez njega:** Minimum Commitment, Rofr/Rofo/Rofn, Covenant Not To Sue;
- **formulaične, dobijaju u obe verzije:** Governing Law, Agreement Date (Effective Date se pominje uz Agreement Date).

Post-Termination Services iz nacrta ostaje samo u uvodnom pasusu (sa šablonom −, bez njega oko nule).

**Primeri u časopisu biraju se pravilom, ne ručno** (`implementacija/src/eval/category_examples.py`): najkraći anotirani gold span sa 80–300 znakova posle sažimanja belina, prednost celim rečenicama, izjednačenje po ugovoru. Zato se razlikuju od ekstremnih primera iz [primeri.md](primeri.md) gore. Brojevi (dužina i položaj gold-a, udeo reči iz „Details“ u gold-u, R_unique po retrieveru pre i posle reranka sa i bez šablona) su u `journal/tables/category_examples_numbers.tex` (ključevi `cex-*`) i `implementacija/runs/category-examples/`.

### Nove kategorije (hipoteze, za pravnika)

- **Price Restrictions** (ograničenje promene cene). Primer: „Commencing with ****, Dexcel may adjust the Supply Price for the next following Year not more often than ****.“ Pravni sadržaj je u rečima ograničenja („not more often than“) i u zacrnjenoj vrednosti, a rečnik je isti kao u svakoj odredbi o plaćanju. Hipoteza: reranker ne razlikuje ograničenje cene od određivanja cene. Samo 15 upita; značajno u 1 od 10 podešavanja. **Pravnik:** da li CUAD ovde meša ograničenje cene sa mehanizmom usklađivanja cene.
- **Most Favored Nation** (klauzula najpovlašćenije strane). Primer: „The parties agree that Client will not be charged a higher fee than what is being made available by EFS to its other Clients for similar services.“ Klauzula retko nosi svoje ime; to je poređenje sa trećim licima, često uz mehanizam obaveštenja, revizije i povraćaja. LEGAL-BERT je ovde najbolji prvi stepen, a rerank ga obara. 28 upita. **Pravnik:** da li su delovi o reviziji i povraćaju deo klauzule ili posebna odredba.
- **Change Of Control** (promena kontrole). Primer: „A Change of Control shall be deemed an assignment for purposes of this Agreement.“ Klauzula je vezana za definiciju „Change of Control“ i za zabranu ustupanja (Anti-Assignment, gde rerank jako pomaže). Hipoteza: reranker meša susedne odredbe (definiciju, opštu zabranu ustupanja) sa odredbom koja promeni kontrole daje posledicu. Jedina gubitnička kategorija na koju šablon ne utiče. **Pravnik i O11:** da li su pasusi koje reranker podiže upravo definicija i opšta klauzula o ustupanju.
- **Covenant Not To Sue** (obaveza da se ne tuži, odnosno da se ne osporava pravo). Primer po pravilu: „The parties desire to resolve disputes arising out of this Agreement without litigation.“ To je izjava namere, a ne obaveza; CUAD kategoriju shvata široko. Najveći obrt sa šablonom i bez njega. Hipoteza: šablon vuče ka svim odredbama o sporovima (arbitraža, nadležnost, sudska zabrana, advokatski troškovi), koje potiskuju samu obavezu. **Pravnik:** da li ovakva izjava spada u kategoriju.
- **Rofr/Rofo/Rofn**, novi primer po pravilu: „Pretzel Time shall have the unrestricted right to assign this option to purchase.“ (franšizerova opcija kupovine imovine franšize po prestanku ugovora, odredba 20.H). Rečenica sama ne kaže šta je opcija; to je u prethodnoj rečenici iste odredbe. **Pravnik:** da li opcija kupovine po prestanku ugovora spada u Rofr/Rofo/Rofn.
