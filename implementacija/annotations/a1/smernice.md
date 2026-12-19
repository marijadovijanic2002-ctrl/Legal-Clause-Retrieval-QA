# A1: Smernice za označavanje tipova ciljnih spanova

Verzija 0.4 (19. 12. 2026): dodata pravila 22–49 iz rešenih neslaganja tima i pravnika (A4.2); odeljak „Analiza (A1.7)“ nepromenjen (v0.3). Dalje dopune se upisuju; izmene se upisuju u odeljak „Izmene“ na kraju.

## Šta se označava

Span je deo teksta ugovora ili politike privatnosti koji je u skupu podataka (CUAD ili LegalBench-RAG) označen kao odgovor na pitanje. Za svaki span treba odrediti kakvu pravnu sadržinu ima: da li nameće obavezu, zabranjuje nešto, uvodi izuzetak, uslov, definiciju, rok ili upućuje na drugi deo dokumenta.

Ove oznake služe da se izmeri da li pretraga češće gubi kvalifikacije (izuzetke i uslove) nego opšta pravila. Zato je važno označiti svaki izuzetak i uslov koji se nalazi u spanu, i kada nije glavna stvar u njemu.

## Fajlovi i postupak

Fajlovi su Excel tabele (`.xlsx`; otvaraju se u Excelu, LibreOffice-u ili Google Sheets-u):

| Fajl | Ko | Spanova |
| --- | --- | ---: |
| `pilot_anotator_1.xlsx`, `pilot_anotator_2.xlsx` | dva anotatora iz tima, nezavisno | 50 |
| `glavna_anotacija.xlsx` | tim, posle dorade smernica | 450 |
| `pravnik.xlsx` | pravnik iz A4, nezavisno od tima | 100 (podskup glavnih) |

Kolone:

- `span_id`: oznaka spana. Ne menjati.
- `dataset`, `source`, `category`: skup, pod-skup i CUAD kategorija (samo za samostalni CUAD).
- `question`: pitanje na koje span odgovara. Služi samo za razumevanje; ne određuje tip.
- `context_before`, `span_text`, `context_after`: do 300 znakova pre spana, sam span i do 300 znakova posle. „…“ znači da je kontekst skraćen.
- `obaveza`, `zabrana_pravilo`, `izuzetak`, `uslov`, `definicija`, `rok_trajanje`, `upucivanje`, `ostalo`: upisati `1` za svaki tip koji span ima; ostala polja ostaviti prazna (ili `0`).
- `komentar`: nesigurnost, problem sa spanom, predlog za smernice.

Pravila postupka:

1. Označava se tekst u koloni `span_text`. Kontekst služi samo da se span razume; tip koji postoji samo u kontekstu se ne označava.
2. Svaki red mora imati bar jedan tip. Red bez ijednog tipa smatra se neoznačenim.
3. Kolone sa tekstom se mogu menjati (npr. širina, prelom), ali se pri čuvanju čita samo `span_id`, kolone tipova i `komentar`.
4. Fajl se čuva u istom formatu (`.xlsx`). Ne prebacivati redove između fajlova i ne dodavati listove ispred prvog.
5. Pilot: anotatori rade nezavisno i ne razgovaraju o spanovima dok oba ne završe. Zatim se računa slaganje, razgovara o svakom neslaganju i dopunjuju smernice.
6. Ako se za predanotaciju koristi model, sme da bude samo lokalni model. Svaku oznaku proverava čovek, a u `komentar` se upisuje da je oznaka predložena modelom. Pilot i fajl za pravnika se rade bez predanotacije.

## Tipovi

Span može imati više tipova; označiti sve koji važe. Izuzetak je `ostalo`, koje ide samo kada nijedan drugi tip ne važi.

### 1. Obaveza (`obaveza`)

**Definicija:** span nalaže nekoj strani da nešto uradi ili obezbedi: da plati, isporuči, održava, obavesti, preduzme napore. Tipični izrazi: *shall*, *must*, *agrees to*, *will* (kada nalaže radnju), *is responsible for*, *undertakes to*. Garancije (*warrants that*, *represents and warrants*) se označavaju kao obaveza, jer strana za njih odgovara.

**Primer** (CUAD, Insurance, `SPIENERGYCO,LTD_03_09_2011-EX-99.5-OPERATIONS AND MAINTENANCE AGREEMENT`):

> Service Provider shall provide and maintain excess liability insurance covering employer's liability, commercial general liability, and business automobile liability, in the amount of Five Million Dollars ($5,000,000) combined single limit policy limit per occurrence and in the aggregate for bodily injury and property damage.

Oznake: `obaveza`.

### 2. Zabrana ili pravilo (`zabrana_pravilo`)

**Definicija:** (a) zabrana: span nekome zabranjuje radnju ili ograničava odgovornost ili pravo (*shall not*, *may not*, *in no event*, *no party shall*, *liability shall not exceed*); (b) pravilo: normativna odredba koja ne nalaže radnju određenoj strani, već uređuje odnos: merodavno pravo, ovlašćenje ili pravo (*may*, *is entitled to*, *hereby grants … a license*), posledica (*any assignment … shall be void*, *this Agreement shall terminate*), pravilo o tumačenju. U politikama privatnosti ovde idu izjave o tome šta kompanija radi ili sme da radi sa podacima (*we may share*, *we collect*, *you can opt out*).

**Primer, zabrana** (CUAD, Anti-Assignment, `MARTINMIDSTREAMPARTNERSLP_01_23_2004-EX-10.3-TRANSPORTATION SERVICES AGREEMENT`):

> Charterer shall not be permitted to sublet the use of any vessels to any third party.

Oznake: `zabrana_pravilo`.

**Primer, pravilo** (CUAD, Governing Law, `OFGBANCORP_03_28_2007-EX-10.23-OUTSOURCING AGREEMENT`):

> The validity, construction and interpretation of this Agreement and the rights and duties of the parties hereto shall be governed by the internal laws of the State of New York, excluding its principles of conflict of laws.

Oznake: `zabrana_pravilo` i `izuzetak` (*excluding its principles of conflict of laws* isključuje deo prava iz opšteg pravila).

### 3. Izuzetak (`izuzetak`)

**Definicija:** span isključuje slučajeve iz nekog pravila ili ograničava njegov domašaj. Tipični izrazi: *except*, *unless*, *other than*, *excluding*, *notwithstanding*, *shall not apply to*, *provided, however, that* (kada sužava pravilo), *save as*. Označava se i kada je pravilo na koje se izuzetak odnosi van spana.

**Primer** (CUAD, Competitive Restriction Exception, `DovaPharmaceuticalsInc_20181108_10-Q_EX-10.2_11414857_EX-10.2_Promotion Agreement`):

> Notwithstanding the foregoing, this Section 2.3.1(a) shall not apply to any products marketed, promoted, detailed, offered for sale, or sold by any business (or any portion thereof), other Person, or group of Persons, [***].

Oznake: `izuzetak` i `upucivanje` (Section 2.3.1(a), *the foregoing*).

### 4. Uslov (`uslov`)

**Definicija:** span čini da pravna posledica nastupa samo ako se nešto dogodi ili je ispunjeno. Tipični izrazi: *if*, *in the event that*, *upon* (događaj), *provided that* (kada je preduslov), *subject to* (kada je preduslov), *to the extent that*, *only if*, *conditioned upon*.

**Primer** (LegalBench-RAG, CUAD deo, `cuad/MusclepharmCorp_20170208_10-KA_EX-10.38_9893581_EX-10.38_Co-Branding Agreement.txt`):

> In the event a shortfall in the amount of five percent (5%) or more is discovered, MusclePharm shall reimburse the AS Parties for the cost of the audit including any reasonable attorney's fees incurred in connection therewith.

Oznake: `uslov` i `obaveza`.

### 5. Definicija (`definicija`)

**Definicija:** span određuje značenje pojma: *"X" means …*, *"X" shall mean …*, *"X" includes …* kada definiše pojam, ili uvodi definisani pojam u zagradi (*… (the "Effective Date")*), ili kaže šta se smatra nečim (*… is "Confidential Information"*).

**Primer** (LegalBench-RAG, CUAD deo, `cuad/UpjohnInc_20200121_10-12G_EX-2.6_11948692_EX-2.6_Manufacturing Agreement_ Supply Agreement.txt`):

> "Customer Property" means all Intellectual Property, together with all materials, data, writings and other property in any form whatsoever, which is (a) owned or controlled by Customer or its Affiliates as of and following the Effective Date and (b) provided to Manufacturer by or on behalf of Customer or its Personnel under this Agreement.

Oznake: `definicija`.

### 6. Rok ili trajanje (`rok_trajanje`)

**Definicija:** span određuje vreme: rok za radnju (*within thirty (30) days*), trajanje ugovora ili prava (*for a period of five years*), otkazni rok, period obnove, vreme do kog nešto važi (*survive for two years*), datum od kog ili do kog ugovor važi (datum stupanja na snagu, datum isteka). Datum potpisivanja ugovora sam po sebi nije rok (vidi `ostalo`).

**Primer** (CUAD, Expiration Date, `IdeanomicsInc_20151124_8-K_EX-10.2_9354744_EX-10.2_Content License Agreement`):

> The Term of this Agreement (the "Term") shall commence on the Effective Date listed above and continue for twenty (20) years, unless sooner terminated as provided in Section 7(b).

Oznake: `rok_trajanje`, `definicija` (*the "Term"*), `izuzetak` (*unless sooner terminated*) i `upucivanje` (Section 7(b)).

### 7. Upućivanje (`upucivanje`)

**Definicija:** span upućuje na tekst van sebe čiji je sadržaj potreban da bi se span razumeo: član, odeljak, prilog ili raspored istog dokumenta (*Section 4.2*, *Article III*, *Exhibit A*, *Schedule 1*, *Company Disclosure Letter*), drugi dokument (*the Primary Agreement*, *Western Union's privacy policy*), ili određeni deo teksta opisno (*the foregoing*, *as described below*, *set forth above*). Ne označava se za opšte izraze *this Agreement*, *herein*, *hereunder*, ni kada span upućuje na odeljak u kome se sam nalazi, a ceo taj sadržaj je u spanu.

**Primer** (LegalBench-RAG, MAUD, `maud/MSG Networks Inc._Madison Square Garden Entertainment Corp..txt`):

> "Knowledge" means (a) with respect to Parent, the actual knowledge, assuming due inquiry, of any of the Persons set forth in Section 9.4 of the Parent Disclosure Schedule and (b) with respect to the Company, the actual knowledge, assuming due inquiry, of any of the Persons set forth in Section 9.4 of the Company Disclosure Schedule.

Oznake: `definicija` i `upucivanje`.

### 8. Ostalo (`ostalo`)

**Definicija:** span nema nijedan od gornjih tipova: naziv ugovora, imena strana, datum potpisivanja, naslov, adresa, uvodne napomene (*WHEREAS …*) bez normativne sadržine, opis činjenica. `ostalo` se ne kombinuje sa drugim tipovima.

**Primer** (CUAD, Parties, `HUBEIMINKANGPHARMACEUTICALLTD_09_19_2006-EX-10.1-OUTSOURCING AGREEMENT`):

> Dolphin Industries Limited

Oznake: `ostalo`.

## Pravila odlučivanja

1. **Više tipova.** Označiti svaki tip koji se javlja bilo gde u spanu. Span od tri rečenice sa obavezom, rokom i izuzetkom dobija sva tri.
2. **Obaveza ili zabrana.** Odlučuje šta se nalaže: radnja (`obaveza`) ili uzdržavanje (`zabrana_pravilo`). *Shall not fail to* je obaveza. *Shall use commercially reasonable efforts* je obaveza.
3. **Ograničenje odgovornosti** (*liability shall not exceed*, *in no event shall … be liable*) je `zabrana_pravilo`. Ako sadrži *except for*, dodaje se `izuzetak`.
4. **Izuzetak ili uslov.** Izuzetak isključuje slučajeve iz pravila („važi, osim kada…“); uslov određuje kada pravilo uopšte važi („važi samo ako…“). *Unless* je izuzetak. *Provided that* je izuzetak kada sužava pravilo, a uslov kada postavlja preduslov; ako je oboje, označiti oba.
5. **Subject to.** *Subject to Section X* se označava kao `upucivanje` i `izuzetak` (druga odredba ima prednost i sužava pravilo). *Subject to the payment of fees* (preduslov) je `uslov`.
6. **Upon / following.** *Upon termination* i slično, kada vezuju posledicu za događaj, su `uslov`. Ako je navedeno i vreme (*within 30 days after termination*), dodaje se `rok_trajanje`.
7. **Opšte fraze.** *Unless sooner terminated as provided herein* se označava kao `izuzetak`; `upucivanje` samo ako je naveden određen odeljak.
8. **Datumi.** Datum potpisivanja (CUAD kategorija Agreement Date) je `ostalo`. Datum stupanja na snagu i datum isteka su `rok_trajanje`.
9. **Licenca i prava.** Dodeljivanje licence ili prava (*hereby grants*, *shall have the right to*) je `zabrana_pravilo` (pravilo). Ograničenje licence (*non-transferable*, *non-sublicensable*) je takođe `zabrana_pravilo`.
10. **Odredba prekinuta usred rečenice.** Ako span počinje ili se završava usred rečenice, označava se samo ono što je u njemu. U `komentar` upisati „prekinut span“.
11. **Zatamnjen tekst** (`[***]`) se tumači po strukturi rečenice.
12. **Politike privatnosti.** Izjave o prikupljanju, korišćenju i deljenju podataka su `zabrana_pravilo` (*we will not share* je zabrana, *we may share* i *we collect* su pravilo). Obećanje da će kompanija nešto uraditi (*we will notify you*) je `obaveza`.
13. **Nesigurnost.** Upisati najbolju procenu i u `komentar` napisati „nesigurno:“ i razlog. Ne ostavljati red prazan.

Pravila 14–21 dodata su posle pilota (v0.2), iz odluka o neslaganjima.

14. **Provided that: uslov ili izuzetak.** „Provided that“ označava uslov kada traži prethodno ispunjenje nekog zahteva, a izuzetak samo ako izdvaja slučajeve iz već postavljenog pravila.
15. **As follows: upućivanje.** „As follows“ je upućivanje kada najavljuje nabrajanje van spana bez kojeg se ne mogu utvrditi slučajevi primene pravila.
16. **Pravo dato van spana.** Kada izdvojena tačka sadrži samo nosioca i uslove za korišćenje prava, samo pravo se ne označava ako je dato isključivo u uvodnoj rečenici van spana.
17. **Alternativna kvalifikacija.** Alternativna posledica koja nastupa ako prva pravna kvalifikacija izostane označava se kao uslov kada ne ukida primenu postojećeg pravila.
18. **Količinska granica činidbe.** Količinska granica same činidbe ne dobija zasebnu oznaku zabrana_pravilo, a sati koji mere obim usluge nisu rok_trajanje.
19. **Ograničenje kruga primalaca.** „Will provide access only to“ označava ograničenje kruga primalaca, a obaveza se dodaje samo ako tekst zasebno nalaže davanje pristupa.
20. **Opšte pozivanje na pravo.** Opšte pozivanje na pravo države nije upucivanje ako nije izdvojen konkretan pravni izvor čiji je sadržaj potreban za tumačenje.
21. **Zabrana uz saglasnost.** Zabrana formulisana kao „shall not … without approval“ dobija uslov za potrebnu saglasnost, a izuzetak se dodaje samo ako tekst izričito izdvaja slučaj iz šire zabrane.

Pravila 22–49 dodata su posle rešavanja 40 neslaganja tima i pravnika na pravnikovom podskupu (v0.4, `annotations/a1/odgovori/neslaganja_odluke.xlsx`, kolona `napomena`). U zagradi je span iz kog je pravilo proisteklo. Glavna anotacija je urađena po v0.3; ova pravila se primenjuju samo u proveri sa rešenim oznakama (`annotations/span_types_resolved.csv`), ne u unapred utvrđenoj analizi.

**Uslov**

22. **Omeđena svrha nije uslov.** Kada „except to the extent necessary“ samo omeđuje dozvoljenu svrhu, `uslov` se dodaje jedino ako postoji zaseban preduslov (a1-213).
23. **Opšta rezerva nije uslov.** Opšte podvrgavanje svim odredbama ugovora, odnosno opšta rezerva primene ostalih odredaba, bez određenog preduslova ili konkretnog događaja ne dobija `uslov` (a1-369, a1-287).
24. **„Even if“.** Izraz „even if“ koji potvrđuje istu posledicu bez obzira na događaj ne uvodi uslov (a1-346).
25. **Saglasnost u listi izuzetaka.** Pisanu saglasnost u listi izuzetaka označiti i kao `uslov` kada je neophodna za korišćenje tog izuzetka (a1-416).
26. **Izdvojena stavka uslovnog nabrajanja.** Izdvojenu stavku označiti kao `uslov` ako sama opisuje događaj iz uslovnog nabrajanja (a1-413).
27. **Neizvršenje kao okidač.** Neizvršenje označiti kao `uslov` kada od njega zavisi ugovorena pretpostavka o šteti (a1-428).
28. **Preduslov sa datumom.** Ispunjenost obaveza do relevantnog datuma u listi preduslova označiti kao `uslov` i `rok_trajanje` (a1-426).
29. **Radnja potrebna za zaštitu.** Izričitu radnju označavanja potrebnu za zaštitu informacije označiti i kao `uslov` (a1-222).
30. **Merila prepoznavanja nisu uslov.** Alternativna opisna merila prepoznavanja informacije u otvorenoj listi sama po sebi ne uvode zaseban uslov (a1-248).
31. **Uputstvo za popunjavanje obrasca.** Uredničko uputstvo za izbor verzije obrasca izostaviti pri označavanju uslova (a1-059).
32. **Politike privatnosti: okidač.** U politici privatnosti označiti `uslov` kada je konkretna radnja korisnika okidač za opisano prikupljanje, i kada zavisnost prikupljanja od podešavanja uređaja menja mogućnost prikupljanja (a1-469, a1-499).
33. **Politike privatnosti: opis nije uslov.** Opis tehnologije koja omogućava praćenje sam po sebi ne postavlja uslov primene; ljubazan poziv da se postave pitanja ne uslovljava pravo na kontakt (a1-455, a1-466).

**Izuzetak**

34. **„Only“ nije automatski izuzetak.** Reč „only“ koja određuje predmet prava ne tretirati automatski kao izuzetak (a1-059).
35. **Razgraničenje obima pojma.** Razgraničenje obima definisanog pojma (npr. znanja) označiti kao `izuzetak` samo ako ukida već ustanovljenu obavezu ili pretpostavku (a1-393).
36. **Izuzeti primalac.** Primaoca izričito izuzetog od zabrane označiti kao `izuzetak` (ne kao uslov) kada njegov pravni status samo opisuje krug primalaca (a1-231).
37. **Obnova i prestanak.** Obnovu koja ima prednost nad prestankom označiti kao `izuzetak`, a obaveznu najavu kao `uslov` (a1-136).
38. **Automatska obnova.** Kod automatske obnove razlikovati istek kao događaj koji pokreće obnovu (`uslov`) i izričiti izuzetak uveden sa „unless“ (`izuzetak`) (a1-359).

**Pravilo i obaveza**

39. **Zadržana odgovornost.** Zadržavanje postojeće odgovornosti označiti kao pravilo (`zabrana_pravilo`), a ne kao `obaveza`, kada nema novog naloga za činidbu (a1-020).
40. **Pretpostavka poverljivosti.** Posebno pravilo o pretpostavci poverljivosti označiti (`zabrana_pravilo`) uz definiciju (a1-238).

**Definicija**

41. **Naslov u zagradi.** Naslov citiranog odeljka u zagradi sam po sebi ne uvodi definisani pojam (a1-194).
42. **Stavka koja određuje obim pojma.** Stavku koja određuje šta ulazi u pojam označiti kao `definiciju`; uslov za traženu naknadnu potvrdu označiti posebno kao `uslov` (a1-247).

**Rok ili trajanje**

43. **Okolnosti nisu trajanje.** Opis okolnosti saopštavanja ne određuje trajanje prava ili obaveze i nije `rok_trajanje` (a1-237).
44. **Radno vreme.** Radno vreme označiti kao `rok_trajanje` (vremensko ograničenje) ako određuje kada se pravo sme koristiti (a1-309).
45. **Obračunski period.** Period koji služi samo za obračun iznosa naknade ne označavati kao rok za plaćanje (a1-118).

**Upućivanje**

46. **„This Section“.** Izraz „this Section“ ne označavati kao `upucivanje` kada se sankcija u celosti može povezati sa zabranom u istom odlomku (a1-019).
47. **Samoupućivanje.** Samoupućivanje označiti kao `upucivanje` ako relevantni deo nabrajanja ostaje izvan odlomka (a1-243).
48. **Imenovana konvencija ili politika.** Imenovanu konvenciju označiti kao `upucivanje` kada je njen sadržaj potreban za razgraničenje isključenih pravila; poziv na čitanje imenovane politike je `upucivanje` bez `uslov`a kada interesovanje čitaoca nema pravnu posledicu (a1-305, a1-482).

**Ostalo**

49. **Bez normativne sadržine.** Sam završetak naziva bez pojma koji se definiše i bez sadržaja definicije, kao i opis mogućeg prisustva tuđih oglasa bez pravila o obradi podataka ili pravima korisnika, označiti kao `ostalo` (a1-092, a1-456).

## Analiza (A1.7), utvrđeno unapred

Odlučio tim 18. 12. 2026, pre analize i dok glavna anotacija traje (`annotations/a1/grupisanje_odluke.xlsx`). Ne menja se posle uvida u rezultate.

**Grupe.** Svaki span ide u tačno jednu grupu:

1. **Kvalifikacija:** span ima `izuzetak` ili `uslov`. Ova oznaka ima prednost nad svim drugim. Mešoviti spanovi (kvalifikacija uz `obaveza` ili `zabrana_pravilo`) su u ovoj grupi i prikazuju se i kao zasebna podgrupa.
2. **Opšte pravilo:** span ima `obaveza` ili `zabrana_pravilo`, a nema `izuzetak` ni `uslov`. Dodatna `definicija`, `upucivanje` ili `rok_trajanje` ne menja grupu.
3. **Definicija i upućivanje:** `definicija` i/ili `upucivanje`, bez kvalifikacije i bez opšteg pravila; prikazuje se, ali je van glavnog poređenja.
4. **Izostavljeno:** samo `rok_trajanje` i/ili `ostalo`.

Izjave i garancije su `obaveza`; činjenični uvod bez drugih tipova je `ostalo`. Uz „Subject to Section X“ ide `upucivanje` i `izuzetak` kada druga odredba ima prednost, odnosno `uslov` kada propisuje preduslov; oba slučaja su kvalifikacije (pravilo 5).

**Mera.** R_unique po spanu pri budžetu od 2.500 znakova, posebno za CUAD (`paper2-doc-fixed`) i LegalBench-RAG (`paper2-corpus`). Oznaka važi za ceo span, pa test meri spanove koji sadrže kvalifikaciju, a ne samu kvalifikaciju; i uz visok R_unique može izostati baš red sa izuzetkom. To se navodi uz rezultate.

**Poređenje.** Za svaki skup, retriever (5) i konfiguraciju (fiksni prozori ili A, sa ili bez reranka): Δ = ponderisani prosek R_unique kvalifikacija − ponderisani prosek R_unique opštih pravila. Kontrasti: Δ(konfiguracija) − Δ(A bez reranka) za preostale tri konfiguracije; negativan kontrast znači relativno slabiju pokrivenost kvalifikacija. Intervali 95% uparenim bootstrapom po dokumentima, Holm preko pet retrievera po kontrastu i skupu.

**Težine.** Ponderisani prosek grupe je zbir `weight` × R_unique podeljen zbirom težina grupe; ponavlja se sa jednakim težinama kao provera.

**Dužina spana.** U svakom skupu zajedničke granice na 1/3 i 2/3 raspodele dužine (u znakovima) svih uključenih spanova; vrednost na granici ide u nižu grupu; iste granice za sve konfiguracije. Isti Δ i kontrasti po grupi dužine; ako u grupi nema jednog od dva tipa, razlika se ne procenjuje.

**Pouzdanost.** Kappa 0,956 je rezultat pilota i navodi se samo tako. Drugi anotator nezavisno označava 50 nasumičnih spanova glavnog uzorka (`annotations/a1/drugo_oznacavanje_50.xlsx`); pre usaglašavanja računa se Cohenova kappa za konačne grupe (sve četiri, uključujući izostavljene) i procenat slaganja.

## Ocena slaganja

Posle pilota (iz foldera `implementacija/`):

```bash
python -m src.annotation.span_types kappa annotations/a1/pilot_anotator_1.xlsx annotations/a1/pilot_anotator_2.xlsx --out annotations/a1/kappa_pilot.csv
```

Komanda ispisuje Cohenovu kappu po tipu, udeo spanova sa istim skupom tipova i spisak spanova oko kojih se anotatori ne slažu; log ide u `runs/a1-kappa.log`. Za slaganje pravnika i tima ista komanda se pokreće nad `pravnik.xlsx` i konačnim oznakama tima.

## Izmene

- 0.1 (18. 12. 2026): nacrt pre pilota.
- 0.2 (18. 12. 2026): posle pilota (kappa 0,956, 8 neslaganja); dodata pravila 14–21 iz odluka o neslaganjima (`annotations/a1/neslaganja_pilot_odluke.xlsx`); konačne oznake pilota u `annotations/a1/pilot_konacno.csv`.
- 0.3 (18. 12. 2026): dodat odeljak „Analiza (A1.7)“ sa odlukom tima o grupama, meri, poređenju, težinama, dužini i pouzdanosti; pravila označavanja nepromenjena.
- 0.4 (19. 12. 2026): dodata pravila 22–49 iz rešenih 40 neslaganja tima i pravnika (A4.2; `annotations/a1/odgovori/neslaganja_odluke.xlsx`: 23 odluke kao pravnik, 14 kao tim, 3 drugačije). Glavna anotacija i unapred utvrđena analiza ostaju po v0.3; rešene oznake su u `annotations/span_types_resolved.csv` (`span_types resolve`) i služe kao provera.
