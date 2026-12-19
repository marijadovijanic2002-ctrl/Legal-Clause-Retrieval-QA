# A3.4: ručna provera definicija i granice preambule

Program u koraku A3 pronalazi definisane pojmove u ugovoru i, kad pasus koji je sistem vratio koristi takav pojam, uz pasus dodaje njegovu definiciju. Definicije iz preambule i pojmovi sa stop-liste (Agreement, Party, Effective Date …) se ne dodaju. Ovom proverom merimo koliko je ono što program nalazi tačno (preciznost), koliko definicija propušta (odziv) i da li dobro određuje gde se preambula završava.

Ugovori su istih 20 CUAD ugovora kao u proveri granica (O8.3), pa su vam tekstovi poznati.

## Šta je u zipu

| Fajl | Sadržaj |
| --- | --- |
| `ugovori/NN_….html` | 20 ugovora sa obeleženim definicijama i krajem preambule; otvoriti u pregledaču (Firefox, Chrome) |
| `definicije.xlsx` | 449 definicija koje je program našao, jedna po redu |
| `propustene.xlsx` | prazni redovi za definicije koje program nije našao |
| `preambula.xlsx` | jedan red po ugovoru: gde je program stavio kraj preambule |

Ugovori (broj je i početak imena HTML fajla):

- **01** ANIXABIOSCIENCESINC_06_09_2020-EX-10.1-COLLABORATION AGREEMENT: 25 definicija, ≈ 14 str.
- **02** ENTRUSTINC_07_24_1998-EX-10.5-STRATEGIC ALLIANCE AGREEMENT: 30 definicija, ≈ 16 str.
- **03** FTENETWORKS,INC_02_18_2016-EX-99.4-STRATEGIC ALLIANCE AGREEMENT: 17 definicija, ≈ 13 str.
- **04** GluMobileInc_20070319_S-1A_EX-10.09_436630_EX-10.09_Content License Agreement4: 4 definicija, ≈ 1 str.
- **05** HPILHOLDING_01_07_2015-EX-99.1-COOPERATION AGREEMENT: 8 definicija, ≈ 7 str.
- **06** ICORECONNECTINC_10_13_2010-EX-7.1-Strategic Alliance Agreement: 6 definicija, ≈ 9 str.
- **07** INNOVIVA,INC_08_07_2014-EX-10.1-COLLABORATION AGREEMENT: 116 definicija, ≈ 64 str.
- **08** KUBIENT,INC_07_02_2020-EX-10.14-MASTER SERVICES AGREEMENT_Part2: 7 definicija, ≈ 3 str.
- **09** LEJUHOLDINGSLTD_03_12_2014-EX-10.34-INTERNET CHANNEL COOPERATION AGREEMENT: 2 definicija, ≈ 13 str.
- **10** LinkPlusCorp_20050802_8-K_EX-10_3240252_EX-10_Affiliate Agreement: 8 definicija, ≈ 9 str.
- **11** NEOMEDIATECHNOLOGIESINC_12_15_2005-EX-16.1-DISTRIBUTOR AGREEMENT: 10 definicija, ≈ 13 str.
- **12** SANDRIDGEENERGYINC_08_06_2009-EX-10.6-OPERATIONS AND MAINTENANCE AGREEMENT: 54 definicija, ≈ 25 str.
- **13** SPARKLINGSPRINGWATERHOLDINGSLTD_07_03_2002-EX-10.13-SOFTWARE LICENSE AND MAINTENANCE AGREEMENT: 6 definicija, ≈ 10 str.
- **14** Sonos, Inc. - Manufacturing Agreement : 76 definicija, ≈ 37 str.
- **15** SteelVaultCorp_20081224_10-K_EX-10.16_3074935_EX-10.16_Affiliate Agreement: 4 definicija, ≈ 7 str.
- **16** UNITEDNATIONALBANCORP_03_03_1999-EX-99-Outsourcing Agreement with the BISYS Group, Inc.: 0 definicija, ≈ 1 str.
- **17** URSCORPNEW_03_17_2014-EX-99-COOPERATION AGREEMENT: 16 definicija, ≈ 13 str.
- **18** VIOLINMEMORYINC_12_12_2012-EX-10.14-SPONSORSHIP AGREEMENT: 32 definicija, ≈ 18 str.
- **19** WatchitMediaInc_20061201_8-K_EX-10.1_4148672_EX-10.1_Content License Agreement: 0 definicija, ≈ 1 str.
- **20** WaterNowInc_20191120_10-Q_EX-10.12_11900227_EX-10.12_Distributor Agreement: 28 definicija, ≈ 17 str.

Ukupno 449 definicija i oko 280 strana teksta (strana = 3.000 znakova).

## Šta je definicija

Definicija je mesto na kom ugovor pojmu (obično pisanom velikim početnim slovom i pod navodnicima) daje značenje koje važi za ceo ugovor. Tipični oblici:

- `"Affiliate" means …`, `"Territory" shall mean …`, `"Products" shall have the meaning set forth in …`, `"X" refers to …`;
- pojam uveden u zagradi posle opisa: `ABC Inc., a Delaware corporation (the "Company")`, `(hereinafter "Distributor")`, `(each a "Party" and together the "Parties")`; tada je definicija opis ispred zagrade.

Nije definicija:

- tekst pod navodnicima koji pojmu ne daje značenje: naslov, citat, izraz poput `"AS IS"`, naziv dokumenta na koji se ugovor samo poziva;
- upotreba pojma koji je definisan na drugom mestu (`the Products shall be …`);
- ponovljena definicija istog pojma: program uzima samo prvu. Ako se pojam definiše ponovo kasnije, to se ne upisuje kao propušteno.

## Šta je preambula

Preambula je deo pre prvog numerisanog člana ili odeljka (`1.`, `ARTICLE I`, `Section 1`): naslov ugovora, podaci o stranama i uvodni stavovi (`WHEREAS …`, `NOW, THEREFORE … agree as follows:`). U nju spadaju i sadržaj (spisak članova sa brojevima strana) i zaglavlje `Exhibit 10.x` iz EDGAR-a. Prvi numerisani član, makar to bio član „Definitions“, više nije preambula. Ako ugovor nema numerisane članove, preambula se završava tamo gde počinje prva odredba posle uvodnog dela. Ako ugovor nema ni uvodni deo (npr. kratak aneks ili pismo), granica je tačna ako je na početku prve odredbe.

## Kako se radi

Za svaki ugovor otvorite njegov HTML i paralelno tri tabele. U HTML-u je:

- **pojam** narandžast i ispred njega plava oznaka reda (`D012`), koja je ista kao `definicija_id` u `definicije.xlsx`; siva oznaka znači da je definicija u preambuli ili na stop-listi (i nju ocenjujete);
- **tekst definicije** žut;
- **preambula** siva, a njen kraj označen crvenom trakom „KRAJ PREAMBULE“;
- **podvučeni navodi** (talasasta crvena linija): tekst pod navodnicima sa velikim početnim slovom koji program nije prepoznao kao definiciju. To je samo pomoć za traženje propuštenih definicija; većina podvučenih nisu definicije.

### 1. `definicije.xlsx`

U koloni `tacno` izaberite:

- **da**: označeni pojam je zaista definisan na tom mestu, a žuti tekst sadrži njegovo značenje (može da bude duži ili kraći za deo rečenice);
- **delimicno**: pojam jeste definisan tu, ali je izdvajanje pogrešno: pojam je pogrešno isečen (npr. `Effective` umesto `Effective Date`) ili žuti tekst ne sadrži značenje (presečen pre značenja ili obuhvata pogrešnu rečenicu);
- **ne**: nije definicija (vidi gore).

U `napomena` ukratko napišite šta nije u redu kod „delimicno“ i „ne“, i sve što vam je sporno. Kolona `tekst_definicije` prikazuje do 300 znakova; ceo tekst je u HTML-u. Ne ocenjuje se da li je pojam trebalo staviti na stop-listu niti da li je u preambuli; to su odluke tima.

### 2. `propustene.xlsx`

Svaku definiciju koju program nije našao upišite u jedan red: `dokument` (broj ugovora sa liste, npr. `07`), `pojam` (tačno kako piše, bez navodnika), `pocetak_teksta_definicije` (prvih desetak reči definicije, kopirano iz HTML-a) i, po potrebi, `napomena`. Kako tražiti:

- odeljak „Definitions“ (ako postoji) pročitajte ceo;
- prođite podvučene navode;
- u pregledaču pretražite (Ctrl+F) `mean`, `defined` i `referred to`; definicije bez navodnika (npr. pojam u posebnom redu, pa `means`) postoje kod ugovora kojima su navodnici izgubljeni.

Ceo ugovor ne treba čitati reč po reč. Ako redova ponestane, dodajte nove ispod istim redosledom kolona.

### 3. `preambula.xlsx`

Za svaki ugovor pogledajte crvenu traku u HTML-u (link „Skok na kraj preambule“ na vrhu) i kolone `tekst_pre_granice` i `tekst_posle_granice`. U `granica_tacna` izaberite **da** ako traka stoji na početku prvog numerisanog člana (ili, bez njega, prve odredbe), inače **ne**. Razmaci i prazni redovi oko trake nisu bitni. Kod „ne“ u `prava_granica_pocetak_teksta` kopirajte iz HTML-a prvih 40–60 znakova teksta na kom preambula stvarno prestaje (npr. `1. Defined Terms. 1.1 "Affiliate" means`), tačno kako piše, da bi se mesto moglo pronaći.

## Pravila

- Radite samostalno. Ne koristite ChatGPT, Claude ni druge alate veštačke inteligencije.
- U tabelama ne menjajte kolone osim `tacno`, `granica_tacna`, `prava_granica_pocetak_teksta`, `napomena` i redova u `propustene.xlsx`; ne brišite i ne premeštajte redove. Sačuvajte kao `.xlsx`, pod istim imenom.
- Kad niste sigurni, izaberite ono što vam se čini verovatnijim i objasnite u `napomena`.

## Procena vremena

oko 1 h 45 min (449 definicija po oko 8 s, 106 podvučenih navoda po oko 3 s, oko 2 min po ugovoru za preambulu i odeljak definicija). Može u više navrata.

## Vraćanje

Vratite tri popunjena fajla (`definicije.xlsx`, `propustene.xlsx`, `preambula.xlsx`), zajedno u jednom folderu ili zipu.
