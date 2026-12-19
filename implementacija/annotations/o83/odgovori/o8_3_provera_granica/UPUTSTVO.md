# O8.3: ručna provera granica odredbi

Ovo je ručna provera parsera strukture iz koraka O8 (plan istraživanja, korak O8.3). Na 87 dokumenata merimo koliko su granice koje parser nalazi tačne (preciznost) i koliko ih nalazi (odziv). Rezultat ulazi u rad 2.

## Šta je u zipu

| Putanja | Sadržaj |
| --- | --- |
| `boundaries/<pod-skup>/*.txt` | 87 dokumenata sa oznakama granica |
| `boundaries/index.jsonl` | Originalne pozicije i otisci teksta; ne dirati |
| `boundaries/INSTRUCTIONS.txt` | Kratko uputstvo na engleskom, isto kao ovde |
| `pregled.xlsx` | Spisak fajlova: ko ih pregleda i šta je gotovo |
| `.vscode/settings.json` | Podešavanja da VS Code ne menja tekst pri čuvanju |

| Pod-skup | Dokumenata | Oznaka parsera | Obim (≈ strana od 3.000 znakova) |
| --- | ---: | ---: | ---: |
| `cuad` | 20 | 1.629 | 280 |
| `legalbenchrag_contractnli` | 20 | 505 | 68 |
| `legalbenchrag_cuad` | 20 | 3.016 | 574 |
| `legalbenchrag_maud` | 20 | 5.911 | 2.292 |
| `legalbenchrag_privacy_qa` | 7 (svi) | 1.085 | 59 |
| **Ukupno** | **87** | **12.146** | **3.274** |

## Zadatak

Parser je u tekst upisao oznaku `⟦B:vrsta⟧` na svako mesto gde po njemu počinje nova jedinica. U svakom fajlu:

1. **Pogrešna granica:** obrišite celu oznaku, od `⟦` do `⟧`.
2. **Granica koja nedostaje:** upišite `⟦+⟧` neposredno ispred prvog znaka jedinice koja tu počinje, na primer ispred „1.“, „(a)“ ili „Section“.
3. **Ništa drugo ne menjajte.** Skripta proverava da je tekst van oznaka ostao isti do poslednjeg znaka. Svaka druga izmena (razmak, ispravljeno slovo, novi red) čini fajl neupotrebljivim.

Ocenjuje se samo mesto oznake, a ne vrsta upisana u njoj (`numbered`, `enumerated`, …). Ako je mesto dobro, a vrsta pogrešna, kao u `⟦B:enumerated⟧I. TERM AND TERMINATION`, ostavite oznaku.

## Šta je granica

### Ugovori

Važi za `cuad`, `legalbenchrag_cuad`, `legalbenchrag_maud` i `legalbenchrag_contractnli`. Granica je početak:

- člana ili priloga: `ARTICLE IV`, `Article 2`, `EXHIBIT A`, `Schedule 1`, `Annex B`;
- naslova velikim slovima u sopstvenom redu: `INDEMNIFICATION`, `TERM AND TERMINATION`;
- numerisane odredbe: `Section 5.2`, `5.`, `5.2`, `5.2.1`, `1)`, `1.1)`;
- stavke nabrajanja: `(a)`, `(i)`, `(A)`, `(1)`, `a.`;
- definicije: `"Affiliate" means …`;
- uvodnog stava: `WHEREAS`, `NOW, THEREFORE`.

Kad su prelomi redova izgubljeni, nova odredba ponekad počinje usred reda, posle kraja rečenice (`… Marketplace. 1.2 "Platform Rules" refers to …`). I to je granica.

Nije granica:

- broj strane, zaglavlje ili podnožje strane (`Page 3`, `- 3 -`, `Source: …`) ni oznaka redakcije `[***]`;
- nastavak rečenice koju je prekinuo prelom strane ili reda;
- pasus bez oznake unutar odredbe, jer on namerno ostaje deo odredbe;
- poziv na odredbu usred rečenice („as set forth in Section 5.2“, „thirty (30) days“).

### Politike privatnosti

Važi za `legalbenchrag_privacy_qa`. Granica je početak svakog naslova, svakog pasusa i svake stavke liste. Red koji počinje malim slovom nastavlja prethodni i nije granica.

### Kad niste sigurni

Ne pogađajte. Mesto ostavite kakvo jeste, a u kolonu `napomena` u `pregled.xlsx` upišite kratak citat. O takvim mestima odlučujemo zajedno pre računanja.

## Kako raditi

1. Raspakujte zip. U VS Code-u otvorite **ceo folder** `o8_3_provera_granica` (File → Open Folder), da bi važila podešavanja iz `.vscode/`. Drugi editor je u redu ako čuva UTF-8 i ne briše razmake na kraju redova.
2. U `pregled.xlsx` upišite svoje ime u kolonu `recenzent` kod fajlova koje uzimate. MAUD je najobimniji, pa ga je najbolje podeliti.
3. Sa `Ctrl+F` i pretragom `⟦B:` skačete sa oznake na oznaku. Oznaku `⟦+⟧` kopirajte jednom odavde, pa je lepite sa `Ctrl+V` gde god granica nedostaje.
4. Pročitajte **ceo** dokument. Granice koje nedostaju vide se samo tako, ne skakanjem po oznakama.
5. Kad završite fajl, u kolonu `gotovo` upišite `da`. Nedovršen fajl ne označavajte kao gotov: neizmenjen fajl se računa kao savršen i lažno bi podigao rezultat.
6. Fajlove ne preimenujte, ne brišite i ne dodajte nove. `index.jsonl` ne dirajte.

## Predaja

Ceo folder `o8_3_provera_granica`, sa izmenjenim `.txt` fajlovima i popunjenim `pregled.xlsx`, spakujte u zip i pošaljite. Ako više ljudi radi paralelno, svako šalje svoj folder, a mi spajamo fajlove po imenu.

Ako imate repo, iz foldera `implementacija/` možete sami proveriti da tekst nije oštećen i videti rezultat:

```bash
python -m src.chunking.boundary_review score --out <putanja>/o8_3_provera_granica/boundaries
```

## Za tim

- **Izvoz:** `python -m src.chunking.boundary_review export --per-source 20 --seed 0`, parser iz commita `0416f6d` (grana `research/lex-ex-machina`).
- **Metrike:** preciznost = zadržane oznake / sve oznake parsera; odziv = zadržane / (zadržane + upisane `⟦+⟧`).
- Pre računanja proveriti da su svi fajlovi u `pregled.xlsx` označeni sa `gotovo = da` i pregledati napomene.
