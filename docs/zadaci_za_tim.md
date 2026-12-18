# Šta treba da urade ljudi (stanje 18. 12. 2026)

Sve ostalo (runovi, analize, kod) radi se automatski; ovo ne može bez ljudi.

## Odluke tima (brzo, bez većeg rada)

1. **A3, stop-lista za definicije.** Proširenje definicijama ne pomaže; dobitak na CUAD-u dolazi samo iz Agreement Date, Document Name, Parties i Effective Date (definicija „Agreement“/„Party“ dovlači preambulu). Da li uvodimo stop-listu za opšte pojmove (Agreement, Party, Effective Date…) i da li ostaje granica od 1000 znakova po dodatku? Posle odluke ide novi run.
2. **O9, dužina ulaza.** Trenirani modeli čitaju 256 tokena, netrenirani (a, c) 512. Razlika pogađa 0,2–0,4% pasusa. Ostaviti ili ograničiti i a i c na 256 (čist 2×2)?
3. **A1, otvorena pitanja u smernicama** (`implementacija/annotations/a1/smernice.md`): obim tipa „zabrana ili pravilo“; da li su izjave i garancije obaveza; „Subject to Section X“ kao upućivanje + izuzetak; podela „opšte pravilo“ prema „kvalifikacija“ za test u A1.7 — fiksirati pre analize.
4. **A1, predanotacija lokalnim LLM-om (Ollama)?** Preporuka: samo za glavnih 450 spanova, pilot i pravnikov deo ručno.
5. **Ko radi šta** od anotacija ispod.

## Ručni rad

Spremni paketi (uputstvo u PDF-u + fajlovi) su zipovi u korenu repozitorijuma. U O11 paketu su `demoted.csv` i `missed.csv` preimenovani u `potisnuti.csv` i `promaseni.csv`; vraćene fajlove staviti pod originalnim imenima u `implementacija/annotations/o11/`.

| Zadatak | Fajl | Obim | Ko |
| --- | --- | --- | --- |
| A1 pilot: tipovi spanova, dva anotatora nezavisno | `implementacija/annotations/a1/pilot_anotator_1.csv`, `pilot_anotator_2.csv` | 50 spanova svaki | 2 člana tima |
| A1 glavna anotacija (posle pilota i kappa) | `implementacija/annotations/a1/glavna_anotacija.csv` | 450 spanova | 1–2 člana tima |
| A1 pravnikov podskup | `implementacija/annotations/a1/pravnik.csv` | 100 spanova | pravnik (A4) |
| O11 uzroci grešaka: potisnuti pasusi | `implementacija/annotations/o11/demoted.csv` | 40 primera | član tima |
| O11 uzroci grešaka: promašeni spanovi | `implementacija/annotations/o11/missed.csv` | 40 primera | član tima |
| O8.3 ručna provera granica parsera | `O8_3_provera_granica.zip` u korenu repozitorijuma | 87 dokumenata (~3.270 strana, MAUD ~2.290) | treba odrediti; može se smanjiti MAUD |
| A2.3 pregled pravnih tumačenja | `docs/a2/tumacenja.md`, `docs/a2/primeri.md` | 6 kategorija | pravnik (A4) |

Uputstva su u samim fajlovima (`smernice.md`, zaglavlja CSV-ova, uputstvo u zip-u). Kolona uzroka u O11: `general_answer`, `boundary_cut`, `needs_definition`, `lexical_mismatch`, `other`. Kad je neki fajl popunjen, samo ga vratiti u isti folder; ocenjivanje (kappa, spajanje, statistika) je automatsko.

## Pravnik (A4)

Treba naći pravnika (poželjno sa iskustvom u američkim ugovorima ili bar ugovornom pravu) za: A1 podskup od 100 spanova, pregled A2 tumačenja, i eventualno O8.3. Odlučiti da li ulazi kao autor ili u zahvalnicu.

## Tehničko

- Za prevođenje `journal/` na RTX 5090 mašini: `sudo apt install texlive-latex-recommended texlive-latex-extra texlive-fonts-extra` (ili Overleaf).
- A10: pitati urednika AI and Law kako gledaju na proširenje dva ICIST rada (uputstva časopisa to ne pominju).
