# Provera referenci za časopis (journal/refs.bib)

Provereno 18. 12. 2026. Za svaki ključ: izvor koji je otvoren i šta je potvrđeno. „Crossref“ znači `https://api.crossref.org/works/<DOI>` (ili `https://doi.org/<DOI>` sa `Accept: application/x-bibtex`); „OpenAlex“ znači `https://api.openalex.org/works/https://doi.org/<DOI>` (sažetak iz `abstract_inverted_index`). Unosi iz ACL Anthology-ja prate njihov `.bib`, a NeurIPS unosi `.bib` sa proceedings.neurips.cc. Unosi iz O12 (2025–2026) provereni su ranije, vidi [o12_srodni_radovi.md](o12_srodni_radovi.md).

Provera ključeva: svi `\cite*` ključevi iz `journal/**/*.tex` postoje u `journal/refs.bib` (95 unosa 19. 12. 2026, posle druge A5 runde i čišćenja, bez duplikata; nekorišćen je samo `qu2024`, zamenjen sa `qu2025semantic`). Probni bibtex sa `sn-basic.bst` (`\nocite{*}`, natbib) prolazi bez upozorenja; ceo `main.tex` se lokalno ne prevodi (nema `cuted.sty`).

## Skupovi podataka

| Ključ | Provereno na | Potvrđeno |
| --- | --- | --- |
| `cuad` | https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/6ea9ab1baa0efb9e19094440c317e21b-Abstract-round1.html (+ `.bib`, PDF) | Hendrycks, Burns, Chen, Ball; NeurIPS Datasets and Benchmarks 2021, vol. 1, bez strana i DOI-ja; ugovori iz SEC EDGAR-a (PDF) |
| `contractnli` | https://aclanthology.org/2021.findings-emnlp.164.bib, Crossref, PDF | Findings of EMNLP 2021, str. 1907–1919, DOI 10.18653/v1/2021.findings-emnlp.164; NDA iz EDGAR-a i pretraživača; sažetak navodi „negations by exceptions“ kao izvor težine |
| `maud` | https://aclanthology.org/2023.emnlp-main.1019.bib, Crossref, PDF | EMNLP 2023, str. 16369–16382, DOI 10.18653/v1/2023.emnlp-main.1019; 152 ugovora o spajanju iz SEC EDGAR-a |
| `privacyqa` | https://aclanthology.org/D19-1500.bib, PDF | Ravichander i dr., EMNLP-IJCNLP 2019, str. 4947–4958 (Anthology; Crossref kaže 4946–4957, uzeto Anthology), DOI 10.18653/v1/D19-1500; politike 35 mobilnih aplikacija sa Google Play-a |
| `legalbenchrag` | arXiv API, https://arxiv.org/abs/2408.10343 | Pipitone, Houir Alami, 2024; samo preprint (nema recenzirane verzije u arXiv metapodacima) |

## Modeli i metode

| Ključ | Provereno na | Potvrđeno |
| --- | --- | --- |
| `bm25` | Crossref 10.1561/1500000019; izdavač (nowpublishers.com, INR-019, preko pretrage), DBLP | Robertson, Zaragoza, FnTIR 3(4):333–389, 2009. Crossref zapis ima pogrešno vol. 4, br. 1–2, str. 1–174; uzeti su podaci izdavača |
| `rrf` | Crossref 10.1145/1571941.1572114 | SIGIR 2009, str. 758–759; dodat DOI |
| `sbert` | https://aclanthology.org/D19-1410.bib | str. 3982–3992 (Anthology; Crossref kaže 3980–3990), DOI dodat |
| `legalbert` | https://aclanthology.org/2020.findings-emnlp.261.bib; model card https://huggingface.co/nlpaueb/legal-bert-base-uncased | str. 2898–2904, DOI dodat. Model card: `legal-bert-base-uncased` je LEGAL-BERT-SC, treniran od nule sa sopstvenim rečnikom; tekst u methods.tex je ispravljen u skladu s tim |
| `dpr` | https://aclanthology.org/2020.emnlp-main.550.bib | str. 6769–6781, DOI dodat |
| `bert` | https://aclanthology.org/N19-1423.bib | NAACL-HLT 2019, str. 4171–4186, DOI 10.18653/v1/N19-1423 |
| `mpnet` | https://proceedings.neurips.cc/paper/2020/hash/c3a690be93aa602ee2dc0ccab5b7b67e-Abstract.html (+ `.bib`) | Song i dr., NeurIPS 33, str. 16857–16867 |
| `minilm` | https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html (+ `.bib`) | Wang i dr., NeurIPS 33, str. 5776–5788 |
| `rag` | https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html (+ `.bib`) | Lewis i dr., NeurIPS 33, str. 9459–9474 |
| `msmarco` | https://ceur-ws.org/Vol-1773/ | Nguyen, Rosenberg, Song, Gao, Tiwary, Majumder, Deng; CoCo@NIPS 2016, CEUR-WS vol. 1773, rad `CoCoNIPS_2016_paper9`. (arXiv v3 ima drugi spisak autora; citirana je recenzirana verzija) |
| `cpack` | Crossref 10.1145/3626772.3657878; model card https://huggingface.co/BAAI/bge-base-en-v1.5 (upućuje na arXiv:2309.07597 = C-Pack) | Xiao i dr., SIGIR 2024, str. 641–649 |
| `e5` | arXiv API 2212.03533; model card https://huggingface.co/intfloat/e5-base-v2 | Wang i dr., 2022; samo preprint (Crossref pretraga bez recenzirane verzije) |
| `gte` | arXiv API 2308.03281; model card https://huggingface.co/thenlper/gte-base | Li i dr., 2023; samo preprint |
| `bgem3` | https://aclanthology.org/2024.findings-acl.137.bib; model card https://huggingface.co/BAAI/bge-reranker-v2-m3 | Findings of ACL 2024, str. 2318–2335; model card navodi bge-m3 kao osnovni model za bge-reranker-v2-m3 |
| `henderson2017` | arXiv API 1705.00652 | Henderson i dr., „Efficient Natural Language Response Suggestion for Smart Reply“, 2017; izvor gubitka sa negativima u batchu (MultipleNegativesRankingLoss); samo preprint |
| `efron1993` | Crossref 10.1007/978-1-4899-4541-9 | Efron, Tibshirani, An Introduction to the Bootstrap, 1993 (Springer US zapis izdanja Chapman & Hall) |
| `holm` | JSTOR stable 4615733 (preko pretrage) | Scand. J. Statist. 6(2):65–70, 1979; DOI 10.2307/4615733 ne postoji u Crossref-u, pa je dodat samo JSTOR URL |
| `smucker2007` | Crossref 10.1145/1321440.1321528 | CIKM 2007, str. 623–632 |
| `langchain` | https://github.com/langchain-ai/langchain (CITATION.cff, GitHub API), https://pypi.org/project/langchain-text-splitters/1.2.0/ | CITATION.cff: autor Harrison Chase, „LangChain“, 17. 10. 2022, MIT; u venv-u je `langchain-text-splitters` 1.2.0 |
| `rankbm25` | https://github.com/dorianbrown/rank_bm25, PyPI 0.2.2, https://doi.org/10.5281/zenodo.4520057 | D. Brown; 0.2.2 objavljen 16. 2. 2022 (verzija u venv-u); Zenodo DOI postoji za 0.2.1 |
| `liu2025contracteval` | https://aclanthology.org/2025.nllp-1.19/ i PDF | U zborniku NLLP 2025 je sažetak od jedne strane (str. 291); `pages = {291}` i napomena o punom radu arXiv:2508.03080 (proveren u arXiv API-ju) |

## A5: Artificial Intelligence and Law, COLIEE, ICAIL, JURIX

Kandidati su nađeni Crossref pretragom sa `filter=issn:1572-8382` (pojmovi retrieval, contract, statute, deontic, defeasible). Sažeci su pročitani na Springer stranici (preko WebFetch-a) ili u OpenAlex-u.

| Ključ | Provereno na | Potvrđeno (iz sažetka) |
| --- | --- | --- |
| `li2026berttsr` | Crossref, https://link.springer.com/article/10.1007/s10506-026-09513-w | Li, Zhu, Luo; AI&Law, online 13. 4. 2026, bez volumena; BM25 prvi stepen + fino podešen BERT za rerangiranje, kineski slučajevi, LeCaRD. Ovo je rad koji plan naziva „BERT-TSR, 2026“ (KSEM 2022 rad istih autora je raniji) |
| `alshehri2026ukstatute` | Crossref (sa sažetkom) | AI&Law, online 5. 2. 2026; pretraga na nivou odredbe UK propisa, BM25 i MPNet prvi stepen, 10 rerankera, rerangiranje dosledno podiže nDCG i MRR; 100 upita, svaki vezan za odredbe jednog propisa |
| `li2026legalmalr` | Crossref, OpenAlex (sažetak) | AI&Law, online 12. 10. 2026; višeagentska reformulacija upita + LLM reranker, kineski propisi (CSAID, STARD) |
| `savelka2022statutory` | Crossref, Springer stranica | AI&Law 30(2):245–289, 2022 (online 2021); pronalaženje rečenica iz presuda koje objašnjavaju zakonski pojam, kao ad hoc pretraga; 42 upita, 26.959 rečenica |
| `vanopijnen2017relevance` | Crossref, OpenAlex (sažetak) | AI&Law 25(1):65–87, 2017; okvir dimenzija relevantnosti za pravnu pretragu |
| `graham2025deontic` | Crossref, Springer stranica | AI&Law 33(1):79–100, 2025 (online 2023); klasifikacija rečenica ugovora po deontičkim modalitetima (obaveze, dozvole, zabrane) |
| `lippi2019claudette` | Crossref, Springer stranica | AI&Law 27(2):117–139, 2019; mašinsko učenje za automatsko otkrivanje potencijalno nepravičnih klauzula u uslovima korišćenja |
| `galassi2025unfair` | Crossref (sa sažetkom) | AI&Law 33(3):641–689, 2025 (online 2024); nepravične klauzule u uslovima korišćenja na više jezika |
| `prakken1996dialectical` | Crossref, Springer stranica | AI&Law 4(3–4):331–368, 1996; logika za defeasible argumente, sukobi se rešavaju prioritetima pravila, o kojima se i samo može argumentovati |
| `goebel2023coliee` | Crossref, OpenAlex (sažetak) | ICAIL 2023, str. 472–480; COLIEE 2023, zadaci pretrage i entailmenta za sudsku praksu i propise |
| `goebel2025coliee` | Crossref, OpenAlex (sažetak) | ICAIL 2025, str. 506–515; COLIEE 2025, isti zadaci plus pilot za deliktno pravo |
| `savelka2019sentence` | Crossref, OpenAlex (sažetak) | ICAIL 2019, str. 113–122; pretraga rečenica iz sudske prakse za tumačenje zakona |
| `chalkidis2017contract` | Crossref, OpenAlex (sažetak) | ICAIL 2017, str. 19–28; izdvajanje elemenata ugovora pravilima i linearnim klasifikatorima |
| `ferraris2024chunking` | https://ebooks.iospress.nl/doi/10.3233/FAIA241255, Crossref (sažetak) | JURIX 2024, FAIA 395, str. 275–281; jednostavno, rekurzivno i semantičko deljenje na GDPR-u, nijedno nije dosledno dalo visoku relevantnost po pasusu |
| `wiggers2024lererag` | https://ebooks.iospress.nl/doi/10.3233/FAIA241284, Crossref (sažetak) | JURIX 2024, FAIA 395, str. 404–406; proširuje okvir relevantnosti van Opijnen i Santos na RAG |
| `wehnert2024hybrid` | https://ebooks.iospress.nl/doi/10.3233/FAIA241245, Crossref (sažetak) | JURIX 2024, FAIA 395, str. 191–203; graf znanja japanskog Građanskog zakonika + tekst za COLIEE zadatak 3 |
| JURIX 2024 urednici | https://ebooks.iospress.nl/volume/legal-knowledge-and-information-systems-jurix-2024-the-thirty-seventh-annual-conference-brno-czech-republic-11-13-december-2024 | Savelka, Harasta, Novotná, Míšek; FAIA 395, 2024 |
| JURIX 2025 urednici | Crossref 10.3233/FAIA416; https://ebooks.iospress.nl/doi/10.3233/FAIA251618 (FAIA 416) | Markovich, Di Caro, Rapp, Schifanella; FAIA 416, 2025 |
| JURIX 2026 urednici | https://ebooks.iospress.nl/volume/legal-knowledge-and-information-systems-jurix-2026-the-thirty-ninth-annual-conference-toulouse-france-8-10-december-2026 | Westermann, Mailly; FAIA 436, 2026 |

### Druga A5 runda (18. 12. 2026)

Kandidati iz Crossref pretrage (`filter=issn:1572-8382`, od 2024) i OpenAlex pretrage po izvoru (ICAIL `S4306419144`, FAIA `S4210201731`, 2023–2026). Metapodaci iz Crossref-a (`api.crossref.org/works/<DOI>`), strane JURIX radova iz `citation_firstpage`/`citation_lastpage` na ebooks.iospress.nl; sažeci iz OpenAlex-a, a gde ih tamo nema sa Springer stranice (WebFetch) ili arXiv-a.

| Ključ | Provereno na | Potvrđeno (iz sažetka) |
| --- | --- | --- |
| `mori2025` (ispravka) | Crossref 10.1145/3769126.3769205, OpenAlex (sažetak) | Bio je citiran kao arXiv:2506.12895; recenzirana verzija je ICAIL 2025, str. 114–128. Pretraga pasusa iz presuda CJEU; BM25 jak osnovni model, fino podešen gusti model ga pretiče |
| `sovrano2025discolqa` | Crossref, OpenAlex (sažetak) | AI&Law 33(2):323–359, 2025 (online 10. 1. 2024); zero-shot QA nad propisima EU; pretraga samo nad elementarnim jedinicama diskursa (EDU) daje najbolje F1, NDCG i MRR; skup Q4EU |
| `vandijck2026annotation` | Crossref, OpenAlex (sažetak) | AI&Law 34(1):191–226, 2026 (online 12. 11. 2024); anotacija odredbi EU propisa (Definitions, References, IF-THEN, Exceptions, Scope, Hierarchy, Deontic Clauses, uloge); slaganje zavisi od zadatka i načina merenja i raste posle revizije |
| `sheik2025sbd` | Crossref; Springer stranica (WebFetch) | AI&Law 33(2):519–549, 2025 (online 14. 3. 2024); detekcija granica rečenica u engleskim pravnim tekstovima, hibrid CNN + CRF, bolji od CRF osnove i otvorenih biblioteka |
| `khoja2026contractcheck` | Crossref, OpenAlex (sažetak) | AI&Law 34(3):881–922, 2026 (online 13. 5. 2025); ContractCheck: preduslovi klauzula ugovora o kupoprodaji udela kodirani u FOL, SMT solver nalazi sukobljene klauzule |
| `colombo2025legissearch` | Crossref, OpenAlex (sažetak) | AI&Law, online 6. 10. 2025, bez volumena; relevantna pravila mogu biti skrivena u članovima do kojih se stiže preko citata i upućivanja; property graph italijanskih zakona + LLM + embeddinzi |
| `olsen2026pincite` | Crossref; Springer stranica (WebFetch) | AI&Law, online 7. 1. 2026, bez volumena; preporuka na nivou pasusa (pincite) umesto celih presuda, sudska praksa CJEU, model na embeddinzima |
| `bakker2025semantic` | Crossref, OpenAlex (sažetak) | AI&Law, online 24. 3. 2025, bez volumena; 2.335 rečenica sa pravnim semantičkim ulogama (Flint); fino podešeni domenski modeli bolji od promptovanih LLM-ova |
| `benchcapon1992isomorphism` | Crossref; Springer stranica (WebFetch) | AI&Law 1(1):65–86, 1992; izomorfizam: jasno preslikavanje između baze znanja i izvornih pravnih tekstova |
| `prakken2015lawlogic` | Crossref (metapodaci); preprint sa stranice autora https://webspace.science.uu.nl/~prakk101/pubs/ReviewLogicAndLawRevised.pdf (sažetak i odeljak „Exceptions and hierarchies“, deo o teretu dokazivanja) | Artificial Intelligence 227:214–245, 2015; odvajanje opštih pravila i izuzetaka kao često strukturno obeležje propisa i prvi razlog za nemonotonu logiku u AI&Law; izuzetak kao uslov „unless exception“ ili kao prioritet; teret dokazivanja za izuzetke se razlikuje |
| `sergot1986bna` | Crossref (sa kratkim sažetkom); navedeno i u Prakken i Sartor 2015 | CACM 29(5):370–386, 1986; formalizacija British Nationality Act kao logičkog programa |
| `governatori2005ruleml` | Crossref (sa sažetkom) | IJCIS 14(2–3):181–216, 2005; praćenje izvršenja ugovora traži logički opis deontičkih i defeasible aspekata pravnog jezika; proširenje RuleML-a |
| `sisodiya2023paragraph` | Crossref, OpenAlex (sažetak) | ICAIL 2023, str. 452–456; informacija na nivou pasusa bolje razlikuje presude od osnove na nivou dokumenta (indijski Vrhovni sud) |
| `brugger2023multilegalsbd` | Crossref (naslov + podnaslov), OpenAlex (sažetak) | ICAIL 2023, str. 42–51; MultiLegalSBD, 130.000 rečenica na 6 jezika; postojeći SBD modeli slabi na pravnim podacima |
| `servantez2023olg` | Crossref, OpenAlex (sažetak) | ICAIL 2023, str. 267–276; Obligation Logic Graph: obaveze i zavisnosti među njima iz odredbi ugovora; skup Contract-OLG (1.876 odredbi) |
| `panarelli2025unfair` | Crossref, OpenAlex (sažetak) | ICAIL 2025, str. 139–149; promptovani LLM-ovi prema fino podešenim BERT modelima za nepravične klauzule u uslovima korišćenja |
| `mumford2025goldilocks` | Crossref, OpenAlex (sažetak) | ICAIL 2025, str. 434–438; za izdvajanje konteksta citata u presudama ESLJP postoji „Goldilocks“ prozor na nivou pasusa |
| `garneau2024pincites` | Crossref, OpenAlex (sažetak); ebooks.iospress.nl (strane) | JURIX 2024, FAIA 395, str. 282–287; pretraga citiranih pasusa CJEU, mreža citata na nivou predmeta + tekst na nivou pasusa |
| `ecobichon2025exceptions` | Crossref, OpenAlex (sažetak); ebooks.iospress.nl (strane) | JURIX 2025, FAIA 416, str. 392–394; prioritizovana default logika za pravna pravila i izuzetke, alat za praktičare |
| `zilli2025definitions` | Crossref, OpenAlex (sažetak); ebooks.iospress.nl (strane) | JURIX 2025, FAIA 416, str. 251–262; pronalaženje i generisanje zakonskih definicija (EU, Italija), RAG uz hijerarhiju izvora |
| `dequeiroz2026graph` | Crossref, OpenAlex (sažetak); ebooks.iospress.nl (strane) | JURIX 2026, FAIA 436, str. 157–168; razdvaja doprinos grafa pretrazi i generisanju; graf podiže Hits@10 dokaza, ne i kvalitet odgovora jakog generatora (korekcija za višestruka poređenja) |
| `vishnuprabha2026semantic` | Crossref, OpenAlex (sažetak); ebooks.iospress.nl (strane i imena autora) | JURIX 2026, FAIA 436, str. 722–733; prednost BM25 nad fino podešenim bi-enkoderom zavisi od leksičkog preklopa i veličine skupa kandidata; hibrid jednak ili bolji; upareni testovi |
| `mohanty2026dlkg` | Crossref, OpenAlex (sažetak); ebooks.iospress.nl (strane) | JURIX 2026, FAIA 436, str. 494–506; sloj tipizovanih upućivanja između propisa u grafu znanja ne daje merljiv dobitak na nemačkoj pretrazi propisa, sloj citata iz presuda daje |

## Licence skupova podataka (19. 12. 2026)

Za A8 (`journal/sections/limitations.tex`, „Data and people“) i izjavu o dostupnosti podataka (`journal/sections/declarations.tex`). Svi skupovi su već citirani u `refs.bib` (`cuad`, `contractnli`, `maud`, `privacyqa`, `legalbenchrag`).

| Skup | Licenca | Izvor | Napomena |
| --- | --- | --- | --- |
| CUAD v1 | CC BY 4.0 | https://www.atticusprojectai.org/cuad (oznaka „CC BY 4.0“); Zenodo API https://zenodo.org/api/records/4595826 (`license: cc-by-4.0`, DOI 10.5281/zenodo.4595826); HF `theatticusproject/cuad` (`cc-by-4.0`) | GitHub repo `The-Atticus-Project/cuad` nema LICENSE fajl; stranica Atticusa dodaje da upotreba podleže njihovoj politici privatnosti i odricanju odgovornosti |
| MAUD | CC BY 4.0 | https://www.atticusprojectai.org/maud (oznaka „CC BY 4.0“); HF `theatticusproject/maud` (`cc-by-4.0`) | GitHub repo `The-Atticus-Project/maud` nema LICENSE fajl |
| ContractNLI | CC BY 4.0 | lokalni zip `implementacija/data/raw/contractnli/contract-nli.zip`: `LICENSE` (pun tekst CC BY 4.0), `README.md` („Our dataset is released under CC BY 4.0“), `TERMS` (uslovi Hitachi America, Ltd., koji upućuju na CC BY 4.0); GitHub API `stanfordnlp/contract-nli` → `CC-BY-4.0`; https://stanfordnlp.github.io/contract-nli/ | — |
| PrivacyQA | MIT (repozitorijum) | GitHub API `AbhilashaRavichander/PrivacyQA_EMNLP` → `MIT`, fajl `LICENSE` | `LICENSE` je doslovna kopija MIT licence AngularJS-a („Copyright (c) 2010-2019 Google, Inc.“); README ne pominje licencu podataka. Politike privatnosti su tekstovi trećih lica. U radu piše „the PrivacyQA repository … under the MIT licence“, ne tvrdi se više |
| LegalBench-RAG | MIT (kod); podaci bez navedene licence | GitHub API `ZeroEntropy-AI/legalbenchrag` → `MIT`, fajl `LICENSE`; README: „Please ensure you agree to the usage policies of ContractNLI, CUAD, MAUD, and PrivacyQA, before running this script.“ | Zip sa Dropbox-a (corpus, benchmarks) nema fajl sa licencom; dokumenti su kopije iz četiri izvora |

Zaključak za O13: CC BY 4.0 i MIT dozvoljavaju redistribuciju uz navođenje autora i licence. Pošto LegalBench-RAG fajlovi nemaju svoju licencu, javni repozitorijum daje samo imena dokumenata, offsete, anotacije i izvedene rezultate, bez kopija dokumenata (tako piše i u radu).

## DOI (19. 12. 2026)

Časopis traži DOI kao pun link gde postoji. Od 95 unosa u `journal/refs.bib` DOI je imalo 61; dodato je 24, pa ga sada ima 85. Ostala polja nisu menjana. Za svaki dodat DOI provereni su naslov, svi autori i godina u metapodacima registra: arXiv DOI-ji (10.48550) u DataCite API-ju (`https://api.datacite.org/dois/10.48550/arxiv.<id>`), ostali u Crossref-u (`https://api.crossref.org/works/<DOI>`). arXiv DOI je dodat samo unosima koji su citirani kao arXiv preprint (`@misc` sa `eprint` ili „arXiv:…“).

| Ključ | DOI | Izvor |
| --- | --- | --- |
| `densex` | 10.18653/v1/2024.emnlp-main.845 | Crossref: EMNLP 2024, str. 15159–15177, 8 autora kao u unosu |
| `lumberchunker` | 10.18653/v1/2024.findings-emnlp.377 | Crossref: Findings of EMNLP 2024, str. 6473–6486, 6 autora |
| `reuter2025` | 10.18653/v1/2025.nllp-1.3 | Crossref: Proceedings of the Natural Legal Language Processing Workshop 2025, str. 17–30, 8 autora; unos navodi NLLP 2025, pa je uzet DOI objavljene verzije, ne arXiv |
| `weller2025rank1` | 10.52202/087201-0217 | Crossref: Second Annual Conference on Language Modeling (COLM 2025), str. 5696–5713, 6 autora |
| `legalbenchrag` | 10.48550/arXiv.2408.10343 | DataCite (arXiv) |
| `althammer2021` | 10.48550/arXiv.2108.03937 | DataCite (arXiv) |
| `qu2024` | 10.48550/arXiv.2410.13070 | DataCite (arXiv) |
| `monobert` | 10.48550/arXiv.1901.04085 | DataCite (arXiv) |
| `strucchunk` | 10.48550/arXiv.2610.26313 | DataCite (arXiv) |
| `prior2026` | 10.48550/arXiv.2605.19806 | DataCite (arXiv) |
| `nitibench` | 10.48550/arXiv.2502.10868 | DataCite (arXiv) |
| `jimeno2024` | 10.48550/arXiv.2402.05131 | DataCite (arXiv) |
| `li2026legaldc` | 10.48550/arXiv.2603.11772 | DataCite (arXiv) |
| `rampisela2026legalpincite` | 10.48550/arXiv.2608.03756 | DataCite (arXiv) |
| `keisha2025allforlaw` | 10.48550/arXiv.2508.13107 | DataCite (arXiv) |
| `li2025lexrag` | 10.48550/arXiv.2502.20640 | DataCite (arXiv) |
| `stammbach2026public` | 10.48550/arXiv.2601.14348 | DataCite (arXiv) |
| `merola2025reconstructing` | 10.48550/arXiv.2504.19754 | DataCite (arXiv) |
| `gunther2024late` | 10.48550/arXiv.2409.04701 | DataCite (arXiv) |
| `butler2025mleb` | 10.48550/arXiv.2510.19365 | DataCite (arXiv) |
| `zhang2025qwen3` | 10.48550/arXiv.2506.05176 | DataCite (arXiv) |
| `e5` | 10.48550/arXiv.2212.03533 | DataCite (arXiv) |
| `gte` | 10.48550/arXiv.2308.03281 | DataCite (arXiv) |
| `henderson2017` | 10.48550/arXiv.1705.00652 | DataCite (arXiv) |

**Bez DOI-ja (10 unosa):**

- `cuad`, `beir` (NeurIPS Datasets and Benchmarks 2021), `mpnet`, `minilm`, `rag` (NeurIPS 2020) i `raptor` (ICLR 2024): ovi zbornici nemaju DOI; Crossref pretraga po naslovu ne nalazi nijedan zapis.
- `holm` (Scandinavian Journal of Statistics 6(2), 1979): JSTOR 4615733 nema DOI; Crossref nema nijedan rad tog časopisa iz 1979 (filter ISSN 0303-6898).
- `msmarco` (CEUR Workshop Proceedings 1773): CEUR ne dodeljuje DOI.
- `langchain` (softver) i `rankbm25` (softver, verzija 0.2.2): nemaju DOI. Zenodo DOI 10.5281/zenodo.4520057 važi za verziju 0.2.1 i već je u napomeni unosa, pa nije dodat kao `doi`, da ne bi označio drugu verziju.

**Za odluku (polja nisu menjana):**

- `li2025lexrag` je citiran kao arXiv preprint uz napomenu „reported as SIGIR 2025, proceedings entry not verified“. Crossref sada potvrđuje objavljenu verziju: SIGIR 2025, str. 3606–3615, DOI 10.1145/3726302.3730340, istih 10 autora. Unos se može prebaciti na `@inproceedings` sa tim DOI-jem.
- `qu2024` (arXiv 2410.13070) ima objavljenu verziju u Findings of NAACL 2025, DOI 10.18653/v1/2025.findings-naacl.114 (Crossref, isti autori); po napomeni iznad nije citiran (zamenjen sa `qu2025semantic`).
- `weller2025rank1` u polju `url` i `note` i dalje upućuje na arXiv; uz COLM DOI to je suvišno, ali nije menjano.

## Nije provereno ili nije uključeno

- Volumen i strane za `li2026berttsr`, `alshehri2026ukstatute` i `li2026legalmalr` još ne postoje (online first); dopuniti pre slanja.
- Governatori i dr. 2018 (AI&Law 26:377–409, pametni ugovori) je pročitan, ali nije uključen: sažetak je o jezicima za pametne ugovore, a ne o pravilu i izuzetku.
- COLIEE pregledi u The Review of Socionetwork Strategies (2021, 2023, 2025) postoje (Crossref), ali su citirani ICAIL pregledi.
- Volumen i strane za `colombo2025legissearch`, `olsen2026pincite` i `bakker2025semantic` još ne postoje (online first); dopuniti pre slanja.
- Pročitani, ali neuključeni (druga runda): Thenmozhi i dr. 2025 (graf znanja, indijsko pravo), Mentzingen i dr. 2025 (presedani, ADA embeddinzi), Do i dr. 2025 (R2GQA, vijetnamski propisi), Dal Pont i dr. ICAIL 2025 (obaveze u GDPR/DSA/AI Act), Libal i dr. ICAIL 2025 (anotacije za tumačenje zakona), Darji i dr. ICAIL 2023 (nemačka upućivanja), Nguyen i Satoh JURIX 2024 (ConsRAG), de Martim JURIX 2025/2026 (SAT-Graph RAG, Probability Isolation), Gordon, Prakken i Walton 2007 (Carneades; sažetak nije bio dostupan, ScienceDirect 403).

- `li2025lexrag` prebačen 19. 12. 2026 sa preprinta na SIGIR 2025 (str. 3606–3615, DOI 10.1145/3726302.3730340), po Crossref-u; isti autori i naslov.
