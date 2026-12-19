# O12: Novi srodni radovi (2025–2026)

Pretraga je urađena 18. 12. 2026. Svaki rad je proveren na stranici arXiv-a, ACL Anthology-ja ili izdavača: naslov, autori, godina i mesto objavljivanja. BibTeX je u [o12_refs.bib](o12_refs.bib); unosi iz ACL Anthology-ja su preuzeti iz njihovog `.bib` fajla. Radovi bez recenzije označeni su kao **preprint**.

Oznake pokazuju koji deo našeg rada rad podržava: `chunking`, `struktura`, `reranking`, `LegalBench-RAG`, `CUAD`, `ugovori`, `pravni embedding`, `evaluacija`, `zavisnosti klauzula` (A3: definicije i unakrsne reference).

Sedam radova je već citirano u radu 2 (`icist_2/refs.bib`) pod drugim ključevima: `legalbenchrag` = `pipitone2024legalbenchrag`, `reuter2025` = `reuter2025towards`, `strucchunk` = `singh2026strucchunk`, `prior2026` = `prior2026chunking`, `nitibench` = `akarajaradwong2025nitibench`, `qu2024` = `qu2025semantic`, `mori2025` = `mori2025assessing`. Za časopis treba `qu2024` zameniti verzijom iz Findings of NAACL 2025.

## 1. Pet obaveznih radova iz plana

**Legal-DC** (`li2026legaldc`). Yaocong Li, Qiang Lan, Leihan Zhang, Le Zhang. *Legal-DC: Benchmarking Retrieval-Augmented Generation for Legal Documents.* arXiv:2603.11772, 2026, **preprint**. https://arxiv.org/abs/2603.11772
- Šta radi: kineski pravni benchmark (480 dokumenata, 2.475 parova pitanje–odgovor vezanih za klauzule) i sistem LegRAG, koji deli dokumente po granicama klauzula i proverava odgovor dvostrukom samorefleksijom.
- Razlika: oni mere ceo RAG sa LLM-om na kineskim propisima; mi izolujemo pretragu na nivou karaktera na engleskim ugovorima i merimo koliko granice klauzula menjaju jedinstvenu pokrivenost dokaza i ulaz rerankera, sa uparenom statistikom po dokumentu.
- Oznake: `chunking`, `struktura`, `evaluacija`.

**LegalPincite** (`rampisela2026legalpincite`). Theresia Veronika Rampisela, Henrik Palmer Olsen, Giovanni Colavizza. *LegalPincite: Multi-level Legal Information Retrieval Dataset.* NLLP 2026 (EMNLP 2026), prihvaćen; arXiv:2608.03756. https://arxiv.org/abs/2608.03756
- Šta radi: skup iz presuda Suda pravde EU sa citatima na nivou predmeta i pasusa, maskiranim upitima i korpusom svih pasusa, da evaluacija ne bi bila veštački laka.
- Razlika: oni definišu relevantnost na nivou pasusa u sudskoj praksi; mi gold spanove imamo na nivou karaktera, pa merimo i koliko pasus sečenje menja rezultat, što skup sa fiksnim pasusima ne može da pokaže.
- Oznake: `evaluacija`, `pravna pretraga`.

**NORA 2026, zavisnosti klauzula u ugovorima** (`biswas2026multiview`). Momojit Biswas, Preethu Rose Anish. *Multi-View Contract Graph: A Knowledge Graph-Based Retrieval Framework for Contract Information Extraction.* Proc. 3rd Workshop on KNOwledge GRaphs & Agentic Systems Interplay (NORA 2026), ACL, str. 53–62. https://aclanthology.org/2026.nora-1.5/
- Šta radi: graf jednog ugovora povezuje klauzule semantičkim, entitetskim, ključno-rečnim i strukturnim vezama, pa obilaskom grafa dodaje prateće klauzule koje direktno poklapanje promaši; na CUAD-u (15 kategorija, 5 otvorenih LLM-ova) najbolji F1 je 0,460, oko 10% bolje od BM25-RAG.
- Razlika: oni mere krajnju ekstrakciju posle LLM-a; mi proširenje definicijama i unakrsnim referencama (A3) merimo kao promenu jedinstvene pokrivenosti gold karaktera pod istim budžetom, bez grafa i bez LLM-a u pretrazi.
- Oznake: `zavisnosti klauzula`, `CUAD`, `ugovori`.
- Napomena: plan kaže „rad o zavisnostima klauzula u RAG-u za ugovore (NORA 2026)“. U zborniku NORA 2026 (11 radova) ovo je jedini rad o ugovorima i vezama među klauzulama, pa je identifikacija naša; naslov ne sadrži reč „dependencies“. **Tim je potvrdio 19. 12. 2026 da je to traženi rad.**

**PAKTON** (`raptopoulos2025pakton`). Petros Raptopoulos, Giorgos Filandrianos, Maria Lymperaiou, Giorgos Stamou. *PAKTON: A Multi-Agent Framework for Question Answering in Long Legal Agreements.* EMNLP 2025, str. 7948–7984. https://aclanthology.org/2025.emnlp-main.403/ (arXiv:2506.00608)
- Šta radi: otvoren višeagentski sistem za pitanja nad dugim ugovorima, sa višestepenom RAG komponentom i izveštajem sa citatima.
- Razlika: oni grade ceo sistem i porede ga kao celinu; mi rastavljamo pretragu na splitter, retriever i reranker i merimo doprinos svakog dela na istim gold spanovima, uz testove po dokumentu.
- Oznake: `ugovori`, `reranking`, `LegalBench-RAG` (vidi nesigurno).

**Adaptivni RAG nad LegalBench-RAG korpusom** (`keisha2025allforlaw`). Figarri Keisha, Prince Singh, Pallavi, Dion Fernandes, Aravindh Manivannan, Ilham Wicaksono, Faisal Ahmad, Wiem Ben Rim. *All for Law and Law for All: Adaptive RAG Pipeline for Legal Research.* arXiv:2508.13107, 2025, **preprint** (poslat na NLLP 2025, ali nije u zborniku). https://arxiv.org/abs/2508.13107
- Šta radi: ceo RAG nad LegalBench-RAG korpusom sa prevodiocem upita koji odvaja referencu na dokument od pitanja, otvorenim embeddinzima (SBERT, GTE) i evaluacijom odgovora (RAGAS, BERTScore, ROUGE); navode da je Cohere reranker u originalnom LegalBench-RAG-u smanjio uspeh pretrage.
- Razlika: oni procenjuju kvalitet odgovora, a pretragu podešavaju za ceo sistem; mi merimo samo pretragu, odvajamo dupli kredit (R_unique) i budžet znakova i razlažemo kada reranker pomaže a kada šteti, što je za njih otvoreno pitanje.
- Oznake: `LegalBench-RAG`, `reranking`.

## 2. Pravni RAG: benchmarci i sistemi

**LegalBench-RAG** (`pipitone2024legalbenchrag`). Nicholas Pipitone, Ghita Houir Alami. arXiv:2408.10343, 2024, **preprint**. https://arxiv.org/abs/2408.10343
- Šta radi: benchmark pretrage za pravni RAG sa 6.858 upita i spanovima na nivou karaktera u CUAD, ContractNLI, MAUD i PrivacyQA dokumentima; polazna tačka našeg rada (2024, ali osnova za sve ostale).
- Razlika: oni daju jednu mrežu (naive, RCTS × retrieveri) i P@k/R@k; mi dodajemo strukturne splittere, R_unique, budžet, candidate recall i statistiku po dokumentu.
- Oznake: `LegalBench-RAG`, `evaluacija`.

**Summary-Augmented Chunking** (`reuter2025towards`). Markus Reuter i dr. *Towards Reliable Retrieval in RAG Systems for Large Legal Datasets.* NLLP 2025, str. 17–30. https://aclanthology.org/2025.nllp-1.3/
- Šta radi: imenuje grešku „Document-Level Retrieval Mismatch“ (pasus iz pogrešnog, strukturno sličnog dokumenta) i smanjuje je dodavanjem sažetka dokumenta svakom pasusu, na LegalBench-RAG-u.
- Razlika: isti problem vidimo kod samostalnog CUAD-a (41 tekst pitanja na 510 ugovora), ali ga rešavamo dizajnom evaluacije (`corpus` i `document` runovi), a strukturu koristimo unutar dokumenta, ne između dokumenata.
- Oznake: `LegalBench-RAG`, `chunking`, `evaluacija`.

**Bar Exam QA i Housing Statute QA** (`zheng2025reasoning`). Lucia Zheng i dr. *A Reasoning-Focused Legal Retrieval Benchmark.* CS&Law 2025, ACM, doi:10.1145/3709025.3712219. https://arxiv.org/abs/2505.03970
- Šta radi: dva benchmarka pravne pretrage gde upit i dokument malo dele reči, pa BM25 i gusti retrieveri podbacuju; proširenje upita pravnim zaključivanjem pomaže.
- Razlika: oni rade sa sudskom praksom i propisima i relevantnošću na nivou pasusa; mi sa ugovorima, gde je leksičko poklapanje jače, i pitamo koliko granice pasusa, a ne zaključivanje, ograničavaju pretragu.
- Oznake: `pravna pretraga`, `evaluacija`.

**CLERC** (`hou2025clerc`). Abe Bohan Hou i dr. Findings of NAACL 2025, str. 7913–7928. https://aclanthology.org/2025.findings-naacl.441/
- Šta radi: skup za pretragu američke sudske prakse i generisanje pravne analize; zero-shot retrieveri dostižu tek 48,3% recall@1000.
- Razlika: pretraga predmeta po citatu nasuprot našoj pretrazi spanova unutar ugovora; koristimo ga kao primer da je pravna pretraga teška i van ugovora.
- Oznake: `pravna pretraga`.

**LexRAG** (`li2025lexrag`). Haitao Li i dr. arXiv:2502.20640, 2025, **preprint** (navodi se kao SIGIR 2025, vidi nesigurno). https://arxiv.org/abs/2502.20640
- Šta radi: benchmark RAG-a u višekružnom pravnom savetovanju (1.013 dijaloga, 17.228 članova zakona) i alat LexiT.
- Razlika: konverzacijska pretraga članova kineskih zakona; mi pretražujemo spanove u ugovorima jednim upitom.
- Oznake: `pravna pretraga`.

**Pretraga za javne branioce** (`stammbach2026public`). Dominik Stammbach i dr. *Legal Retrieval for Public Defenders.* TMLR (prihvaćen, „forthcoming“); arXiv:2601.14348. https://arxiv.org/abs/2601.14348
- Šta radi: alat NJ BriefBank i skup za pretragu podnesaka; postojeći pravni benchmarci se slabo prenose na praksu, a pravno znanje u upitu i sintetički primeri pomažu.
- Razlika: dokazuje da benchmarci ne predviđaju upotrebljivost; to podržava našu ocenu upotrebljivosti od strane pravnika (korelacija ocene sa R_unique).
- Oznake: `evaluacija`, `pravni embedding`.

**ObliQA-MP i learning-to-rank** (`gokhan2025grounded`). Tuba Gokhan, Ted Briscoe. *Grounded Answers from Multi-Passage Regulations: Learning-to-Rank for Regulatory RAG.* NLLP 2025, str. 135–146. https://aclanthology.org/2025.nllp-1.10/
- Šta radi: QA nad propisima gde odgovor traži više pasusa; reranker sa leksičkim, semantičkim i grafovskim obeležjima nadmašuje guste, hibridne i fuzione osnove.
- Razlika: oni treniraju reranker na propisima; mi merimo opšti cross-encoder i pravno prilagođeni reranker (O7) i razlažemo da li gubitak dolazi od kandidata ili od redosleda.
- Oznake: `reranking`.

## 3. Ugovori: pretraga i analiza klauzula

**ACORD** (`wang2025acord`). Steven H. Wang i dr. ACL 2025 (Long Papers), str. 24739–24762. https://aclanthology.org/2025.acl-long.1206/
- Šta radi: ekspertski benchmark pretrage klauzula za sastavljanje ugovora (114 upita, više od 126.000 parova sa ocenom 1–5); bi-encoder sa LLM rerankerima je najbolji, ali daleko od potreba pravnika.
- Razlika: oni pretražuju gotove klauzule kao jedinice; mi gold spanove imamo na nivou karaktera unutar dugih ugovora, pa sečenje na pasuse postaje deo problema.
- Oznake: `ugovori`, `reranking`.

**ContractEval** (`liu2025contracteval`). Shuang Liu i dr. NLLP 2025. https://aclanthology.org/2025.nllp-1.19/
- Šta radi: na CUAD-u poredi 4 zatvorena i 15 otvorenih LLM-ova u prepoznavanju rizika na nivou klauzule; otvoreni modeli zaostaju.
- Razlika: oni ocenjuju LLM nad datom klauzulom; mi merimo da li pretraga uopšte donese klauzulu, što je uslov za njihov zadatak.
- Oznake: `CUAD`, `ugovori`.

## 4. Chunking i segmentacija za RAG

**StrucChunk** (`singh2026strucchunk`). Surya Deep Singh, Ashutosh Tripathi, Gaurav Deep Singh. arXiv:2610.26313, 2026, **preprint**. https://arxiv.org/abs/2610.26313
- Šta radi: dokument tretira kao DAG odredbi, čuva granice klauzula, razrešava unakrsne reference pre embeddinga i spaja BM25 i BGE-M3 RRF-om; na LegalBench-RAG-u navodi Char-Recall@8 od 48,18% prema 23,59% za najbolju osnovu.
- Razlika: najbliži rad našim varijantama A/B/C i A3, ali meri recall bez kontrole duplikata i budžeta i bez testova; mi pitamo da li dobit ostaje pri istom broju znakova i posle uklanjanja duplog kredita, i za koje retrievere.
- Oznake: `chunking`, `struktura`, `LegalBench-RAG`, `zavisnosti klauzula`.

**Chunking nemačkog zakonika** (`prior2026chunking`). Max Prior, Natalia Milanova, Andreas Schultz. ASAIL 2026 (uz ICAIL 2026), prihvaćen; arXiv:2605.19806. https://arxiv.org/abs/2605.19806
- Šta radi: na Građanskom zakoniku Nemačke poredi chunking po paragrafima i stavovima, rečenicama, fiksnim prozorima, semantičkom grupisanju, RAPTOR-u i kontekstualnom chunkingu; pasusi koji prate strukturu zakona daju najveći recall.
- Razlika: propisi sa čistom strukturom nasuprot ugovorima sa spljoštenim tekstom, gde parser mora da pogađa granice (O8.3); mi merimo i pokrivenost pri budžetu i efekat na reranker.
- Oznake: `chunking`, `struktura`.

**NitiBench** (`akarajaradwong2025nitibench`). Pawitsapak Akarajaradwong i dr. arXiv:2502.10868, 2025, **preprint**. https://arxiv.org/abs/2502.10868
- Šta radi: tajlandski pravni QA benchmark; chunking po odeljcima pomaže, retrieveri podbacuju na složenim upitima, a dugi kontekst zaostaje za RAG-om.
- Razlika: chunking po odeljcima je kod njih jedan od faktora celog sistema; mi ga izolujemo i merimo kroz fragmentaciju gold spanova i R_unique.
- Oznake: `chunking`, `struktura`.

**Semantički chunking** (`qu2025semantic`). Renyi Qu, Ruixuan Tu, Forrest Sheng Bao. Findings of NAACL 2025, str. 2155–2177. https://aclanthology.org/2025.findings-naacl.114/
- Šta radi: semantički chunking (po prelomima i grupisanju) ne donosi doslednu dobit nad fiksnim prozorima koja bi opravdala cenu.
- Razlika: oni koriste opšte skupove; mi umesto semantike koristimo eksplicitnu pravnu strukturu, koja je jeftina i proverljiva.
- Oznake: `chunking`.

**Late chunking i kontekstualna pretraga** (`merola2025reconstructing`). Carlo Merola, Jaspinder Singh. *Reconstructing Context: Evaluating Advanced Chunking Strategies for Retrieval-Augmented Generation.* Second Workshop on Knowledge-Enhanced IR, ECIR 2025; arXiv:2504.19754. https://arxiv.org/abs/2504.19754
- Šta radi: poredi late chunking i kontekstualnu pretragu; druga bolje čuva smisao, ali je skuplja.
- Razlika: kontekst oni dodaju modelom; mi ga dodajemo strukturom (roditeljski odeljak u C, definicije u A3) i plaćamo ga budžetom znakova, što merimo.
- Oznake: `chunking`.

**Late chunking** (`gunther2024late`). Michael Günther, Isabelle Mohr, Daniel James Williams, Bo Wang, Han Xiao. arXiv:2409.04701, 2024 (v3 2025), **preprint**. https://arxiv.org/abs/2409.04701
- Šta radi: embedding modelom dugog konteksta kodira ceo dokument, pa tek onda deli i usrednjava po pasusima.
- Razlika: metoda zavisi od modela dugog konteksta, a naši retrieveri (MPNet, LEGAL-BERT) imaju 512 tokena; navodimo je kao alternativu varijanti C. Rad je iz 2024, ali je osnovna referenca za late chunking.
- Oznake: `chunking`.

**HiChunk** (`lu2026hichunk`). Wensheng Lu, Keyu Chen, Zhifeng Shen, Ruizhi Qiao, Xing Sun. ACL 2026 (Long Papers), str. 29738–29753. https://aclanthology.org/2026.acl-long.1372/
- Šta radi: benchmark HiCBench sa ručno označenim hijerarhijskim granicama i metoda koja LLM-om gradi hijerarhiju dokumenta, uz Auto-Merge pretragu (spajanje dece u roditelja).
- Razlika: Auto-Merge je srodan našoj varijanti C, ali granice kod nas daje pravilima vođen parser, a ne LLM, i proveravamo ih ručno (O8.3).
- Oznake: `chunking`, `struktura`.

## 5. Pravni embeddinzi i reranking

**MLEB** (`butler2025mleb`). Umar Butler, Abdur-Rahman Butler, Adrian Lucas Malec. *The Massive Legal Embedding Benchmark (MLEB).* arXiv:2510.19365, 2025, **preprint**. https://arxiv.org/abs/2510.19365
- Šta radi: deset ekspertski označenih pravnih skupova iz više jurisdikcija za evaluaciju embedding modela (pretraga, klasifikacija, QA).
- Razlika: rangira modele po opštim pravnim zadacima; naš 2×2 (O9) razdvaja uticaj pravnog predtreninga i treninga za sličnost na istom zadatku.
- Oznake: `pravni embedding`.

**Leksički nasuprot semantičkim modelima** (`mori2025assessing`). Larissa Mori, Carlos Sousa de Oliveira, Yuehwern Yih, Mario Ventresca. arXiv:2506.12895, 2025, **preprint**. https://arxiv.org/abs/2506.12895
- Šta radi: na pasusima Suda pravde EU pokazuje da je BM25 jednak gustim modelima kod ponavljanog jezika i bolji kada je ponavljanja manje.
- Razlika: podržava naš nalaz da BM25 na ugovorima nije slab; mi to proveravamo po splitteru i sa rerankom.
- Oznake: `pravni embedding`, `retrieveri`.

**Qwen3 Embedding i Reranker** (`zhang2025qwen3`). Yanzhao Zhang i dr. arXiv:2506.05176, 2025, **tehnički izveštaj**. https://arxiv.org/abs/2506.05176
- Šta radi: serija embedding i reranker modela na Qwen3 LLM-ovima, trenirana višestepeno i sa sintetičkim podacima.
- Razlika: kandidat za lokalni LLM reranker u poređenju rerankera (O7); mi ne predlažemo nov model, već merimo kada reranker menja pokrivenost dokaza.
- Oznake: `reranking`, `pravni embedding`.

**Rank1** (`weller2025rank1`). Orion Weller, Kathryn Ricci, Eugene Yang, Andrew Yates, Dawn Lawrie, Benjamin Van Durme. COLM 2025; arXiv:2502.18418. https://arxiv.org/abs/2502.18418
- Šta radi: reranker koji koristi zaključivanje u vreme upita, destilovan iz tragova velikih modela zaključivanja.
- Razlika: LLM rerankeri skupo preuređuju isti top-n; naše razlaganje promašaja kandidata i redosleda pokazuje gornju granicu koju svaki reranker ima zbog prvog stepena.
- Oznake: `reranking`.

## 6. Šta ovi radovi ne pokrivaju (za pozicioniranje)

- Nijedan od pronađenih radova ne kontroliše dupli kredit preklopljenih pasusa niti poredi pri istom budžetu znakova; StrucChunk i LegalBench-RAG prijavljuju recall na nivou znakova bez toga.
- Nijedan ne razlaže efekat rerankera na dobijene i izgubljene dokaze, niti ga vezuje za granice pasusa.
- Testovi značajnosti po dokumentu se ne koriste; rezultati su tačkaste ocene.

## 7. Nije pronađeno / nesigurno

- ~~Zavisnosti klauzula, NORA 2026~~: rešeno 19. 12. 2026, tim je potvrdio `biswas2026multiview`.
- ~~PAKTON i LegalBench-RAG~~: rešeno 19. 12. 2026, tim je u PDF-u rada potvrdio da ima rezultate na LegalBench-RAG-u; sme se citirati i kao rad koji koristi isti skup.
- **LexRAG:** sekundarni izvori ga navode kao SIGIR 2025, ali stranicu u ACM DL i DOI nisam našao; citiran je kao arXiv preprint.
- **Keisha i dr. (2508.13107):** na arXiv-u piše „submitted to NLLP 2025“, ali rada nema u zborniku NLLP 2025; citiran je kao preprint.
- **ACORD:** arXiv kaže „ACL 2025 Findings“, a ACL Anthology ga vodi u glavnom zborniku (Long Papers, 2025.acl-long.1206); korišćen je podatak iz Anthology-ja.
- **CLERC:** stranica na Anthology-ju i Scopus navode različite strane (7898–7913 i 7913–7928); `.bib` sa Anthology-ja daje 7913–7928, i to je upisano.
- **StrucChunk:** u sažetku piše 5.256 upita, a zbir po skupovima je drugačiji; brojeve iz tog rada ne prenositi bez provere PDF-a.
- **Late chunking (2409.04701)** je iz 2024. i nije recenziran; uključen jer je osnovna referenca za tu metodu.
- Rad posvećen samoj metrici pokrivenosti dokaza bez duplikata (2025–2026) nije pronađen; to je argument za naš doprinos, a ne praznina u pretrazi.

## Provera tima (19. 12. 2026)

Tim je pregledao listu: NORA 2026 je traženi rad, PAKTON ima rezultate na LegalBench-RAG-u, i nijedan rad iz 2025–2026 ne fali.
