# Provera referenci za časopis (journal/refs.bib)

Provereno 18. 12. 2026. Za svaki ključ: izvor koji je otvoren i šta je potvrđeno. „Crossref“ znači `https://api.crossref.org/works/<DOI>` (ili `https://doi.org/<DOI>` sa `Accept: application/x-bibtex`); „OpenAlex“ znači `https://api.openalex.org/works/https://doi.org/<DOI>` (sažetak iz `abstract_inverted_index`). Unosi iz ACL Anthology-ja prate njihov `.bib`, a NeurIPS unosi `.bib` sa proceedings.neurips.cc. Unosi iz O12 (2025–2026) provereni su ranije, vidi [o12_srodni_radovi.md](o12_srodni_radovi.md).

Provera ključeva: svi `\cite*` ključevi iz `journal/**/*.tex` postoje u `journal/refs.bib` (75 unosa, bez duplikata; nekorišćen je samo `qu2024`, zamenjen sa `qu2025semantic`). Probni bibtex sa `sn-basic.bst` prolazi bez upozorenja.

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

## Nije provereno ili nije uključeno

- Volumen i strane za `li2026berttsr`, `alshehri2026ukstatute` i `li2026legalmalr` još ne postoje (online first); dopuniti pre slanja.
- Governatori i dr. 2018 (AI&Law 26:377–409, pametni ugovori) je pročitan, ali nije uključen: sažetak je o jezicima za pametne ugovore, a ne o pravilu i izuzetku.
- COLIEE pregledi u The Review of Socionetwork Strategies (2021, 2023, 2025) postoje (Crossref), ali su citirani ICAIL pregledi.
