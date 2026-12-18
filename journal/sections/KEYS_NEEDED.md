# Keys for `\res{...}` used in journal/sections/*.tex

Every result in the journal text goes through `\res{key}`, defined by the generated `journal/tables/numbers.tex` (same macro as `icist_2/tables/numbers.tex`). Until a key exists it prints as a red `??key??`. Format: key: meaning (source). LBR = LegalBench-RAG in corpus scope (`runs/paper2-corpus`); CUAD = standalone CUAD in document scope (`runs/paper2-doc-fixed`), unless noted. "Range" keys print a formatted range, e.g. `0.03--0.08`.

## Collections (data.tex)

- `n-queries-lbr`: number of LegalBench-RAG queries (dataset_counts.csv, all).
- `n-docs-lbr`: number of LegalBench-RAG documents.
- `n-queries-cuad`: number of standalone CUAD queries (also used in results.tex).
- `n-docs-cuad`: number of standalone CUAD contracts (also used in results.tex).
- `n-docs-lbrcuad`: contracts in the CUAD part of LegalBench-RAG (all also in standalone CUAD).
- `n-docs-privacyqa`: PrivacyQA documents in LegalBench-RAG.
- Table `tab:collections` (todo in data.tex): `n-queries-<source>`, `n-docs-<source>`, `n-distractors-<source>-corpus`, `n-distractors-<source>-document` for source in contractnli, lbrcuad, maud, privacyqa, cuad (dataset_counts.csv); a generated table is preferable to keys.
- `o9-heldout-docs`: number of held-out (test) documents of the O9 split (`runs/o9-pairs.log`, `held_out`).
- `a1-kappa-pilot`: Cohen's kappa between the two pilot annotators, 50 spans (A1, `span_types kappa`).
- `a1-kappa-expert`: Cohen's kappa between the team and the legal expert, 100 spans (A1/A4).

## Methods and protocol (methods.tex)

- `o83-n-docs`: documents in the manual boundary check (O8.3).
- `o83-precision-all`, `o83-recall-all`: boundary precision and recall over all checked documents (O8.3; per source in the appendix).
- `o7-bgererank-tie-share`: share of bge-reranker-v2-m3 scores that tie after fp16 logits (O7 calibration log).
- `o7-ms-per-query-<model>`: mean time per query per model for table `tab:models` (O7 step 4); placeholder `o7-ms-per-query-*` in the todo.
- `o9-share-queries-with-positive`: share of training queries that get a positive passage under the span-coverage rule (O9 pairs).
- `o9-train-pairs`, `o9-train-distinct-questions`, `o9-train-docs`: training triplets, distinct questions and documents (`runs/o9-pairs.log`, train).
- `o9-dev-pairs`, `o9-dev-docs`: development triplets and documents (same log, dev).
- `o10-train-pairs`: cross-encoder training pairs after removing repeats (legal reranker, `configs/legal_reranker.yaml` comment / training log).
- `a3-n-terms-cuad`: defined terms extracted on standalone CUAD (`runs/a3-extraction/cuad_stats_v2.csv`).
- `a3-median-terms-per-contract`: median defined terms per CUAD contract (same file).
- `a3-ref-resolved-share`: share of cross-references resolved to a parser unit (A3 extraction).
- `a2-min-category-queries`: queries in the smallest CUAD category (`cuad_categories`).

## Results drafts (results.tex)

Reranking on CUAD, sample vs full:
- `p1sample-rerank-cuad-nneg`: number of the five retrievers whose recall fell after reranking on CUAD in the 75-query sample (`runs/paper1-repro`; same as icist_1 `samplerr-cuad-nneg`).
- `rerank-cuad-ru-k-min`, `rerank-cuad-ru-k-max`: smallest and largest pooled reranking effect on R_unique at fixed k over the five retrievers, CUAD.
- `rerank-cuad-best-nreranked`, `rerank-cuad-best-n`: depths (k and budgets) at which the best CUAD configuration is reranked, and number of depths.
- `sub-lbrcuad-bm25-rerank-diff`: reranking effect for BM25 on the CUAD part of LegalBench-RAG at B = 2500 (subsets_comparisons.csv).

Query template ablation (A2, `runs/a2-template-ablation`, B = 2500, fixed windows and A x five retrievers):
- `a2tmpl-diff-min`, `a2tmpl-diff-max`: range of R_unique(rerank, Details-only query) minus R_unique(rerank, original query) over the settings.
- `a2tmpl-nsig`, `a2tmpl-n`: settings with a significant difference, and number of settings.
- `a2tmpl-gain-with-min`, `a2tmpl-gain-with-max`: range of the reranking gain over the first stage with the original question.
- `a2tmpl-gain-without-min`, `a2tmpl-gain-without-max`: the same with the Details-only query.
- `a2tmpl-nharm-with`, `a2tmpl-nharm-without`: categories (of 41) with a negative mean reranking effect with and without the template sentence.
- `a2tmpl-mincommit-with`, `a2tmpl-mincommit-without`: mean reranking effect for Minimum Commitment with and without the sentence.
- `a2-lawyerword-first-range`, `a2-lawyerword-rerank-range`: range of the share of top-5 passages with attorney/counsel/lawyer/legal fees/arbitrat/injunct before and after reranking (`runs/a2-lawyer-word-check.log`), as percentages.

CUAD categories (A2):
- `a2-split-nsigneg`, `a2-split-n`: significant negative splitter effects (RCTS and A minus fixed windows) over all category comparisons, and their number.
- `a2-cat-*`: per-category numbers for the selected categories (placeholder; to be defined with the category table).

Expansion (A3, `runs/<id>/expansion/effects.csv`, `category_effects.csv`, B = 2500; preliminary run):
- `a3-cuad-defs-nsigpos`, `a3-cuad-defs-n`: CUAD settings where definitions raise R_unique significantly, and number of settings.
- `a3-cuad-defs-min`, `a3-cuad-defs-max`: range of that gain.
- `a3-cuad-refs-nsigneg`, `a3-cuad-refs-n`: CUAD settings where references lower R_unique significantly, and number of settings.
- `a3-preamble-min`, `a3-preamble-max`: range of the definitions effect in the four preamble categories (Agreement Date, Document Name, Parties, Effective Date).
- `a3-cuad-defs-nonpreamble-mean`: mean definitions effect without those four categories.
- `a3-cuad-defs-ncat-worse`: categories significantly worse in at least one setting.
- `a3-lbr-defs-nsigneg`, `a3-lbr-defs-n`: LBR settings where definitions lower R_unique significantly, and number of settings.

Reranker lift (O4.3, `runs/rerank-lift/`):
- `lift-legalbert-share-range`, `lift-mpnet-share-range`: range of the share of reranked recall covered only by passages of first-stage rank 11-50, LEGAL-BERT and MPNet.

Error analysis (O11, `runs/o11-error-sample.log`):
- `o11-n-demoted-lbr`, `o11-n-demoted-cuad`: relevant passages pushed out of the top 5 by reranking.
- `o11-n-missed-lbr`, `o11-n-missed-cuad`: gold spans without a character in the top 10 of any configuration.

O9 2x2: `o9-*` placeholder; keys to be defined with `src.eval.o9_tables` output (cells, contrasts, seed ranges).
