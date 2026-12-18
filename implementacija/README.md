# Legal Clause Retrieval & QA

Master's thesis implementation: retrieval and QA over legal contracts, comparing
BM25, dense (generic vs. LEGAL-BERT), and hybrid retrieval architectures, with
span-level Precision@k/Recall@k evaluation on LegalBenchRAG and CUAD.

## Setup

The virtualenv lives outside this directory (`~/.venvs/legal-clause-rag`)
rather than in `.venv/` here — this project sits on a Windows-mounted drive
under WSL (`/mnt/c/...`), and installing packages there is dramatically
slower than on the native Linux filesystem.

```bash
python3 -m venv ~/.venvs/legal-clause-rag
source ~/.venvs/legal-clause-rag/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY when reaching the generation step
```

On the Linux GPU machine (RTX 5090), `scripts/run_linux.sh` does the setup
with a CUDA 12.8 build of torch, fetches both datasets, runs the tests with
a GPU check, and runs the O1 reproduction:

```bash
bash scripts/run_linux.sh setup && bash scripts/run_linux.sh data
bash scripts/run_linux.sh test && bash scripts/run_linux.sh o1
```

## Data

Datasets are not committed to the repo (`data/raw/`, `data/processed/` are
gitignored). Download instructions:

- **LegalBenchRAG**: the official data package is the Dropbox folder linked
  from `https://github.com/zeroentropy-ai/legalbenchrag` (the repo itself is
  code only). One command downloads it as a zip (~90 MB) and extracts it to
  `data/raw/legalbenchrag/corpus/<source>/...` and
  `data/raw/legalbenchrag/benchmarks/<source>.json` (sources: `cuad`,
  `contractnli`, `maud`, `privacy_qa`; 714 documents, 6,889 test cases):

  ```bash
  python -m src.data.fetch_legalbenchrag            # or --zip <file> for a zip you already have
  ```

  17 file names contain `:` or `||`, which Windows forbids. They are stored
  as U+F000 + the character's code (WSL's convention on NTFS), and the loader
  maps them back, so a document's id is always the `file_path` its snippets
  use. The loader also normalizes ids to NFC, because one CUAD snippet names
  `LECLANCHÉ` in NFD. It reads text with CRLF turned into LF, which is where
  the gold spans of the 148 CRLF MAUD files point. Every one of the 10,928
  snippets then reproduces its `answer` field exactly.
- **CUAD**: already scripted — `CUAD_v1.zip` is fetched directly from Zenodo
  (record 4595826) and extracted into `data/raw/cuad/CUAD_v1/`:

  ```bash
  curl -sL "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content" \
    -o data/raw/cuad/CUAD_v1.zip
  unzip -o data/raw/cuad/CUAD_v1.zip -d data/raw/cuad/
  ```

  The zip's MD5 should be `c38f490a984420b8a62600db401fafd5`, as listed on
  Zenodo. The loader reads `CUAD_v1.json` (already in SQuAD format: per-contract
  context + one QA pair per clause category with character-offset answers).

- **ContractNLI** (training only, plan step O9; CC BY 4.0): the full release,
  of which LegalBenchRAG uses 95 of 607 contracts. Put its `train.json`,
  `dev.json` and `test.json` directly in `data/raw/contractnli/`:

  ```bash
  mkdir -p data/raw/contractnli
  curl -sL https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip \
    -o data/raw/contractnli/contract-nli.zip
  unzip -oj data/raw/contractnli/contract-nli.zip 'contract-nli/*.json' -d data/raw/contractnli/
  ```

Run `python -m src.data.legalbenchrag_loader` and `python -m src.data.cuad_loader`
to materialize the unified `Document`/`Query` schema into `data/processed/`.

## Running experiments

```bash
# Smoke test on a small subset first (fast, ~20 docs/queries per dataset)
python -m src.eval.run_experiments --dev

# Paper 2's grid: fixed windows, RCTS and structure-aware variants A, B and C
python -m src.eval.run_experiments --config configs/experiments.yaml

# Paper 1's grid and sample (fixed windows and RCTS; 60 LegalBench-RAG + 15 CUAD queries)
python -m src.eval.run_experiments --config configs/paper1.yaml --max-docs 15 --max-queries-per-source 15 --run-id paper1-grid
```

Each run gets its own directory, `runs/<run_id>/` (timestamp by default,
or `--run-id paper1-grid`), holding the per-query logs every metric is
computed from:

| File | Content |
|---|---|
| `run_config.json` | config, query sample, seed, git commit, library versions, model revisions, corpus and gold fingerprints |
| `gold.jsonl` | per query: gold document and character spans |
| `candidates/<dataset>__<chunking>__<retriever>.jsonl` | per query: the first-stage top-100 (rank, score, offsets) and the cross-encoder score and rank of the top 50 |
| `results.csv` | mean Precision@k/Recall@k for every {retriever} x {chunking} x {rerank} x {k}; also copied to `results/results.csv` |

Both rerank settings and every k are views of the same candidate list, so
the first stage runs once per query. A candidates file is written as soon as
its retriever finishes; `--resume` continues an interrupted run and refuses
to if the config, sample or data changed.

Recompute the metrics from the logs alone, and compare them with an earlier
results table (exit status 1 if any value differs by more than 1e-4):

```bash
python -m src.eval.recompute runs/<run_id> --compare results/results_grid.csv
# against the configuration values printed in paper 1 (Tables 4-5, Sections 4.3-5)
python -m src.eval.recompute runs/<run_id> --compare reference/paper1_reported.csv --partial
```

Each run also writes `runs/<run_id>/tables/` (regenerate with
`python -m src.eval.tables runs/<run_id> [--budgets 500 2500 5000]`). Every
configuration is evaluated at depth k and at a character budget B, and each
metric comes in two versions:

- **P_k / R_k** (paper 1): characters that overlapping passages share are
  counted once per passage, so R_k can exceed 1.
- **precision without duplicates / R_unique**: retrieved passages are merged
  per document and gold spans are merged, so every character counts once.
- **Budget B**: passages in rank order until their summed length reaches B
  characters, the last one cut to keep its first characters. Overlapping
  text spends budget, as it would in an LLM context.
- **Candidates** (`cut = candidates`, no reranking): the first-stage top 20,
  50 and 100, i.e. candidate recall before reranking.

| File | Content |
|---|---|
| `per_query.csv` | every metric per query, configuration and depth (input for paired statistics) |
| `summary.csv` | means per configuration and depth, with passages and characters returned |
| `comparisons.csv` | each one-factor comparison (rerank, chunking, retriever) as a difference of means under both metric versions; `direction_changes` marks where they disagree |
| `contrasts.csv` | paper 1's Table 3 in both metric versions: mean rerank and chunking differences per retriever and how many are positive |
| `best.csv` | best configuration per dataset and depth by R_unique, and whether R_k picks the same |

The same run also writes paired statistics to `tables/` (regenerate with
`python -m src.eval.stats runs/<run_id> [--n-boot 10000] [--seed 42]`).
Every one-factor comparison is tested at two levels: per setting (fixed
collection, other factors and depth) and pooled per retriever over the 12
settings of paper 1's Table 3 (equal weight per setting).

- **Interval**: 95% percentile, paired bootstrap that resamples documents
  with all of their queries (10,000 draws).
- **p-value**: two-sided sign-flip permutation test at document level;
  exact when the test involves at most 12 documents. With very few documents
  no p-value can be small, which is the honest answer.
- **Holm correction** within each family: kind of comparison x metric x
  kind of depth (k or budget).

| File | Content |
|---|---|
| `stats_comparisons.csv` | per setting: mean difference, interval, queries better/worse/tied, p, Holm p |
| `stats_contrasts.csv` | pooled per retriever (rerank, chunking) and per retriever pair: the same columns |
| `stats_settings.json` | draws, seed and rules used |

Runs with reranking also get the rerank decomposition (regenerate with
`python -m src.eval.rerank_effect runs/<run_id>`), all in shares of a
query's distinct gold characters:

- `recall_rerank − recall_first = gained − lost`: gold text the reranker
  lifted above the cut, minus gold text it pushed below it. Since the
  reranker reorders the first-stage top 50, a drop is always an ordering
  effect.
- `1 − recall_rerank = missed_candidates + missed_order`: what is still
  missing, split into gold text that never reached the reranker (not in the
  top 50) and gold text it had but left below the cut.
- Passage counts: relevant passages lifted into the cut (`n_lifted`; from
  first-stage ranks beyond the largest k: `n_lifted_deep`) and pushed out
  (`n_demoted`).

| File | Content |
|---|---|
| `rerank_per_query.csv` | the decomposition per query, configuration and depth |
| `rerank_decomposition.csv` | means per configuration and depth, queries that rose/dropped, `candidate_share_of_miss` |

### Structure-aware chunking (plan step O8)

`src/chunking/structure.py` parses a document into structural units.

- **Contracts:** articles, exhibits, capitals headings, `Section 5.2`, `5.2`, `1.1)`, definitions, recitals and `(a)`/`(i)` enumerations at block starts; numbered markers also mid-line in contracts whose line breaks were lost. A block starts after a blank line, or at every line in a document without any blank line (all of ContractNLI, which puts one paragraph per line).
- **Not boundaries:** page noise, page-break continuations and running headers.
- **Privacy policies:** headings, paragraphs and bullets by line.

`src/chunking/structural.py` turns the units into passages:

- `struct_a`: one unit per passage, up to 500 characters. Longer units are split at paragraphs, then sentences, then `;`/`:`, then spaces; passages under 100 characters join a neighbor in the same section.
- `struct_b`: one whole provision per passage (with its enumerations and definitions), natural length. Compare it only at character budgets.
- `struct_c`, parent–child (`src/chunking/parent_child.py`): the `struct_a` clauses are indexed and reranked, but each hit returns its `struct_b` provision. Provisions follow the order of their first retrieved clause and are cut to the budget. C has no index of its own; the runner derives its logs from the `struct_a` logs (`chunk_params.struct_c: {child: struct_a, parent: struct_b}`). Like B, compare it only at character budgets.

Each run writes `tables/fragmentation.csv`: the share of gold spans that fit in one passage per splitter and sub-collection, and passage lengths. The same numbers are available without a run:

```bash
python -m src.eval.fragmentation --datasets cuad --chunking naive struct_a struct_b
```

Boundary check by hand (20 documents per sub-collection). The reviewer deletes wrong `⟦B:...⟧` tokens and adds `⟦+⟧` where a boundary is missing; `score` then reports boundary precision and recall:

```bash
python -m src.chunking.boundary_review export --out annotations/boundaries --per-source 20
python -m src.chunking.boundary_review score --out annotations/boundaries
```

### Legal SBERT training (plan step O9)

```bash
python -m src.training.pairs                      # split and triplets
python -m src.training.train --model d --seed 42  # b, d or e; seeds 42, 43, 44
```

Settings are in `configs/legal_sbert.yaml`.

- **Split** (`src/training/split.py`): documents with mostly shared text form one group, and a group is never divided. `held_out.scope: split` draws 30% of the groups of LegalBench-RAG and CUAD as test, within each combination of sources, and locks them in `splits/o9_test.json` on first use; the rest of the pool is divided 90/10 into train and dev within each source. Evaluate the models on the test documents only: `python -m src.eval.run_experiments ... --documents splits/o9_test.json`. `collections` holds out all of both collections instead.
- **Pairs** (`src/training/pairs.py`): a positive covers at least 50% of a gold span; two hard negatives come from the BM25 top 10 of the same document and share no character with the gold spans. `stats.json` counts the queries that yield no pair.
- **Training** (`src/training/train.py`): MultipleNegativesRankingLoss, mean pooling, the same settings for every model. The checkpoint with the best dev recall is kept. Training stops if the triplets were built with other settings or an evaluation document is in train or dev.

Triplets go to `data/processed/legal_sbert/<scope>/`, models and `training_run.json` to `models/legal_sbert/<scope>/<model>-seed<seed>/`. `--max-steps` and `--max-dev-queries` run a short trial.

Tests (no models or data needed):

```bash
python -m pytest
```

## Results

`results/results_grid.csv` holds a medium-sized run (`--max-docs 15
--max-queries-per-source 15`: 60 LegalBenchRAG queries across its 4 sources,
15 CUAD contracts) over the full retriever/chunking/rerank grid — large
enough to see real trends without paying the multi-hour full-corpus
embedding cost (~1200 documents) of the true full grid. Aggregating over all
(dataset, chunking, rerank, k) combinations:

- **`dense_generic` (generic sentence-transformer) is the strongest single
  retriever**, ahead of `hybrid_generic`, with `bm25` well behind both. At
  k=10 it reaches P=0.066/R=0.393 on CUAD and P=0.060/R=0.552 on
  LegalBenchRAG — the best recall of any configuration.
- **LEGAL-BERT underperforms the generic model substantially**, both alone
  (`dense_legalbert`: P=0.014/R=0.097 mean) and in the hybrid
  (`hybrid_legalbert`: P=0.019/R=0.117 mean) — roughly a third of
  `dense_generic`'s numbers. `nlpaueb/legal-bert-base-uncased` is a raw
  encoder checkpoint (mean-pooled here, see `chunking/metadata.py`), not
  fine-tuned for sentence embeddings the way `all-mpnet-base-v2` is; that
  training-objective gap outweighs its domain-specific vocabulary at this
  corpus size.
- **Reranking hurts more than it helps** in this setup: mean precision drops
  from 0.037 (no rerank) to 0.023 (rerank), and mean recall from 0.153 to
  0.134. `cross-encoder/ms-marco-MiniLM-L-6-v2` is trained on MS MARCO web
  passages, not legal text, and no reranked configuration appears in the
  top 5 for any k — the out-of-domain cross-encoder reorders away from the
  correct chunks more often than it corrects the first-stage ranking.
- **Naive and RCTS chunking are close to a wash** on average (P=0.031/R=0.143
  naive vs. P=0.030/R=0.144 RCTS) — RCTS's structure-aware splitting doesn't
  show a clear edge at this sample size, though it does win narrowly at
  larger k (e.g. best k=10 recall configurations are all RCTS).
- LegalBenchRAG shows higher recall than CUAD at comparable precision
  (R=0.170 vs. R=0.117 mean) — CUAD's per-category clause spans are shorter
  and more numerous per contract, making full recall harder to achieve.

Caveat: this is a bounded run for fast iteration, not the full-corpus grid
the thesis's final numbers should cite — rerun with
`python -m src.eval.run_experiments --config configs/experiments.yaml`
(no `--max-docs`/`--max-queries-per-source`) on a machine that can sustain a
multi-hour/multi-day CPU job; if it is interrupted, rerun the same command
with `--run-id <id> --resume`.

## Demo app

```bash
streamlit run src/app/streamlit_app.py
```

## Project layout

See `src/` for modules: `data/` (loaders), `chunking/`, `retrieval/`
(bm25, dense, hybrid, reranker), `eval/` (metrics + experiment grid),
`generation/` (LLM QA), `app/` (Streamlit demo), `extraction/` (stretch goal:
structured attribute extraction).

## Reproducing the tables (O13)

One command recomputes every table, statistic, figure and `numbers.tex` from the run logs in `runs/` (CPU only, about 35 minutes, about 5 GB):

    bash scripts/reproduce.sh tables

It never writes into an existing run. Output goes to a fresh `runs/repro-<date>/` (or `REPRO_ROOT=...`), laid out like `runs/`: each run folder holds copies of `run_config.json`, `gold.jsonl` and `results.csv` and a link to the original `candidates/`; `tables/`, `tables-perm100k/` and the journal analyses are recomputed there. It ends by comparing everything with the committed outputs (`<root>/compare/*.txt`); every file comes out identical or differs only in a figure's creation date. Log: `runs/reproduce-tables.log`.

From raw data (GPU, days): `bash scripts/reproduce.sh full`. Options: `JOURNAL=0` skips the journal analyses; `PARALLEL=1` processes the runs one after another. `bash scripts/reproduce.sh compare <root>` repeats only the comparison.
