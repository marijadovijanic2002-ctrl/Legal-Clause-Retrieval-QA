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

## Data

Datasets are not committed to the repo (`data/raw/`, `data/processed/` are
gitignored). Download instructions:

- **LegalBenchRAG**: download the official data package from the Dropbox
  link in `https://github.com/zeroentropy-ai/legalbenchrag` (the repo itself
  is code only; the corpus/benchmarks are distributed separately). Extract it
  so you end up with `data/raw/legalbenchrag/corpus/<source>/...` and
  `data/raw/legalbenchrag/benchmarks/<source>.json` (sources: `cuad`,
  `contractnli`, `maud`, `privacy_qa`).
- **CUAD**: already scripted — `CUAD_v1.zip` is fetched directly from Zenodo
  (record 4595826) and extracted into `data/raw/cuad/CUAD_v1/`:

  ```bash
  curl -sL "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content" \
    -o data/raw/cuad/CUAD_v1.zip
  unzip -o data/raw/cuad/CUAD_v1.zip -d data/raw/cuad/
  ```

  The loader reads `CUAD_v1.json` (already in SQuAD format: per-contract
  context + one QA pair per clause category with character-offset answers).

Run `python -m src.data.legalbenchrag_loader` and `python -m src.data.cuad_loader`
to materialize the unified `Document`/`Query` schema into `data/processed/`.

## Running experiments

```bash
# Smoke test on a small subset first (fast, ~20 docs/queries per dataset)
python -m src.eval.run_experiments --dev

# Full grid
python -m src.eval.run_experiments --config configs/experiments.yaml
```

Writes `results/results.csv` with Precision@k/Recall@k for every
{retriever} x {chunking} x {rerank} x {k} combination.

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
multi-hour/multi-day CPU job, since `run_experiments.py` holds all rows in
memory and only writes the CSV once at the end (no checkpointing).

## Demo app

```bash
streamlit run src/app/streamlit_app.py
```

## Project layout

See `src/` for modules: `data/` (loaders), `chunking/`, `retrieval/`
(bm25, dense, hybrid, reranker), `eval/` (metrics + experiment grid),
`generation/` (LLM QA), `app/` (Streamlit demo), `extraction/` (stretch goal:
structured attribute extraction).
