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

## Demo app

```bash
streamlit run src/app/streamlit_app.py
```

## Project layout

See `src/` for modules: `data/` (loaders), `chunking/`, `retrieval/`
(bm25, dense, hybrid, reranker), `eval/` (metrics + experiment grid),
`generation/` (LLM QA), `app/` (Streamlit demo), `extraction/` (stretch goal:
structured attribute extraction).
