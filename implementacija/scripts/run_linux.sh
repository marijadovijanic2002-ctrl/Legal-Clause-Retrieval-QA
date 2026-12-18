#!/usr/bin/env bash
# Runs for paper 2 on the Linux GPU machine (RTX 5090). From implementacija/:
#
#   bash scripts/run_linux.sh setup   # venv with a CUDA 12.8 torch (Blackwell needs it) and requirements
#   bash scripts/run_linux.sh data    # CUAD from Zenodo (md5 checked), LegalBench-RAG from Dropbox
#   bash scripts/run_linux.sh test    # unit tests and a GPU check
#   bash scripts/run_linux.sh o1      # paper 1's grid on paper 1's sample, compared with paper 1 (O1)
#   bash scripts/run_linux.sh paper2  # paper 2's grid on the full datasets: paper2-corpus, then paper2-doc
#   bash scripts/run_linux.sh o7      # O7: newer embedders (o7-corpus, o7-doc), then the newer reranker
#                                     # on their first stage (o7-corpus-rerank, o7-doc-rerank); about a day
#
# Each step can be repeated. "o1", "paper2" and "o7" continue an interrupted run (--resume) and
# end with runs/archives/<run_id>-tables.tgz: the run's config, results and tables, small
# enough to send back. The per-query logs stay in runs/<run_id>/candidates/.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-$HOME/.venvs/legal-clause-rag}"
PY="$VENV/bin/python"
export PYTHONUNBUFFERED=1   # logs fill line by line, also through tee

case "${1:-}" in
  setup)
    python3 -m venv "$VENV"
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    "$PY" -m pip install -r requirements.txt
    ;;
  data)
    mkdir -p data/raw/cuad
    if [ ! -f data/raw/cuad/CUAD_v1/CUAD_v1.json ]; then
      curl -fL "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content" -o data/raw/cuad/CUAD_v1.zip
      echo "c38f490a984420b8a62600db401fafd5  data/raw/cuad/CUAD_v1.zip" | md5sum -c -
      unzip -o -q data/raw/cuad/CUAD_v1.zip "CUAD_v1/CUAD_v1.json" -d data/raw/cuad/
    fi
    if [ ! -d data/raw/legalbenchrag/benchmarks ]; then
      "$PY" -m src.data.fetch_legalbenchrag
    fi
    "$PY" -m src.data.legalbenchrag_loader   # expect 714 documents and 6889 queries
    ;;
  test)
    "$PY" -m pytest -q
    "$PY" - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA is not available to torch"
name, cap = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
assert arch in torch.cuda.get_arch_list(), f"this torch build has no kernels for {arch}: {torch.cuda.get_arch_list()}"
x = torch.randn(512, 512, device="cuda")
torch.cuda.synchronize()
print(f"GPU ok: {name} ({arch}), torch {torch.__version__}, matmul {float((x @ x).abs().sum()):.1f}")
EOF
    ;;
  o1)
    RUN_ID="${RUN_ID:-paper1-repro}"
    mkdir -p runs
    RESUME=()
    [ -d "runs/$RUN_ID" ] && RESUME=(--resume)
    "$PY" -m src.eval.run_experiments --config configs/paper1.yaml --max-docs 15 --max-queries-per-source 15 \
      --run-id "$RUN_ID" "${RESUME[@]}" 2>&1 | tee -a "runs/$RUN_ID.log"
    # Exit status 1 means some value differs from paper 1 by more than 1e-4: report it, do not stop.
    "$PY" -m src.eval.recompute "runs/$RUN_ID" --compare reference/paper1_reported.csv --partial \
      > "runs/$RUN_ID/compare_paper1.txt" 2>&1 || echo "Differences from paper 1: see runs/$RUN_ID/compare_paper1.txt"
    mkdir -p runs/archives && tar czf "runs/archives/$RUN_ID-tables.tgz" "runs/$RUN_ID.log" "runs/$RUN_ID/run_config.json" "runs/$RUN_ID/results.csv" \
      "runs/$RUN_ID/tables" "runs/$RUN_ID/compare_paper1.txt"
    echo "Send back: $(pwd)/runs/archives/$RUN_ID-tables.tgz"
    ;;
  paper2)
    # Two runs of the same grid: ranking the whole corpus of each dataset
    # (as in paper 1) and ranking only the query's document. Hours each.
    mkdir -p runs
    for SCOPE in corpus document; do
      RUN_ID="paper2-${SCOPE/document/doc}"
      RESUME=()
      [ -d "runs/$RUN_ID" ] && RESUME=(--resume)
      "$PY" -m src.eval.run_experiments --config configs/experiments.yaml --retrieval-scope "$SCOPE" \
        --run-id "$RUN_ID" "${RESUME[@]}" 2>&1 | tee -a "runs/$RUN_ID.log"
      mkdir -p runs/archives && tar czf "runs/archives/$RUN_ID-tables.tgz" "runs/$RUN_ID.log" "runs/$RUN_ID/run_config.json" "runs/$RUN_ID/results.csv" \
        "runs/$RUN_ID/tables"
      echo "Send back: $(pwd)/runs/archives/$RUN_ID-tables.tgz"
    done
    ;;
  o7)
    # Paper 2's logs are linked, not rerun (--first-stage-from); the rerank runs only rerank.
    mkdir -p runs
    for SCOPE in corpus document; do
      BASE="o7-${SCOPE/document/doc}"
      SOURCE="runs/paper2-corpus"
      [ "$SCOPE" = document ] && SOURCE="runs/paper2-doc-fixed"
      for STEP in "$BASE configs/o7.yaml $SOURCE" "$BASE-rerank configs/o7_rerank.yaml runs/$BASE"; do
        read -r RUN_ID CONFIG FROM <<< "$STEP"
        RESUME=()
        [ -d "runs/$RUN_ID" ] && RESUME=(--resume)
        "$PY" -m src.eval.run_experiments --config "$CONFIG" --retrieval-scope "$SCOPE" --first-stage-from "$FROM" \
          --run-id "$RUN_ID" "${RESUME[@]}" 2>&1 | tee -a "runs/$RUN_ID.log"
      done
      [ -d "runs/$BASE-rerank/tables-rerankers" ] || "$PY" -m src.eval.reranker_compare "runs/$BASE" "runs/$BASE-rerank" \
        --labels minilm bge --n-perm 100000 --out "runs/$BASE-rerank/tables-rerankers" 2>&1 | tee -a "runs/$BASE-rerank-compare.log"
    done
    ;;
  *)
    sed -n '2,14p' "$0"
    exit 2
    ;;
esac
