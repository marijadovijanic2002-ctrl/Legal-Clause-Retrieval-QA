#!/usr/bin/env bash
# Journal revision, GPU part. From implementacija/, in tmux:
#   1. header x question for the MiniLM reranker on LegalBench-RAG (same logged top 50);
#   2. splitter controls (no overlap, length-matched random cuts), both scopes.
# Overview: runs/revision-runs.log
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/.venvs/legal-clause-rag/bin/python}"
OVERVIEW="runs/revision-runs.log"
note() { echo "$(date '+%F %T') $*" | tee -a "$OVERVIEW"; }
step() {  # name, command...
  local name="$1"; shift
  note "start $name"
  "$@" 2>&1 | tee -a "runs/$name.log"
  note "end $name exit ${PIPESTATUS[0]}"
}
MINILM=cross-encoder/ms-marco-MiniLM-L-6-v2
COMMON=(-u -m src.eval.rerank_compare --model "$MINILM" --datasets legalbenchrag --chunkings naive struct_a
        --all-queries --passage-header --n-perm 1000)  # tests: src.eval.revision_header
step rev-header-orig "$PY" "${COMMON[@]}" --label msmarco_header --out runs/rev-header-orig-v2
step rev-header-core "$PY" "${COMMON[@]}" --query-rewrite lbr_core --label msmarco_core_header --out runs/rev-header-core
step rev-splitters-corpus "$PY" -u -m src.eval.run_experiments --config configs/revision_splitters.yaml \
  --retrieval-scope corpus --first-stage-from runs/o7-corpus --run-id rev-splitters-corpus --resume
step rev-splitters-doc "$PY" -u -m src.eval.run_experiments --config configs/revision_splitters.yaml \
  --retrieval-scope document --first-stage-from runs/o7-doc --run-id rev-splitters-doc --resume
note "GPU after: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
note "REVISION_RUNS_DONE"
