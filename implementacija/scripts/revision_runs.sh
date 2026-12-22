#!/usr/bin/env bash
# Journal revision, GPU part. From implementacija/, in tmux:
#   1. header x question for the MiniLM reranker on LegalBench-RAG (same logged top 50);
#   2. splitter controls (no overlap, length-matched random cuts), each collection in its main scope.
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
# Three independent lanes on one GPU; the two header runs share a lane.
(
  step rev-header-orig-v2 "$PY" "${COMMON[@]}" --label msmarco_header --out runs/rev-header-orig-v2
  step rev-header-core "$PY" "${COMMON[@]}" --query-rewrite lbr_core --label msmarco_core_header --out runs/rev-header-core
) &
step rev-controls-lbr "$PY" -u -m src.eval.run_experiments --config configs/revision_splitters_lbr.yaml \
  --retrieval-scope corpus --run-id rev-controls-lbr --resume &
step rev-controls-cuad "$PY" -u -m src.eval.run_experiments --config configs/revision_splitters_cuad.yaml \
  --retrieval-scope document --run-id rev-controls-cuad --resume &
wait
note "GPU after: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
note "REVISION_RUNS_DONE"
