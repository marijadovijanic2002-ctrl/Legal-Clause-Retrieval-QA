#!/usr/bin/env bash
# A1: pre-annotation of the main annotation file with a local Ollama model.
# Run from anywhere; works in implementacija/. Start in tmux, follow with
#   tail -f implementacija/runs/a1-preannotate.log
# Refuses if the output already exists. The model is unloaded at the end,
# also on failure, so the GPU is free for the next job.
set -euo pipefail

cd "$(dirname "$0")/.."
MODEL="${MODEL:-gemma4:31b}"
IN=annotations/a1/glavna_anotacija.csv
OUT=annotations/a1/glavna_anotacija_predlog.csv
LOG=runs/a1-preannotate.log
PY="${PY:-$HOME/.venvs/legal-clause-rag/bin/python}"
mkdir -p runs

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }

cleanup() {
    status=$?
    log "ollama stop $MODEL (exit status $status)"
    ollama stop "$MODEL" >>"$LOG" 2>&1 || log "warning: ollama stop failed"
    sleep 2
    log "GPU after unload:"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv >>"$LOG" 2>&1 || true
    if [ "$status" -eq 0 ]; then
        log "A1_PREANNOTATE_DONE"
    else
        log "A1_PREANNOTATE_FAILED"
    fi
}

if [ -e "$OUT" ]; then
    log "refusing: $OUT exists"
    exit 1
fi
trap cleanup EXIT

log "start: $MODEL on $IN -> $OUT"
log "GPU before:"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv >>"$LOG" 2>&1 || true
"$PY" -m pytest -q tests/test_preannotate.py tests/test_span_types.py >>"$LOG" 2>&1
"$PY" -m src.annotation.preannotate run "$IN" --out "$OUT" --model "$MODEL" --log "$LOG" "$@"
