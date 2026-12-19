#!/usr/bin/env bash
# O11 query-template ablation on LegalBench-RAG (the A2 ablation, for the
# "Consider the ...;" document reference). Waits until both O7 scopes are done
# and no process computes on the GPU, runs the tests, then the MS MARCO reranker
# rescores the logged top-50 with the reference cut off: document scope (main),
# then corpus scope (secondary), each with per-source statistics.
# Run from implementacija/.
set -uo pipefail
cd /home/matija/Desktop/Legal-Clause-Retrieval-QA/implementacija
PY="${PY:-$HOME/.venvs/legal-clause-rag/bin/python}"
OVERVIEW="runs/o11-template-ablation.log"
note() { echo "$(date '+%F %T') $*" >> "$OVERVIEW"; }

note "waiting for O7_DONE o7-corpus and o7-doc"
until grep -q "O7_DONE o7-corpus$" runs/o7-overview.log && grep -q "O7_DONE o7-doc$" runs/o7-overview.log; do sleep 120; done
note "O7 done; waiting for a free GPU"
waited=0
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
  sleep 60; waited=$((waited + 1))
  [ $((waited % 10)) -eq 0 ] && note "GPU still busy: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
done
note "GPU free"

"$PY" -m pytest -q > runs/pytest-o11-template.log 2>&1
status=$?
note "pytest exit $status: $(tail -n 1 runs/pytest-o11-template.log)"
[ $status -eq 0 ] || { note "tests failed; ablation not started"; exit 1; }

for SCOPE in doc corpus; do
  SOURCE="runs/paper2-doc-fixed"
  [ "$SCOPE" = corpus ] && SOURCE="runs/paper2-corpus"
  RUN="runs/o11-lbr-template-ablation-$SCOPE"
  LOG="runs/o11-lbr-template-ablation-$SCOPE.log"
  if [ -e "$RUN" ]; then note "$RUN exists; not overwritten"; continue; fi
  note "start $RUN from $SOURCE"
  "$PY" -u -m src.eval.rerank_compare --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
    --datasets legalbenchrag --source "legalbenchrag=$SOURCE" --chunkings naive struct_a --all-queries \
    --query-rewrite lbr_core --label msmarco_core --n-perm 100000 --out "$RUN" 2>&1 | tee -a "$LOG"
  status=${PIPESTATUS[0]}
  note "end $RUN exit $status"
  [ $status -eq 0 ] || continue
  "$PY" -u -m src.eval.template_ablation "$RUN" --n-perm 100000 2>&1 | tee -a "$LOG"
  note "per-source statistics for $RUN exit ${PIPESTATUS[0]}"
done

note "GPU after the ablation: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
note "O11TMPL_DONE"
