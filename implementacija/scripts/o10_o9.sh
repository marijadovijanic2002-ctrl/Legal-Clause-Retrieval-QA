#!/usr/bin/env bash
# O10.3 on the O9 first stages: the legal reranker (three seeds) rescores the
# logged top-50 of the O9 evaluation runs (held-out documents only).
# Overview log: runs/o10-o9.log; per seed: runs/o10-o9-compare-seed<s>.log.
set -u
cd "$(dirname "$0")/.."
PY=~/.venvs/legal-clause-rag/bin/python
LOG=runs/o10-o9.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
say "pytest"
$PY -m pytest -q >> "$LOG" 2>&1 || { say "pytest failed"; exit 1; }
for s in 42 43 44; do
  out=runs/o10-o9-minilm-seed$s
  if [ -e "$out" ]; then say "skip seed $s: $out exists"; continue; fi
  say "start seed $s"
  $PY -m src.eval.rerank_compare --config configs/legal_reranker_o9.yaml \
      --model models/legal_reranker/split/minilm-seed$s --n-perm 100000 \
      --out "$out" > runs/o10-o9-compare-seed$s.log 2>&1
  say "seed $s exit $?"
done
say "GPU after: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | wc -l) apps"
say "O10_O9_DONE"
