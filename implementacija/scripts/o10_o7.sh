#!/usr/bin/env bash
# O10.3 on the O7 first stages: the legal reranker (three seeds) rescores the
# logged top-50 of the O7 runs for the six O7 retrievers (BGE, E5 and GTE, alone
# and fused with BM25), held-out documents only. LegalBench-RAG comes from the
# corpus-scope run and CUAD from the document-scope run, as in O10 for the five
# retrievers of paper 2; those five are hard links to paper 2's logs in the O7
# runs and are already covered by runs/o10-minilm-seed<s>, so they are left out.
# Needs only the O7 first stage (runs/o7-corpus, runs/o7-doc), not the BGE
# reranker runs.
# Overview log: runs/o10-o7.log; per seed: runs/o10-o7-compare-seed<s>.log.
set -u
cd "$(dirname "$0")/.."
PY=~/.venvs/legal-clause-rag/bin/python
LOG=runs/o10-o7.log
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
say "pytest"
$PY -m pytest -q >> "$LOG" 2>&1 || { say "pytest failed"; exit 1; }
for s in 42 43 44; do
  out=runs/o10-o7-minilm-seed$s
  if [ -e "$out" ]; then say "skip seed $s: $out exists"; continue; fi
  say "start seed $s"
  $PY -u -m src.eval.rerank_compare --config configs/legal_reranker.yaml \
      --source legalbenchrag=runs/o7-corpus --source cuad=runs/o7-doc \
      --retrievers dense_bge dense_e5 dense_gte hybrid_bge hybrid_e5 hybrid_gte \
      --model models/legal_reranker/split/minilm-seed$s --n-perm 100000 \
      --out "$out" > runs/o10-o7-compare-seed$s.log 2>&1
  say "seed $s exit $?"
done
say "GPU after: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"
say "O10_O7_DONE"
