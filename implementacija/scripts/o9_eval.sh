#!/usr/bin/env bash
# Plan steps O9.7 and O9.8: evaluate the Legal SBERT 2x2 cells, then the 2x2 table.
# From implementacija/, in tmux:
#
#   tmux new -s o9eval 'bash scripts/o9_eval.sh'     # then: tail -f runs/o9-eval.log
#
# 1. Waits until all nine trained models (b, d, e x seeds 42-44) have training_run.json.
# 2. Runs the tests; stops if they fail.
# 3. Two runs of configs/o9_eval.yaml on the O9 test documents (splits/o9_test.json),
#    each collection in paper 2's scope, in parallel (SEQUENTIAL=1: one after the other):
#      runs/o9-eval-corpus   LegalBench-RAG, ranking the whole (test) corpus
#      runs/o9-eval-doc      CUAD, ranking only the query's document
#    Always --resume: an interrupted run continues; a finished one (results.csv) is skipped.
# 4. Statistics with 100,000 permutations into runs/<id>/tables-perm100k/ (Odluke), and
#    runs/archives/<id>-tables.tgz.
# 5. The 2x2 table: runs/o9-tables/ (src.eval.o9_tables), if it does not exist yet.
#
# Logs, appended line by line: runs/o9-eval.log (steps), runs/<id>.log, runs/<id>-stats.log,
# runs/o9-eval-pytest.log, runs/o9-tables.log.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-$HOME/.venvs/legal-clause-rag}"
PY="$VENV/bin/python"
export PYTHONUNBUFFERED=1
CONFIG=configs/o9_eval.yaml
DOCS=splits/o9_test.json
LOG=runs/o9-eval.log
mkdir -p runs runs/archives

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

# 1. Trained models
while true; do
  missing=()
  for model in b d e; do
    for seed in 42 43 44; do
      [ -f "models/legal_sbert/split/$model-seed$seed/training_run.json" ] || missing+=("$model-seed$seed")
    done
  done
  [ ${#missing[@]} -eq 0 ] && break
  say "waiting for trained models: ${missing[*]}"
  sleep 300
done
say "all nine trained models present"

# 2. Tests
say "pytest"
if ! "$PY" -m pytest -q >> runs/o9-eval-pytest.log 2>&1; then
  say "pytest FAILED, see runs/o9-eval-pytest.log; stopping"
  exit 1
fi
say "pytest passed"

# 3-4. One run per collection
evaluate() {
  local run_id=$1 dataset=$2 scope=$3
  if [ -f "runs/$run_id/results.csv" ]; then
    say "$run_id: already finished, skipping the run"
  else
    say "$run_id: start ($dataset, $scope scope)"
    "$PY" -m src.eval.run_experiments --config "$CONFIG" --datasets "$dataset" --retrieval-scope "$scope" \
      --documents "$DOCS" --run-id "$run_id" --resume >> "runs/$run_id.log" 2>&1
    say "$run_id: run done"
  fi
  if [ -f "runs/$run_id/tables-perm100k/stats_comparisons.csv" ]; then
    say "$run_id: 100k statistics already there"
  else
    say "$run_id: statistics, 100,000 permutations"
    "$PY" -m src.eval.stats "runs/$run_id" --n-perm 100000 --out-dir "runs/$run_id/tables-perm100k" \
      >> "runs/$run_id-stats.log" 2>&1
  fi
  tar czf "runs/archives/$run_id-tables.tgz" "runs/$run_id.log" "runs/$run_id/run_config.json" \
    "runs/$run_id/results.csv" "runs/$run_id/tables" "runs/$run_id/tables-perm100k"
  say "$run_id: done, runs/archives/$run_id-tables.tgz"
}

if [ "${SEQUENTIAL:-0}" = 1 ]; then
  evaluate o9-eval-corpus legalbenchrag corpus
  evaluate o9-eval-doc cuad document
else
  evaluate o9-eval-corpus legalbenchrag corpus & p1=$!
  evaluate o9-eval-doc cuad document & p2=$!
  status=0
  wait $p1 || status=1
  wait $p2 || status=1
  [ $status -eq 0 ] || { say "a run FAILED, see runs/o9-eval-corpus.log and runs/o9-eval-doc.log"; exit 1; }
fi

# 5. The 2x2 table
if [ -d runs/o9-tables ]; then
  say "runs/o9-tables exists, not overwritten"
else
  say "2x2 table"
  "$PY" -m src.eval.o9_tables runs/o9-eval-corpus runs/o9-eval-doc --n-perm 100000 --out runs/o9-tables \
    >> runs/o9-tables.log 2>&1
  say "2x2 table in runs/o9-tables/o9_2x2.md"
fi
say O9_EVAL_DONE
