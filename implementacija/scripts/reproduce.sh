#!/usr/bin/env bash
# One command for every table, statistic and number of papers 1 and 2 (plan step O13.5). From implementacija/:
#
#   bash scripts/reproduce.sh tables   # from the run logs already in runs/ (CPU only, about an hour)
#   bash scripts/reproduce.sh full     # from raw data: setup, data, tests, runs (GPU, days), then "tables"
#   bash scripts/reproduce.sh compare <root>   # only the comparison step, for an existing <root>
#
# "tables" never writes into an existing run directory. It builds a fresh root,
# runs/repro-<date>/ (or $REPRO_ROOT, which must not exist), laid out like runs/:
#
#   <root>/<run_id>/            run_config.json, gold.jsonl, results.csv (copies) and
#                               candidates/ (a symlink to the run's logs, only read);
#                               tables/, tables-perm100k/ and the journal folders are recomputed
#   <root>/paper-tables/{main,other}, <root>/paper1-tables     paper scripts, as in runs/
#   <root>/icist_1_tables, <root>/icist_2_tables               what --latex-out copies to the papers
#   <root>/o11, <root>/README.md, <root>/docs-figures          error sample, README build
#   <root>/compare/*.txt                                       reproduced vs committed / earlier
#
# Then it compares the paper folders with the committed icist_1/tables and
# icist_2/tables, and each recomputed run folder with the one in runs/.
#
# Settings (environment):
#   REPRO_ROOT   output root (default runs/repro-<YYYYmmdd-HHMMSS>)
#   RUNS_SRC     where the run logs are (default runs)
#   JOURNAL=0    skip the journal additions (O6 ir_metrics, A2 cuad_categories, O5.4
#                dataset_counts, A3 expansion and expansion_stats, O11 error_sample)
#   PARALLEL=1   recompute the three runs one after another (default: in parallel)
#
# Log: runs/reproduce-tables.log (or runs/reproduce-full.log), appended line by line.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-$HOME/.venvs/legal-clause-rag}"
PY="$VENV/bin/python"
export PYTHONUNBUFFERED=1
# Figures carry a fixed creation date, so a later reproduction gives the same PDF bytes.
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1798761600}"

RUNS_SRC="${RUNS_SRC:-runs}"
RUN_P1=paper1-repro
RUN_CORPUS=paper2-corpus
RUN_DOC=paper2-doc-fixed

log() { echo "$(date '+%F %T') reproduce: $*" | tee -a "$LOG"; }

# step <name> <command...>: runs one command, its output to the log line by line.
step() {
  local name="$1"; shift
  log "start $name: $*"
  local t0=$SECONDS
  if "$@" 2>&1 | while IFS= read -r line; do printf '[%s] %s\n' "$name" "$line"; done >> "$LOG"; then
    log "done $name ($((SECONDS - t0)) s)"
  else
    log "FAILED $name ($((SECONDS - t0)) s)"
    return 1
  fi
}

# A run folder under the root: small inputs copied, the candidate logs linked (read only).
prepare_run() {
  local run="$1" src="$RUNS_SRC/$1" dst="$ROOT/$1"
  [ -d "$src/candidates" ] || { log "missing $src/candidates"; exit 1; }
  mkdir -p "$dst"
  cp -p "$src/run_config.json" "$src/gold.jsonl" "$src/results.csv" "$dst/"
  ln -s "$(realpath "$src/candidates")" "$dst/candidates"
  # The experiment config exactly as the run used it, for the fragmentation table.
  "$PY" -c "import json,sys; json.dump(json.load(open(sys.argv[1]))['config'], open(sys.argv[2],'w'), indent=2)" \
    "$dst/run_config.json" "$dst/experiment_config.json"
}

# What run_experiments derives from a run's logs: tables/ (with fragmentation and default statistics).
run_tables() {
  local run="$1" d="$ROOT/$1"; shift
  step "$run/fragmentation" "$PY" -m src.eval.fragmentation --config "$d/experiment_config.json" "$@" \
    --output "$d/tables/fragmentation.csv" || return 1
  step "$run/tables" "$PY" -m src.eval.tables "$d" || return 1
  step "$run/stats" "$PY" -m src.eval.stats "$d" || return 1
  step "$run/rerank_effect" "$PY" -m src.eval.rerank_effect "$d" || return 1
}

# Paper 2's extra folder of a run: 100k-permutation statistics and the analyses read from it.
run_perm100k() {
  local run="$1" ds="$2" d="$ROOT/$1"
  step "$run/stats-perm100k" "$PY" -m src.eval.stats "$d" --n-perm 100000 --out-dir "$d/tables-perm100k" || return 1
  step "$run/candidate_budget" "$PY" -m src.eval.candidate_budget "$d" --dataset "$ds" --n-perm 100000 --out-dir "$d/tables-perm100k" || return 1
  step "$run/parent_window" "$PY" -m src.eval.parent_window "$d" --dataset "$ds" --n-perm 100000 --out-dir "$d/tables-perm100k" || return 1
  if [ "$ds" = legalbenchrag ]; then
    step "$run/subsets" "$PY" -m src.eval.subsets "$d" --n-perm 100000 --out-dir "$d/tables-perm100k" || return 1
  fi
}

chain_p1() {
  local sub; sub=$("$PY" -c "import json,sys; s=json.load(open(sys.argv[1]))['subset']; print(f\"--max-docs {s['max_docs']} --max-queries-per-source {s['max_queries_per_source']}\")" "$ROOT/$RUN_P1/run_config.json")
  # shellcheck disable=SC2086
  run_tables "$RUN_P1" $sub
}
chain_corpus() { run_tables "$RUN_CORPUS" && run_perm100k "$RUN_CORPUS" legalbenchrag; }
chain_doc() { run_tables "$RUN_DOC" && run_perm100k "$RUN_DOC" cuad; }

compare_all() {
  local root="$1" status=0
  mkdir -p "$root/compare"
  local C=("$PY" scripts/compare_outputs.py)
  log "compare: paper 2 tables (icist_2/tables)"
  "${C[@]}" ../icist_2/tables "$root/icist_2_tables" > "$root/compare/icist_2.txt" 2>&1 || status=1
  log "compare: paper 1 tables (icist_1/tables)"
  "${C[@]}" ../icist_1/tables "$root/icist_1_tables" > "$root/compare/icist_1.txt" 2>&1 || status=1
  for pair in "paper-tables/main" "paper-tables/other" "paper1-tables"; do
    [ -d "$RUNS_SRC/$pair" ] && { "${C[@]}" "$RUNS_SRC/$pair" "$root/$pair" > "$root/compare/${pair//\//_}.txt" 2>&1 || status=1; }
  done
  for run in "$RUN_P1" "$RUN_CORPUS" "$RUN_DOC"; do
    for sub in tables tables-perm100k ir_metrics cuad_categories expansion; do
      [ -d "$RUNS_SRC/$run/$sub" ] && [ -d "$root/$run/$sub" ] || continue
      "${C[@]}" "$RUNS_SRC/$run/$sub" "$root/$run/$sub" > "$root/compare/${run}_${sub}.txt" 2>&1 || status=1
    done
  done
  if [ -f "$root/$RUN_CORPUS/dataset_counts.csv" ]; then
    "${C[@]}" "$RUNS_SRC/$RUN_CORPUS" "$root/$RUN_CORPUS" --only dataset_counts.csv results.csv > "$root/compare/${RUN_CORPUS}_top.txt" 2>&1 || status=1
  fi
  [ -d "$root/o11" ] && { "${C[@]}" annotations/o11 "$root/o11" --only demoted.csv missed.csv > "$root/compare/o11.txt" 2>&1 || status=1; }
  log "compare summary (reference vs reproduced):"
  for f in "$root"/compare/*.txt; do
    log "  $(basename "$f" .txt): $(tail -n 1 "$f")"
  done
  return $status
}

tables_mode() {
  ROOT="${REPRO_ROOT:-runs/repro-$(date +%Y%m%d-%H%M%S)}"
  LOG="${LOG:-runs/reproduce-tables.log}"
  mkdir -p "$(dirname "$LOG")"
  if [ -e "$ROOT" ]; then echo "$ROOT exists; choose a new REPRO_ROOT" >&2; exit 1; fi
  mkdir -p "$ROOT"
  log "=== tables mode: root $ROOT, run logs from $RUNS_SRC, git $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
  for run in "$RUN_P1" "$RUN_CORPUS" "$RUN_DOC"; do prepare_run "$run"; done
  log "prepared $RUN_P1, $RUN_CORPUS, $RUN_DOC (candidates linked, nothing written to $RUNS_SRC)"

  log "[1/5] run tables and statistics"
  if [ "${PARALLEL:-0}" = 1 ]; then
    chain_p1; chain_corpus; chain_doc
  else
    chain_p1 & p1=$!; chain_corpus & p2=$!; chain_doc & p3=$!
    fail=0; for p in $p1 $p2 $p3; do wait "$p" || fail=1; done
    [ $fail = 0 ] || { log "a run chain failed; see above"; exit 1; }
  fi

  log "[2/5] paper 2 (icist_2) tables, numbers and figures"
  step paper_tables/main "$PY" -m src.eval.paper_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --out "$ROOT/paper-tables/main" --latex-out "$ROOT/icist_2_tables" || return 1
  step paper_tables/other "$PY" -m src.eval.paper_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --other-scope --out "$ROOT/paper-tables/other" || return 1

  log "[3/5] paper 1 (icist_1) tables on the full collections"
  step paper1_tables "$PY" -m src.eval.paper1_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --sample "$ROOT/$RUN_P1" --n-perm 100000 --out "$ROOT/paper1-tables" --latex-out "$ROOT/icist_1_tables" || return 1

  log "[4/5] journal additions and README"
  if [ "${JOURNAL:-1}" = 1 ]; then
    step ir_metrics/corpus "$PY" -m src.eval.ir_metrics "$ROOT/$RUN_CORPUS" || return 1
    step ir_metrics/doc "$PY" -m src.eval.ir_metrics "$ROOT/$RUN_DOC" || return 1
    step dataset_counts "$PY" -m src.eval.dataset_counts "$ROOT/$RUN_CORPUS" || return 1
    step cuad_categories "$PY" -m src.eval.cuad_categories "$ROOT/$RUN_DOC" || return 1
    step error_sample "$PY" -m src.eval.error_sample --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --out "$ROOT/o11" || return 1
    step expansion/cuad "$PY" -m src.eval.expansion "$ROOT/$RUN_DOC" --dataset cuad --chunking naive rcts struct_a || return 1
    step expansion/legalbenchrag "$PY" -m src.eval.expansion "$ROOT/$RUN_CORPUS" --dataset legalbenchrag --chunking naive rcts struct_a || return 1
    step expansion_stats/cuad "$PY" -m src.eval.expansion_stats "$ROOT/$RUN_DOC" || return 1
    step expansion_stats/legalbenchrag "$PY" -m src.eval.expansion_stats "$ROOT/$RUN_CORPUS" || return 1
  else
    log "JOURNAL=0: journal additions skipped"
  fi
  step readme "$PY" -m src.eval.readme --runs "$ROOT" --paper1 "$ROOT/icist_1_tables/numbers.tex" \
    --paper2 "$ROOT/icist_2_tables/numbers.tex" --out "$ROOT/README.md" --figures-out "$ROOT/docs-figures" \
    --log "$ROOT/readme.log" || return 1

  log "[5/5] compare with the committed paper tables and the earlier run tables"
  if compare_all "$ROOT"; then log "all reproduced files match (identical or same numbers)"; else
    log "some files differ or are missing: see $ROOT/compare/"; fi
  log "=== tables mode done: $ROOT"
}

full_mode() {
  LOG="${LOG:-runs/reproduce-full.log}"
  mkdir -p runs
  log "=== full mode: setup, data, tests, O1 run, paper 2 runs, then tables"
  step setup bash scripts/run_linux.sh setup || return 1
  step data bash scripts/run_linux.sh data || return 1
  step test bash scripts/run_linux.sh test || return 1
  step o1 bash scripts/run_linux.sh o1 || return 1          # runs/paper1-repro (+ comparison with paper 1)
  step paper2 bash scripts/run_linux.sh paper2 || return 1  # runs/paper2-corpus and runs/paper2-doc
  # paper2-doc from scratch with the fixed code already has correct hybrids;
  # the paper reads it under the name paper2-doc-fixed (see CLAUDE.md, Odluke).
  if [ ! -e "runs/$RUN_DOC" ]; then ln -s paper2-doc "runs/$RUN_DOC"; log "runs/$RUN_DOC -> paper2-doc"; fi
  tables_mode
}

case "${1:-}" in
  tables) tables_mode || { log "tables mode stopped"; exit 1; } ;;
  full) full_mode || { log "full mode stopped"; exit 1; } ;;
  compare)
    ROOT="${2:?usage: reproduce.sh compare <root>}"; LOG="${LOG:-runs/reproduce-tables.log}"
    compare_all "$ROOT" ;;
  *) sed -n '2,28p' "$0"; exit 2 ;;
esac
