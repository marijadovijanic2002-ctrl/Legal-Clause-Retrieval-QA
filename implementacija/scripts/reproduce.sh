#!/usr/bin/env bash
# One command for every table, statistic and number of papers 1 and 2 and of the journal article
# (plan step O13.5). From implementacija/:
#
#   bash scripts/reproduce.sh tables   # from the run logs already in runs/ (CPU only, 1-1.5 hours)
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
#   <root>/<analysis>/, <root>/<analysis>.log                  journal analyses, named as in runs/
#   <root>/annotations, <root>/configs, <root>/data            files derived from the returned labels,
#                                                              the A3 stop-list and the O9 pairs
#   <root>/journal-tables, <root>/journal_tables_latex         journal_tables (as runs/journal-tables-v29)
#                                                              and what goes to journal/tables
#   <root>/o11, <root>/README.md, <root>/docs-figures          error sample, README build
#   <root>/compare/*.txt                                       reproduced vs committed / earlier
#
# Then it compares the paper folders with the committed icist_1/tables,
# icist_2/tables and journal/tables, and each recomputed folder with the one in runs/.
#
# Stages of "tables": [1/6] tables and statistics of the three main runs (in parallel),
# [2/6] paper 2, [3/6] paper 1, [4/6] journal analyses (8 lanes, JOBS at once),
# [5/6] journal_tables and the other journal table generators, then the README,
# [6/6] the comparison. The journal's inputs are checked before anything runs.
#
# Journal stage (JOURNAL=1, the default). What needed a GPU is taken as logged
# and only read: the candidate logs and scores of the O7, O9 and O10 runs, the
# rescoring runs (rerank_compare --rescored-from recomputes their tables from
# the logged scores) and the trained models' training_run.json. The returned
# human labels in annotations/ are inputs; kappas, merged labels, the A3
# stop-list and the O9 training pairs are recomputed from them. No model is
# run: model_sizes only counts parameters from the local Hugging Face cache.
#
# Settings (environment):
#   REPRO_ROOT   output root (default runs/repro-<YYYYmmdd-HHMMSS>)
#   RUNS_SRC     where the run logs are (default runs)
#   JOURNAL=0    papers 1 and 2 and the README only (no journal stage)
#   JOURNAL_REF  journal_tables output in RUNS_SRC to compare with (default journal-tables-v29)
#   JOBS         journal lanes at once (default 4; each lane runs its steps one after another)
#   MIN_FREE_GB  start another lane only with this much memory available (default 16)
#   PARALLEL=1   everything one after another (default: the three runs and the journal lanes in parallel)
#
# Log: runs/reproduce-tables.log (or runs/reproduce-full.log), appended line by line;
# every step logs its duration and peak memory (max RSS).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

VENV="${VENV:-$HOME/.venvs/legal-clause-rag}"
PY="$VENV/bin/python"
export PYTHONUNBUFFERED=1
# Figures carry a fixed creation date, so a later reproduction gives the same PDF bytes.
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1798761600}"

RUNS_SRC="${RUNS_SRC:-runs}"
RUN_P1=paper1-repro
RUN_CORPUS=paper2-corpus
RUN_DOC=paper2-doc-fixed
# Journal: first-stage runs of O7 (new encoders) and O9 (trained encoders) and
# the bge-reranker runs over O7, whose logs are read like those of the main runs.
O7_RUNS=(o7-corpus o7-doc)
O7_RERANK_RUNS=(o7-corpus-rerank o7-doc-rerank)
O9_RUNS=(o9-eval-corpus o9-eval-doc)
SEEDS=(42 43 44)
JOURNAL_REF="${JOURNAL_REF:-journal-tables-v29}"

log() { echo "$(date '+%F %T') reproduce: $*" | tee -a "$LOG"; }

# step <name> <command...>: runs one command, its output to the log line by line,
# then its duration and, for a program (not a shell function), its peak memory.
step() {
  local name="$1"; shift
  log "start $name: $*"
  local t0=$SECONDS rss_file="" cmd=("$@") ok=0 rss=""
  if [ -x /usr/bin/time ] && [ "$(type -t "$1")" = file ]; then
    rss_file=$(mktemp)
    cmd=(/usr/bin/time -f %M -o "$rss_file" "$@")
  fi
  if "${cmd[@]}" 2>&1 | while IFS= read -r line; do printf '[%s] %s\n' "$name" "$line"; done >> "$LOG"; then ok=1; fi
  if [ -n "$rss_file" ]; then
    local kb; kb=$(tail -n 1 "$rss_file" 2>/dev/null || true)
    [[ "$kb" =~ ^[0-9]+$ ]] && rss=", max RSS $((kb / 1024)) MB"
    rm -f "$rss_file"
  fi
  if [ $ok = 1 ]; then
    log "done $name ($((SECONDS - t0)) s$rss)"
  else
    log "FAILED $name ($((SECONDS - t0)) s$rss)"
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

# --- journal --------------------------------------------------------------------------------

# The files derived from the returned labels, under <root> as in the repository
# (kappas, merged and settled span types, the A3 stop-list), a view of
# annotations/a1 with the recomputed kappas, and the journal's run folders.
journal_prepare() {
  local odg=annotations/a1/odgovori a1="$ROOT/annotations/a1" f run
  mkdir -p "$a1" "$ROOT/configs" "$ROOT/a3-extraction"
  step a1/kappa_pilot "$PY" -m src.annotation.span_types kappa "$odg/pilot_anotator_1.xlsx" "$odg/pilot_anotator_2.xlsx" \
    --out "$a1/kappa_pilot.csv" --log "$ROOT/a1-kappa.log" || return 1
  step a1/kappa_main "$PY" -m src.annotation.span_types kappa "$odg/drugo_oznacavanje_50.xlsx" "$odg/glavna_anotacija.xlsx" \
    --out "$a1/kappa_glavna_50.csv" --log "$ROOT/a1-kappa.log" || return 1
  step a1/kappa_expert "$PY" -m src.annotation.span_types kappa "$odg/pravnik.xlsx" "$odg/glavna_anotacija.xlsx" \
    --out "$a1/kappa_pravnik.csv" --log "$ROOT/a1-kappa.log" || return 1
  step a1/merge "$PY" -m src.annotation.span_types merge annotations/a1/pilot_konacno.csv "$odg/glavna_anotacija.xlsx" \
    --out "$ROOT/annotations/span_types.csv" --log "$ROOT/a1-merge.log" || return 1
  step a1/resolve "$PY" -m src.annotation.span_types resolve --types "$ROOT/annotations/span_types.csv" \
    --decisions "$odg/neslaganja_odluke.xlsx" --out "$ROOT/annotations/span_types_resolved.csv" --log "$ROOT/a1-resolve.log" || return 1
  step a3/stoplist "$PY" -m src.chunking.stoplist --xlsx annotations/a3/stop_lista_odluka.xlsx \
    --out "$ROOT/configs/a3_stoplist.yaml" || return 1
  for f in odgovori pilot_konacno.csv sample.csv; do ln -s "$(realpath "annotations/a1/$f")" "$a1/$f"; done
  for run in "${O7_RUNS[@]}" "${O7_RERANK_RUNS[@]}" "${O9_RUNS[@]}"; do prepare_run "$run"; done
  log "prepared ${O7_RUNS[*]} ${O7_RERANK_RUNS[*]} ${O9_RUNS[*]} (candidates linked) and the derived annotation files"
}

# rescored <run> <rerank_compare options>: the tables of an earlier rescoring run
# (GPU) recomputed from its logged scores, with the options it was run with.
rescored() {
  local run="$1"; shift
  [ -d "$RUNS_SRC/$run/candidates" ] || { log "missing $RUNS_SRC/$run/candidates"; return 1; }
  step "$run" "$PY" -m src.eval.rerank_compare "$@" --n-perm 100000 --rescored-from "$RUNS_SRC/$run" --out "$ROOT/$run"
}

# O9 training pairs (CPU): their statistics are the JSON that runs/o9-pairs.log starts with.
o9_pairs() {
  # src.training.pairs writes a new test split when splits/o9_test.json is missing.
  [ -f splits/o9_test.json ] || { echo "splits/o9_test.json is missing"; return 1; }
  "$PY" -m src.training.pairs --output-dir "$ROOT/data/processed/legal_sbert" > "$ROOT/o9-pairs.log" &&
    echo PAIRS_DONE >> "$ROOT/o9-pairs.log"
}

# Lanes: each runs its steps one after another; lanes are independent of each other.

# 100k-permutation statistics of the O7 and O9 first-stage runs (the most memory), one at a time.
journal_lane_stats() {
  local run
  for run in "${O7_RUNS[@]}" "${O9_RUNS[@]}"; do
    step "$run/stats-perm100k" "$PY" -m src.eval.stats "$ROOT/$run" --n-perm 100000 --out-dir "$ROOT/$run/tables-perm100k" || return 1
  done
}

# O11 error analysis: sample, automatic indicators, by span type, manual labels.
journal_lane_errors() {
  step error_sample "$PY" -m src.eval.error_sample --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --out "$ROOT/o11" || return 1
  step error_causes "$PY" -m src.eval.error_causes --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --out "$ROOT/o11-causes" || return 1
  step error_types "$PY" -m src.eval.error_types --types "$ROOT/annotations/span_types.csv" --causes "$ROOT/o11-causes" \
    --out "$ROOT/o11-types" --log "$ROOT/o11-types.log" || return 1
  step error_types/resolved "$PY" -m src.eval.error_types --types "$ROOT/annotations/span_types_resolved.csv" \
    --causes "$ROOT/o11-causes" --out "$ROOT/o11-types-resolved" --log "$ROOT/o11-types-resolved.log" || return 1
  step error_labels "$PY" -m src.eval.error_labels --auto "$ROOT/o11-causes" --out "$ROOT/o11-manual" --log "$ROOT/o11-manual.log" || return 1
}

# The tables of the rescoring runs (O10 legal reranker, A2 and O11 query-template ablations) from their logged scores.
journal_lane_rescored() {
  local s scope src
  for s in "${SEEDS[@]}"; do
    rescored "o10-minilm-seed$s" --model "models/legal_reranker/split/minilm-seed$s" \
      --source "legalbenchrag=$ROOT/$RUN_CORPUS" --source "cuad=$ROOT/$RUN_DOC" || return 1
    rescored "o10-o9-minilm-seed$s" --config configs/legal_reranker_o9.yaml --model "models/legal_reranker/split/minilm-seed$s" \
      --source "legalbenchrag=$ROOT/o9-eval-corpus" --source "cuad=$ROOT/o9-eval-doc" || return 1
    rescored "o10-o7-minilm-seed$s" --model "models/legal_reranker/split/minilm-seed$s" \
      --source "legalbenchrag=$ROOT/o7-corpus" --source "cuad=$ROOT/o7-doc" \
      --retrievers dense_bge dense_e5 dense_gte hybrid_bge hybrid_e5 hybrid_gte || return 1
  done
  rescored a2-template-ablation --model cross-encoder/ms-marco-MiniLM-L-6-v2 --datasets cuad --source "cuad=$ROOT/$RUN_DOC" \
    --chunkings naive struct_a --all-queries --query-rewrite cuad_details --label msmarco_details || return 1
  for scope in doc corpus; do
    src=$RUN_DOC; [ $scope = corpus ] && src=$RUN_CORPUS
    rescored "o11-lbr-template-ablation-$scope" --model cross-encoder/ms-marco-MiniLM-L-6-v2 --datasets legalbenchrag \
      --source "legalbenchrag=$ROOT/$src" --chunkings naive struct_a --all-queries --query-rewrite lbr_core \
      --label msmarco_core || return 1
    step "o11-lbr-template-ablation-$scope/template_ablation" "$PY" -m src.eval.template_ablation \
      "$ROOT/o11-lbr-template-ablation-$scope" --n-perm 100000 || return 1
  done
  step o7-corpus-rerank/reranker_compare "$PY" -m src.eval.reranker_compare "$ROOT/o7-corpus" "$ROOT/o7-corpus-rerank" \
    --labels minilm bge --n-perm 100000 --out "$ROOT/o7-corpus-rerank/tables-rerankers" || return 1
}

# A3 second run (stop-list and preamble rule): expansion, its statistics, by span type.
journal_lane_a3_v2() {
  local ds run
  for ds in cuad legalbenchrag; do
    run=$RUN_DOC; [ $ds = legalbenchrag ] && run=$RUN_CORPUS
    step "expansion-v2/$ds" "$PY" -m src.eval.expansion "$ROOT/$run" --dataset $ds --chunking naive rcts struct_a \
      --modes none defs defs_stoplist defs_stop_only defs_preamble_only --stoplist "$ROOT/configs/a3_stoplist.yaml" \
      --out-dir "$ROOT/$run/expansion-v2" || return 1
    step "expansion_stats-v2/$ds" "$PY" -m src.eval.expansion_stats "$ROOT/$run" --expansion-dir "$ROOT/$run/expansion-v2" || return 1
  done
  step expansion_types-v2 "$PY" -m src.eval.expansion_types --types "$ROOT/annotations/span_types.csv" \
    --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --stored-corpus "$ROOT/$RUN_CORPUS/expansion-v2" \
    --stored-doc "$ROOT/$RUN_DOC/expansion-v2" --out "$ROOT/a3-expansion-types-v2" --log "$ROOT/a3-expansion-types-v2.log" || return 1
  step expansion_types-v2/resolved "$PY" -m src.eval.expansion_types --types "$ROOT/annotations/span_types_resolved.csv" \
    --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --stored-corpus "$ROOT/$RUN_CORPUS/expansion-v2" \
    --stored-doc "$ROOT/$RUN_DOC/expansion-v2" --out "$ROOT/a3-expansion-types-v2-resolved" \
    --log "$ROOT/a3-expansion-types-v2-resolved.log" || return 1
}

# Tables of the O7 and O9 runs, the O9 analyses (pairs, 2x2, repeated questions), O7 rerankers on CUAD.
journal_lane_o7o9() {
  local run
  for run in "${O7_RUNS[@]}" "${O9_RUNS[@]}"; do
    step "$run/tables" "$PY" -m src.eval.tables "$ROOT/$run" || return 1
  done
  step o9_pairs o9_pairs || return 1
  step o9_tables "$PY" -m src.eval.o9_tables "$ROOT/o9-eval-corpus" "$ROOT/o9-eval-doc" --n-perm 100000 --out "$ROOT/o9-tables" || return 1
  step o9_question_clusters "$PY" -m src.eval.o9_question_clusters "$ROOT/o9-eval-corpus" "$ROOT/o9-eval-doc" \
    --train-pairs "$ROOT/data/processed/legal_sbert/split/train.jsonl" --o9-tables "$ROOT/o9-tables" --n-perm 100000 \
    --out "$ROOT/o9-question-clusters-v2" || return 1
  step o7-doc-rerank/reranker_compare "$PY" -m src.eval.reranker_compare "$ROOT/o7-doc" "$ROOT/o7-doc-rerank" \
    --labels minilm bge --n-perm 100000 --out "$ROOT/o7-doc-rerank/tables-rerankers" || return 1
}

# A3 first run (definitions and references): expansion, its statistics, by span type.
journal_lane_a3() {
  step expansion/cuad "$PY" -m src.eval.expansion "$ROOT/$RUN_DOC" --dataset cuad --chunking naive rcts struct_a || return 1
  step expansion/legalbenchrag "$PY" -m src.eval.expansion "$ROOT/$RUN_CORPUS" --dataset legalbenchrag --chunking naive rcts struct_a || return 1
  step expansion_stats/cuad "$PY" -m src.eval.expansion_stats "$ROOT/$RUN_DOC" || return 1
  step expansion_stats/legalbenchrag "$PY" -m src.eval.expansion_stats "$ROOT/$RUN_CORPUS" || return 1
  step expansion_types "$PY" -m src.eval.expansion_types --types "$ROOT/annotations/span_types.csv" \
    --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --out "$ROOT/a3-expansion-types" --log "$ROOT/a3-expansion-types.log" || return 1
  step expansion_types/resolved "$PY" -m src.eval.expansion_types --types "$ROOT/annotations/span_types_resolved.csv" \
    --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --out "$ROOT/a3-expansion-types-resolved" \
    --log "$ROOT/a3-expansion-types-resolved.log" || return 1
}

# Analyses of the main runs (O6, O5, A2, O4.3, robustness checks).
journal_lane_runs() {
  local b
  step ir_metrics/corpus "$PY" -m src.eval.ir_metrics "$ROOT/$RUN_CORPUS" || return 1
  step ir_metrics/doc "$PY" -m src.eval.ir_metrics "$ROOT/$RUN_DOC" || return 1
  step dataset_counts "$PY" -m src.eval.dataset_counts "$ROOT/$RUN_CORPUS" --out "$ROOT/$RUN_CORPUS/dataset_counts_lengths.csv" || return 1
  step cuad_categories "$PY" -m src.eval.cuad_categories "$ROOT/$RUN_DOC" || return 1
  for b in 500 2500 5000; do
    step "subsets/b$b" "$PY" -m src.eval.subsets "$ROOT/$RUN_CORPUS" --budget "$b" --n-perm 100000 \
      --out-dir "$ROOT/$RUN_CORPUS/tables-perm100k-subsets-budgets/b$b" || return 1
  done
  step zero_coverage/legalbenchrag "$PY" -m src.eval.zero_coverage "$ROOT/$RUN_CORPUS" --dataset legalbenchrag \
    --out "$ROOT/zero-coverage/legalbenchrag-corpus.csv" || return 1
  step zero_coverage/cuad "$PY" -m src.eval.zero_coverage "$ROOT/$RUN_DOC" --dataset cuad --out "$ROOT/zero-coverage/cuad-document.csv" || return 1
  step question_clusters "$PY" -m src.eval.question_clusters --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --n-perm 100000 --out "$ROOT/question-clusters" || return 1
  step macro_sources "$PY" -m src.eval.macro_sources "$ROOT/$RUN_CORPUS" --out "$ROOT/macro-sources" --log "$ROOT/macro-sources.log" || return 1
  step rerank_lift "$PY" -m src.eval.rerank_lift --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" --out "$ROOT/rerank-lift" || return 1
  step a2_expert_checks "$PY" scripts/a2_expert_checks.py --doc "$ROOT/$RUN_DOC" --out "$ROOT/a2-expert-checks" \
    --log "$ROOT/a2-expert-checks.log" || return 1
  step a2_lawyer_word_check "$PY" scripts/a2_lawyer_word_check.py --doc "$ROOT/$RUN_DOC" --out "$ROOT/a2-lawyer-word-check.log" || return 1
}

# Analyses of the returned labels (A1, A4, O8.3, A3.4), the A3 extraction and the O7 model sizes.
journal_lane_labels() {
  local odg=annotations/a1/odgovori labels=(annotations/a1/pilot_konacno.csv annotations/a1/odgovori/glavna_anotacija.xlsx)
  local qt=(src.annotation.qualification_test)
  step a1/qualification "$PY" -m "${qt[@]}" analyze --labels "${labels[@]}" --out-dir "$ROOT/a1-qualification" \
    --log "$ROOT/a1-qualification.log" || return 1
  step a1/reliability "$PY" -m "${qt[@]}" reliability "$odg/drugo_oznacavanje_50.xlsx" "$odg/glavna_anotacija.xlsx" --only-second \
    --out-dir "$ROOT/a1-qualification" --log "$ROOT/a1-reliability.log" || return 1
  step a1/reliability-expert "$PY" -m "${qt[@]}" reliability "$odg/pravnik.xlsx" "$odg/glavna_anotacija.xlsx" \
    --out-dir "$ROOT/a1-expert" --log "$ROOT/a1-reliability.log" || return 1
  step a1/qualification-expert "$PY" -m "${qt[@]}" analyze --labels "${labels[@]}" --override "$odg/pravnik.xlsx" \
    --out-dir "$ROOT/a1-qualification-expert" --log "$ROOT/a1-qualification-expert.log" || return 1
  step a1/qualification-resolved "$PY" -m "${qt[@]}" analyze --labels "${labels[@]}" --decisions "$odg/neslaganja_odluke.xlsx" \
    --out-dir "$ROOT/a1-qualification-resolved" --log "$ROOT/a1-qualification-resolved.log" || return 1
  step a1/span_types "$PY" -m src.annotation.type_coverage --labels "${labels[@]}" --out-dir "$ROOT/a1-span-types" \
    --log "$ROOT/a1-span-types.log" || return 1
  step a1/span_types-resolved "$PY" -m src.annotation.type_coverage --labels "${labels[@]}" --decisions "$odg/neslaganja_odluke.xlsx" \
    --out-dir "$ROOT/a1-span-types-resolved" --log "$ROOT/a1-span-types-resolved.log" || return 1
  step a4/usability "$PY" -m src.annotation.usability analyze annotations/a4/odgovori/ocene.xlsx --key annotations/a4/kljuc.csv \
    --out-dir "$ROOT/a4-usability" --log "$ROOT/a4-usability-analyze.log" || return 1
  step a4/comments "$PY" -m src.annotation.usability_comments "$ROOT/a4-usability" --log "$ROOT/a4-usability-comments.log" || return 1
  step o83/score "$PY" -m src.chunking.boundary_review score --out annotations/o83/odgovori/o8_3_provera_granica/boundaries \
    --csv-dir "$ROOT/o83-score" --log "$ROOT/o83-score-tables.log" || return 1
  step a3/definitions_check "$PY" -m src.annotation.definitions_check score --returned annotations/a3/provera_definicija/odgovori \
    --out-dir "$ROOT/a3-definitions-check" --log "$ROOT/a3-definitions-check.log" || return 1
  step a3/extraction "$PY" -m src.chunking.definitions --dataset cuad --out "$ROOT/a3-extraction/cuad_stats_v2.csv" \
    --export "$ROOT/a3-extraction/cuad_extraction_v2.jsonl" || return 1
  # Parameter counts of the O7 models from the local Hugging Face cache (no download).
  step o7/model_sizes env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" -m src.eval.model_sizes --out "$ROOT/o7-models" \
    --log "$ROOT/o7-models.log" --rerank-config configs/o7_rerank.yaml || return 1
}

# Longest first, so that JOBS lanes at once finish close together (minutes from the logs of the runs).
JOURNAL_LANES=(journal_lane_errors journal_lane_rescored journal_lane_stats journal_lane_a3_v2
               journal_lane_o7o9 journal_lane_a3 journal_lane_runs journal_lane_labels)

mem_available_gb() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }

# run_lanes <function...>: at most JOBS at once (PARALLEL=1: one by one), and another lane
# only while MIN_FREE_GB (default 16) of memory is available. A failed lane does not stop
# the others; run_lanes fails once all have ended.
run_lanes() {
  local max="${JOBS:-4}" min_free="${MIN_FREE_GB:-16}" fail=0 lane running=0 done_pid st
  local -A name_of=()
  [ "${PARALLEL:-0}" = 1 ] && max=1
  lane_ended() {
    st=0; wait -n -p done_pid || st=$?
    running=$((running - 1))
    if [ "$st" = 0 ]; then log "lane ${name_of[$done_pid]} done"; else fail=1; log "lane ${name_of[$done_pid]} FAILED (exit $st)"; fi
  }
  for lane in "$@"; do
    [ $running -lt "$max" ] || lane_ended
    while [ $running -gt 0 ] && [ "$(mem_available_gb)" -lt "$min_free" ]; do
      log "$(mem_available_gb) GB of memory available (MIN_FREE_GB $min_free): $lane waits for a lane to end"
      lane_ended
    done
    log "lane $lane started ($(mem_available_gb) GB of memory available)"
    "$lane" & name_of[$!]=$lane
    running=$((running + 1))
  done
  while [ $running -gt 0 ]; do lane_ended; done
  return $fail
}

# The journal's inputs that tables mode does not make: logs of the GPU runs, the trained
# models' training_run.json, the returned labels and their translations, the configs read.
# Checked before anything runs.
journal_inputs_missing() {
  local run s missing=()
  for run in "${O7_RUNS[@]}" "${O7_RERANK_RUNS[@]}" "${O9_RUNS[@]}" a2-template-ablation \
             o11-lbr-template-ablation-doc o11-lbr-template-ablation-corpus; do
    [ -d "$RUNS_SRC/$run/candidates" ] || missing+=("$RUNS_SRC/$run/candidates")
  done
  for s in "${SEEDS[@]}"; do
    for run in "o10-minilm-seed$s" "o10-o9-minilm-seed$s" "o10-o7-minilm-seed$s"; do
      [ -d "$RUNS_SRC/$run/candidates" ] || missing+=("$RUNS_SRC/$run/candidates")
    done
    [ -f "models/legal_reranker/split/minilm-seed$s/training_run.json" ] || missing+=("models/legal_reranker/split/minilm-seed$s")
  done
  for f in splits/o9_test.json models/legal_sbert/split configs/legal_sbert.yaml configs/legal_reranker_o9.yaml \
           configs/o7_rerank.yaml annotations/a1/pilot_konacno.csv annotations/a1/sample.csv annotations/a1/pilot_anotator_1.csv \
           annotations/a1/odgovori/{pilot_anotator_1,pilot_anotator_2,drugo_oznacavanje_50,glavna_anotacija,pravnik,neslaganja_odluke}.xlsx \
           annotations/a2/example_flags.csv annotations/a3/stop_lista_odluka.xlsx annotations/a3/provera_definicija/odgovori \
           annotations/a4/odgovori/ocene.xlsx annotations/a4/kljuc.csv annotations/a4/komentari_en.csv \
           annotations/a7/posledice_en.csv annotations/a7/odgovori/A7_posledice.xlsx annotations/o11/demoted.csv \
           annotations/o11/missed.csv annotations/o11/odgovori/potisnuti.xlsx annotations/o11/odgovori/promaseni.xlsx \
           annotations/o11/komentari_en.csv annotations/o83/odgovori/o8_3_provera_granica/boundaries; do
    [ -e "$f" ] || missing+=("$f")
  done
  [ ${#missing[@]} = 0 ] && return 1
  printf '%s\n' "${missing[@]}"
}

journal_analyses() {
  journal_prepare || return 1
  run_lanes "${JOURNAL_LANES[@]}" || { log "a journal lane failed; see above"; return 1; }
}

# journal_tables with every input from <root> (the final command of runs/journal-tables-v29.log,
# its defaults spelled out), then the tables made by the other generators.
journal_outputs() {
  local J="$ROOT/journal_tables_latex"
  step journal_tables "$PY" -m src.eval.journal_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --sample "$ROOT/$RUN_P1" --lift "$ROOT/rerank-lift/per_setting.csv" --template "$ROOT/a2-template-ablation" \
    --lawyer-log "$ROOT/a2-lawyer-word-check.log" --dataset-counts "$ROOT/$RUN_CORPUS/dataset_counts_lengths.csv" \
    --o10 "$ROOT"/o10-minilm-seed{42,43,44} --zero-coverage "$ROOT/zero-coverage" \
    --subsets-budgets "$ROOT/$RUN_CORPUS/tables-perm100k-subsets-budgets" --question-clusters "$ROOT/question-clusters" \
    --macro-sources "$ROOT/macro-sources" --a1-dir "$ROOT/annotations/a1" --a1-qualification "$ROOT/a1-qualification" \
    --a1-span-types "$ROOT/a1-span-types" --a1-main-kappa "$ROOT/annotations/a1/kappa_glavna_50.csv" \
    --a1-main-files annotations/a1/odgovori/drugo_oznacavanje_50.xlsx annotations/a1/odgovori/glavna_anotacija.xlsx \
    --a1-expert-kappa "$ROOT/annotations/a1/kappa_pravnik.csv" --a1-expert "$ROOT/a1-expert" \
    --a1-expert-files annotations/a1/odgovori/pravnik.xlsx annotations/a1/odgovori/glavna_anotacija.xlsx \
    --a1-qualification-expert "$ROOT/a1-qualification-expert" --a1-qualification-resolved "$ROOT/a1-qualification-resolved" \
    --a1-decisions annotations/a1/odgovori/neslaganja_odluke.xlsx --a1-span-types-resolved "$ROOT/a1-span-types-resolved" \
    --o11-types-resolved "$ROOT/o11-types-resolved" --a3-types-resolved "$ROOT/a3-expansion-types-resolved" \
    --a3-types-v2-resolved "$ROOT/a3-expansion-types-v2-resolved" --a2-checks "$ROOT/a2-expert-checks" \
    --a3-stats "$ROOT/a3-extraction/cuad_stats_v2.csv" --o9-split splits/o9_test.json --o9-pairs-log "$ROOT/o9-pairs.log" \
    --o9-models models/legal_sbert/split --o9-tables "$ROOT/o9-tables" --o9-runs "$ROOT/o9-eval-corpus" "$ROOT/o9-eval-doc" \
    --o9-question-clusters "$ROOT/o9-question-clusters-v2" --o10-o9-runs "$ROOT"/o10-o9-minilm-seed{42,43,44} \
    --o10-o7-runs "$ROOT"/o10-o7-minilm-seed{42,43,44} --o7-corpus "$ROOT/o7-corpus" --o7-doc "$ROOT/o7-doc" \
    --o7-rerank-corpus "$ROOT/o7-corpus-rerank" --o7-rerank-doc "$ROOT/o7-doc-rerank" --o7-models "$ROOT/o7-models" --o7-ties \
    --o11-causes "$ROOT/o11-causes" --o11-types "$ROOT/o11-types" --a3-types "$ROOT/a3-expansion-types" \
    --expansion-v2 expansion-v2 --a3-types-v2 "$ROOT/a3-expansion-types-v2" --a3-stoplist "$ROOT/configs/a3_stoplist.yaml" \
    --a3-stoplist-xlsx annotations/a3/stop_lista_odluka.xlsx --a4-usability "$ROOT/a4-usability" \
    --a4-translations annotations/a4/komentari_en.csv --o11-manual "$ROOT/o11-manual" \
    --o11-translations annotations/o11/komentari_en.csv --o83 "$ROOT/o83-score" --a3-defcheck "$ROOT/a3-definitions-check" \
    --o11-template "$ROOT/o11-lbr-template-ablation-doc" "$ROOT/o11-lbr-template-ablation-corpus" \
    --out "$ROOT/journal-tables" --latex-out "$J" || return 1
  journal_examples
}

# The journal tables of the other generators, next to journal_tables' in <root>/journal_tables_latex.
journal_examples() {
  local J="$ROOT/journal_tables_latex"
  mkdir -p "$J"
  # A2 examples per CUAD category (with the legal expert's flags), from journal_tables' template effects.
  step category_examples "$PY" -m src.eval.category_examples --doc "$ROOT/$RUN_DOC" \
    --template-effects "$ROOT/journal-tables/template_category_effects.csv" --expert-flags annotations/a2/example_flags.csv \
    --out "$ROOT/category-examples-expert" --latex-out "$ROOT/category-examples-expert/results_category_examples.tex" \
    --numbers-out "$ROOT/category-examples-expert/category_examples_numbers.tex" --log "$ROOT/category-examples-expert.log" || return 1
  cp -p "$ROOT/category-examples-expert/results_category_examples.tex" "$ROOT/category-examples-expert/category_examples_numbers.tex" \
    "$J/" || return 1
  # A7 misses: candidates and selection, then the expert's verdicts in the journal layout (runs/...-journal-v7).
  step miss_examples "$PY" -m src.eval.miss_examples --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --out "$ROOT/a7-miss-examples" --log "$ROOT/a7-miss-examples.log" || return 1
  step miss_examples/expert "$PY" -m src.eval.miss_examples --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --reuse-from "$ROOT/a7-miss-examples" --out "$ROOT/a7-miss-examples-expert-journal-v7" \
    --expert annotations/a7/posledice_en.csv --expert-xlsx annotations/a7/odgovori/A7_posledice.xlsx \
    --latex-out "$J/discussion_misses.tex" --log "$ROOT/a7-miss-examples-expert.log" || return 1
  # A1 guideline examples (appendix).
  step guideline_examples "$PY" -m src.annotation.guideline_examples --latex-out "$J/appendix_a1_examples.tex" \
    --log "$ROOT/a1-guideline-examples.log" || return 1
}

# Paths that the reproduction writes into its outputs (settings.json, logs) are read as
# those of the repository and of runs/; provenance that changes with every run is left out.
alias_opts() {
  local r="$1"
  printf '%s\n' --alias "$r/annotations/=annotations/" --alias "$r/configs/=configs/" --alias "$r/data/=data/" \
    --alias "$r/=runs/" --ignore-keys git command created_at environment
}

# cmp_to <name> <reference> <reproduced> [compare_outputs options]: report in <root>/compare/<name>.txt.
cmp_to() {
  local name="$1" ref="$2" rep="$3"; shift 3
  if [ ! -e "$ref" ]; then log "compare: $name: no reference $ref, skipped"; return 0; fi
  "$PY" scripts/compare_outputs.py "$ref" "$rep" "$@" > "$CMP/$name.txt" 2>&1
}

compare_journal() {
  local root="$1" status=0 d f run s A
  mapfile -t A < <(alias_opts "$root")
  log "compare: journal tables (journal/tables) and the journal folders"
  cmp_to journal ../journal/tables "$root/journal_tables_latex" "${A[@]}" || status=1
  cmp_to journal-tables "$RUNS_SRC/$JOURNAL_REF" "$root/journal-tables" "${A[@]}" || status=1
  cmp_to annotations annotations "$root/annotations" \
    --only span_types.csv span_types_resolved.csv kappa_pilot.csv kappa_glavna_50.csv kappa_pravnik.csv || status=1
  cmp_to configs configs/a3_stoplist.yaml "$root/configs/a3_stoplist.yaml" || status=1
  cmp_to o9-pairs-data data/processed/legal_sbert/split "$root/data/processed/legal_sbert/split" "${A[@]}" || status=1
  for f in o9-pairs.log a2-lawyer-word-check.log; do
    cmp_to "${f%.log}" "$RUNS_SRC/$f" "$root/$f" "${A[@]}" || status=1
  done
  for d in macro-sources zero-coverage question-clusters rerank-lift a2-expert-checks o11-causes o11-types \
           o11-types-resolved o11-manual a1-qualification a1-expert a1-qualification-expert a1-qualification-resolved \
           a1-span-types a1-span-types-resolved a4-usability o83-score a3-definitions-check o7-models o9-tables \
           o9-question-clusters-v2 a3-expansion-types a3-expansion-types-resolved a3-expansion-types-v2 \
           a3-expansion-types-v2-resolved category-examples-expert a7-miss-examples a7-miss-examples-expert-journal-v7; do
    [ -d "$root/$d" ] || { log "compare: $d not reproduced"; status=1; continue; }
    cmp_to "$d" "$RUNS_SRC/$d" "$root/$d" "${A[@]}" || status=1
  done
  cmp_to a3-extraction "$RUNS_SRC/a3-extraction" "$root/a3-extraction" --only cuad_stats_v2.csv cuad_extraction_v2.jsonl || status=1
  for run in "${O7_RUNS[@]}" "${O9_RUNS[@]}"; do
    # tables/ also holds the default statistics, rerank_effect and fragmentation, which the journal does not read.
    cmp_to "${run}_tables" "$RUNS_SRC/$run/tables" "$root/$run/tables" \
      --only per_query.csv summary.csv comparisons.csv contrasts.csv best.csv || status=1
    cmp_to "${run}_tables-perm100k" "$RUNS_SRC/$run/tables-perm100k" "$root/$run/tables-perm100k" || status=1
  done
  for run in "${O7_RERANK_RUNS[@]}"; do
    cmp_to "${run}_tables-rerankers" "$RUNS_SRC/$run/tables-rerankers" "$root/$run/tables-rerankers" || status=1
  done
  for s in "${SEEDS[@]}"; do
    for run in "o10-minilm-seed$s" "o10-o9-minilm-seed$s" "o10-o7-minilm-seed$s"; do
      cmp_to "${run}_tables" "$RUNS_SRC/$run/tables" "$root/$run/tables" || status=1
    done
  done
  for run in a2-template-ablation o11-lbr-template-ablation-doc o11-lbr-template-ablation-corpus; do
    cmp_to "${run}_tables" "$RUNS_SRC/$run/tables" "$root/$run/tables" || status=1
  done
  return $status
}

compare_all() {
  local root="${1%/}" status=0 A
  CMP="$root/compare"
  mkdir -p "$CMP"
  mapfile -t A < <(alias_opts "$root")
  log "compare: paper 2 tables (icist_2/tables)"
  cmp_to icist_2 ../icist_2/tables "$root/icist_2_tables" || status=1
  log "compare: paper 1 tables (icist_1/tables)"
  cmp_to icist_1 ../icist_1/tables "$root/icist_1_tables" || status=1
  # Files of runs/paper-tables and runs/paper1-tables under older names (figures renumbered and the
  # old paper 1 tables, 18. 12. 2026), which the paper scripts no longer write: stale, not missing.
  local stale=('figure1_budget.*' 'figure2_rerank.*' 'figure3_rerank.*' 'figure4_candidates.*' 'figure_fragmentation.*'
               recall.tex reranking.tex)
  for pair in "paper-tables/main" "paper-tables/other" "paper1-tables"; do
    cmp_to "${pair//\//_}" "$RUNS_SRC/$pair" "$root/$pair" --stale "${stale[@]}" || status=1
  done
  for run in "$RUN_P1" "$RUN_CORPUS" "$RUN_DOC"; do
    for sub in tables tables-perm100k tables-perm100k-subsets-budgets ir_metrics cuad_categories expansion expansion-v2; do
      [ -d "$RUNS_SRC/$run/$sub" ] && [ -d "$root/$run/$sub" ] || continue
      cmp_to "${run}_${sub}" "$RUNS_SRC/$run/$sub" "$root/$run/$sub" "${A[@]}" || status=1
    done
  done
  for f in results.csv dataset_counts_lengths.csv; do
    [ -f "$root/$RUN_CORPUS/$f" ] || continue
    cmp_to "${RUN_CORPUS}_${f%.csv}" "$RUNS_SRC/$RUN_CORPUS/$f" "$root/$RUN_CORPUS/$f" || status=1
  done
  [ -d "$root/o11" ] && { cmp_to o11 annotations/o11 "$root/o11" --only demoted.csv missed.csv || status=1; }
  [ -d "$root/journal-tables" ] && { compare_journal "$root" || status=1; }
  log "compare summary (reference vs reproduced):"
  for f in "$CMP"/*.txt; do
    log "  $(basename "$f" .txt): $(tail -n 1 "$f")"
  done
  return $status
}

tables_mode() {
  ROOT="${REPRO_ROOT:-runs/repro-$(date +%Y%m%d-%H%M%S)}"
  ROOT="${ROOT%/}"
  LOG="${LOG:-runs/reproduce-tables.log}"
  mkdir -p "$(dirname "$LOG")"
  if [ -e "$ROOT" ]; then echo "$ROOT exists; choose a new REPRO_ROOT" >&2; exit 1; fi
  local missing
  if [ "${JOURNAL:-1}" = 1 ] && missing=$(journal_inputs_missing); then
    log "journal inputs missing, nothing done (JOURNAL=0 skips the journal): $(echo "$missing" | tr '\n' ' ')"
    exit 1
  fi
  mkdir -p "$ROOT"
  # CPU only, and nothing is downloaded.
  export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  log "=== tables mode: root $ROOT, run logs from $RUNS_SRC, git $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (dirty)')"
  for run in "$RUN_P1" "$RUN_CORPUS" "$RUN_DOC"; do prepare_run "$run"; done
  log "prepared $RUN_P1, $RUN_CORPUS, $RUN_DOC (candidates linked, nothing written to $RUNS_SRC)"

  log "[1/6] run tables and statistics"
  if [ "${PARALLEL:-0}" = 1 ]; then
    chain_p1 && chain_corpus && chain_doc || { log "a run chain failed; see above"; exit 1; }
  else
    chain_p1 & p1=$!; chain_corpus & p2=$!; chain_doc & p3=$!
    fail=0; for p in $p1 $p2 $p3; do wait "$p" || fail=1; done
    [ $fail = 0 ] || { log "a run chain failed; see above"; exit 1; }
  fi

  log "[2/6] paper 2 (icist_2) tables, numbers and figures"
  step paper_tables/main "$PY" -m src.eval.paper_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --out "$ROOT/paper-tables/main" --latex-out "$ROOT/icist_2_tables" || return 1
  step paper_tables/other "$PY" -m src.eval.paper_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --other-scope --out "$ROOT/paper-tables/other" || return 1

  log "[3/6] paper 1 (icist_1) tables on the full collections"
  step paper1_tables "$PY" -m src.eval.paper1_tables --corpus "$ROOT/$RUN_CORPUS" --doc "$ROOT/$RUN_DOC" \
    --sample "$ROOT/$RUN_P1" --n-perm 100000 --out "$ROOT/paper1-tables" --latex-out "$ROOT/icist_1_tables" || return 1

  if [ "${JOURNAL:-1}" = 1 ]; then
    log "[4/6] journal analyses: ${#JOURNAL_LANES[@]} lanes, ${JOBS:-4} at once$([ "${PARALLEL:-0}" = 1 ] && echo ' (PARALLEL=1: one at a time)')"
    journal_analyses || return 1
    log "[5/6] journal tables, numbers and figures (journal/tables), then the README"
    journal_outputs || return 1
  else
    log "[4/6] and [5/6]: JOURNAL=0, journal skipped; the README"
  fi
  step readme "$PY" -m src.eval.readme --runs "$ROOT" --paper1 "$ROOT/icist_1_tables/numbers.tex" \
    --paper2 "$ROOT/icist_2_tables/numbers.tex" --out "$ROOT/README.md" --figures-out "$ROOT/docs-figures" \
    --log "$ROOT/readme.log" || return 1

  log "[6/6] compare with the committed paper and journal tables and the earlier run outputs"
  if compare_all "$ROOT"; then log "all reproduced files match (identical, same numbers, content or pixels)"; else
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
  # The journal's GPU runs (O7, O9 training and evaluation, O10) are not part of "full":
  # without their logs the journal stage is skipped.
  if [ "${JOURNAL:-1}" = 1 ] && journal_inputs_missing > /dev/null; then
    log "journal inputs missing (GPU runs of O7, O9, O10): JOURNAL=0"; JOURNAL=0
  fi
  tables_mode
}

# Sourced (for checks of single steps), only the functions are defined.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  case "${1:-}" in
    tables) tables_mode || { log "tables mode stopped"; exit 1; } ;;
    full) full_mode || { log "full mode stopped"; exit 1; } ;;
    compare)
      ROOT="${2:?usage: reproduce.sh compare <root>}"; LOG="${LOG:-runs/reproduce-tables.log}"
      compare_all "$ROOT" ;;
    *) awk 'NR > 1 && !/^#/ {exit} NR > 1' "$0"; exit 2 ;;  # the header comment
  esac
fi
