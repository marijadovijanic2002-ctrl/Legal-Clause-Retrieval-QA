#!/usr/bin/env bash
# O7 for one retrieval scope (corpus | document), same steps as `run_linux.sh o7`;
# lets the two scopes run in parallel on one GPU. Run from implementacija/.
set -uo pipefail
SCOPE="$1"
PY="${PY:-$HOME/.venvs/legal-clause-rag/bin/python}"
BASE="o7-${SCOPE/document/doc}"
SOURCE="runs/paper2-corpus"
[ "$SCOPE" = document ] && SOURCE="runs/paper2-doc-fixed"
OVERVIEW="runs/o7-overview.log"
echo "$(date '+%F %T') start $BASE" >> "$OVERVIEW"
for STEP in "$BASE configs/o7.yaml $SOURCE" "$BASE-rerank configs/o7_rerank.yaml runs/$BASE"; do
  read -r RUN_ID CONFIG FROM <<< "$STEP"
  RESUME=()
  [ -d "runs/$RUN_ID" ] && RESUME=(--resume)
  "$PY" -u -m src.eval.run_experiments --config "$CONFIG" --retrieval-scope "$SCOPE" --first-stage-from "$FROM" \
    --run-id "$RUN_ID" "${RESUME[@]}" 2>&1 | tee -a "runs/$RUN_ID.log"
  echo "$(date '+%F %T') end $RUN_ID exit ${PIPESTATUS[0]}" >> "$OVERVIEW"
done
[ -d "runs/$BASE-rerank/tables-rerankers" ] || "$PY" -u -m src.eval.reranker_compare "runs/$BASE" "runs/$BASE-rerank" \
  --labels minilm bge --n-perm 100000 --out "runs/$BASE-rerank/tables-rerankers" 2>&1 | tee -a "runs/$BASE-rerank-compare.log"
echo "$(date '+%F %T') O7_DONE $BASE" >> "$OVERVIEW"
