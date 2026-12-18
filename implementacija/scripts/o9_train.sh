#!/bin/bash
cd /home/matija/Desktop/Legal-Clause-Retrieval-QA/implementacija
source ~/.venvs/legal-clause-rag/bin/activate
export PYTHONUNBUFFERED=1
for model in b d e; do
  for seed in 42 43 44; do
    log=runs/o9-train-$model-seed$seed.log
    if [ -f models/legal_sbert/split/$model-seed$seed/training_run.json ]; then echo "skip $model $seed (done)" | tee -a runs/o9-train.log; continue; fi
    echo "$(date '+%F %T') start $model seed $seed" | tee -a runs/o9-train.log
    /usr/bin/time -v python -m src.training.train --model $model --seed $seed > $log 2>&1
    echo "$(date '+%F %T') end $model seed $seed exit $?" | tee -a runs/o9-train.log
  done
done
echo O9_TRAIN_DONE | tee -a runs/o9-train.log
