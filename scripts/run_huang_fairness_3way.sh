#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/FlexFair-reproduction_data
LOG_ROOT=/home/zmh/spu-flexfair

cd "$PROJECT_ROOT"
for spec in "afl,qffl:1" "fedmgda,fcfl:2" "fedheal,fedce:3"; do
  methods=${spec%%:*}
  worker=${spec##*:}
  nohup "$PYTHON" scripts/run_huang_fairness_formal_1pct.py \
    --data-root "$DATA_ROOT" --methods "$methods" --seeds 0,1,2,3,4 \
    --epochs 30 --num-workers 0 --gpu 0 \
    > "$LOG_ROOT/huang_fairness_3way_${worker}.log" 2>&1 < /dev/null &
  echo "[huang-queue] worker${worker}=$! methods=${methods}"
done
wait
echo "[huang-queue] COMPLETE"
