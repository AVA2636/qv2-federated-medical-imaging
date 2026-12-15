#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/FlexFair-reproduction_data
LOG_ROOT=/home/zmh/spu-flexfair

cd "$PROJECT_ROOT"
echo "[flexfair-queue] waiting for SPU-FlexFair-v2 jobs"
while pgrep -f "run_spuv2_formal_1pct.py|FedPublicTrain.py.*method spuflexfairv2.*experiment_id spuv2_v2_20261108" >/dev/null; do
  sleep 30
done

echo "[flexfair-queue] v2 finished; starting three FlexFair workers"
for spec in "2,3,4:1" "5,6,7:2" "8,9,10:3"; do
  weights=${spec%%:*}
  worker=${spec##*:}
  nohup "$PYTHON" scripts/run_flexfair_formal_1pct.py \
    --data-root "$DATA_ROOT" --seeds 0,1,2,3,4 \
    --weights "$weights" --epochs 30 --num-workers 0 --gpu 0 \
    > "$LOG_ROOT/flexfair_formal_3way_${worker}.log" 2>&1 < /dev/null &
  echo "[flexfair-queue] worker${worker}=$! weights=${weights}"
done
wait
echo "[flexfair-queue] COMPLETE"
