#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/FlexFair-reproduction_data
LOG_ROOT=/home/zmh/spu-flexfair

echo "[transition] waiting for the current formal training processes" 
while pgrep -f 'FedPublicTrain.py.*experiment_id spuv2_v2_20261108' >/dev/null; do
  sleep 30
done

cd "$PROJECT_ROOT"
echo "[transition] preparing any missing FedAvg floors"
"$PYTHON" scripts/run_spuv2_formal_1pct.py \
  --data-root "$DATA_ROOT" --seeds 0,1,2,3,4 --weights '' \
  --epochs 30 --num-workers 0 --gpu 0 --max-gpu-used-mib 0 \
  > "$LOG_ROOT/spuv2_formal_prepare.log" 2>&1

echo "[transition] starting three formal workers"
nohup "$PYTHON" scripts/run_spuv2_formal_1pct.py \
  --data-root "$DATA_ROOT" --seeds 0,1,2,3,4 --weights 2,3,4 \
  --epochs 30 --num-workers 0 --gpu 0 --max-gpu-used-mib 0 \
  > "$LOG_ROOT/spuv2_formal_3way_1.log" 2>&1 < /dev/null &
echo "[transition] worker1=$!"

nohup "$PYTHON" scripts/run_spuv2_formal_1pct.py \
  --data-root "$DATA_ROOT" --seeds 0,1,2,3,4 --weights 5,6,7 \
  --epochs 30 --num-workers 0 --gpu 0 --max-gpu-used-mib 0 \
  > "$LOG_ROOT/spuv2_formal_3way_2.log" 2>&1 < /dev/null &
echo "[transition] worker2=$!"

nohup "$PYTHON" scripts/run_spuv2_formal_1pct.py \
  --data-root "$DATA_ROOT" --seeds 0,1,2,3,4 --weights 8,9,10 \
  --epochs 30 --num-workers 0 --gpu 0 --max-gpu-used-mib 0 \
  > "$LOG_ROOT/spuv2_formal_3way_3.log" 2>&1 < /dev/null &
echo "[transition] worker3=$!"
