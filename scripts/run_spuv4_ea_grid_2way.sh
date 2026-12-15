#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/FlexFair-reproduction_data
RUNNER="$CODE_ROOT/scripts/run_spuv4_formal_1pct.py"
LOG_ROOT=/home/zmh/spu-flexfair

run_weight() {
  local weight="$1"
  "$PYTHON" -u "$RUNNER" \
    --data-root "$DATA_ROOT" \
    --seeds 0,1,2,3,4 \
    --weight "$weight" \
    --python "$PYTHON" \
    --gpu 0 \
    --num-workers 0 \
    --max-gpu-used-mib 12000 \
    >"$LOG_ROOT/spuv4_ea_w${weight}_20261112.log" 2>&1
}

run_weight 2 &
pid_w2=$!
run_weight 4 &
pid_w4=$!

wait "$pid_w2"
run_weight 5
wait "$pid_w4"

echo "SPUV4_EA_GRID_COMPLETE"
