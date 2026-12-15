#!/usr/bin/env bash
set -euo pipefail

cd /home/zmh/spu-flexfair/code

CURRENT_RUNNER_PID=597712
while kill -0 "${CURRENT_RUNNER_PID}" 2>/dev/null; do
    sleep 60
done

exec /home/zmh/flexfair_env/bin/python scripts/run_fundus_40pct_three_methods.py \
    --data-root /home/zmh/preserved_assets/fundus_validation_dataset \
    --methods spuflexfairv2,spuflexfairv5,flexfair \
    --weights 2,3,4,5,6,7,8,9,10 \
    --seeds 0,1,2,3,4 \
    --epochs 30 \
    --gpu 0 \
    --num-workers 0 \
    --python /home/zmh/flexfair_env/bin/python
