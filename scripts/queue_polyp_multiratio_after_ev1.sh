#!/usr/bin/env bash
set -euo pipefail

cd /home/zmh/spu-flexfair/code

EV1_MASTER_PID="${1:?EV1 master PID is required}"
while kill -0 "${EV1_MASTER_PID}" 2>/dev/null; do
    sleep 60
done

exec /home/zmh/flexfair_env/bin/python \
    scripts/run_polyp_multiratio_comparison.py \
    --data-root /home/zmh/preserved_assets/FlexFair-reproduction_data \
    --ratios 0.05,0.1,0.2 \
    --weights 2,3,4,5,6,7,8,9,10 \
    --seeds 0,1,2,3,4 \
    --epochs 30 \
    --workers 3 \
    --gpu 0 \
    --num-workers 0 \
    --python /home/zmh/flexfair_env/bin/python
