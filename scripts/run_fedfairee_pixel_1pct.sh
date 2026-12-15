#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/FlexFair-reproduction_data
OUTPUT_ROOT="$CODE_ROOT/results/fedfairee_pixel_1pct_20261113"
mkdir -p "$OUTPUT_ROOT"

checkpoints=(
  "output/public_small_sample/r0p01/fedavg/s0_w0/2026-11-08 20_45_57/model/model_global-epoch=30"
  "output/public_small_sample/r0p01/fedavg/s1_w0/2026-11-08 20_48_31/model/model_global-epoch=30"
  "output/public_small_sample/r0p01/fedavg/s2_w0/2026-11-08 20_50_56/model/model_global-epoch=30"
  "output/public_small_sample/r0p01/fedavg/s3_w0/2026-11-08 21_22_54/model/model_global-epoch=30"
  "output/public_small_sample/r0p01/fedavg/s4_w0/2026-11-08 21_25_17/model/model_global-epoch=30"
)

pids=()
for seed in 1 2 3 4; do
  "$PYTHON" -u "$CODE_ROOT/scripts/evaluate_fedfairee_polyp_1pct.py" \
    --checkpoint "$CODE_ROOT/${checkpoints[$seed]}" \
    --data-root "$DATA_ROOT" \
    --sample-seed "$seed" \
    --output "$OUTPUT_ROOT/seed_${seed}.json" \
    --device cuda:0 \
    --fairness-alpha 0.10 \
    --confidence 0.95 \
    --monte-carlo-draws 1000 \
    --grid-size 129 \
    >"$OUTPUT_ROOT/seed_${seed}.log" 2>&1 &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

echo FEDFAIREE_PIXEL_COMPLETE
