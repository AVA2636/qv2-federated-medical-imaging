#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/datasets/ISIC2018_FL_5pct
EXP=isic5_flexfair_paper_qv2_b16w4_20261205
LOG_ROOT="$CODE_ROOT/logs/$EXP"
mkdir -p "$LOG_ROOT"

echo "[$(date -Is)] starting three protocol lanes" >> "$LOG_ROOT/three_lane_driver.log"
cd "$CODE_ROOT"
pids=()
for shard in 0 1 2; do
    "$PYTHON" scripts/run_locked_isic5_paper_protocol.py \
        --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
        --attempts 2 --stage run --shard-count 3 --shard-index "$shard" \
        >> "$LOG_ROOT/three_lane_${shard}.log" 2>&1 &
    pids+=("$!")
done
echo "[$(date -Is)] lane_pids=${pids[*]}" >> "$LOG_ROOT/three_lane_driver.log"

set +e
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
set -e
echo "[$(date -Is)] lanes finished rc=$rc" >> "$LOG_ROOT/three_lane_driver.log"
if (( rc != 0 )); then
    exit 1
fi

"$PYTHON" scripts/run_locked_isic5_paper_protocol.py \
    --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
    --stage summary >> "$LOG_ROOT/summary.log" 2>&1
echo "[$(date -Is)] protocol complete" >> "$LOG_ROOT/three_lane_driver.log"
