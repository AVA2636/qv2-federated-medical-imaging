#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/datasets/ISIC2018_FL_5pct
EXP=isic5_flexfair_paper_qv2_b16w4_20261205
LOG_ROOT="$CODE_ROOT/logs/$EXP"
mkdir -p "$LOG_ROOT"

echo "[$(date -Is)] starting two protocol lanes" >> "$LOG_ROOT/two_lane_driver.log"
cd "$CODE_ROOT"
"$PYTHON" scripts/run_locked_isic5_paper_protocol.py \
    --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
    --attempts 2 --stage run --shard-count 2 --shard-index 0 \
    >> "$LOG_ROOT/lane_0.log" 2>&1 &
lane_0=$!
"$PYTHON" scripts/run_locked_isic5_paper_protocol.py \
    --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
    --attempts 2 --stage run --shard-count 2 --shard-index 1 \
    >> "$LOG_ROOT/lane_1.log" 2>&1 &
lane_1=$!
echo "[$(date -Is)] lane_0=$lane_0 lane_1=$lane_1" >> "$LOG_ROOT/two_lane_driver.log"

set +e
wait "$lane_0"; rc_0=$?
wait "$lane_1"; rc_1=$?
set -e
echo "[$(date -Is)] lanes finished rc_0=$rc_0 rc_1=$rc_1" >> "$LOG_ROOT/two_lane_driver.log"
if (( rc_0 != 0 || rc_1 != 0 )); then
    exit 1
fi

"$PYTHON" scripts/run_locked_isic5_paper_protocol.py \
    --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
    --stage summary >> "$LOG_ROOT/summary.log" 2>&1
echo "[$(date -Is)] protocol complete" >> "$LOG_ROOT/two_lane_driver.log"
