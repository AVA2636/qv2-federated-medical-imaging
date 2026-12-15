#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/fundus_validation_dataset
EV3_SUMMARY="$CODE_ROOT/output/uniform_fundus_full_ev3_joint25_5val_20261118/formal_summary.json"
LOG="$CODE_ROOT/logs/uniform_fundus_full_remaining_v2_20261118_queue.log"

mkdir -p "$CODE_ROOT/logs"
printf '%s waiting for EV3 completion: %s\n' "$(date -Is)" "$EV3_SUMMARY" >> "$LOG"
while [[ ! -s "$EV3_SUMMARY" ]]; do
  sleep 30
done

printf '%s EV3 complete; starting remaining-method protocol\n' "$(date -Is)" >> "$LOG"
exec "$PYTHON" "$CODE_ROOT/scripts/run_uniform_fundus_full_20261117.py" \
  --data-root "$DATA_ROOT" \
  --python "$PYTHON" \
  --gpu 0 \
  --workers 2 \
  --attempts 2 \
  --stage all >> "$LOG" 2>&1
