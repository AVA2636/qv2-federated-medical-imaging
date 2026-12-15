#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
FUNDUS=/home/zmh/preserved_assets/fundus_validation_dataset
POLYP=/home/zmh/preserved_assets/polyp_stratified_5pct_v2
LOG_ROOT="$CODE_ROOT/logs/ev11_protocol_queue_20261119"
mkdir -p "$LOG_ROOT"

while pgrep -f 'run_ev3_polyp_stratified_5pct_protocol.py' >/dev/null; do
    sleep 30
done

cd "$CODE_ROOT"
"$PYTHON" scripts/run_ev11_protocol.py \
    --dataset fundus --data-root "$FUNDUS" --python "$PYTHON" \
    --gpu 0 --workers 2 --attempts 2 --stage all \
    >"$LOG_ROOT/fundus.log" 2>&1

"$PYTHON" scripts/run_ev11_protocol.py \
    --dataset polyp5 --data-root "$POLYP" --python "$PYTHON" \
    --gpu 0 --workers 2 --attempts 2 --stage all \
    >"$LOG_ROOT/polyp5.log" 2>&1

printf '%s EV11_ALL_PROTOCOLS_COMPLETE\n' "$(date --iso-8601=seconds)" \
    >"$LOG_ROOT/complete.txt"
