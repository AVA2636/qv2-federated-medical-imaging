#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA=/home/zmh/preserved_assets/polyp_stratified_5pct_v4p1
FUNDUS_DONE="$CODE_ROOT/logs/fundus_seed0_selected_paper_protocol_20261120/complete.txt"
LOG_ROOT="$CODE_ROOT/logs/polyp5_seed0_selected_paper_protocol_20261121"
mkdir -p "$LOG_ROOT"
while [[ ! -s "$FUNDUS_DONE" ]]; do
  sleep 30
done
cd "$CODE_ROOT"
"$PYTHON" scripts/run_seed0_selected_polyp5_protocol.py \
  --data-root "$DATA" --python "$PYTHON" --gpu 0 --workers 1 \
  --attempts 2 --stage all >"$LOG_ROOT/protocol.log" 2>&1
date --iso-8601=seconds >"$LOG_ROOT/complete.txt"
