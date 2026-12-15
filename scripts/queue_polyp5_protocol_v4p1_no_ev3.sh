#!/usr/bin/env bash
# Compatibility entry point. The primary protocol is now FlexFair paper-style.
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA=/home/zmh/preserved_assets/polyp_stratified_5pct_v4p1
LOG_ROOT="$CODE_ROOT/logs/polyp5_flexfair_paper_protocol_20261120"
mkdir -p "$LOG_ROOT"
cd "$CODE_ROOT"

"$PYTHON" scripts/run_flexfair_paper_polyp5_protocol.py \
  --data-root "$DATA" --python "$PYTHON" --gpu 0 --workers 1 \
  --attempts 2 --stage all >"$LOG_ROOT/protocol.log" 2>&1

date --iso-8601=seconds >"$LOG_ROOT/complete.txt"
