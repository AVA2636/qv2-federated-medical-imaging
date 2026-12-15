#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA=/home/zmh/preserved_assets/fundus_validation_dataset
LOG_ROOT="$CODE_ROOT/logs/fundus_protocol_v4r1_no_ev3_20261120"
mkdir -p "$LOG_ROOT"
cd "$CODE_ROOT"

"$PYTHON" scripts/run_fundus_protocol_v4_determinism_gate.py \
  --data-root "$DATA" --python "$PYTHON" --gpu 0 \
  >"$LOG_ROOT/determinism_gate.log" 2>&1

"$PYTHON" scripts/run_uniform_fundus_protocol_v4.py \
  --data-root "$DATA" --python "$PYTHON" --gpu 0 --workers 1 \
  --attempts 2 --stage all >"$LOG_ROOT/uniform.log" 2>&1

"$PYTHON" scripts/run_ev11_protocol_v4.py \
  --dataset fundus --data-root "$DATA" --python "$PYTHON" --gpu 0 \
  --workers 1 --attempts 2 --stage all >"$LOG_ROOT/ev11.log" 2>&1

"$PYTHON" scripts/run_ev12_protocol_v4.py \
  --dataset fundus --data-root "$DATA" --python "$PYTHON" --gpu 0 \
  --workers 1 --attempts 2 --stage all >"$LOG_ROOT/ev12.log" 2>&1

"$PYTHON" scripts/run_qv1_protocol_v4.py \
  --dataset fundus --data-root "$DATA" --python "$PYTHON" --gpu 0 \
  --workers 1 --attempts 2 --stage all >"$LOG_ROOT/qv1.log" 2>&1

date --iso-8601=seconds >"$LOG_ROOT/complete.txt"
