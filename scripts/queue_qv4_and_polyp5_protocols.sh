#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
FUNDUS_DATA=/home/zmh/preserved_assets/fundus_validation_dataset
POLYP5_DATA=/home/zmh/preserved_assets/polyp_stratified_5pct_v4p1
PROSTATE_DATA=/home/zmh/preserved_assets/multisite_prostate_mri/prepared_v1
QUEUE_ROOT="$CODE_ROOT/logs/qv4_and_polyp5_queue_20261126"
mkdir -p "$QUEUE_ROOT"
cd "$CODE_ROOT"

run_protocol() {
  local name=$1
  shift
  date --iso-8601=seconds >"$QUEUE_ROOT/${name}.started"
  "$@" >"$QUEUE_ROOT/${name}.log" 2>&1
  date --iso-8601=seconds >"$QUEUE_ROOT/${name}.complete"
}

run_protocol fundus_qv4 \
  "$PYTHON" scripts/run_qv4_fundus_paper_protocol.py \
  --data-root "$FUNDUS_DATA" --python "$PYTHON" --gpu 0 \
  --workers 1 --attempts 2 --stage all

run_protocol polyp5_all_methods \
  "$PYTHON" scripts/run_locked_polyp5_paper_protocol.py \
  --data-root "$POLYP5_DATA" --python "$PYTHON" --gpu 0 \
  --workers 1 --attempts 2 --stage all

run_protocol prostate_qv4 \
  "$PYTHON" scripts/run_qv4_prostate_paper_protocol.py \
  --data-root "$PROSTATE_DATA" --python "$PYTHON" --gpu 0 \
  --workers 1 --attempts 2 --stage all

date --iso-8601=seconds >"$QUEUE_ROOT/all.complete"
