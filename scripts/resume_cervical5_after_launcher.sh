#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[0-9]+$ ]]; then
    echo "usage: $0 ORIGINAL_LAUNCHER_PID" >&2
    exit 2
fi

ORIGINAL_PID=$1
CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/cervical_stratified_5pct_v1

while kill -0 "$ORIGINAL_PID" 2>/dev/null; do
    sleep 60
done

cd "$CODE_ROOT"
exec "$PYTHON" scripts/run_cervical5_baselines_ev1_qv2_av1_protocol.py \
    --data-root "$DATA_ROOT" \
    --python "$PYTHON" \
    --gpu 0 --workers 1 --attempts 2 --stage all
