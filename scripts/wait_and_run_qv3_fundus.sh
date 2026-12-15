#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/fundus_validation_dataset
STATE_LOG=/tmp/qv3_fundus_formal_wait.log
MAX_USED_MIB=2000

while true; do
    used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        | head -1 | tr -d ' ')
    printf '%s gpu_used_mib=%s threshold_mib=%s\n' \
        "$(date --iso-8601=seconds)" "$used_mib" "$MAX_USED_MIB" >> "$STATE_LOG"
    if [[ "$used_mib" =~ ^[0-9]+$ ]] && (( used_mib <= MAX_USED_MIB )); then
        break
    fi
    sleep 60
done

cd "$CODE_ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$PYTHON" scripts/run_qv3_fundus_paper_protocol.py \
    --data-root "$DATA_ROOT" \
    --python "$PYTHON" \
    --gpu 0 \
    --workers 1 \
    --attempts 2 >> "$STATE_LOG" 2>&1
