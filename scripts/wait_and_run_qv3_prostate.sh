#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/multisite_prostate_mri/prepared_v1
STATE_LOG=/tmp/qv3_prostate_formal_wait.log
MAX_USED_MIB=2000
REQUIRED_STABLE_CHECKS=5
stable_checks=0

while true; do
    used_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        | head -1 | tr -d ' ')
    if pgrep -f 'ray::ActorHospitalSiteWorker' >/dev/null; then
        ray_active=1
    else
        ray_active=0
    fi
    if [[ "$used_mib" =~ ^[0-9]+$ ]] \
            && (( used_mib <= MAX_USED_MIB )) \
            && (( ray_active == 0 )); then
        stable_checks=$((stable_checks + 1))
    else
        stable_checks=0
    fi
    printf '%s gpu_used_mib=%s threshold_mib=%s ray_active=%s stable=%s/%s\n' \
        "$(date --iso-8601=seconds)" "$used_mib" "$MAX_USED_MIB" \
        "$ray_active" "$stable_checks" "$REQUIRED_STABLE_CHECKS" >> "$STATE_LOG"
    if (( stable_checks >= REQUIRED_STABLE_CHECKS )); then
        break
    fi
    sleep 60
done

cd "$CODE_ROOT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$PYTHON" scripts/run_qv3_prostate_paper_protocol.py \
    --data-root "$DATA_ROOT" \
    --python "$PYTHON" \
    --gpu 0 \
    --workers 1 \
    --attempts 2 >> "$STATE_LOG" 2>&1
