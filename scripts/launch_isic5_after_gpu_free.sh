#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/datasets/ISIC2018_FL_5pct
DRIVER_LOG="$CODE_ROOT/logs/isic5_flexfair_paper_qv2_batch16_20261205/queue_driver.log"
mkdir -p "$(dirname "$DRIVER_LOG")"

echo "[$(date -Is)] queued: waiting for GPU 0 to become idle" >> "$DRIVER_LOG"
idle_checks=0
while [[ "${ISIC_SKIP_GPU_WAIT:-0}" != "1" ]] && (( idle_checks < 3 )); do
    IFS=, read -r used util < <(
        nvidia-smi --query-gpu=memory.used,utilization.gpu \
            --format=csv,noheader,nounits -i 0 | tr -d ' '
    )
    if (( used < 1500 && util < 10 )); then
        ((idle_checks+=1))
    else
        idle_checks=0
    fi
    echo "[$(date -Is)] gpu memory=${used}MiB util=${util}% idle_checks=${idle_checks}/3" >> "$DRIVER_LOG"
    (( idle_checks < 3 )) && sleep 60
done

echo "[$(date -Is)] starting one-round FedAvg smoke test" >> "$DRIVER_LOG"
cd "$CODE_ROOT/src"
"$PYTHON" FedPublicTrain.py \
    --datapath "$DATA_ROOT/seed_0/formal/" \
    --test_data_path "$DATA_ROOT/shared/" \
    --public_dataset isic --method fedavg \
    --sample_ratio 1 --sample_seed 0 --seed 0 --epoch 1 \
    --num_workers 0 --start_test_epoch 100 --target_GPU 0 \
    --fairness_step 8 --fedavg_match_spuv2_budget 1 --fairness_amp 0 \
    --isic_test_batch_size 16 \
    --deterministic_training 1 \
    --run_output_root "$CODE_ROOT/output/isic5_smoke_20261204" \
    --experiment_id isic5_smoke_20261204 \
    >> "$DRIVER_LOG" 2>&1

echo "[$(date -Is)] smoke test passed; starting 405 locked jobs" >> "$DRIVER_LOG"
cd "$CODE_ROOT"
"$PYTHON" scripts/run_locked_isic5_paper_protocol.py \
    --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
    --attempts 2 --stage all >> "$DRIVER_LOG" 2>&1
echo "[$(date -Is)] protocol complete" >> "$DRIVER_LOG"
