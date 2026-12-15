#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/multisite_prostate_mri/prepared_v1
LOG_ROOT="$CODE_ROOT/logs/prostate_flexfair_paper_v1_all_methods_20261121"

while pgrep -f '[r]un_locked_prostate_paper_protocol.py' >/dev/null; do
  sleep 60
done

cd "$CODE_ROOT"
printf '%s starting repaired missing-job recovery\n' "$(date -Is)" \
  >> "$LOG_ROOT/recovery.log"

COMMON=(
  --datapath "$DATA_ROOT/" --test_data_path "$DATA_ROOT/"
  --public_dataset prostate --sample_ratio 1 --sample_seed 0 --seed 0
  --epoch 1 --num_workers 0 --start_test_epoch 100 --target_GPU 0
  --fairness_step 8 --fedavg_match_spuv2_budget 1 --fairness_amp 0
  --deterministic_training 1 --max_steps_per_epoch 1
  --protocol_id flexfair-paper-v1-prostate-v1
)

cd "$CODE_ROOT/src"
"$PYTHON" FedPublicTrain.py "${COMMON[@]}" --method flexfair \
  --penalty_weight 1 --experiment_id prostate_flexfair_repair_smoke_v1 \
  --run_output_root "$CODE_ROOT/output/prostate_flexfair_repair_smoke_v1" \
  >> "$LOG_ROOT/recovery.log" 2>&1
"$PYTHON" FedPublicTrain.py "${COMMON[@]}" --method fedlwr \
  --fedlwr_similarity_max 0.9 \
  --experiment_id prostate_fedlwr_repair_smoke_v1 \
  --run_output_root "$CODE_ROOT/output/prostate_fedlwr_repair_smoke_v1" \
  >> "$LOG_ROOT/recovery.log" 2>&1

cd "$CODE_ROOT"
"$PYTHON" scripts/run_locked_prostate_paper_protocol.py \
  --data-root "$DATA_ROOT" --python "$PYTHON" --gpu 0 --workers 1 \
  --attempts 2 --stage all >> "$LOG_ROOT/recovery.log" 2>&1
