#!/usr/bin/env bash
set -uo pipefail

project_root=/home/zmh/FlexFair-reproduction
run_root="$project_root/official_env_full"
source_dir="$run_root/src"
output_root="$run_root/output/public"
python_bin=/data/zy/Fairness/medical-fairness-20261007/.venv/bin/python
launcher="$project_root/scripts/run_official_env_full.py"
summarizer="$project_root/scripts/summarize_official_env_full.py"
log_file="$run_root/logs/full_run.log"
lock_file="$run_root/full_run.lock"
max_background_used_mib=7000
max_attempts=3

mkdir -p "$run_root/logs" "$output_root"
cd "$source_dir"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec 9>"$lock_file"
if ! flock -n 9; then
  printf '[%s] Another official-environment full runner already holds %s\n' "$(date --iso-8601=seconds)" "$lock_file" | tee -a "$log_file"
  exit 1
fi

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$log_file"
}

wait_for_capacity() {
  local used
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used <= max_background_used_mib )); then
      return 0
    fi
    log "GPU memory used=${used:-unknown} MiB; waiting for <=${max_background_used_mib} MiB"
    sleep 60
  done
}

result_complete() {
  local result_dir=$1
  local global_file model_dir
  while IFS= read -r global_file; do
    model_dir=${global_file%/global.csv}
    if [[ $(wc -l < "$global_file") -ge 29 ]] && [[ -f "$model_dir/epoch_30_PREC.csv" ]]; then
      return 0
    fi
  done < <(find "$result_dir" -type f -path "*/model/global.csv" -print 2>/dev/null)
  return 1
}

run_one() {
  local method=$1 seed=$2 weight=$3 result_dir=$4
  local attempt rc
  shift 4

  if result_complete "$result_dir"; then
    log "SKIP method=$method seed=$seed weight=$weight (complete result exists)"
    return 0
  fi

  for ((attempt=1; attempt<=max_attempts; attempt++)); do
    wait_for_capacity
    if result_complete "$result_dir"; then
      log "SKIP method=$method seed=$seed weight=$weight (completed while waiting)"
      return 0
    fi
    log "START method=$method seed=$seed weight=$weight attempt=$attempt/$max_attempts"
    "$python_bin" "$launcher" "$@" 2>&1 | tee -a "$log_file"
    rc=${PIPESTATUS[0]}
    if (( rc == 0 )) && result_complete "$result_dir"; then
      log "DONE method=$method seed=$seed weight=$weight"
      return 0
    fi
    log "FAILED method=$method seed=$seed weight=$weight rc=$rc attempt=$attempt/$max_attempts"
    sleep 120
  done
  log "ABORT method=$method seed=$seed weight=$weight after $max_attempts attempts"
  return 1
}

log "ENVIRONMENT $($python_bin -c 'import sys,torch,torchvision,numpy,cv2,albumentations,timm; print(f"python={sys.version.split()[0]} torch={torch.__version__} torchvision={torchvision.__version__} numpy={numpy.__version__} opencv={cv2.__version__} albumentations={albumentations.__version__} timm={timm.__version__}")')"
log "PLAN FedAvg seeds=0..4; FlexFair seeds=0..4 weights=2..10; epochs=30"

for seed in 0 1 2 3 4; do
  run_one fedavg "$seed" 0 "$output_root/fedavg/s${seed}_w0" \
    --method fedavg \
    --seed "$seed" \
    --epoch 30 \
    --num_workers 4 \
    --start_test_epoch 100 \
    --target_GPU 0 || exit 1
done

for seed in 0 1 2 3 4; do
  for weight in 2 3 4 5 6 7 8 9 10; do
    run_one flexfair "$seed" "$weight" "$output_root/flexfair/s${seed}_w${weight}.0" \
      --method flexfair \
      --seed "$seed" \
      --epoch 30 \
      --num_workers 4 \
      --start_test_epoch 100 \
      --penalty_weight "$weight" \
      --sequential_fairness_backward 1 \
      --fairness_amp 1 \
      --target_GPU 0 || exit 1
  done
done

log "ALL TRAINING DONE; START TOP20 SUMMARY"
"$python_bin" "$summarizer" 2>&1 | tee -a "$log_file"
rc=${PIPESTATUS[0]}
if (( rc != 0 )); then
  log "SUMMARY FAILED rc=$rc"
  exit "$rc"
fi
log "ALL DONE including TOP20 summary"
