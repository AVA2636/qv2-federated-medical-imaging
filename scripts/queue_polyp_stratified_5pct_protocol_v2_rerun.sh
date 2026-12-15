#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/polyp_stratified_5pct_v2
EXPERIMENT_ID=polyp_stratified_5pct_protocol_v2_rerun_20261118
DEPENDENCY="$CODE_ROOT/output/uniform_fundus_full_remaining_v2_20261118/formal_summary.json"
LOG_ROOT="$CODE_ROOT/logs/$EXPERIMENT_ID"
QUEUE_LOG="$LOG_ROOT/queue.log"
GATE_ROOT="$CODE_ROOT/output/$EXPERIMENT_ID/stability_gate"

mkdir -p "$LOG_ROOT"
printf '%s waiting for fundus remaining-method completion: %s\n' \
  "$(date -Is)" "$DEPENDENCY" >> "$QUEUE_LOG"
while [[ ! -s "$DEPENDENCY" ]]; do
  sleep 30
done

printf '%s dependency complete; running FedAvg stability gate\n' \
  "$(date -Is)" >> "$QUEUE_LOG"
cd "$CODE_ROOT/src"
if ! find "$GATE_ROOT" -type f -path '*/model/global.csv' 2>/dev/null \
    | grep -q .; then
  "$PYTHON" FedPublicTrain.py \
    --datapath "$DATA_ROOT/seed_0/formal/" \
    --test_data_path "$DATA_ROOT/seed_0/formal/" \
    --public_dataset polyp --method fedavg \
    --sample_ratio 1 --sample_seed 0 --seed 0 --epoch 30 \
    --num_workers 0 --start_test_epoch 100 --target_GPU 0 \
    --fairness_step 8 --fedavg_match_spuv2_budget 1 --fairness_amp 0 \
    --polyp_natural_small_protocol 1 \
    --run_output_root "$GATE_ROOT" \
    --experiment_id "${EXPERIMENT_ID}_gate" \
    > "$LOG_ROOT/stability_gate.log" 2>&1
fi

GATE_CSV=$(find "$GATE_ROOT" -type f -path '*/model/global.csv' \
  -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2- || true)
if [[ -z "$GATE_CSV" ]]; then
  printf '%s GATE_FAILED: missing global.csv\n' "$(date -Is)" >> "$QUEUE_LOG"
  exit 1
fi

"$PYTHON" - "$GATE_CSV" <<'PY' >> "$QUEUE_LOG"
import csv
import math
import sys

with open(sys.argv[1], newline='', encoding='utf-8') as handle:
    rows = [row for row in csv.reader(handle) if row]
if len(rows) != 30 or len(rows[-1]) < 3:
    raise SystemExit('GATE_FAILED: incomplete epoch-30 result')
sites = [float(rows[-1][1]), float(rows[-1][2])]
print('gate_site_dice=' + ','.join(map(str, sites)))
if not all(math.isfinite(value) and value > 0 for value in sites):
    raise SystemExit('GATE_FAILED: epoch-30 prediction collapse')
PY

printf '%s GATE_PASSED; starting 5-seed validation protocol\n' \
  "$(date -Is)" >> "$QUEUE_LOG"
cd "$CODE_ROOT"
"$PYTHON" scripts/run_polyp_natural_small_protocol.py \
  --data-base "$DATA_ROOT" --experiment-id "$EXPERIMENT_ID" \
  --python "$PYTHON" --gpu 0 --workers 2 --attempts 2 --stage validation \
  >> "$QUEUE_LOG" 2>&1

printf '%s validation complete; starting formal protocol\n' \
  "$(date -Is)" >> "$QUEUE_LOG"
"$PYTHON" scripts/run_polyp_natural_small_protocol.py \
  --data-base "$DATA_ROOT" --experiment-id "$EXPERIMENT_ID" \
  --python "$PYTHON" --gpu 0 --workers 2 --attempts 2 --stage formal \
  >> "$QUEUE_LOG" 2>&1

printf '%s baseline formal runs complete; starting EV3 joint protocol\n' \
  "$(date -Is)" >> "$QUEUE_LOG"
"$PYTHON" scripts/run_ev3_polyp_stratified_5pct_protocol.py \
  --data-base "$DATA_ROOT" --python "$PYTHON" --gpu 0 \
  --workers 2 --attempts 2 --stage all >> "$QUEUE_LOG" 2>&1

printf '%s POLYP_5PCT_PROTOCOL_COMPLETE\n' "$(date -Is)" >> "$QUEUE_LOG"
