#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT=/home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
DATA_ROOT=/home/zmh/preserved_assets/polyp_stratified_5pct_v2
EXPERIMENT_ID=polyp_stratified_5pct_protocol_v2_20261118
LOG_ROOT="$CODE_ROOT/logs/$EXPERIMENT_ID"
GATE_ROOT="$CODE_ROOT/output/$EXPERIMENT_ID/stability_gate"

mkdir -p "$LOG_ROOT"
while pgrep -f "experiment_id ${EXPERIMENT_ID}_gate" >/dev/null; do
    sleep 30
done

GATE_CSV=$(find "$GATE_ROOT" -type f -path '*/model/global.csv' \
    -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2- || true)
if [[ -z "$GATE_CSV" ]]; then
    echo 'GATE_FAILED: missing global.csv' | tee "$LOG_ROOT/gate_status.txt"
    exit 1
fi

if ! "$PYTHON" - "$GATE_CSV" <<'PY'
import csv
import math
import sys

with open(sys.argv[1], newline='', encoding='utf-8') as handle:
    rows = [row for row in csv.reader(handle) if row]
if len(rows) != 30 or len(rows[-1]) < 3:
    raise SystemExit(1)
sites = [float(rows[-1][1]), float(rows[-1][2])]
print('gate_site_dice=' + ','.join(map(str, sites)))
raise SystemExit(0 if all(math.isfinite(x) and x > 0 for x in sites) else 1)
PY
then
    echo 'GATE_FAILED: epoch-30 predictions collapsed' \
        | tee "$LOG_ROOT/gate_status.txt"
    exit 1
fi

echo 'GATE_PASSED' | tee "$LOG_ROOT/gate_status.txt"
cd "$CODE_ROOT"
"$PYTHON" scripts/run_polyp_natural_small_protocol.py \
    --data-base "$DATA_ROOT" --experiment-id "$EXPERIMENT_ID" \
    --python "$PYTHON" --gpu 0 --workers 2 --attempts 2 --stage validation \
    > "$LOG_ROOT/validation_launcher.log" 2>&1
"$PYTHON" scripts/run_polyp_natural_small_protocol.py \
    --data-base "$DATA_ROOT" --experiment-id "$EXPERIMENT_ID" \
    --python "$PYTHON" --gpu 0 --workers 2 --attempts 2 --stage formal \
    > "$LOG_ROOT/formal_launcher.log" 2>&1
echo 'PROTOCOL_COMPLETE' | tee "$LOG_ROOT/protocol_status.txt"
