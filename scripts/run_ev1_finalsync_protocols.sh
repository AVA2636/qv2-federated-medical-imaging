#!/usr/bin/env bash
set -euo pipefail

cd /home/zmh/spu-flexfair/code
PYTHON=/home/zmh/flexfair_env/bin/python
FUNDUS=/home/zmh/preserved_assets/fundus_validation_dataset
POLYP=/home/zmh/preserved_assets/FlexFair-reproduction_data

"${PYTHON}" scripts/run_ev1_fundus_full_grid.py \
    --data-root "${FUNDUS}" --python "${PYTHON}" --workers 3

"${PYTHON}" scripts/run_ev1_fundus40_grid.py \
    --data-root "${FUNDUS}" --python "${PYTHON}" --workers 3

"${PYTHON}" scripts/run_ev1_polyp1_grid.py \
    --data-root "${POLYP}" --python "${PYTHON}" --workers 3

echo '[ev1-finalsync] ALL_PROTOCOLS_COMPLETE'
