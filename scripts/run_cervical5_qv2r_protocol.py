#!/usr/bin/env python3
"""Run qV2-R on the locked stratified cervical 5% paper protocol."""

import importlib.util
import sys
from pathlib import Path


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_SPEC = importlib.util.spec_from_file_location(
    '_cervical5_qv2r_base',
    _SCRIPT_DIR / 'run_cervical5_baselines_ev1_qv2_av1_protocol.py',
)
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)

runner.base.PROTOCOL_ID = 'flexfair-paper-v1-cervical5-qv2r-v1'
runner.base.EXPERIMENT_ID = 'cervical5_qv2r_20261202'
runner.base.GRIDS = {
    'qv2-r': (
        'penalty_weight',
        tuple(float(value) for value in range(1, 11)),
    ),
}


if __name__ == '__main__':
    runner.base.main()
