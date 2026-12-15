#!/usr/bin/env python3
"""Run qV2-R2 on the locked stratified cervical 5% paper protocol."""

import importlib.util
import sys
from pathlib import Path


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
# Load a private copy of the common protocol module.  Several legacy wrapper
# scripts mutate its module-level constants at import time; isolation prevents
# importing another wrapper in the same process from changing this protocol.
_BASE_SPEC = importlib.util.spec_from_file_location(
    '_qv2r2_flexfair_base',
    _SCRIPT_DIR / 'run_flexfair_paper_protocol.py',
)
_private_base = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_SPEC.name] = _private_base
_BASE_SPEC.loader.exec_module(_private_base)

_SPEC = importlib.util.spec_from_file_location(
    '_cervical5_qv2r2_base',
    _SCRIPT_DIR / 'run_cervical5_baselines_ev1_qv2_av1_protocol.py',
)
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_shared_base = sys.modules.get('run_flexfair_paper_protocol')
sys.modules['run_flexfair_paper_protocol'] = _private_base
try:
    _SPEC.loader.exec_module(runner)
finally:
    if _shared_base is None:
        del sys.modules['run_flexfair_paper_protocol']
    else:
        sys.modules['run_flexfair_paper_protocol'] = _shared_base

runner.base.PROTOCOL_ID = 'flexfair-paper-v1-cervical5-qv2r2-v1'
runner.base.EXPERIMENT_ID = 'cervical5_qv2r2_20261202'
runner.base.GRIDS = {
    'qv2-r2': (
        'penalty_weight',
        tuple(float(value) for value in range(1, 11)),
    ),
}


if __name__ == '__main__':
    runner.base.main()
