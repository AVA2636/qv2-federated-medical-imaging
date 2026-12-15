#!/usr/bin/env python3
"""Run qV3 under the locked six-site prostate paper protocol."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_locked_prostate_protocol',
    Path(__file__).with_name('run_locked_prostate_paper_protocol.py'),
)
locked = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = locked
_SPEC.loader.exec_module(locked)

locked.protocol.PROTOCOL_ID = 'flexfair-paper-v1-prostate-qv3-general-v2'
locked.protocol.EXPERIMENT_ID = 'prostate_qv3_general_v2_20261126'
locked.protocol.GRIDS = {
    'qv3': ('penalty_weight', tuple(float(value) for value in range(1, 11))),
}


if __name__ == '__main__':
    locked.protocol.main()
