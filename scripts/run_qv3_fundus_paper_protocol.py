#!/usr/bin/env python3
"""Run qV3 under the locked three-site fundus paper protocol."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_fundus_paper_protocol',
    Path(__file__).with_name('run_flexfair_paper_protocol.py'),
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)

protocol.PROTOCOL_ID = 'flexfair-paper-v1-fundus-qv3-general-v2'
protocol.EXPERIMENT_ID = 'fundus_qv3_general_v2_20261126'
protocol.GRIDS = {
    'qv3': ('penalty_weight', tuple(float(value) for value in range(1, 11))),
}


if __name__ == '__main__':
    protocol.main()
