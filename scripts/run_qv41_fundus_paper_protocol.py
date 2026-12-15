#!/usr/bin/env python3
"""Run qV4-1 under the locked three-site fundus paper protocol."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_fundus_paper_protocol_qv41',
    Path(__file__).with_name('run_flexfair_paper_protocol.py'),
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)

protocol.PROTOCOL_ID = 'flexfair-paper-v1-fundus-qv41-v1'
protocol.EXPERIMENT_ID = 'fundus_qv41_v1_20261127'
protocol.GRIDS = {
    'qv41': ('penalty_weight', tuple(float(value) for value in range(1, 11))),
}


if __name__ == '__main__':
    protocol.main()
