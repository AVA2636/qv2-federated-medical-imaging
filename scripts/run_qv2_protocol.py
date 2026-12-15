#!/usr/bin/env python3
"""Reproduce the preliminary validation-selected qV2 protocol.

This runner predates the locked formal protocol in EXPERIMENT_PROTOCOL.md.
Its outputs are preliminary and must not be reported as flexfair-paper-v1.
"""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_qv2_protocol_base', Path(__file__).with_name('run_ev11_protocol.py')
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)


protocol.METHOD = 'qv2'
protocol.LABEL = 'qv2'
protocol.EXPERIMENT_IDS = {
    'fundus': 'qv2_fundus_full_preliminary_v1',
    'polyp5': 'qv2_polyp_stratified_5pct_preliminary_v1',
}


if __name__ == '__main__':
    protocol.main()

