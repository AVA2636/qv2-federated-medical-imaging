#!/usr/bin/env python3
"""Fixed five-candidate qV1 protocol for fundus or polyp 5%."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_qv1_protocol_base', Path(__file__).with_name('run_ev11_protocol.py')
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)


protocol.METHOD = 'qv1'
protocol.LABEL = 'qv1'
protocol.EXPERIMENT_IDS = {
    'fundus': 'qv1_fundus_full_protocol_v3_20261120',
    'polyp5': 'qv1_polyp_stratified_5pct_protocol_v3_20261120',
}


if __name__ == '__main__':
    protocol.main()
