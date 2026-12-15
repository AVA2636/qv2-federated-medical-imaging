#!/usr/bin/env python3
"""v3 98%-floor EV1-2 protocol."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_ev12_v3_base', Path(__file__).with_name('run_ev11_protocol.py')
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)
protocol.METHOD = 'ev1-2'
protocol.LABEL = 'ev12'
protocol.EXPERIMENT_IDS = {
    'fundus': 'ev12_fundus_full_protocol_v3_20261120',
    'polyp5': 'ev12_polyp_stratified_5pct_protocol_v3_20261120',
}


if __name__ == '__main__':
    protocol.main()
