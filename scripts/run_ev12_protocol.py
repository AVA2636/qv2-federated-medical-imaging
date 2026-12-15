#!/usr/bin/env python3
"""Fixed five-candidate EV1-2 protocol for fundus or polyp 5%."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_ev12_protocol_base', Path(__file__).with_name('run_ev11_protocol.py')
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)


protocol.METHOD = 'ev1-2'
protocol.LABEL = 'ev12'
protocol.EXPERIMENT_IDS = {
    'fundus': 'ev12r1_fundus_full_protocol_v2_20261119',
    'polyp5': 'ev12r1_polyp_stratified_5pct_protocol_v2_20261119',
}


if __name__ == '__main__':
    protocol.main()
