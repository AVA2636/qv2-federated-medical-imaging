#!/usr/bin/env python3
"""Protocol-v4 deterministic and stability-aware EV1-2 runner."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_ev12_v4_base', Path(__file__).with_name('run_ev11_protocol.py')
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)
protocol.METHOD = 'ev1-2'
protocol.LABEL = 'ev12'
protocol.EXPERIMENT_IDS = {
    'fundus': 'ev12_fundus_full_protocol_v4r1_20261120',
    'polyp5': 'ev12_polyp_stratified_5pct_protocol_v4r1_20261120',
}
protocol.FORMAL_SEEDS = (5, 6, 7, 8, 9)
protocol.STABILITY_SELECTION = True
protocol.DETERMINISTIC_TRAINING = True
protocol.DETERMINISM_GATE_PATHS = {
    'fundus': Path('output/uniform_fundus_full_protocol_v4r1_20261120/determinism_gate.json'),
    'polyp5': Path('output/polyp5_all_methods_protocol_v4r1_20261120/determinism_gate.json'),
}
protocol.PUBLIC_REFERENCE_SELECTIONS = {
    'fundus': Path('output/uniform_fundus_full_protocol_v4r1_20261120/selection.json'),
    'polyp5': Path('output/polyp5_all_methods_protocol_v4r1_20261120/selection.json'),
}


if __name__ == '__main__':
    protocol.main()
