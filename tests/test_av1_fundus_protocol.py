import importlib.util
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts' / 'run_av1_fundus_paper_protocol.py'
)
SPEC = importlib.util.spec_from_file_location('av1_fundus_protocol', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_av1_fundus_protocol_is_independent_and_locked():
    protocol = MODULE.protocol
    assert protocol.PROTOCOL_ID == 'flexfair-paper-v1-fundus-av1-v1'
    assert protocol.EXPERIMENT_ID == 'fundus_av1_v1_20261127'
    assert protocol.GRIDS == {
        'av1': (
            'penalty_weight', tuple(float(value) for value in range(1, 11))
        ),
    }


def test_av1_fundus_protocol_has_fifty_jobs():
    protocol = MODULE.protocol
    assert protocol.SEEDS == (0, 1, 2, 3, 4)
    assert protocol.EPOCHS == 30
    assert protocol.TOP_K == 20
    assert sum(len(values) for _, values in protocol.GRIDS.values()) * 5 == 50
