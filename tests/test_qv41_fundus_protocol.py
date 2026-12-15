import importlib.util
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts' / 'run_qv41_fundus_paper_protocol.py'
)
SPEC = importlib.util.spec_from_file_location('qv41_fundus_protocol', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_qv41_fundus_protocol_is_isolated_and_locked():
    protocol = MODULE.protocol
    assert protocol.PROTOCOL_ID == 'flexfair-paper-v1-fundus-qv41-v1'
    assert protocol.EXPERIMENT_ID == 'fundus_qv41_v1_20261127'
    assert protocol.GRIDS == {
        'qv41': (
            'penalty_weight', tuple(float(value) for value in range(1, 11))
        ),
    }


def test_qv41_fundus_protocol_has_fifty_deterministic_jobs():
    protocol = MODULE.protocol
    assert protocol.SEEDS == (0, 1, 2, 3, 4)
    assert protocol.EPOCHS == 30
    assert protocol.TOP_K == 20
    assert sum(len(values) for _, values in protocol.GRIDS.values()) * 5 == 50
