import importlib.util
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts' / 'run_locked_fundus_paper_protocol.py'
)
SPEC = importlib.util.spec_from_file_location('locked_fundus_protocol', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_locked_protocol_identity_and_method_set():
    protocol = MODULE.protocol
    assert protocol.PROTOCOL_ID == 'flexfair-paper-v1'
    assert protocol.EXPERIMENT_ID == 'fundus_flexfair_paper_v1_dense_all_methods_20261121'
    assert set(protocol.GRIDS) == {
        'fedavg', 'flexfair', 'afl', 'qffl', 'fedmgda', 'fcfl',
        'fedheal', 'fedce', 'fedlwr', 'ev1', 'qv1', 'qv2',
    }


def test_every_registered_configuration_uses_all_five_seeds():
    protocol = MODULE.protocol
    configurations = sum(
        len(values) for _, values in protocol.GRIDS.values()
    )
    assert protocol.SEEDS == (0, 1, 2, 3, 4)
    assert configurations == 101
    assert configurations * len(protocol.SEEDS) == 505
    assert len(protocol.GRIDS['fedavg'][1]) == 1
    assert any(len(values) > 5 for _, values in protocol.GRIDS.values())


def test_no_validation_selection_stage():
    source = SCRIPT.read_text(encoding='utf-8')
    assert 'VALIDATION_SEEDS' not in source
    assert 'select_candidate' not in source

