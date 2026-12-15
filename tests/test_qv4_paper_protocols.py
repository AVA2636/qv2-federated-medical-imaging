import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def load(name):
    path = SCRIPTS / name
    spec = importlib.util.spec_from_file_location(name.removesuffix('.py'), path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_qv4_fundus_grid_is_locked_to_five_seeds_and_ten_weights():
    module = load('run_qv4_fundus_paper_protocol.py')
    assert module.protocol.SEEDS == (0, 1, 2, 3, 4)
    assert module.protocol.GRIDS == {
        'qv4': ('penalty_weight', tuple(float(value) for value in range(1, 11)))
    }
    assert module.protocol.EPOCHS == 30
    assert module.protocol.TOP_K == 20


def test_qv4_prostate_uses_locked_six_site_metric_protocol():
    module = load('run_qv4_prostate_paper_protocol.py')
    assert module.locked.protocol.SEEDS == (0, 1, 2, 3, 4)
    assert module.locked.protocol.GRIDS['qv4'][1] == tuple(
        float(value) for value in range(1, 11)
    )
    assert module.locked.protocol.PROSTATE_TEST_COUNTS == (3, 6, 3, 4, 6, 3)


def test_polyp5_full_method_grid_includes_qv4_and_all_locked_baselines():
    import run_flexfair_paper_polyp5_protocol as shared

    snapshot = {
        'protocol_id': shared.base.PROTOCOL_ID,
        'experiment_id': shared.base.EXPERIMENT_ID,
        'grids': shared.base.GRIDS,
    }
    try:
        module = load('run_locked_polyp5_paper_protocol.py')
        assert set(module.polyp.base.GRIDS) == {
            'fedavg', 'flexfair', 'afl', 'qffl', 'fedmgda', 'fcfl',
            'fedheal', 'fedce', 'fedlwr', 'ev1', 'qv2', 'qv3', 'qv4',
        }
        configurations = sum(
            len(values) for _, values in module.polyp.base.GRIDS.values()
        )
        assert configurations == 111
        assert configurations * len(module.polyp.base.SEEDS) == 555
    finally:
        shared.base.PROTOCOL_ID = snapshot['protocol_id']
        shared.base.EXPERIMENT_ID = snapshot['experiment_id']
        shared.base.GRIDS = snapshot['grids']
