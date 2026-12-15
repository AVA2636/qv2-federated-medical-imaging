import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
sys.path.insert(0, str(SCRIPTS))


def test_protocol_has_expected_methods_and_job_count():
    path = SCRIPTS / 'run_polyp5_baselines_ev1_qv2_av1_protocol.py'
    spec = importlib.util.spec_from_file_location('polyp5_final_protocol', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    grids = module.polyp.base.GRIDS
    assert set(grids) == {
        'fedavg', 'flexfair', 'afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal',
        'fedce', 'fedlwr', 'ev1', 'qv2', 'av1',
    }
    assert sum(len(values) for _, values in grids.values()) == 101
    assert sum(len(values) for _, values in grids.values()) * 5 == 505
