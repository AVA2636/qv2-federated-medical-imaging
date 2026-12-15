import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'run_fundus_baselines_ev1_qv2_av1_protocol_rerun.py'
SPEC = importlib.util.spec_from_file_location('fundus_rerun_protocol', SCRIPT)
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


def test_fundus_rerun_is_independent_and_locked():
    protocol = RUNNER.protocol
    assert protocol.PROTOCOL_ID == (
        'flexfair-paper-v1-fundus-baselines-ev1-qv2-av1-rerun-v1'
    )
    assert protocol.EXPERIMENT_ID == (
        'fundus_flexfair_paper_v1_baselines_ev1_qv2_av1_rerun_20261201'
    )
    assert set(protocol.GRIDS) == {
        'fedavg', 'flexfair', 'afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal',
        'fedce', 'fedlwr', 'ev1', 'qv2', 'av1',
    }


def test_fundus_rerun_has_complete_registered_grid():
    grids = RUNNER.protocol.GRIDS
    assert sum(len(values) for _, values in grids.values()) == 101
    assert sum(len(values) for _, values in grids.values()) * 5 == 505
    assert grids['fedmgda'][1][-1] == 1.0 / 3.0
    assert all(3 * value <= 1.0 + 1e-12 for value in grids['fedmgda'][1])


def test_fundus_rerun_uses_locked_paper_metrics():
    protocol = RUNNER.protocol
    result = protocol.paper_metrics(['unused', '0.7', '0.8', '0.6'])
    expected = (0.7 * 7 + 0.8 * 20 + 0.6 * 5) / 32
    assert result['overall_dice'] == expected
    assert result['worst_site_dice'] == 0.6
    assert result['paper_ea'] == max(
        abs(value - expected) for value in (0.7, 0.8, 0.6)
    )
