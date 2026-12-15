import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'run_cervical5_qv2_repeat_protocol.py'
SPEC = importlib.util.spec_from_file_location('cervical5_qv2_repeat', SCRIPT)
REPEAT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = REPEAT
SPEC.loader.exec_module(REPEAT)


def test_repeat_is_independent_and_locked_to_qv2():
    base = REPEAT.runner.base
    assert base.PROTOCOL_ID == 'flexfair-paper-v1-cervical5-qv2-repeat-v1'
    assert base.EXPERIMENT_ID == 'cervical5_qv2_repeat_20261201'
    assert base.GRIDS == {
        'qv2': (
            'penalty_weight',
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        ),
    }


def test_repeat_has_fifty_jobs_and_same_cervical_metrics():
    base = REPEAT.runner.base
    assert sum(len(values) for _, values in base.GRIDS.values()) * 5 == 50
    result = REPEAT.runner.paper_metrics(['0.7', '0.8', '0.6', '0.75', '0.65'])
    assert result['overall_dice'] == 0.7
    assert result['worst_site_dice'] == 0.6
