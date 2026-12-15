import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'run_cervical5_qv2s_protocol.py'
SPEC = importlib.util.spec_from_file_location('cervical5_qv2s', SCRIPT)
PROTOCOL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROTOCOL
SPEC.loader.exec_module(PROTOCOL)


def test_protocol_is_independent_and_locked_to_qv2s():
    base = PROTOCOL.runner.base
    assert base.PROTOCOL_ID == 'flexfair-paper-v1-cervical5-qv2s-v1'
    assert base.EXPERIMENT_ID == 'cervical5_qv2s_20261201'
    assert base.GRIDS == {
        'qv2-s': (
            'penalty_weight',
            (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0),
        ),
    }


def test_protocol_has_fifty_jobs_and_paper_metrics():
    base = PROTOCOL.runner.base
    assert sum(len(values) for _, values in base.GRIDS.values()) * 5 == 50
    result = PROTOCOL.runner.paper_metrics(
        ['0.7', '0.8', '0.6', '0.75', '0.65']
    )
    assert result == {
        'overall_dice': 0.7,
        'worst_site_dice': 0.6,
        'paper_ea': 0.10000000000000009,
        'site_dice': (0.8, 0.6, 0.75, 0.65),
    }


def test_commands_use_frozen_formal_data_without_resampling():
    base = PROTOCOL.runner.base
    job = base.Job('qv2-s', 'penalty_weight', 3.0, 2)

    class Args:
        python = 'python'
        gpu = '0'

    command = PROTOCOL.runner.command(
        ROOT, Path('/datasets/cervical5'), job, Args()
    )
    data_path = command[command.index('--datapath') + 1].replace('\\', '/')
    assert data_path.endswith('/seed_2/formal/')
    assert command[command.index('--method') + 1] == 'qv2-s'
    assert command[command.index('--sample_ratio') + 1] == '1'
    assert command[command.index('--sample_seed') + 1] == '2'
    assert command[command.index('--penalty_weight') + 1] == '3.0'
