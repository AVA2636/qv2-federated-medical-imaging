import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'run_cervical5_baselines_ev1_qv2_av1_protocol.py'
SPEC = importlib.util.spec_from_file_location('cervical5_paper', SCRIPT)
PROTOCOL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PROTOCOL
SPEC.loader.exec_module(PROTOCOL)


def test_grid_matches_locked_polyp_method_set_with_cervical_feasibility():
    grids = PROTOCOL.base.GRIDS
    assert set(grids) == {
        'fedavg', 'flexfair', 'afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal',
        'fedce', 'fedlwr', 'ev1', 'qv2', 'av1',
    }
    assert sum(len(values) for _, values in grids.values()) == 99
    assert sum(len(values) for _, values in grids.values()) * 5 == 495
    parameter, values = grids['fedmgda']
    assert parameter == 'fedmgda_min_weight'
    assert max(values) == 0.25
    assert all(4 * value <= 1 for value in values)


def test_cervical_metrics_use_all_four_sites_and_weighted_overall():
    result = PROTOCOL.paper_metrics(['0.7', '0.8', '0.6', '0.75', '0.65'])
    assert result['overall_dice'] == 0.7
    assert result['worst_site_dice'] == 0.6
    assert result['paper_ea'] == pytest.approx(0.1)
    assert result['site_dice'] == (0.8, 0.6, 0.75, 0.65)


def test_records_preserve_fourth_site():
    job = PROTOCOL.base.Job('fedavg', 'none', 0.0, 0)
    records = PROTOCOL.records_for_run(
        job, Path('global.csv'), [['0.7', '0.8', '0.6', '0.75', '0.65']]
    )
    assert records[0]['site_4_dice'] == 0.65


def test_uses_frozen_formal_dataset_for_each_seed(tmp_path):
    job = PROTOCOL.base.Job('fedavg', 'none', 0.0, 3)
    assert PROTOCOL.data_root(tmp_path, job) == tmp_path / 'seed_3' / 'formal'


def test_command_disables_second_subsampling(tmp_path):
    job = PROTOCOL.base.Job('qv2', 'penalty_weight', 7.0, 2)
    args = SimpleNamespace(python='python', gpu='0')
    command = PROTOCOL.command(ROOT, tmp_path, job, args)
    joined = ' '.join(map(str, command))
    assert '--public_dataset cervical' in joined
    assert '--sample_ratio 1' in joined
    assert '--sample_seed 2' in joined
    assert '--deterministic_training 1' in joined
    assert '--protocol_id flexfair-paper-v1-cervical5' in joined


def test_ev1_qv2_and_av1_entry_points_register_cervical_formal_data():
    source = (ROOT / 'src' / 'FedPublicTrain.py').read_text(encoding='utf-8')
    for method in ('ev1', 'qv2', 'av1'):
        marker = f"args.method == '{method}'"
        start = source.index(marker)
        block = source[start:start + 1600]
        assert "args.public_dataset == 'cervical'" in block
        assert 'args.sample_ratio == 1.0' in block
