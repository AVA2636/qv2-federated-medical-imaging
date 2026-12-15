import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))


def load_runner():
    path = ROOT / 'scripts' / 'run_locked_prostate_paper_protocol.py'
    spec = importlib.util.spec_from_file_location('prostate_protocol', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protocol_identity_grid_and_ours_lock():
    module = load_runner()
    manifest = json.loads((
        ROOT / 'PROSTATE_CONFIG_GRID_flexfair-paper-v1.json'
    ).read_text(encoding='utf-8'))
    assert module.protocol.PROTOCOL_ID == 'flexfair-paper-v1-prostate-v1'
    assert manifest['method_roles']['qv2'] == 'ours'
    assert sum(len(values) for _, values in module.protocol.GRIDS.values()) == 97
    assert 97 * 5 == manifest['job_count'] == 485


def test_prostate_metrics_use_six_sites_and_case_weighted_overall():
    module = load_runner()
    row = ['ignored', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', 'ignored']
    metrics = module.paper_metrics(row)
    expected = sum(
        value * count for value, count in zip(
            (0.1, 0.2, 0.3, 0.4, 0.5, 0.6), (3, 6, 3, 4, 6, 3)
        )
    ) / 25
    assert abs(metrics['overall_dice'] - expected) < 1e-12
    assert metrics['worst_site_dice'] == 0.1


def test_adjacent_slices_repeat_volume_edges():
    from FedBasicFunc.Data.DataProstate import adjacent_slices

    volume = np.arange(2 * 2 * 3).reshape(2, 2, 3)
    first = adjacent_slices(volume, 0)
    last = adjacent_slices(volume, 2)
    assert np.array_equal(first[:, :, 0], first[:, :, 1])
    assert np.array_equal(last[:, :, 1], last[:, :, 2])


def test_flexfair_uses_memory_equivalent_sequential_backward():
    source = (ROOT / 'src' / 'FedPublicTrain.py').read_text(encoding='utf-8')
    branch = source.split("elif args.method == 'flexfair':", 1)[1].split(
        "elif args.method == 'spuflexfair':", 1
    )[0]
    assert 'args.sequential_fairness_backward = 1' in branch


def test_prostate_dataset_keeps_args_for_fedlwr_audit():
    source = (
        ROOT / 'src' / 'FedBasicFunc' / 'Data' / 'DataProstate.py'
    ).read_text(encoding='utf-8')
    assert 'self.args = args' in source


def test_fresh_rerun_has_isolated_experiment_id():
    path = ROOT / 'scripts' / 'run_locked_prostate_paper_protocol_rerun.py'
    source = path.read_text(encoding='utf-8')
    assert 'prostate_flexfair_paper_v1_all_methods_rerun_20261123' in source
    assert 'run_locked_prostate_paper_protocol.py' in source


def test_av1_runner_uses_locked_six_site_protocol_and_full_grid():
    path = ROOT / 'scripts' / 'run_av1_prostate_paper_protocol.py'
    spec = importlib.util.spec_from_file_location('prostate_av1_protocol', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    assert module.locked.protocol.PROTOCOL_ID == (
        'flexfair-paper-v1-prostate-av1-v1'
    )
    assert module.locked.protocol.EXPERIMENT_ID == 'prostate_av1_v1_20261202'
    assert module.locked.protocol.GRIDS == {
        'av1': (
            'penalty_weight', tuple(float(value) for value in range(1, 11))
        ),
    }
    assert module.locked.protocol.SEEDS == (0, 1, 2, 3, 4)
    assert module.locked.protocol.EPOCHS == 30
    assert module.locked.protocol.PROSTATE_TEST_COUNTS == (3, 6, 3, 4, 6, 3)
