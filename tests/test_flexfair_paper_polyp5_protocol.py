import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'run_flexfair_paper_polyp5_protocol.py'
SPEC = importlib.util.spec_from_file_location('paper_polyp', SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = protocol
SPEC.loader.exec_module(protocol)


def test_polyp_paper_metric_uses_test_sample_overall():
    result = protocol.paper_metrics(['0.65', '0.5', '0.8'])
    assert result['overall_dice'] == 0.65
    assert result['worst_site_dice'] == 0.5
    assert result['paper_ea'] == pytest.approx(0.15)


def test_polyp_uses_frozen_formal_small_dataset_for_each_seed(tmp_path):
    job = protocol.base.Job('fedavg', 'none', 0.0, 3)
    assert protocol.data_root(tmp_path, job) == tmp_path / 'seed_3' / 'formal'
