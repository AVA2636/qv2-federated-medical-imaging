import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_qv2_protocol.py'
SPEC = importlib.util.spec_from_file_location('run_qv2_protocol', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_qv2_protocol_contains_only_verified_datasets():
    assert set(MODULE.RUNS) == {'fundus', 'polyp5', 'isic5'}
    assert MODULE.RUNS['polyp5'].sample_design == 'fixed_stratified_5_percent'
    assert MODULE.RUNS['isic5'].sample_design == 'fixed_stratified_5_percent_non_iid'
    assert MODULE.RUNS['fundus'].sample_design == 'natural_small_full_training'
