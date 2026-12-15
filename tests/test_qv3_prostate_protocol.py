import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_runner():
    path = ROOT / 'scripts' / 'run_qv3_prostate_paper_protocol.py'
    spec = importlib.util.spec_from_file_location('qv3_prostate_protocol', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_qv3_protocol_is_preregistered_and_isolated():
    module = load_runner()
    manifest = json.loads((
        ROOT / 'PROSTATE_QV3_CONFIG_GRID_flexfair-paper-v1.json'
    ).read_text(encoding='utf-8'))

    assert module.locked.protocol.PROTOCOL_ID == manifest['protocol_id']
    assert module.locked.protocol.EXPERIMENT_ID == manifest['experiment_id']
    assert module.locked.protocol.GRIDS == {
        'qv3': ('penalty_weight', tuple(float(value) for value in range(1, 11)))
    }
    assert manifest['job_count'] == 50
