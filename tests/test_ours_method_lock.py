import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_qv2_is_the_only_locked_primary_method():
    lock = json.loads((ROOT / 'OURS_METHOD_LOCK.json').read_text(encoding='utf-8'))

    assert lock['status'] == 'locked'
    assert lock['method_id'] == 'qv2'
    assert lock['paper_label'] == 'qV2 (ours)'
    assert lock['role'] == 'sole_primary_method'
    assert set(lock['development_variants']) == {'ev1', 'qv1'}


def test_paired_statistics_defaults_to_qv2():
    path = ROOT / 'scripts' / 'paired_protocol_statistics.py'
    spec = importlib.util.spec_from_file_location('paired_protocol_statistics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.DEFAULT_OURS_METHOD == 'qv2'
