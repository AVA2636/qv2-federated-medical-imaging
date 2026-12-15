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


def test_public_documentation_identifies_qv2_as_ours():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    method = (ROOT / 'docs' / 'QV2_METHOD.md').read_text(encoding='utf-8')
    assert '**qV2 (ours)**' in readme
    assert 'qV2 is the sole primary method' in method
