import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_release_contains_only_qv2_and_verified_datasets():
    lock = json.loads((ROOT / 'QV2_RELEASE.json').read_text(encoding='utf-8'))

    assert lock['method'] == 'qv2'
    assert lock['release_scope'] == 'qv2_only'
    assert set(lock['supported_datasets']) == {'fundus', 'polyp', 'isic'}


def test_public_documentation_identifies_qv2_as_ours():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    method = (ROOT / 'docs' / 'QV2_METHOD.md').read_text(encoding='utf-8')
    assert '本仓库只包含 qV2' in readme
    assert 'qV2 方法定义' in method
