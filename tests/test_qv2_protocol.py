import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_qv2_protocol.py'
SPEC = importlib.util.spec_from_file_location('run_qv2_protocol', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_qv2_protocol_isolated_from_qv1():
    assert MODULE.protocol.METHOD == 'qv2'
    assert MODULE.protocol.LABEL == 'qv2'
    assert MODULE.protocol.EXPERIMENT_IDS['fundus'].startswith('qv2_')
    assert MODULE.protocol.EXPERIMENT_IDS['polyp5'].startswith('qv2_')

