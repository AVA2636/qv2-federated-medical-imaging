import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'run_ev12_protocol', SCRIPTS / 'run_ev12_protocol.py'
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class EV12ProtocolTests(unittest.TestCase):
    def test_uses_only_five_registered_candidates(self):
        self.assertEqual(
            MODULE.protocol.WEIGHTS, (2.0, 4.0, 6.0, 8.0, 10.0)
        )
        self.assertEqual(MODULE.protocol.METHOD, 'ev1-2')

    def test_has_isolated_experiment_ids(self):
        self.assertEqual(
            MODULE.protocol.EXPERIMENT_IDS['fundus'],
            'ev12r1_fundus_full_protocol_v2_20261119',
        )
        self.assertEqual(
            MODULE.protocol.EXPERIMENT_IDS['polyp5'],
            'ev12r1_polyp_stratified_5pct_protocol_v2_20261119',
        )


if __name__ == '__main__':
    unittest.main()
