import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    'run_qv1_protocol', SCRIPTS / 'run_qv1_protocol.py'
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class QV1ProtocolTests(unittest.TestCase):
    def test_uses_registered_five_candidate_budget(self):
        self.assertEqual(
            MODULE.protocol.WEIGHTS, (2.0, 4.0, 6.0, 8.0, 10.0)
        )
        self.assertEqual(MODULE.protocol.METHOD, 'qv1')

    def test_uses_isolated_experiment_ids(self):
        self.assertEqual(
            MODULE.protocol.EXPERIMENT_IDS['fundus'],
            'qv1_fundus_full_protocol_v3_20261120',
        )
        self.assertEqual(
            MODULE.protocol.EXPERIMENT_IDS['polyp5'],
            'qv1_polyp_stratified_5pct_protocol_v3_20261120',
        )

    def test_shared_selector_enforces_two_98_percent_floors(self):
        source = (SCRIPTS / 'run_ev11_protocol.py').read_text(encoding='utf-8')
        self.assertIn('PERFORMANCE_FLOOR_RATIO = 0.98', source)
        self.assertIn("'overall_dice': PERFORMANCE_FLOOR_RATIO * best_overall", source)
        self.assertIn("'worst_site_dice': PERFORMANCE_FLOOR_RATIO * best_worst", source)
        self.assertIn("summaries[weight]['ea']", source)


if __name__ == '__main__':
    unittest.main()
