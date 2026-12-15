import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2R import QV2RTrainPublic
from tests.test_qv2 import make_qv2
from tests.test_qv1 import stats


def make_qv2r():
    algorithm = make_qv2()
    algorithm.__class__ = QV2RTrainPublic
    algorithm.qv2r_gap_ema_decay = 0.7
    algorithm.qv2r_gap_step_limit = 0.25
    algorithm.qv2r_gap_confirm_rounds = 2
    algorithm.qv2r_uncertainty_ratio = 1.0
    algorithm._qv2r_smoothed_deviations = None
    algorithm._qv2r_pending_directions = [0, 0, 0]
    algorithm._qv2r_direction_streaks = [0, 0, 0]
    algorithm._qv2r_initialized = False
    return algorithm


class QV2RTests(unittest.TestCase):
    def test_first_update_preserves_qv2_direction_without_zero_warm_start(self):
        algorithm = make_qv2r()
        current = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        algorithm._update_weak_coefficients(current)
        coefficients = algorithm._qv2_gap_coefficients
        self.assertLess(coefficients[0], 0.0)
        self.assertGreater(coefficients[1], 0.0)
        self.assertLess(coefficients[2], 0.0)
        self.assertEqual(algorithm.last_ev1_stats['qv2r_controller_action'],
                         'initialize')

    def test_unreliable_audit_holds_previous_coefficients(self):
        algorithm = make_qv2r()
        first = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        algorithm._update_weak_coefficients(first)
        previous = list(algorithm._qv2_gap_coefficients)
        noisy = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        noisy['ea_se'] = 10.0
        algorithm._update_weak_coefficients(noisy)
        self.assertEqual(algorithm._qv2_gap_coefficients, previous)
        self.assertEqual(algorithm.last_ev1_stats['qv2r_controller_action'],
                         'hold_unreliable_audit')

    def test_trust_region_limits_coefficient_change(self):
        algorithm = make_qv2r()
        first = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        algorithm._update_weak_coefficients(first)
        previous = list(algorithm._qv2_gap_coefficients)
        current = algorithm._audit_values(stats([0.4, 0.8, 0.7]))
        current['ea_se'] = 0.0
        algorithm._update_weak_coefficients(current)
        for old, new in zip(previous, algorithm._qv2_gap_coefficients):
            self.assertLessEqual(abs(new - old), 0.25 + 1e-12)

    def test_qv2r_entry_points_are_independent(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        factory = (SOURCE_ROOT / 'FedBasicFunc' / 'FedBasic.py').read_text(
            encoding='utf-8'
        )
        self.assertIn("args.method in ('qv2-r', 'qv2r')", source)
        self.assertIn("args.alg = 'qv2r'", source)
        self.assertIn("args.alg == 'qv2r'", factory)


if __name__ == '__main__':
    unittest.main()
