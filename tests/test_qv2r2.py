import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2R2 import QV2R2TrainPublic
from tests.test_qv2 import make_qv2


def site_stats(values, counts=None, ses=None):
    counts = counts or [20] * len(values)
    ses = ses or [0.005] * len(values)
    return [
        {'mean': value, 'se': se, 'count': count}
        for value, se, count in zip(values, ses, counts)
    ]


def make_qv2r2():
    algorithm = make_qv2()
    algorithm.__class__ = QV2R2TrainPublic
    algorithm.qv2r2_gap_ema_decay = 0.5
    algorithm.qv2r2_gap_step_limit = 0.25
    algorithm.qv2r2_gap_confirm_rounds = 2
    algorithm.qv2r2_uncertainty_ratio = 1.0
    algorithm.qv2r2_weight_ema_decay = 0.5
    algorithm.qv2r2_weight_step_limit = 0.08
    algorithm._qv2r2_smoothed_deviations = None
    algorithm._qv2r2_pending_directions = [0, 0, 0]
    algorithm._qv2r2_direction_streaks = [0, 0, 0]
    algorithm._qv2r2_aggregation_weights = None
    return algorithm


class QV2R2Tests(unittest.TestCase):
    def test_audit_matches_case_weighted_paper_ea(self):
        algorithm = make_qv2r2()
        current = algorithm._audit_values(site_stats(
            [0.8, 0.4, 0.7], counts=[90, 5, 5], ses=[0.0, 0.0, 0.0]
        ))
        self.assertAlmostEqual(current['overall'], 0.775)
        self.assertAlmostEqual(current['ea'], 0.375)
        self.assertEqual(current['ea_site'], 1)

    def test_unreliable_site_decays_instead_of_holding_stale_control(self):
        algorithm = make_qv2r2()
        first = algorithm._audit_values(site_stats(
            [0.8, 0.4, 0.7], ses=[0.0, 0.0, 0.0]
        ))
        algorithm._update_weak_coefficients(first)
        previous = list(algorithm._qv2_gap_coefficients)
        noisy = algorithm._audit_values(site_stats(
            [0.8, 0.4, 0.7], ses=[10.0, 10.0, 10.0]
        ))
        algorithm._update_weak_coefficients(noisy)
        for old, new in zip(previous, algorithm._qv2_gap_coefficients):
            self.assertLessEqual(abs(new), abs(old) + 1e-12)
        self.assertTrue(all(
            algorithm.last_ev1_stats['qv2r2_site_unreliable']
        ))

    def test_unconfirmed_reversal_moves_old_control_toward_zero(self):
        algorithm = make_qv2r2()
        first = algorithm._audit_values(site_stats(
            [0.8, 0.4, 0.7], ses=[0.0, 0.0, 0.0]
        ))
        algorithm._update_weak_coefficients(first)
        old = algorithm._qv2_gap_coefficients[0]
        reversed_audit = algorithm._audit_values(site_stats(
            [0.4, 0.8, 0.7], ses=[0.0, 0.0, 0.0]
        ))
        algorithm._qv2r2_smoothed_deviations = list(
            reversed_audit['site_deviations']
        )
        algorithm._update_weak_coefficients(reversed_audit)
        new = algorithm._qv2_gap_coefficients[0]
        self.assertLessEqual(abs(new), abs(old) + 1e-12)

    def test_final_composed_weights_are_normalized_and_smoothed(self):
        algorithm = make_qv2r2()
        algorithm._ev11_audit_active = True
        algorithm._ev11_reliability = 1.0
        algorithm._ev11_trust = 1.0
        algorithm._qv1_weak_coefficients = [0.0, 1.0, 0.0]
        algorithm._qv2_gap_coefficients = [-1.0, 1.0, 0.0]
        fedavg = [0.4, 0.35, 0.25]
        weights = algorithm._aggregation_weights([40, 35, 25])
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], fedavg[1])
        self.assertLess(max(
            abs(value - base) for value, base in zip(weights, fedavg)
        ), 0.081)

    def test_entry_points_are_independent(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        factory = (SOURCE_ROOT / 'FedBasicFunc' / 'FedBasic.py').read_text(
            encoding='utf-8'
        )
        self.assertIn("args.method in ('qv2-r2', 'qv2r2')", source)
        self.assertIn("args.alg = 'qv2r2'", source)
        self.assertIn("args.alg == 'qv2r2'", factory)


if __name__ == '__main__':
    unittest.main()
