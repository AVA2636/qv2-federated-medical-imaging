import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2S import QV2STrainPublic
from tests.test_qv2 import make_qv2
from tests.test_qv1 import stats


def make_qv2s():
    algorithm = make_qv2()
    algorithm.__class__ = QV2STrainPublic
    algorithm.qv2s_gap_ema_decay = 0.8
    return algorithm


class QV2STests(unittest.TestCase):
    def test_uncertainty_shrinks_noisy_gap_control(self):
        algorithm = make_qv2s()
        current = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        algorithm._update_weak_coefficients(current)

        max_gap = algorithm.last_ev1_stats['qv2_max_site_gap']
        uncertainty = algorithm.last_ev1_stats['qv2s_gap_uncertainty']
        expected_raw = max_gap / (
            max_gap + uncertainty + algorithm.ev1_eps
        )
        raw = algorithm.last_ev1_stats['qv2s_raw_gap_coefficients']
        self.assertAlmostEqual(max(abs(value) for value in raw), expected_raw)
        self.assertLess(max(abs(value) for value in raw), 1.0)

    def test_gap_coefficients_use_cross_round_ema(self):
        algorithm = make_qv2s()
        current = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        algorithm._update_weak_coefficients(current)
        first = list(algorithm._qv2_gap_coefficients)
        raw = algorithm.last_ev1_stats['qv2s_raw_gap_coefficients']
        for actual, target in zip(first, raw):
            self.assertAlmostEqual(actual, 0.2 * target)

        algorithm._update_weak_coefficients(current)
        second = algorithm._qv2_gap_coefficients
        for actual, old, target in zip(second, first, raw):
            self.assertAlmostEqual(actual, 0.8 * old + 0.2 * target)

    def test_aggregation_weights_remain_normalized(self):
        algorithm = make_qv2s()
        algorithm._ev11_audit_active = True
        algorithm._ev11_reliability = 1.0
        algorithm._ev11_trust = 1.0
        algorithm._qv1_weak_coefficients = [0.0, 1.0, 0.0]
        algorithm._qv2_gap_coefficients = [-0.2, 0.2, 0.0]

        weights = algorithm._aggregation_weights([40, 35, 25])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertLessEqual(max(weights), algorithm.ev1_max_client_weight)

    def test_entry_point_is_independent_from_qv2(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        factory = (SOURCE_ROOT / 'FedBasicFunc' / 'FedBasic.py').read_text(
            encoding='utf-8'
        )
        self.assertIn("args.method in ('qv2-s', 'qv2s')", source)
        self.assertIn("args.alg = 'qv2s'", source)
        self.assertIn("args.alg == 'qv2s'", factory)


if __name__ == '__main__':
    unittest.main()
