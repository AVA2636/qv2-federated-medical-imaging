import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV1 import QV1TrainPublic
from FedMethods.Fairness.Weighted.Public.QV3 import QV3TrainPublic
from FedMethods.Fairness.Weighted.Public.QV41 import QV41TrainPublic
from tests.test_qv3 import make_qv3


def make_qv41(site_count=3):
    algorithm = make_qv3(site_count)
    algorithm.__class__ = QV41TrainPublic
    return algorithm


class QV41Tests(unittest.TestCase):
    def test_inherits_unit_aware_2d_and_3d_audit(self):
        self.assertTrue(issubclass(QV41TrainPublic, QV3TrainPublic))

    def test_controller_uses_only_case_weighted_paper_ea_direction(self):
        algorithm = make_qv41()
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 1},
            {'mean': 0.6, 'se': 0.01, 'count': 8},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])

        algorithm._update_weak_coefficients(current)

        self.assertEqual(
            algorithm._qv2_gap_coefficients,
            algorithm.last_ev1_stats['qv3_paper_ea_coefficients'],
        )
        self.assertFalse(
            algorithm.last_ev1_stats['qv41_range_used_for_control']
        )
        self.assertNotEqual(
            algorithm._qv2_gap_coefficients,
            algorithm.last_ev1_stats['qv3_range_coefficients'],
        )

    def test_rollback_adds_only_credible_ea_to_qv1_utility_guards(self):
        algorithm = make_qv41()
        reference = algorithm._audit_values([
            {'mean': 0.70, 'se': 0.001, 'count': 8},
            {'mean': 0.65, 'se': 0.001, 'count': 1},
            {'mean': 0.68, 'se': 0.001, 'count': 1},
        ])
        current = algorithm._audit_values([
            {'mean': 0.72, 'se': 0.001, 'count': 8},
            {'mean': 0.64, 'se': 0.001, 'count': 1},
            {'mean': 0.68, 'se': 0.001, 'count': 1},
        ])

        base = QV1TrainPublic._weighted_rollback_score(
            algorithm, current, reference
        )
        ea_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(algorithm.qv1_ea_tolerance, algorithm.ev1_eps)
        expected = base - algorithm.qv2_gap_weight * ea_delta

        self.assertAlmostEqual(
            algorithm._weighted_rollback_score(current, reference), expected
        )

    def test_entry_point_registers_qv41_and_display_alias(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method in ('qv41', 'qv4-1')", source)
        self.assertIn("args.alg = 'qv41'", source)


if __name__ == '__main__':
    unittest.main()
