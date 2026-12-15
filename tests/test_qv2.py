import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2 import QV2Trainer
from tests.test_qv2_weak_site import make_qv2_weak, stats


def make_qv2():
    algorithm = make_qv2_weak()
    algorithm.__class__ = QV2Trainer
    algorithm.qv2_gap_gain = 1.0
    algorithm.qv2_gap_weight = 0.35
    algorithm.qv2_min_site_factor = 0.5
    algorithm._qv2_gap_coefficients = [0.0, 0.0, 0.0]
    return algorithm


class QV2Tests(unittest.TestCase):
    def test_gap_controller_boosts_low_site_and_restrains_high_site(self):
        algorithm = make_qv2()
        current = algorithm._audit_values(stats([0.8, 0.4, 0.7]))
        algorithm._update_weak_coefficients(current)

        self.assertLess(algorithm._qv2_gap_coefficients[0], 0.0)
        self.assertGreater(algorithm._qv2_gap_coefficients[1], 0.0)
        self.assertLess(algorithm._qv2_gap_coefficients[2], 0.0)

    def test_gap_adjusted_weights_remain_normalized_and_bounded(self):
        algorithm = make_qv2()
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 1.0
        algorithm._qv2_audit_trust = 1.0
        algorithm._qv2_weak_coefficients = [0.0, 1.0, 0.0]
        algorithm._qv2_gap_coefficients = [-1.0, 1.0, 0.0]

        weights = algorithm._aggregation_weights([40, 35, 25])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], weights[0])
        self.assertLessEqual(max(weights), algorithm.qv2_opt_max_client_weight)

    def test_max_gap_worsening_reduces_rollback_score(self):
        algorithm = make_qv2()
        reference = algorithm._audit_values(stats([0.70, 0.65, 0.68]))
        current = algorithm._audit_values(stats([0.80, 0.55, 0.68]))

        score = algorithm._weighted_rollback_score(current, reference)

        self.assertLess(score, 0.0)

    def test_entry_point_registers_qv2(self):
        from FedPublicTrain import build_parser, configure

        args = build_parser().parse_args([])
        configure(args)

        self.assertEqual(args.method, 'qv2')
        self.assertEqual(args.alg, 'qv2')
        dataset_action = next(
            action for action in build_parser()._actions
            if action.dest == 'public_dataset'
        )
        self.assertEqual(tuple(dataset_action.choices), ('polyp', 'fundus', 'isic'))


if __name__ == '__main__':
    unittest.main()

