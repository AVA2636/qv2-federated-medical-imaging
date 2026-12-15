import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV3 import QV3TrainPublic
from tests.test_qv2 import make_qv2


def make_qv3(site_count=3):
    algorithm = make_qv2()
    algorithm.__class__ = QV3TrainPublic
    algorithm.qv3_weight_scale = 1.0
    algorithm.qv3_max_fairness_share = 1.0
    algorithm.qv3_client_cap_multiplier = 2.0
    algorithm.qv3_min_ea_target = 0.005
    algorithm.qv3_uncertainty_scale = 1.0
    algorithm.qv3_case_batch_size = 8
    algorithm.qv3_audit_split = 'auto'
    algorithm.qv3_range_mix = 0.5
    algorithm._qv3_volume_audit = False
    algorithm._qv3_train_unit_counts = [10] * site_count
    algorithm._qv3_audit_unit_counts = [10] * site_count
    algorithm._qv3_dynamic_ea_target = 0.005
    algorithm._qv1_progress_history = [[] for _ in range(site_count)]
    algorithm._qv1_improvement_rate = [None] * site_count
    algorithm._qv1_success_streak = [0] * site_count
    algorithm._qv1_weak_coefficients = [0.0] * site_count
    algorithm._qv2_gap_coefficients = [0.0] * site_count
    return algorithm


class QV3Tests(unittest.TestCase):
    def test_audit_uses_case_weighted_overall_and_official_ea(self):
        algorithm = make_qv3(2)
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 9},
            {'mean': 0.6, 'se': 0.02, 'count': 1},
        ])

        self.assertAlmostEqual(current['overall'], 0.87)
        self.assertAlmostEqual(current['ea'], 0.27)
        self.assertEqual(current['worst_site'], 1)

    def test_audit_ea_se_accounts_for_overall_covariance(self):
        algorithm = make_qv3(2)
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.1, 'count': 3},
            {'mean': 0.5, 'se': 0.2, 'count': 1},
        ])

        expected = ((0.75 * 0.1) ** 2 + (0.75 * 0.2) ** 2) ** 0.5
        self.assertAlmostEqual(current['ea_se'], expected)

    def test_audit_rejects_empty_sites(self):
        algorithm = make_qv3(2)
        with self.assertRaisesRegex(ValueError, 'at least one case per site'):
            algorithm._audit_values([
                {'mean': 0.9, 'se': 0.1, 'count': 3},
                {'mean': 0.0, 'se': 0.0, 'count': 0},
            ])

    def test_penalty_weight_changes_effective_control_strength(self):
        algorithm = make_qv3()
        algorithm._ev11_reliability = 1.0
        algorithm._ev11_trust = 1.0

        algorithm.args.penalty_weight = 1.0
        low = algorithm._control_strength()
        algorithm.args.penalty_weight = 10.0
        high = algorithm._control_strength()

        self.assertGreater(high, low)
        self.assertLessEqual(high, algorithm.qv3_max_fairness_share)

    def test_active_control_restores_reliable_qv2_floor(self):
        algorithm = make_qv3()
        algorithm.args.penalty_weight = 0.0
        algorithm._ev11_audit_active = True
        algorithm._ev11_reliability = 0.8
        algorithm._ev11_trust = 1.0
        algorithm._qv1_weak_coefficients = [1.0, 0.0, 0.0]

        self.assertAlmostEqual(
            algorithm._qv1_control_strength(),
            algorithm.qv1_min_active_strength * 0.8,
        )

    def test_six_client_cap_scales_with_client_count(self):
        algorithm = make_qv3(6)

        self.assertAlmostEqual(algorithm._adaptive_client_cap(6), 1.0 / 3.0)
        self.assertAlmostEqual(algorithm._adaptive_client_cap(3), 0.5)

    def test_aggregation_uses_case_counts_not_slice_counts(self):
        algorithm = make_qv3(3)
        algorithm._qv3_train_unit_counts = [9, 24, 9]
        algorithm._qv3_audit_unit_counts = [2, 2, 2]
        algorithm._ev11_audit_active = False

        weights = algorithm._aggregation_weights([203, 312, 125])

        self.assertEqual(weights, [9 / 42, 24 / 42, 9 / 42])

    def test_first_round_model_aggregation_uses_training_case_counts(self):
        algorithm = make_qv3(3)
        algorithm._qv3_train_unit_counts = [1, 2, 1]
        algorithm._ev11_audit_active = False
        algorithm._ev1_aggregation_round = 0
        algorithm.sub_model_list = [
            torch.nn.Linear(1, 1, bias=False) for _ in range(3)
        ]
        for value, model in enumerate(algorithm.sub_model_list, start=1):
            model.weight.data.fill_(float(value))

        state = algorithm._aggregate_global(
            algorithm.sub_model_list[0].state_dict(), [100, 1, 1], 102
        )

        self.assertAlmostEqual(float(state['weight']), 2.0)
        self.assertEqual(
            algorithm.last_ev1_stats['aggregation_weights'],
            [0.25, 0.5, 0.25],
        )

    def test_qv3_validates_inherited_qv2_parameters(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        branch = source.split("elif args.method == 'qv3':", 1)[1].split(
            "elif args.method == 'ev2':", 1
        )[0]

        self.assertIn('args.qv2_gap_gain < 0', branch)
        self.assertIn('args.qv2_gap_weight < 0', branch)
        self.assertIn('0 < args.qv2_min_site_factor <= 1', branch)

    def test_gap_controller_uses_weighted_overall(self):
        algorithm = make_qv3(3)
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 8},
            {'mean': 0.6, 'se': 0.01, 'count': 1},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])

        algorithm._update_weak_coefficients(current)

        self.assertLess(algorithm._qv2_gap_coefficients[0], 0.0)
        self.assertGreater(algorithm._qv2_gap_coefficients[1], 0.0)
        self.assertGreater(algorithm._qv2_gap_coefficients[2], 0.0)

    def test_gap_controller_blends_range_and_paper_ea(self):
        algorithm = make_qv3(3)
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 8},
            {'mean': 0.6, 'se': 0.01, 'count': 1},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])

        algorithm._update_weak_coefficients(current)

        self.assertEqual(algorithm.last_ev1_stats['qv3_range_mix'], 0.5)
        for actual, expected in zip(
                algorithm.last_ev1_stats['qv3_range_coefficients'],
                [-1.0, 0.5, 1.0]):
            self.assertAlmostEqual(actual, expected)

    def test_rollback_penalizes_range_regression(self):
        algorithm = make_qv3(3)
        reference = algorithm._audit_values([
            {'mean': 0.70, 'se': 0.001, 'count': 10},
            {'mean': 0.65, 'se': 0.001, 'count': 10},
            {'mean': 0.68, 'se': 0.001, 'count': 10},
        ])
        current = algorithm._audit_values([
            {'mean': 0.80, 'se': 0.001, 'count': 10},
            {'mean': 0.55, 'se': 0.001, 'count': 10},
            {'mean': 0.68, 'se': 0.001, 'count': 10},
        ])

        self.assertLess(
            algorithm._weighted_rollback_score(current, reference), 0.0
        )

    def test_volume_audit_detection_is_capability_based(self):
        source = (SOURCE_ROOT / 'FedMethods' / 'Fairness' / 'Weighted' /
                  'Public' / 'QV3.py').read_text(encoding='utf-8')

        self.assertNotIn("public_dataset', None) != 'prostate'", source)
        self.assertIn('_dataset_has_volume_cases', source)

    def test_entry_point_registers_qv3(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method == 'qv3'", source)
        self.assertIn("args.alg = 'qv3'", source)


if __name__ == '__main__':
    unittest.main()
