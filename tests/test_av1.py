import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.AV1 import AV1TrainPublic
from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic
from tests.test_qv2 import make_qv2


def make_av1(site_count=3, volume=False):
    algorithm = make_qv2()
    algorithm.__class__ = AV1TrainPublic
    algorithm.av1_case_batch_size = 8
    algorithm.av1_audit_split = 'auto'
    algorithm.av1_client_cap_multiplier = 2.0
    algorithm._av1_volume_adaptation = volume
    algorithm._av1_train_case_counts = [9, 24, 9][:site_count]
    algorithm._av1_audit_case_counts = list(
        algorithm._av1_train_case_counts
    )
    return algorithm


class AV1Tests(unittest.TestCase):
    def test_directly_inherits_qv2_not_qv3(self):
        self.assertEqual(AV1TrainPublic.__bases__, (QV2TrainPublic,))

    def test_2d_controller_and_rollback_are_exact_qv2(self):
        qv2 = make_qv2()
        av1 = make_av1(volume=False)
        current = {
            'site_means': [0.8, 0.6, 0.7],
            'credible_ea': 0.2,
            'overall': 0.7,
            'overall_se': 0.01,
            'worst': 0.6,
            'worst_se': 0.01,
        }
        reference = dict(current, credible_ea=0.1)

        qv2._update_weak_coefficients(current)
        av1._update_weak_coefficients(current)

        self.assertEqual(
            av1._qv2_gap_coefficients, qv2._qv2_gap_coefficients
        )
        self.assertAlmostEqual(
            av1._weighted_rollback_score(current, reference),
            qv2._weighted_rollback_score(current, reference),
        )

    def test_2d_aggregation_is_exact_qv2(self):
        qv2 = make_qv2()
        av1 = make_av1(volume=False)
        for algorithm in (qv2, av1):
            algorithm._ev11_audit_active = True
            algorithm._ev11_reliability = 0.8
            algorithm._ev11_trust = 0.5
            algorithm._qv1_weak_coefficients = [0.7, 0.0, 0.2]
            algorithm._qv2_gap_coefficients = [1.0, -1.0, 0.0]

        self.assertEqual(
            av1._aggregation_weights([21, 20, 15]),
            qv2._aggregation_weights([21, 20, 15]),
        )

    def test_volume_baseline_uses_case_counts_not_slice_counts(self):
        algorithm = make_av1(volume=True)
        algorithm._ev11_audit_active = False

        self.assertEqual(
            algorithm._aggregation_weights([203, 312, 125]),
            [9 / 42, 24 / 42, 9 / 42],
        )

    def test_volume_audit_keeps_qv2_macro_site_ea(self):
        algorithm = make_av1(volume=True)
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 9},
            {'mean': 0.6, 'se': 0.02, 'count': 1},
        ])

        self.assertAlmostEqual(current['overall'], 0.75)
        self.assertAlmostEqual(current['ea'], 0.3)

    def test_volume_first_round_aggregation_uses_case_counts(self):
        algorithm = make_av1(volume=True)
        algorithm._av1_train_case_counts = [1, 2, 1]
        algorithm._av1_audit_case_counts = [1, 2, 1]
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

    def test_six_site_volume_cap_adapts_to_client_count(self):
        algorithm = make_av1(site_count=3, volume=True)

        self.assertAlmostEqual(
            algorithm._adaptive_volume_client_cap(6), 1.0 / 3.0
        )
        self.assertAlmostEqual(
            algorithm._adaptive_volume_client_cap(3), 0.5
        )

    def test_volume_detection_is_capability_based(self):
        source = (SOURCE_ROOT / 'FedMethods' / 'Fairness' / 'Weighted' /
                  'Public' / 'AV1.py').read_text(encoding='utf-8')

        self.assertNotIn("public_dataset == 'prostate'", source)
        self.assertIn('_dataset_has_volume_cases', source)

    def test_entry_point_registers_av1(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method == 'av1'", source)
        self.assertIn("args.alg = 'av1'", source)


if __name__ == '__main__':
    unittest.main()
