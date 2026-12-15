import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2Audit import QV2Audit


def make_qv2_audit():
    algorithm = QV2Audit.__new__(QV2Audit)
    algorithm.qv2_opt_ea_target = 0.05
    algorithm.qv2_opt_ea_hysteresis = 0.01
    algorithm.qv2_opt_warmup = 2
    algorithm.qv2_opt_worst_weight = 1.0
    algorithm.qv2_opt_temperature = 0.05
    algorithm.qv2_opt_aggregation_beta = 0.25
    algorithm.qv2_opt_aggregation_temperature = 0.05
    algorithm.qv2_opt_max_client_weight = 0.5
    algorithm.qv2_opt_grad_clip = 100.0
    algorithm.qv2_opt_ema_decay = 0.8
    algorithm.qv2_opt_eps = 1e-8
    algorithm.qv2_audit_ema_decay = 0.8
    algorithm.qv2_audit_confidence_z = 1.0
    algorithm.qv2_audit_trust_initial = 0.5
    algorithm.qv2_audit_trust_min = 0.1
    algorithm.qv2_audit_trust_max = 1.0
    algorithm.qv2_audit_trust_grow = 1.1
    algorithm.qv2_audit_trust_shrink = 0.5
    algorithm.qv2_audit_overall_tolerance = 0.01
    algorithm.qv2_audit_worst_tolerance = 0.01
    algorithm._qv2_opt_fairness_active = False
    algorithm._qv2_opt_risk_ema = [None, None, None]
    algorithm._qv2_audit_risk_ema = [None, None, None]
    algorithm._qv2_audit_coefficients = None
    algorithm._qv2_audit_active = False
    algorithm._qv2_audit_reliability = 0.0
    algorithm._qv2_audit_trust = 0.5
    algorithm._qv2_audit_safety_floor = None
    algorithm._qv2_audit_pre_sync_state = None
    algorithm.last_qv2_opt_stats = {}
    algorithm.args = type('Args', (), {
        'penalty_weight': 3.0,
        'qv2_audit_scope': 'train_only',
    })()
    return algorithm


class QV2AuditTests(unittest.TestCase):
    def test_audit_uses_true_max_minus_min_ea(self):
        algorithm = make_qv2_audit()
        values = algorithm._audit_values([
            {'mean': 0.8, 'se': 0.01, 'count': 10},
            {'mean': 0.5, 'se': 0.02, 'count': 10},
            {'mean': 0.7, 'se': 0.01, 'count': 10},
        ])

        self.assertAlmostEqual(values['ea'], 0.3)
        self.assertEqual(values['best_site'], 0)
        self.assertEqual(values['worst_site'], 1)
        self.assertLess(values['credible_ea'], values['ea'])

    def test_overall_dice_is_macro_site_mean(self):
        algorithm = make_qv2_audit()
        values = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 100},
            {'mean': 0.3, 'se': 0.01, 'count': 1},
            {'mean': 0.6, 'se': 0.01, 'count': 1},
        ])

        self.assertAlmostEqual(values['overall'], 0.6)

    def test_uncertain_gap_does_not_activate_fairness(self):
        algorithm = make_qv2_audit()
        stats = [
            {'mean': 0.60, 'se': 0.10, 'count': 2},
            {'mean': 0.50, 'se': 0.10, 'count': 2},
            {'mean': 0.55, 'se': 0.10, 'count': 2},
        ]

        algorithm._update_audit_controller(stats, audit_round=3)

        self.assertFalse(algorithm._qv2_audit_active)
        self.assertEqual(algorithm._qv2_audit_last_audit['credible_ea'], 0.0)

    def test_credible_gap_activates_and_prioritizes_weak_site(self):
        algorithm = make_qv2_audit()
        stats = [
            {'mean': 0.80, 'se': 0.005, 'count': 20},
            {'mean': 0.40, 'se': 0.005, 'count': 20},
            {'mean': 0.70, 'se': 0.005, 'count': 20},
        ]

        algorithm._update_audit_controller(stats, audit_round=3)

        self.assertTrue(algorithm._qv2_audit_active)
        self.assertEqual(algorithm._qv2_audit_coefficients[0], 0.0)
        self.assertEqual(algorithm._qv2_audit_coefficients[1], 1.0)

    def test_performance_floor_rolls_back_and_shrinks_trust(self):
        algorithm = make_qv2_audit()
        algorithm._qv2_audit_safety_floor = {
            'best_overall': 0.8, 'best_overall_se': 0.01,
            'best_worst': 0.7, 'best_worst_se': 0.01,
        }
        stats = [
            {'mean': 0.5, 'se': 0.01, 'count': 10},
            {'mean': 0.4, 'se': 0.01, 'count': 10},
            {'mean': 0.6, 'se': 0.01, 'count': 10},
        ]

        algorithm._update_audit_controller(stats, audit_round=3)

        self.assertTrue(algorithm._qv2_audit_last_audit['rolled_back'])
        self.assertEqual(algorithm._qv2_audit_trust, 0.25)

    def test_rollback_restores_global_and_client_models(self):
        algorithm = make_qv2_audit()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(9.0)
            algorithm.sub_model_list[0].weight.fill_(8.0)
        algorithm._qv2_audit_pre_sync_state = {
            'weight': torch.tensor([[2.0]])
        }
        algorithm._qv2_audit_safety_floor = {
            'best_overall': 0.8, 'best_overall_se': 0.01,
            'best_worst': 0.7, 'best_worst_se': 0.01,
        }

        algorithm._update_audit_controller([
            {'mean': 0.5, 'se': 0.01, 'count': 10},
            {'mean': 0.4, 'se': 0.01, 'count': 10},
            {'mean': 0.6, 'se': 0.01, 'count': 10},
        ], audit_round=3)

        self.assertEqual(float(algorithm.global_model.weight.detach()), 2.0)
        self.assertEqual(
            float(algorithm.sub_model_list[0].weight.detach()), 2.0
        )

    def test_aggregation_is_bounded_blend_with_base_weights(self):
        algorithm = make_qv2_audit()
        algorithm._qv2_audit_risk_ema = [0.2, 0.8, 0.3]
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 1.0
        algorithm._qv2_audit_trust = 1.0

        weights = algorithm._aggregation_weights([40, 35, 25])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], 0.35)
        self.assertLessEqual(max(weights), algorithm.qv2_opt_max_client_weight)

    def test_conflicting_fairness_direction_cannot_reverse_task_step(self):
        algorithm = make_qv2_audit()
        algorithm._qv2_opt_fairness_active = True
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 1.0
        algorithm._qv2_audit_trust = 1.0
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1
        )]
        with torch.no_grad():
            algorithm.sub_model_list[0].weight.fill_(1.0)
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 2.0).pow(2), (value + 2.0).pow(2), epoch=3
        )

        self.assertGreater(
            float(algorithm.sub_model_list[0].weight.detach()), 1.0
        )
        self.assertTrue(algorithm.last_qv2_opt_stats['qv2_audit_task_projected'][0])

    def test_audit_source_does_not_read_formal_test_metrics(self):
        source = (
            SOURCE_ROOT / 'FedMethods/Fairness/Weighted/Public/QV2Audit.py'
        ).read_text(encoding='utf-8')

        self.assertNotIn('RunFedTest', source)

    def test_weight_has_explicit_bounded_fairness_meaning(self):
        algorithm = make_qv2_audit()
        algorithm._qv2_audit_reliability = 1.0
        algorithm._qv2_audit_trust = 1.0

        self.assertAlmostEqual(algorithm._control_strength(), 0.75)
        algorithm.args.penalty_weight = 9.0
        self.assertAlmostEqual(algorithm._control_strength(), 0.9)

if __name__ == '__main__':
    unittest.main()


