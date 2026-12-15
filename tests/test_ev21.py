import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.EV21 import EV21TrainPublic


def make_ev21():
    algorithm = EV21TrainPublic.__new__(EV21TrainPublic)
    algorithm.ev1_ea_target = 0.01
    algorithm.ev1_ea_hysteresis = 0.002
    algorithm.ev1_warmup = 2
    algorithm.ev1_worst_weight = 1.0
    algorithm.ev1_temperature = 0.05
    algorithm.ev1_max_client_weight = 0.5
    algorithm.ev1_aggregation_beta = 0.25
    algorithm.ev1_aggregation_temperature = 0.05
    algorithm.ev1_grad_clip = 100.0
    algorithm.ev1_ema_decay = 0.8
    algorithm.ev1_eps = 1e-8
    algorithm.ev2_afl_eta = 2.0
    algorithm.ev2_afl_blend = 0.7
    algorithm.ev2_min_weight_ratio = 0.25
    algorithm.ev21_fairness_ratio = 0.7
    algorithm.ev21_audit_ema_decay = 0.8
    algorithm.ev21_mixture_decay = 0.2
    algorithm.ev21_confidence_z = 1.0
    algorithm.ev21_trust_initial = 0.5
    algorithm.ev21_trust_min = 0.1
    algorithm.ev21_trust_max = 1.0
    algorithm.ev21_trust_grow = 1.1
    algorithm.ev21_trust_shrink = 0.5
    algorithm.ev21_overall_tolerance = 0.01
    algorithm.ev21_worst_tolerance = 0.01
    algorithm._ev1_fairness_active = True
    algorithm._ev1_risk_ema = [0.8, 0.2, 0.3]
    algorithm._ev2_afl_mixture = [0.5, 0.3, 0.2]
    algorithm._ev2_weakest_site = 0
    algorithm._ev21_audit_risk_ema = [0.2, 0.8, 0.3]
    algorithm._ev21_audit_active = True
    algorithm._ev21_audit_coefficients = [0.0, 1.0, 0.0]
    algorithm._ev21_reliability = 1.0
    algorithm._ev21_trust = 1.0
    algorithm._ev21_reference = None
    algorithm._ev21_pre_sync_state = None
    algorithm.last_ev1_stats = {}
    algorithm.args = type('Args', (), {
        'penalty_weight': 3.0,
        'ev21_audit_scope': 'train_only',
    })()
    return algorithm


class EV21Tests(unittest.TestCase):
    def test_weak_site_change_preserves_cumulative_state(self):
        algorithm = make_ev21()
        before = list(algorithm._ev2_afl_mixture)

        changed = algorithm._update_afl_mixture([0.4, 0.35, 0.25])

        self.assertTrue(changed)
        self.assertGreater(algorithm._ev2_afl_mixture[1], before[1])
        self.assertNotEqual(algorithm._ev2_afl_mixture, [0.4, 0.35, 0.25])

    def test_global_audit_risk_drives_server_weights(self):
        algorithm = make_ev21()

        weights = algorithm._aggregation_weights([40, 35, 25])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], 0.35)
        self.assertEqual(
            algorithm.last_ev1_stats['ev21_risk_source'],
            'global_train_audit',
        )

    def test_global_audit_coefficients_override_local_weak_site(self):
        algorithm = make_ev21()
        risks = torch.tensor([0.9, 0.2, 0.3], requires_grad=True)

        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([21.0, 20.0, 15.0]),
            full_batch=True, epoch=3,
        )

        self.assertTrue(torch.equal(
            gradient, torch.tensor([0.0, 1.0, 0.0])
        ))
        self.assertEqual(
            algorithm.last_ev1_stats['gate_source'], 'global_train_audit'
        )

    def test_explicit_fairness_ratio_controls_direction(self):
        algorithm = make_ev21()
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        with torch.no_grad():
            algorithm.sub_model_list[0].weight.fill_(1.0)
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1
        )]
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 2.0).pow(2), (value + 2.0).pow(2), epoch=3
        )

        self.assertLess(
            float(algorithm.sub_model_list[0].weight.detach()), 1.0
        )
        self.assertAlmostEqual(
            algorithm.last_ev1_stats['ev21_fairness_ratio'][0], 0.7
        )

    def test_credible_decline_rolls_back_and_shrinks_trust(self):
        algorithm = make_ev21()
        algorithm._ev21_reference = {
            'overall': 0.8, 'overall_se': 0.01,
            'worst': 0.7, 'worst_se': 0.01,
        }
        algorithm._ev21_pre_sync_state = None
        previous_risks = list(algorithm._ev21_audit_risk_ema)
        site_stats = [
            {'mean': 0.4, 'se': 0.01, 'count': 10},
            {'mean': 0.5, 'se': 0.01, 'count': 10},
            {'mean': 0.6, 'se': 0.01, 'count': 10},
        ]

        algorithm._update_audit_controller(site_stats)

        self.assertTrue(algorithm._ev21_last_audit['rolled_back'])
        self.assertEqual(algorithm._ev21_trust, 0.5)
        self.assertEqual(algorithm._ev21_audit_risk_ema, previous_risks)

    def test_accepted_audit_builds_weak_site_coefficients(self):
        algorithm = make_ev21()
        algorithm._ev21_reference = None
        algorithm._ev21_audit_risk_ema = [None, None, None]
        algorithm._ev21_audit_coefficients = None
        site_stats = [
            {'mean': 0.7, 'se': 0.01, 'count': 10},
            {'mean': 0.4, 'se': 0.01, 'count': 10},
            {'mean': 0.6, 'se': 0.01, 'count': 10},
        ]

        algorithm._update_audit_controller(site_stats)

        self.assertEqual(algorithm._ev21_audit_coefficients[0], 0.0)
        self.assertEqual(algorithm._ev21_audit_coefficients[1], 1.0)
        self.assertEqual(algorithm._ev21_audit_coefficients[2], 0.0)

    def test_entry_point_registers_ev2_1(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method in ('ev2-1', 'ev21')", source)
        self.assertIn("args.alg = 'ev21'", source)


if __name__ == '__main__':
    unittest.main()
