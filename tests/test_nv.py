import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.NV import NVTrainPublic


def make_nv():
    algorithm = NVTrainPublic.__new__(NVTrainPublic)
    algorithm.nv_dual_eta = 4.0
    algorithm.nv_fairness_priority = 0.8
    algorithm.nv_confidence_z = 1.0
    algorithm.nv_trust_min = 0.1
    algorithm.nv_trust_max = 1.0
    algorithm.nv_trust_grow = 1.1
    algorithm.nv_trust_shrink = 0.5
    algorithm.nv_overall_tolerance = 0.01
    algorithm.nv_worst_tolerance = 0.01
    algorithm.nv_max_client_weight = 0.7
    algorithm.nv_min_weight_ratio = 0.1
    algorithm.nv_warmup_rounds = 0
    algorithm.nv_deployment_weights = (7 / 32, 20 / 32, 5 / 32)
    algorithm.ev1_eps = 1e-8
    algorithm._nv_dual = [0.375, 0.357142857, 0.267857143]
    algorithm._nv_risk_ema = [0.2, 0.8, 0.3]
    algorithm._nv_reliability = 1.0
    algorithm._nv_trust = 1.0
    algorithm._nv_reference = None
    algorithm._nv_audit_count = 1
    algorithm._nv_pre_sync_state = None
    algorithm._nv_pre_controller = None
    algorithm.last_ev1_stats = {}
    algorithm.args = type('Args', (), {'nv_audit_scope': 'train_only'})()
    return algorithm


class NVTests(unittest.TestCase):
    def test_clients_receive_no_local_fairness_gradient(self):
        algorithm = make_nv()
        risks = torch.tensor([0.8, 0.2, 0.3], requires_grad=True)

        penalty, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.ones(3), True, 3
        )

        self.assertEqual(float(penalty), 0.0)
        self.assertTrue(torch.equal(gradient, torch.zeros_like(risks)))
        self.assertFalse(algorithm._ev1_fairness_active)

    def test_hard_dice_matches_official_smoothing(self):
        logits = torch.tensor([[[20.0, -20.0], [-20.0, -20.0]]])
        masks = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])

        score = NVTrainPublic._hard_dice_scores(logits, masks)

        self.assertAlmostEqual(float(score[0]), 3.0 / 4.0)

    def test_afl_dual_upweights_audited_weak_site(self):
        algorithm = make_nv()

        weights = algorithm._aggregation_weights([21, 20, 15])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], 20 / 56)
        self.assertLess(weights[0], 21 / 56)

    def test_warmup_uses_fedavg_weights(self):
        algorithm = make_nv()
        algorithm.nv_warmup_rounds = 5
        algorithm._nv_audit_count = 2

        weights = algorithm._aggregation_weights([21, 20, 15])

        self.assertEqual(weights, [21 / 56, 20 / 56, 15 / 56])

    def test_audit_uses_predeclared_deployment_weights(self):
        algorithm = make_nv()
        stats = [
            {'mean': 0.8, 'se': 0.01, 'fold_means': (0.8, 0.8)},
            {'mean': 0.5, 'se': 0.01, 'fold_means': (0.5, 0.5)},
            {'mean': 0.6, 'se': 0.01, 'fold_means': (0.6, 0.6)},
        ]

        values = algorithm._audit_values(stats)

        expected = (7 * 0.8 + 20 * 0.5 + 5 * 0.6) / 32
        self.assertAlmostEqual(values['overall'], expected)
        self.assertEqual(values['worst_site'], 1)
        self.assertEqual(values['fold_agreement'], 1.0)

    def test_entry_point_registers_nv(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method == 'nv'", source)
        self.assertIn("args.alg = 'nv'", source)


if __name__ == '__main__':
    unittest.main()
