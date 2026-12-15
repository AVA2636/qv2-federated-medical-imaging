import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2Optimization import QV2Optimization


class _Loader:
    def __init__(self, size):
        self.dataset = list(range(size))


def make_qv2_opt():
    algorithm = QV2Optimization.__new__(QV2Optimization)
    algorithm.qv2_opt_ea_target = 0.01
    algorithm.qv2_opt_ea_hysteresis = 0.002
    algorithm.qv2_opt_warmup = 2
    algorithm.qv2_opt_worst_weight = 1.0
    algorithm.qv2_opt_temperature = 0.05
    algorithm.qv2_opt_secondary_task_ratio = 0.25
    algorithm.qv2_opt_aggregation_beta = 0.25
    algorithm.qv2_opt_aggregation_temperature = 0.05
    algorithm.qv2_opt_max_client_weight = 0.5
    algorithm.qv2_opt_aggregation_warmup = 2
    algorithm.qv2_opt_ema_decay = 0.8
    algorithm.qv2_opt_grad_clip = 100.0
    algorithm.qv2_opt_eps = 1e-8
    algorithm._qv2_opt_fairness_active = False
    algorithm._qv2_opt_risk_ema = [None, None, None]
    algorithm._qv2_opt_aggregation_round = 0
    algorithm.last_qv2_opt_stats = {}
    algorithm.loader_list = [_Loader(21), _Loader(20), _Loader(15)]
    algorithm.args = type('Args', (), {'penalty_weight': 3.0})()
    return algorithm


def attach_models(algorithm):
    algorithm.sub_model_list = [
        torch.nn.Linear(1, 1, bias=False) for _ in range(3)
    ]
    for model in algorithm.sub_model_list:
        with torch.no_grad():
            model.weight.fill_(1.0)
    algorithm.optimizer_list = [
        torch.optim.SGD(model.parameters(), lr=0.1)
        for model in algorithm.sub_model_list
    ]


class QV2OptimizationTests(unittest.TestCase):
    def test_uses_dice_risk_as_qv2_controller_mainline(self):
        algorithm = make_qv2_opt()
        ce = torch.tensor(0.7)
        dice = torch.tensor(0.2)

        self.assertIs(algorithm._fairness_risk(ce, dice), dice)

    def test_requires_final_global_sync(self):
        self.assertTrue(make_qv2_opt()._requires_final_sync())

    def test_qv2_controller_penalty_prioritizes_only_high_risk_site(self):
        algorithm = make_qv2_opt()
        risks = torch.tensor([0.8, 0.2, 0.3], requires_grad=True)
        counts = torch.tensor([21.0, 20.0, 15.0])

        penalty, gradient = algorithm._fairness_penalty_gradient(
            risks, counts, full_batch=True, epoch=3
        )

        self.assertGreater(float(penalty), 0.0)
        self.assertTrue(algorithm._qv2_opt_fairness_active)
        self.assertGreater(float(gradient[0]), 0.0)
        self.assertEqual(float(gradient[1]), 0.0)
        self.assertEqual(float(gradient[2]), 0.0)
        self.assertEqual(algorithm.last_qv2_opt_stats['weakest_site'], 0)

    def test_target_hysteresis_disables_unneeded_intervention(self):
        algorithm = make_qv2_opt()
        risks = torch.tensor([0.301, 0.300, 0.299], requires_grad=True)

        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([21.0, 20.0, 15.0]),
            full_batch=True, epoch=3,
        )

        self.assertFalse(algorithm._qv2_opt_fairness_active)
        self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))

    def test_warmup_blocks_fairness_control(self):
        algorithm = make_qv2_opt()
        risks = torch.tensor([0.8, 0.2, 0.3], requires_grad=True)

        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([21.0, 20.0, 15.0]),
            full_batch=True, epoch=1,
        )

        self.assertFalse(algorithm._qv2_opt_fairness_active)
        self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))

    def test_fairness_gradient_wins_when_task_conflicts(self):
        algorithm = make_qv2_opt()
        attach_models(algorithm)
        algorithm._qv2_opt_fairness_active = True
        value = algorithm.sub_model_list[0].weight.squeeze()
        task_loss = (value - 2.0).pow(2)
        fairness_loss = (value + 2.0).pow(2)

        algorithm._fairness_optimizer_step(
            0, task_loss, fairness_loss, epoch=3
        )

        self.assertLess(
            float(algorithm.sub_model_list[0].weight.detach()), 1.0
        )
        self.assertTrue(algorithm.last_qv2_opt_stats['task_projected'][0])
        self.assertEqual(
            algorithm.last_qv2_opt_stats['fairness_primary_ratio'][0], 1.0
        )

    def test_inactive_control_uses_task_gradient_only(self):
        algorithm = make_qv2_opt()
        attach_models(algorithm)
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 2.0).pow(2), (value + 2.0).pow(2), epoch=0
        )

        self.assertGreater(
            float(algorithm.sub_model_list[0].weight.detach()), 1.0
        )
        self.assertEqual(
            algorithm.last_qv2_opt_stats['fairness_primary_ratio'][0], 0.0
        )

    def test_risk_aware_aggregation_upweights_weak_site_with_cap(self):
        algorithm = make_qv2_opt()
        algorithm._qv2_opt_risk_ema = [0.8, 0.2, 0.3]

        weights = algorithm._aggregation_weights([21, 20, 15])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[0], 21.0 / 56.0)
        self.assertLessEqual(weights[0], 0.5)

    def test_audit_scope_excludes_official_test_feedback(self):
        algorithm = make_qv2_opt()
        risks = torch.tensor([0.8, 0.2, 0.3], requires_grad=True)
        algorithm._fairness_penalty_gradient(
            risks, torch.tensor([21.0, 20.0, 15.0]),
            full_batch=True, epoch=3,
        )

        self.assertEqual(
            algorithm.last_qv2_opt_stats['audit_scope'],
            'client_training_batches_no_test_feedback',
        )
        source = (
            SOURCE_ROOT / 'FedMethods/Fairness/Weighted/Public/QV2Optimization.py'
        ).read_text(encoding='utf-8')
        self.assertNotIn('RunFedTest', source)

if __name__ == '__main__':
    unittest.main()

