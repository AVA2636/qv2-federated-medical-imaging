import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV6 import (
    SPUFlexFairV6TrainPublic,
)


class _Dataset:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class _Loader:
    def __init__(self, size):
        self.dataset = _Dataset(size)


class _VectorModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(2))


def make_v6(sizes=(8, 8)):
    algorithm = SPUFlexFairV6TrainPublic.__new__(SPUFlexFairV6TrainPublic)
    algorithm.loader_list = [_Loader(size) for size in sizes]
    algorithm.sub_model_list = []
    algorithm.optimizer_list = []
    algorithm.spu_eps = 1e-8
    algorithm.spu_ema_decay = 0.9
    algorithm.spu_ucb_z = 0.5
    algorithm.spu_grad_clip = 10.0
    algorithm.spuv2_audit_seed = 1729
    algorithm.spuv2_audit_confidence = 0.90
    algorithm.spuv2_audit_bootstrap_samples = 100
    algorithm._spuv2_audit_count = 2
    algorithm.spuv5_audit_ema_decay = 0.0
    algorithm.spuv6_ea_target = 0.05
    algorithm.spuv6_weight_mode = 'adaptive'
    algorithm.spuv6_ea_tolerance = 0.005
    algorithm.spuv6_warmup = 2
    algorithm.spuv6_initial_weight = 1.0
    algorithm.spuv6_dual_lr = 2.0
    algorithm.spuv6_min_weight = 0.25
    algorithm.spuv6_max_weight = 10.0
    algorithm.spuv6_rho = 1.0
    algorithm.spuv6_task_ratio = 0.25
    algorithm.spuv6_aggregation_beta = 2.0
    algorithm.spuv6_max_client_weight = 0.65
    algorithm.spuv6_rollback_steps = 4
    algorithm._spuv6_fairness_weight = 1.0
    algorithm._spuv6_ea_upper_ema = 0.15
    algorithm._spuv6_fairness_gradient = None
    algorithm._spuv6_site_dice_ema = (
        [0.8, 0.5] if len(sizes) == 2 else [0.5] * len(sizes)
    )
    algorithm._spuv6_round_fairness_active = False
    algorithm._spuv6_active_clients = [False] * len(sizes)
    algorithm._spuv5_safety_gradient = None
    algorithm._spu_loss_ema = [None] * len(sizes)
    algorithm._spu_loss_variance = [0.0] * len(sizes)
    algorithm.last_spu_stats = {}
    return algorithm


class SPUFlexFairV6Tests(unittest.TestCase):
    def test_algorithm_does_not_branch_on_sample_ratio(self):
        source = inspect.getsource(SPUFlexFairV6TrainPublic)
        self.assertNotIn('sample_ratio', source)

    def test_one_sided_ea_only_pushes_the_weak_client(self):
        algorithm = make_v6()
        risks = torch.tensor([0.2, 0.6], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 1.0]), True, epoch=3
        )
        self.assertAlmostEqual(float(gradient[0]), 0.0)
        self.assertAlmostEqual(float(gradient[1]), 1.0)
        self.assertTrue(algorithm.last_spu_stats['v6_fairness_active'])

    def test_audited_weak_client_overrides_noisy_batch_ranking(self):
        algorithm = make_v6()
        # This batch makes client 0 look worse, but the full-dataset audit
        # consistently identifies client 1 as weak.
        risks = torch.tensor([0.6, 0.2], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 1.0]), True, epoch=3
        )
        self.assertAlmostEqual(float(gradient[0]), 0.0)
        self.assertAlmostEqual(float(gradient[1]), 1.0)

    def test_partial_tail_batch_keeps_audited_fairness_control(self):
        algorithm = make_v6()
        risks = torch.tensor([0.2, 0.6], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 1.0]), False, epoch=3
        )
        self.assertAlmostEqual(float(gradient[0]), 0.0)
        self.assertAlmostEqual(float(gradient[1]), 1.0)
        self.assertTrue(algorithm._spuv6_round_fairness_active)
        self.assertFalse(algorithm.last_spu_stats['v6_full_batch'])

    def test_equal_client_prior_ignores_dataset_proportions(self):
        algorithm = make_v6(sizes=(6, 900))
        weights = algorithm._aggregation_weights([6, 900])
        self.assertAlmostEqual(weights[0], 0.5)
        self.assertAlmostEqual(weights[1], 0.5)

    def test_ea_center_is_invariant_to_client_sample_proportions(self):
        overall, ea = SPUFlexFairV6TrainPublic._audited_ea(
            [0.8, 0.5], [6, 900]
        )
        self.assertAlmostEqual(overall, 0.65)
        self.assertAlmostEqual(ea, 0.15)
        other_overall, other_ea = SPUFlexFairV6TrainPublic._audited_ea(
            [0.8, 0.5], [600, 9]
        )
        self.assertAlmostEqual(other_overall, overall)
        self.assertAlmostEqual(other_ea, ea)

    def test_uncertain_ea_adapts_fairness_weight(self):
        algorithm = make_v6()
        residual = algorithm._update_fairness_weight(0.10)
        self.assertGreater(residual, 0.0)
        self.assertGreater(algorithm._spuv6_fairness_weight, 1.0)
        previous = algorithm._spuv6_fairness_weight
        residual = algorithm._update_fairness_weight(0.0)
        self.assertLess(residual, 0.0)
        self.assertLess(algorithm._spuv6_fairness_weight, previous)

    def test_manual_fairness_weight_does_not_adapt(self):
        algorithm = make_v6()
        algorithm.spuv6_weight_mode = 'manual'
        algorithm._spuv6_fairness_weight = 6.0
        algorithm._update_fairness_weight(0.20)
        self.assertEqual(algorithm._spuv6_fairness_weight, 6.0)

    def test_conflicting_task_gradient_is_projected_behind_fairness(self):
        algorithm = make_v6(sizes=(1,))
        model = _VectorModel()
        algorithm.sub_model_list = [model]
        algorithm.optimizer_list = [torch.optim.SGD(model.parameters(), lr=0.1)]
        task_loss = (model.value[0] - 1.0).pow(2)
        fairness_loss = (model.value[0] + 1.0).pow(2)
        algorithm._fairness_optimizer_step(
            0, task_loss, fairness_loss, epoch=3
        )
        self.assertLess(float(model.value[0].detach()), 0.0)
        self.assertTrue(algorithm.last_spu_stats['v6_task_projected'][0])

    def test_strong_client_is_held_while_fairness_is_active(self):
        algorithm = make_v6()
        models = [_VectorModel(), _VectorModel()]
        algorithm.sub_model_list = models
        algorithm.optimizer_list = [
            torch.optim.SGD(model.parameters(), lr=0.1) for model in models
        ]
        algorithm._spuv6_round_fairness_active = True
        algorithm._spuv6_active_clients = [False, True]
        task_loss = (models[0].value[0] - 1.0).pow(2)
        zero_fairness = models[0].value[0] * 0.0
        algorithm._fairness_optimizer_step(
            0, task_loss, zero_fairness, epoch=3
        )
        self.assertAlmostEqual(float(models[0].value[0].detach()), 0.0)
        self.assertTrue(
            algorithm.last_spu_stats['v6_strong_client_held'][0]
        )

    def test_controller_log_records_fairness_first_state(self):
        algorithm = make_v6()
        stats = [
            {'mean': 0.8, 'lcb': 0.8, 'ucb': 0.8, 'count': 2,
             'variance': 0.0, 'scores': [0.8, 0.8]},
            {'mean': 0.5, 'lcb': 0.5, 'ucb': 0.5, 'count': 2,
             'variance': 0.0, 'scores': [0.5, 0.5]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            algorithm._spuv6_controller_path = Path(directory) / 'v6.csv'
            algorithm._update_v6_controller(3, stats, 1.0)
            text = algorithm._spuv6_controller_path.read_text(encoding='utf-8')
        self.assertIn('ea_upper_ema', text)
        self.assertIn('fairness_weight', text)


if __name__ == '__main__':
    unittest.main()
