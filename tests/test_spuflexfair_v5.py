import sys
import tempfile
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV5 import (
    SPUFlexFairV5TrainPublic,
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


def make_v5(sizes=(1, 3)):
    algorithm = SPUFlexFairV5TrainPublic.__new__(SPUFlexFairV5TrainPublic)
    algorithm.loader_list = [_Loader(size) for size in sizes]
    algorithm.sub_model_list = []
    algorithm.spu_eps = 1e-8
    algorithm.spu_ema_decay = 0.9
    algorithm.spu_a_small = 0.85
    algorithm.spu_a_large = 0.55
    algorithm.spu_a_kappa = 40.0
    algorithm.spu_grad_clip = 1.0
    algorithm.spuv2_audit_seed = 1729
    algorithm.spuv2_audit_confidence = 0.90
    algorithm.spuv2_audit_bootstrap_samples = 100
    algorithm._spuv2_audit_count = 1
    algorithm.spuv5_ea_target = 0.1
    algorithm.spuv5_ea_hysteresis = 0.0
    algorithm.spuv5_ea_warmup = 1
    algorithm.spuv5_ea_weight = 3.0
    algorithm.spuv5_overall_fixed_floor = -1.0
    algorithm.spuv5_worst_fixed_floor = -1.0
    algorithm.spuv5_floor_tolerance = 0.0
    algorithm.spuv5_floor_warmup = 3
    algorithm.spuv5_floor_window = 2
    algorithm.spuv5_ea_dual_lr = 2.0
    algorithm.spuv5_overall_dual_lr = 2.0
    algorithm.spuv5_worst_dual_lr = 2.0
    algorithm.spuv5_dual_max = 20.0
    algorithm.spuv5_ea_rho = 1.0
    algorithm.spuv5_overall_rho = 1.0
    algorithm.spuv5_worst_rho = 1.0
    algorithm.spuv5_temperature = 0.02
    algorithm.spuv5_audit_ema_decay = 0.0
    algorithm.spuv5_safety_max_ratio = 0.5
    algorithm.spuv5_enable_rollback = True
    algorithm.spuv5_rollback_steps = 4
    algorithm._spuv5_ea_dual = 0.0
    algorithm._spuv5_overall_dual = 0.0
    algorithm._spuv5_worst_dual = 0.0
    algorithm._spuv5_ea_ema = None
    algorithm._spuv5_ea_lower_ema = None
    algorithm._spuv5_ea_upper_ema = None
    algorithm._spuv5_overall_lcb_ema = None
    algorithm._spuv5_worst_lcb_ema = None
    algorithm._spuv5_overall_history = []
    algorithm._spuv5_worst_history = []
    algorithm._spuv5_overall_floor = None
    algorithm._spuv5_worst_floor = None
    algorithm._spuv5_safety_gradient = None
    algorithm._spuv5_ea_effective_weight = 0.0
    algorithm._spu_loss_ema = [None] * len(sizes)
    algorithm._spu_loss_variance = [0.0] * len(sizes)
    algorithm.last_spu_stats = {}
    return algorithm


def site_stat(mean, count):
    return {
        'mean': mean,
        'lcb': mean,
        'ucb': mean,
        'count': count,
        'variance': 0.0,
        'scores': [mean] * count,
    }


class SPUFlexFairV5Tests(unittest.TestCase):
    def test_extremes_match_audit_scale_and_share_tied_gradients(self):
        algorithm = make_v5()
        maximum_values = torch.tensor([0.0, 0.1], requires_grad=True)
        smooth_maximum = algorithm._smooth_extreme(
            maximum_values, largest=True
        )
        maximum_gradients = torch.autograd.grad(
            smooth_maximum, maximum_values
        )[0]
        self.assertTrue((maximum_gradients >= 0.0).all())
        self.assertAlmostEqual(
            float(smooth_maximum.detach()),
            float(maximum_values.max().detach()),
        )

        minimum_values = torch.tensor([0.4, 0.5], requires_grad=True)
        smooth_minimum = algorithm._smooth_extreme(
            minimum_values, largest=False
        )
        minimum_gradients = torch.autograd.grad(
            smooth_minimum, minimum_values
        )[0]
        self.assertTrue((minimum_gradients >= 0.0).all())
        self.assertLessEqual(
            float(smooth_minimum.detach()),
            float(minimum_values.min().detach()),
        )

        equal_values = torch.tensor(
            [0.4, 0.4, 0.4], requires_grad=True
        )
        equal_maximum = algorithm._smooth_extreme(
            equal_values, largest=True
        )
        equal_minimum = algorithm._smooth_extreme(
            equal_values, largest=False
        )
        self.assertAlmostEqual(float(equal_maximum.detach()), 0.4, places=6)
        self.assertAlmostEqual(float(equal_minimum.detach()), 0.4, places=6)
        tied_maximum_gradients = torch.autograd.grad(
            equal_maximum, equal_values, retain_graph=True
        )[0]
        tied_minimum_gradients = torch.autograd.grad(
            equal_minimum, equal_values
        )[0]
        self.assertTrue((tied_maximum_gradients > 0.0).all())
        self.assertTrue((tied_minimum_gradients > 0.0).all())
        self.assertAlmostEqual(
            float(tied_maximum_gradients.sum()), 1.0, places=6
        )
        self.assertAlmostEqual(
            float(tied_minimum_gradients.sum()), 1.0, places=6
        )

    def test_ea_inside_hysteresis_band_has_no_local_penalty(self):
        algorithm = make_v5()
        algorithm.spuv5_ea_hysteresis = 0.05
        algorithm._spuv5_overall_floor = 0.4
        algorithm._spuv5_worst_floor = 0.3
        algorithm._spuv5_ea_dual = 5.0
        risks = torch.tensor([0.2, 0.38], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 3.0]), full_batch=True, epoch=2
        )
        self.assertAlmostEqual(
            algorithm.last_spu_stats['v5_ea_constraint_limit'], 0.15
        )
        self.assertAlmostEqual(
            algorithm.last_spu_stats['v5_ea_violation'], 0.0
        )
        self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))

    def test_ea_just_above_hysteresis_limit_has_local_gradient(self):
        algorithm = make_v5()
        algorithm.spuv5_ea_target = 0.06
        algorithm.spuv5_ea_hysteresis = 0.005
        algorithm._spuv5_overall_floor = 0.4
        algorithm._spuv5_worst_floor = 0.3
        algorithm._spuv5_ea_dual = 1.0
        risks = torch.tensor([0.2, 0.29333335], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 3.0]), full_batch=True, epoch=2
        )
        self.assertGreater(
            algorithm.last_spu_stats['v5_ea_violation'], 0.0
        )
        self.assertGreater(float(torch.linalg.vector_norm(gradient)), 0.0)

    def test_manual_ea_weight_changes_mgda_fairness_activation(self):
        algorithm = make_v5()
        algorithm._spuv5_ea_effective_weight = 0.1
        weak_weight, weak_activation = algorithm._ea_mgda_task_weight(0.6, 0.5)
        algorithm._spuv5_ea_effective_weight = 5.0
        strong_weight, strong_activation = algorithm._ea_mgda_task_weight(0.6, 0.5)
        self.assertGreater(strong_activation, weak_activation)
        self.assertLess(strong_weight, weak_weight)

    def test_soft_ea_uses_sample_weighted_overall_dice(self):
        algorithm = make_v5()
        risks = torch.tensor([0.2, 0.6], requires_grad=True)
        site_dice, overall, ea, worst = algorithm._soft_ea_metrics(risks)
        self.assertTrue(torch.allclose(site_dice, torch.tensor([0.8, 0.4])))
        self.assertAlmostEqual(float(overall.detach()), 0.5, places=6)
        self.assertGreater(float(ea.detach()), 0.25)
        self.assertLessEqual(float(ea.detach()), 0.3 + 1e-6)
        self.assertGreaterEqual(float(worst.detach()), 0.4 - 1e-6)
        self.assertLess(float(worst.detach()), 0.41)

    def test_direct_ea_gradient_improves_weak_site_and_limits_strong_site(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.4
        algorithm._spuv5_worst_floor = 0.3
        algorithm._spuv5_ea_dual = 1.0
        risks = torch.tensor([0.2, 0.6], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 3.0]), full_batch=True, epoch=2
        )
        self.assertLess(float(gradient[0]), 0.0)
        self.assertGreater(float(gradient[1]), 0.0)
        self.assertAlmostEqual(
            algorithm._spuv5_ea_effective_weight,
            algorithm.spuv5_ea_weight,
        )

    def test_performance_floor_gradient_targets_constraint_violations(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.7
        algorithm._spuv5_worst_floor = 0.5
        algorithm._spuv5_overall_dual = 1.0
        algorithm._spuv5_worst_dual = 1.0
        risks = torch.tensor([0.2, 0.6], requires_grad=True)
        algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 3.0]), full_batch=True, epoch=2
        )
        self.assertTrue(torch.isfinite(algorithm._spuv5_safety_gradient).all())
        self.assertTrue((algorithm._spuv5_safety_gradient > 0).all())

    def test_safety_has_priority_when_ea_gradient_conflicts(self):
        algorithm = make_v5()
        algorithm._spuv5_ea_effective_weight = 5.0
        model = _VectorModel()
        algorithm.sub_model_list = [model]
        algorithm.optimizer_list = [torch.optim.SGD(
            model.parameters(), lr=0.1
        )]
        task_loss = model.value[0]
        fairness_loss = model.value[0] + model.value[1]
        safety_loss = -model.value[1]
        algorithm._fairness_optimizer_step(
            0, task_loss, fairness_loss, epoch=1,
            safety_loss=safety_loss,
        )
        # Gradient descent must move value[1] upward, which improves -value[1].
        self.assertGreater(float(model.value[1].detach()), 0.0)
        self.assertTrue(
            algorithm.last_spu_stats['v5_safety_projection_applied'][0]
        )

    def test_safety_updates_when_task_gradient_is_zero(self):
        algorithm = make_v5()
        model = _VectorModel()
        algorithm.sub_model_list = [model]
        algorithm.optimizer_list = [torch.optim.SGD(
            model.parameters(), lr=0.1
        )]
        task_loss = 0.0 * model.value.sum()
        fairness_loss = 0.0 * model.value.sum()
        safety_loss = -model.value[1]
        algorithm._fairness_optimizer_step(
            0, task_loss, fairness_loss, epoch=1,
            safety_loss=safety_loss,
        )
        self.assertGreater(float(model.value[1].detach()), 0.0)
        self.assertTrue(
            algorithm.last_spu_stats['v5_safety_projection_applied'][0]
        )

    def test_only_safety_duals_update_from_audited_violations(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.6
        algorithm._spuv5_worst_floor = 0.45
        with tempfile.TemporaryDirectory() as directory:
            algorithm._spuv5_controller_path = Path(directory) / 'v5.csv'
            algorithm._update_v5_controller(
                2, [site_stat(0.8, 1), site_stat(0.4, 3)], 1.0
            )
            self.assertEqual(algorithm._spuv5_ea_dual, 0.0)
            self.assertGreater(algorithm._spuv5_overall_dual, 0.0)
            self.assertGreater(algorithm._spuv5_worst_dual, 0.0)
            self.assertTrue(algorithm._spuv5_controller_path.is_file())

    def test_global_bounds_are_bootstrapped_from_aggregate_statistics(self):
        algorithm = make_v5()
        stats = [site_stat(0.8, 1), site_stat(0.4, 3)]
        for item in stats:
            item['lcb'] = 0.0
            item['ucb'] = 1.0
        summary = algorithm._audit_summary(stats)
        self.assertAlmostEqual(summary['overall_lcb'], 0.5)
        self.assertAlmostEqual(summary['overall_ucb'], 0.5)
        self.assertAlmostEqual(summary['worst_lcb'], 0.4)
        self.assertAlmostEqual(summary['worst_ucb'], 0.4)

    def test_self_calibrated_floors_freeze_after_warmup(self):
        algorithm = make_v5()
        algorithm._spuv2_audit_count = 0
        algorithm.spuv5_audit_ema_decay = 0.8
        with tempfile.TemporaryDirectory() as directory:
            algorithm._spuv5_controller_path = Path(directory) / 'v5.csv'
            for audit_round, value in enumerate((0.4, 0.5, 0.6), 1):
                algorithm._update_v5_controller(
                    audit_round,
                    [site_stat(value + 0.1, 1), site_stat(value, 3)],
                    1.0,
                )
            self.assertAlmostEqual(algorithm._spuv5_overall_floor, 0.575)
            self.assertAlmostEqual(algorithm._spuv5_worst_floor, 0.55)
            self.assertAlmostEqual(algorithm._spuv5_overall_lcb_ema, 0.625)
            self.assertAlmostEqual(algorithm._spuv5_worst_lcb_ema, 0.6)
            self.assertAlmostEqual(algorithm._spuv5_ea_dual, 0.0)
            self.assertAlmostEqual(algorithm._spuv5_overall_dual, 0.0)
            self.assertAlmostEqual(algorithm._spuv5_worst_dual, 0.0)
            self.assertEqual(
                algorithm.last_spu_stats['v5_rollback_alpha'], 1.0
            )

    def test_ea_stays_inactive_until_self_calibrated_floors_freeze(self):
        algorithm = make_v5()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv5_ea_dual = 5.0
        risks = torch.tensor([0.2, 0.6], requires_grad=True)
        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 3.0]), full_batch=True, epoch=2
        )
        self.assertTrue(torch.equal(gradient, torch.zeros_like(gradient)))

    def test_unsafe_aggregation_is_interpolated_back_to_safe_state(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.8
        algorithm._spuv5_worst_floor = 0.8
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        optimizer = torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1, momentum=0.9
        )
        parameter = next(algorithm.sub_model_list[0].parameters())
        optimizer.state[parameter]['momentum_buffer'] = torch.ones_like(parameter)
        algorithm.optimizer_list = [optimizer]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(1.0)
            algorithm.sub_model_list[0].weight.fill_(0.4)

        algorithm._aggregate_global = lambda *args: {
            'weight': torch.tensor([[0.4]])
        }

        def audit():
            value = float(algorithm.global_model.weight.detach())
            return [site_stat(value, 1), site_stat(value, 1)]

        captured = {}
        algorithm._audit_global_soft_dice = audit
        algorithm._update_v5_controller = lambda round_, stats, alpha, **kwargs: (
            captured.update({'alpha': alpha})
        )
        algorithm._sync_global_models([1], 1, 1)
        self.assertAlmostEqual(captured['alpha'], 0.25)
        self.assertAlmostEqual(
            float(algorithm.global_model.weight.detach()), 0.85, places=6
        )
        self.assertAlmostEqual(
            float(algorithm.sub_model_list[0].weight.detach()), 0.85,
            places=6,
        )
        self.assertAlmostEqual(
            float(optimizer.state[parameter]['momentum_buffer']), 0.25
        )

    def test_unsafe_old_model_can_accept_an_update_that_reduces_shortfall(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.8
        algorithm._spuv5_worst_floor = 0.8
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1, momentum=0.9
        )]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(0.4)
            algorithm.sub_model_list[0].weight.fill_(0.6)

        algorithm._aggregate_global = lambda *args: {
            'weight': torch.tensor([[0.6]])
        }

        def audit():
            value = float(algorithm.global_model.weight.detach())
            return [site_stat(value, 1), site_stat(value, 1)]

        captured = {}
        algorithm._audit_global_soft_dice = audit
        algorithm._update_v5_controller = lambda round_, stats, alpha, **kwargs: (
            captured.update({'alpha': alpha})
        )
        algorithm._sync_global_models([1], 1, 1)
        self.assertAlmostEqual(captured['alpha'], 1.0)
        self.assertAlmostEqual(
            float(algorithm.global_model.weight.detach()), 0.6, places=6
        )

    def test_recovery_cannot_trade_worst_site_for_overall_dice(self):
        algorithm = make_v5(sizes=(10, 1))
        algorithm._spuv5_overall_floor = 0.8
        algorithm._spuv5_worst_floor = 0.8
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1, momentum=0.9
        )]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(0.5)
            algorithm.sub_model_list[0].weight.fill_(0.6)
        algorithm._aggregate_global = lambda *args: {
            'weight': torch.tensor([[0.6]])
        }

        def audit():
            value = float(algorithm.global_model.weight.detach())
            strong = 0.5 + 4.0 * (value - 0.5)
            weak = 0.5 - (value - 0.5)
            return [site_stat(strong, 10), site_stat(weak, 1)]

        captured = {}
        algorithm._audit_global_soft_dice = audit
        algorithm._update_v5_controller = lambda round_, stats, alpha, **kwargs: (
            captured.update({'alpha': alpha})
        )
        algorithm._sync_global_models([1], 1, 1)
        self.assertAlmostEqual(captured['alpha'], 0.0)
        self.assertAlmostEqual(
            float(algorithm.global_model.weight.detach()), 0.5, places=6
        )

    def test_rejected_candidate_drives_safety_duals(self):
        algorithm = make_v5()
        algorithm.spuv5_audit_ema_decay = 0.8
        algorithm._spuv5_overall_lcb_ema = 0.95
        algorithm._spuv5_worst_lcb_ema = 0.95
        algorithm._spuv5_overall_floor = 0.8
        algorithm._spuv5_worst_floor = 0.8
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1, momentum=0.9
        )]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(1.0)
            algorithm.sub_model_list[0].weight.fill_(0.4)
        algorithm._aggregate_global = lambda *args: {
            'weight': torch.tensor([[0.4]])
        }

        def audit():
            value = float(algorithm.global_model.weight.detach())
            return [site_stat(value, 1), site_stat(value, 1)]

        algorithm._audit_global_soft_dice = audit
        with tempfile.TemporaryDirectory() as directory:
            algorithm._spuv5_controller_path = Path(directory) / 'v5.csv'
            algorithm._sync_global_models([1], 1, 1)
        self.assertGreater(algorithm._spuv5_overall_dual, 0.0)
        self.assertGreater(algorithm._spuv5_worst_dual, 0.0)
        self.assertAlmostEqual(
            algorithm.last_spu_stats['v5_candidate_overall_dice'], 0.4
        )
        self.assertGreaterEqual(
            algorithm.last_spu_stats['v5_global_overall_dice'], 0.8
        )

    def test_descending_scan_finds_nonmonotonic_safe_interpolation(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.8
        algorithm._spuv5_worst_floor = 0.8
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1, momentum=0.9
        )]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(0.0)
            algorithm.sub_model_list[0].weight.fill_(1.0)
        algorithm._aggregate_global = lambda *args: {
            'weight': torch.tensor([[1.0]])
        }

        def audit():
            value = float(algorithm.global_model.weight.detach())
            safe = abs(value) < 1e-6 or abs(value - 0.75) < 1e-6
            score = 0.9 if safe else 0.5
            return [site_stat(score, 1), site_stat(score, 1)]

        captured = {}
        algorithm._audit_global_soft_dice = audit
        algorithm._update_v5_controller = lambda round_, stats, alpha, **kwargs: (
            captured.update({'alpha': alpha})
        )
        algorithm._sync_global_models([1], 1, 1)
        self.assertAlmostEqual(captured['alpha'], 0.75)
        self.assertAlmostEqual(
            float(algorithm.global_model.weight.detach()), 0.75, places=6
        )

    def test_unsafe_old_model_uses_same_nonmonotonic_recovery_grid(self):
        algorithm = make_v5()
        algorithm._spuv5_overall_floor = 0.8
        algorithm._spuv5_worst_floor = 0.8
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1, momentum=0.9
        )]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(0.0)
            algorithm.sub_model_list[0].weight.fill_(1.0)
        algorithm._aggregate_global = lambda *args: {
            'weight': torch.tensor([[1.0]])
        }

        def audit():
            value = float(algorithm.global_model.weight.detach())
            if abs(value) < 1e-6:
                scores = (0.5, 0.5)
            elif abs(value - 0.75) < 1e-6:
                scores = (0.7, 0.7)
            elif abs(value - 1.0) < 1e-6:
                scores = (0.9, 0.4)
            else:
                scores = (0.9, 0.3)
            return [site_stat(score, 1) for score in scores]

        captured = {}
        algorithm._audit_global_soft_dice = audit
        algorithm._update_v5_controller = lambda round_, stats, alpha, **kwargs: (
            captured.update({'alpha': alpha})
        )
        algorithm._sync_global_models([1], 1, 1)
        self.assertAlmostEqual(captured['alpha'], 0.75)
        self.assertAlmostEqual(
            float(algorithm.global_model.weight.detach()), 0.75, places=6
        )


if __name__ == '__main__':
    unittest.main()
