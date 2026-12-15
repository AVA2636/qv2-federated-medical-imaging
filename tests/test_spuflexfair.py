import sys
import random
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFair import SPUFlexFairTrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import SPUFlexFairV2TrainPublic
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV3 import SPUFlexFairV3TrainPublic


class _Dataset:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class _Loader:
    def __init__(self, size):
        self.dataset = _Dataset(size)


def make_algorithm(sizes=(6, 9)):
    algorithm = SPUFlexFairTrainPublic.__new__(SPUFlexFairTrainPublic)
    algorithm.loader_list = [_Loader(size) for size in sizes]
    algorithm.spu_tau = 10.0
    algorithm.spu_ucb_z = 0.5
    algorithm.spu_rho = 0.1
    algorithm.spu_temperature = 0.2
    algorithm.spu_ema_decay = 0.9
    algorithm.spu_lambda_kappa = 20.0
    algorithm.spu_lambda_warmup = 6
    algorithm.spu_a_small = 0.85
    algorithm.spu_a_large = 0.55
    algorithm.spu_a_kappa = 40.0
    algorithm.spu_sample_power = 0.5
    algorithm.spu_aggregation_beta = 0.3
    algorithm.spu_score_clip = 2.0
    algorithm.spu_max_weight_factor = 3.0
    algorithm.spu_aggregation_warmup = 0
    algorithm.spu_grad_clip = 1.0
    algorithm.spu_eps = 1e-8
    algorithm._spu_loss_ema = [None, None]
    algorithm._spu_loss_variance = [0.0, 0.0]
    algorithm._spu_aggregation_round = 0
    algorithm.last_spu_stats = {}
    algorithm.args = type('Args', (), {'penalty_weight': 5.0, 'epoch': 30})()
    return algorithm


def make_v2(sizes=(6, 9)):
    algorithm = SPUFlexFairV2TrainPublic.__new__(SPUFlexFairV2TrainPublic)
    base = make_algorithm(sizes)
    algorithm.__dict__.update(base.__dict__)
    algorithm.spuv2_floor_weight = 1.0
    algorithm.spuv2_floor_tolerance = 0.02
    algorithm.spuv2_floor_warmup = 3
    algorithm.spuv2_floor_window = 3
    algorithm.spuv2_fixed_floor = -1.0
    algorithm.spuv2_floor_temperature = 0.1
    algorithm.spuv2_dual_lr = 5.0
    algorithm.spuv2_dual_max = 20.0
    algorithm.spuv2_audit_seed = 1729
    algorithm.spuv2_audit_batch_size = 2
    algorithm.spuv2_audit_repeats = 2
    algorithm.spuv2_audit_confidence = 0.90
    algorithm.spuv2_audit_bootstrap_samples = 200
    algorithm._spuv2_floor_target = None
    algorithm._spuv2_warmup_audits = []
    algorithm._spuv2_audit_count = 0
    algorithm._spuv2_dual = 0.0
    return algorithm


def make_v3(sizes=(6, 9)):
    algorithm = SPUFlexFairV3TrainPublic.__new__(SPUFlexFairV3TrainPublic)
    base = make_v2(sizes)
    algorithm.__dict__.update(base.__dict__)
    algorithm.spuv3_ea_target_gap = 0.05
    algorithm.spuv3_ea_hysteresis = 0.01
    algorithm.spuv3_ea_dual_lr = 2.0
    algorithm.spuv3_ea_min_weight = 0.0
    algorithm.spuv3_ea_max_weight = 10.0
    algorithm.spuv3_ea_initial_weight = 0.0
    algorithm.spuv3_ea_ema_decay = 0.0
    algorithm.spuv3_ea_warmup = 1
    algorithm.spuv3_ea_point_signal = 0.25
    algorithm._spuv3_ea_weight = 0.0
    algorithm._spuv3_ea_ema = None
    algorithm._spuv3_ea_lower_ema = None
    algorithm._spuv3_ea_upper_ema = None
    algorithm._spuv3_mgda_round_stats = None
    return algorithm


class _RandomAuditDataset(Dataset):
    def __init__(self):
        self.calls = 0

    def __len__(self):
        return 3

    def __getitem__(self, index):
        self.calls += 1
        scale = random.random() + float(np.random.random())
        image = torch.rand(3, 4, 4) * scale
        mask = torch.full((4, 4), float(index % 2))
        return image, mask


class _AuditModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 1, kernel_size=1)

    def forward(self, images):
        return self.conv(images)


class SPUFlexFairTests(unittest.TestCase):
    def test_penalty_gradient_is_finite_and_targets_high_loss_site(self):
        algorithm = make_algorithm()
        losses = torch.tensor([0.8, 0.2], requires_grad=True)
        counts = torch.tensor([6.0, 9.0])

        penalty, gradient = algorithm._fairness_penalty_gradient(
            losses, counts, full_batch=True, epoch=0
        )

        self.assertTrue(torch.isfinite(penalty))
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient[0]), 0.0)
        self.assertLess(float(gradient[1]), 0.0)
        self.assertLess(algorithm.last_spu_stats['lambda'], 5.0)

    def test_capped_weights_are_normalized(self):
        algorithm = make_algorithm(sizes=(10, 90))
        algorithm._spu_loss_ema = [1.2, 0.2]
        algorithm._spu_loss_variance = [0.2, 0.01]

        weights = algorithm._aggregation_weights([10, 90])

        self.assertAlmostEqual(sum(weights), 1.0, places=7)
        self.assertLessEqual(weights[0], 0.3 + 1e-7)
        self.assertGreater(weights[0], 0.1)

    def test_larger_samples_enable_stronger_fairness(self):
        small = make_algorithm(sizes=(5, 5))._fairness_weight(epoch=9)
        large = make_algorithm(sizes=(500, 500))._fairness_weight(epoch=9)
        self.assertGreater(large, small)

    def test_mgda_falls_back_to_task_when_objectives_conflict(self):
        algorithm = make_algorithm()
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        algorithm.sub_model_list = [model, torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [
            torch.optim.SGD(model.parameters(), lr=0.1),
            torch.optim.SGD(algorithm.sub_model_list[1].parameters(), lr=0.1),
        ]
        value = model.weight.squeeze()
        task_loss = (value - 2.0).pow(2)
        fairness_loss = (value + 2.0).pow(2)

        algorithm._fairness_optimizer_step(0, task_loss, fairness_loss, epoch=0)

        self.assertGreater(float(model.weight.detach()), 1.0)
        self.assertEqual(algorithm.last_spu_stats['mgda_task_weight'][0], 1.0)

    def test_safety_gradient_bypasses_mgda_norm_rescaling(self):
        def update(multiplier):
            algorithm = make_algorithm()
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1.0)
            algorithm.sub_model_list = [model, torch.nn.Linear(1, 1, bias=False)]
            algorithm.optimizer_list = [
                torch.optim.SGD(model.parameters(), lr=0.1),
                torch.optim.SGD(
                    algorithm.sub_model_list[1].parameters(), lr=0.1
                ),
            ]
            value = model.weight.squeeze()
            task_loss = (value - 2.0).pow(2)
            ea_loss = value * 0.0
            safety_loss = multiplier * value.pow(2)
            algorithm._fairness_optimizer_step(
                0, task_loss, ea_loss, epoch=0,
                safety_loss=safety_loss,
            )
            return float(model.weight.detach())

        weak_safety = update(1.0)
        strong_safety = update(2.0)

        self.assertLess(strong_safety, weak_safety)


class SPUFlexFairV2Tests(unittest.TestCase):
    def test_uses_dice_as_fairness_risk(self):
        algorithm = make_v2()
        ce = torch.tensor(0.7)
        dice = torch.tensor(0.2)
        self.assertIs(algorithm._fairness_risk(ce, dice), dice)

    def test_floor_penalty_targets_the_weak_site(self):
        algorithm = make_v2()
        algorithm.spuv2_fixed_floor = 0.7
        algorithm._spuv2_floor_target = 0.7
        algorithm._spuv2_dual = 1.0
        risks = torch.tensor([0.6, 0.2], requires_grad=True)
        uncertainty = torch.zeros_like(risks)

        penalty = algorithm._extra_fairness_penalty(
            risks, risks, uncertainty, epoch=3
        )
        gradient = torch.autograd.grad(penalty, risks)[0]

        self.assertGreater(float(penalty.detach()), 0.0)
        self.assertGreater(float(gradient[0]), 0.0)
        self.assertEqual(algorithm.last_spu_stats['v2_weak_site'], 0)

    def test_floor_is_inactive_during_warmup(self):
        algorithm = make_v2()
        risks = torch.tensor([0.8, 0.2], requires_grad=True)
        penalty = algorithm._extra_fairness_penalty(
            risks, risks, torch.zeros_like(risks), epoch=1
        )
        self.assertEqual(float(penalty), 0.0)

    def test_floor_uses_raw_risk_instead_of_optimistic_shrinkage(self):
        algorithm = make_v2()
        algorithm._spuv2_floor_target = 0.7
        algorithm._spuv2_dual = 1.0
        raw = torch.tensor([0.6, 0.2], requires_grad=True)
        shrunk = torch.tensor([0.25, 0.25], requires_grad=True)

        penalty = algorithm._extra_fairness_penalty(
            raw, shrunk, torch.zeros_like(raw), epoch=4
        )
        raw_gradient, shrunk_gradient = torch.autograd.grad(
            penalty, (raw, shrunk), allow_unused=True
        )

        self.assertGreater(float(penalty.detach()), 0.0)
        self.assertGreater(float(raw_gradient[0]), 0.0)
        self.assertIsNone(shrunk_gradient)

    def test_safety_gradient_is_not_scaled_by_small_sample_lambda(self):
        algorithm = make_v2()
        algorithm._spuv2_safety_gradient = torch.tensor([1.0, -1.0])
        algorithm._fairness_weight = lambda epoch: 0.25
        total = torch.tensor([3.0, -2.0])

        weighted = algorithm._weighted_fairness_gradient(total, epoch=4)

        # This path now returns only scaled EA. Safety is applied separately
        # after MGDA by _fairness_optimizer_step.
        expected = torch.tensor([0.5, -0.25])
        self.assertTrue(torch.allclose(weighted, expected))

    def test_incomplete_batch_clears_cached_safety_gradient(self):
        algorithm = make_v2()
        algorithm._spuv2_safety_gradient = torch.tensor([1.0, -1.0])
        risks = torch.tensor([0.5, 0.5], requires_grad=True)

        _, gradient = algorithm._fairness_penalty_gradient(
            risks, torch.tensor([1.0, 1.0]), full_batch=False, epoch=4
        )

        self.assertTrue(torch.equal(gradient, torch.zeros_like(risks)))
        self.assertTrue(torch.equal(
            algorithm._spuv2_safety_gradient, torch.zeros_like(risks)
        ))

    def test_adaptive_baseline_freezes_at_warmup_median(self):
        algorithm = make_v2()
        audits = iter([0.4, 0.8, 0.6, 0.9])
        algorithm._audit_global_soft_dice = lambda: [
            {'count': 4, 'mean': value, 'variance': 0.0, 'lcb': value}
            for value in [next(audits)] * 2
        ]

        for epoch in range(3):
            algorithm._after_global_sync(epoch)
        frozen = algorithm._spuv2_floor_target
        algorithm._after_global_sync(3)

        expected = algorithm._softmin(torch.tensor([0.6, 0.6])).item()
        self.assertAlmostEqual(frozen, expected, places=6)
        self.assertEqual(algorithm._spuv2_floor_target, frozen)

    def test_dual_tracks_signed_global_floor_residual(self):
        algorithm = make_v2()
        algorithm._spuv2_floor_target = 0.5
        algorithm._spuv2_audit_count = algorithm.spuv2_floor_warmup
        algorithm.spuv2_floor_temperature = 1e-8
        audit_values = iter([0.6, 0.4, 0.6])
        algorithm._audit_global_soft_dice = lambda: [
            {'count': 4, 'mean': value, 'variance': 0.0, 'lcb': value}
            for value in [next(audit_values)] * 2
        ]

        algorithm._after_global_sync(3)
        self.assertEqual(algorithm._spuv2_dual, 0.0)
        algorithm._after_global_sync(4)
        increased = algorithm._spuv2_dual
        self.assertGreater(increased, 0.0)
        algorithm._after_global_sync(5)
        self.assertLess(algorithm._spuv2_dual, increased)

    def test_fixed_floor_waits_for_calibration_before_dual_ascent(self):
        algorithm = make_v2()
        algorithm.spuv2_fixed_floor = 0.8
        algorithm._spuv2_floor_target = 0.8
        algorithm.spuv2_floor_temperature = 1e-8
        algorithm._audit_global_soft_dice = lambda: [
            {'count': 4, 'mean': 0.4, 'variance': 0.0, 'lcb': 0.4},
            {'count': 4, 'mean': 0.4, 'variance': 0.0, 'lcb': 0.4},
        ]

        algorithm._after_global_sync(1)
        algorithm._after_global_sync(2)
        self.assertEqual(algorithm._spuv2_dual, 0.0)
        algorithm._after_global_sync(3)
        self.assertGreater(algorithm._spuv2_dual, 0.0)

    def test_final_sync_aggregates_clients_and_calls_audit(self):
        algorithm = make_v2(sizes=(1, 1))
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [
            torch.nn.Linear(1, 1, bias=False),
            torch.nn.Linear(1, 1, bias=False),
        ]
        with torch.no_grad():
            algorithm.sub_model_list[0].weight.fill_(1.0)
            algorithm.sub_model_list[1].weight.fill_(3.0)
        audited_rounds = []
        algorithm._after_global_sync = audited_rounds.append

        algorithm._sync_global_models([1, 1], 2, audit_round=5)

        self.assertAlmostEqual(float(algorithm.global_model.weight.detach()), 2.0)
        self.assertTrue(all(
            float(model.weight.detach()) == 2.0
            for model in algorithm.sub_model_list
        ))
        self.assertEqual(audited_rounds, [5])

    def test_plain_flexfair_requires_final_sync(self):
        algorithm = make_algorithm()
        algorithm.args.method = 'flexfair'
        self.assertTrue(algorithm._requires_final_sync())

    def test_unrelated_legacy_method_keeps_legacy_sync_behavior(self):
        algorithm = make_algorithm()
        algorithm.args.method = 'spuflexfair'
        self.assertFalse(algorithm._requires_final_sync())

    def test_global_audit_restores_rng_and_model_mode(self):
        algorithm = make_v2(sizes=(3,))
        algorithm.loader_list = [_Loader(3)]
        algorithm.loader_list[0].dataset = _RandomAuditDataset()
        algorithm.global_model = _AuditModel().train(True)

        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)
        expected = (random.random(), float(np.random.random()), float(torch.rand(())))
        random.seed(123)
        np.random.seed(123)
        torch.manual_seed(123)

        stats = algorithm._audit_global_soft_dice()
        actual = (random.random(), float(np.random.random()), float(torch.rand(())))

        self.assertEqual(actual, expected)
        self.assertTrue(algorithm.global_model.training)
        self.assertEqual(stats[0]['count'], 3)

    def test_global_audit_does_not_advance_training_dataset_state(self):
        algorithm = make_v2(sizes=(3,))
        dataset = _RandomAuditDataset()
        algorithm.loader_list = [_Loader(3)]
        algorithm.loader_list[0].dataset = dataset
        algorithm.global_model = _AuditModel().train(True)

        algorithm._audit_global_soft_dice()

        self.assertIs(algorithm.loader_list[0].dataset, dataset)
        self.assertEqual(dataset.calls, 0)


class SPUFlexFairV3Tests(unittest.TestCase):
    def test_ea_weight_rises_for_a_large_audited_gap(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 1

        stats = algorithm._update_adaptive_ea_weight([0.2, 0.8], [1, 1])

        self.assertAlmostEqual(stats['v3_train_ea'], 0.3)
        self.assertGreater(algorithm._spuv3_ea_weight, 0.0)

    def test_ea_weight_relaxes_when_gap_is_below_target_band(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 1.0

        algorithm._update_adaptive_ea_weight([0.5, 0.51], [1, 1])

        self.assertLess(algorithm._spuv3_ea_weight, 1.0)

    def test_ea_weight_holds_inside_hysteresis_band(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 1.0

        stats = algorithm._update_adaptive_ea_weight([0.5, 0.6], [1, 1])

        self.assertEqual(stats['v3_ea_residual'], 0.0)
        self.assertEqual(algorithm._spuv3_ea_weight, 1.0)

    def test_ea_weight_is_clipped_to_configured_bounds(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm.spuv3_ea_dual_lr = 100.0
        algorithm.spuv3_ea_max_weight = 2.0

        algorithm._update_adaptive_ea_weight([0.0, 1.0], [1, 1])

        self.assertEqual(algorithm._spuv3_ea_weight, 2.0)

    def test_uncertain_gap_uses_discounted_point_signal(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 1.0

        stats = algorithm._update_adaptive_ea_weight(
            [0.4, 0.7], [1, 1], (0.0, 0.6)
        )

        self.assertEqual(stats['v3_ea_signal_source'], 'point_upper_partial')
        self.assertAlmostEqual(stats['v3_ea_residual'], 0.0225)
        self.assertAlmostEqual(algorithm._spuv3_ea_weight, 1.045)

    def test_uncertain_low_gap_uses_discounted_point_signal(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 1.0

        stats = algorithm._update_adaptive_ea_weight(
            [0.5, 0.52], [1, 1], (0.0, 0.2)
        )

        self.assertEqual(stats['v3_ea_signal_source'], 'point_lower_partial')
        self.assertAlmostEqual(stats['v3_ea_residual'], -0.0075)
        self.assertAlmostEqual(algorithm._spuv3_ea_weight, 0.985)

    def test_confidence_violation_has_priority_over_point_signal(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 1.0

        stats = algorithm._update_adaptive_ea_weight(
            [0.2, 0.8], [1, 1], (0.1, 0.5)
        )

        self.assertEqual(
            stats['v3_ea_signal_source'], 'confidence_upper_violation'
        )
        self.assertAlmostEqual(stats['v3_ea_residual'], 0.04)
        self.assertAlmostEqual(algorithm._spuv3_ea_weight, 1.08)

    def test_zero_point_signal_restores_hold_for_overlapping_bounds(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 1.0
        algorithm.spuv3_ea_point_signal = 0.0

        stats = algorithm._update_adaptive_ea_weight(
            [0.2, 0.8], [1, 1], (0.0, 0.6)
        )

        self.assertEqual(stats['v3_ea_signal_source'], 'point_upper_partial')
        self.assertEqual(stats['v3_ea_residual'], 0.0)
        self.assertEqual(algorithm._spuv3_ea_weight, 1.0)

    def test_partial_point_update_is_clipped_to_minimum(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2
        algorithm._spuv3_ea_weight = 0.001
        algorithm.spuv3_ea_dual_lr = 100.0

        stats = algorithm._update_adaptive_ea_weight(
            [0.5, 0.52], [1, 1], (0.0, 0.2)
        )

        self.assertEqual(stats['v3_ea_signal_source'], 'point_lower_partial')
        self.assertEqual(algorithm._spuv3_ea_weight, 0.0)

    def test_adaptive_weight_changes_mgda_mix_after_normalization(self):
        algorithm = make_v3()
        algorithm.sub_model_list = [object(), object()]
        proposed, lower, epoch = 0.8, 0.6, 20

        algorithm._spuv3_ea_weight = 0.0
        task_only = algorithm._adjust_mgda_task_weight(
            proposed, lower, epoch, site_index=0
        )
        algorithm._spuv3_ea_weight = algorithm.spuv3_ea_max_weight
        adaptive = algorithm._adjust_mgda_task_weight(
            proposed, lower, epoch, site_index=0
        )

        self.assertEqual(task_only, 1.0)
        self.assertLess(adaptive, task_only)
        self.assertGreaterEqual(adaptive, proposed)

    def test_ea_bootstrap_matches_reported_metric_scale(self):
        algorithm = make_v3()
        algorithm.spuv2_audit_bootstrap_samples = 500

        lower, upper = algorithm._bootstrap_ea_interval([
            [0.1, 0.2, 0.15, 0.18],
            [0.8, 0.9, 0.85, 0.88],
        ])

        self.assertGreater(lower, 0.25)
        self.assertLess(upper, 0.5)
        self.assertGreaterEqual(upper, lower)

    def test_equal_sites_do_not_get_positive_conservative_gap(self):
        algorithm = make_v3()
        algorithm.spuv2_audit_bootstrap_samples = 500
        scores = [0.1, 0.9, 0.2, 0.8, 0.5, 0.5]

        lower, upper = algorithm._bootstrap_ea_interval([scores, scores])

        self.assertEqual(lower, 0.0)
        self.assertGreaterEqual(upper, lower)

    def test_training_ea_uses_pooled_sample_weighting(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 2

        stats = algorithm._update_adaptive_ea_weight(
            [0.2, 0.8], [6, 9], (0.3, 0.4)
        )

        self.assertAlmostEqual(stats['v3_train_ea'], 0.36)

    def test_v3_rejects_non_finite_audit_values(self):
        algorithm = make_v3()
        with self.assertRaises(ValueError):
            algorithm._update_adaptive_ea_weight(
                [float('nan'), 0.8], [6, 9], (0.3, 0.4)
            )
        with self.assertRaises(ValueError):
            algorithm._bootstrap_ea_interval([[0.2, 0.3], [0.4, float('inf')]])

    def test_v3_uses_partial_point_signal_when_bounds_overlap(self):
        algorithm = make_v3()
        algorithm._spuv2_audit_count = 1
        algorithm._spuv3_ea_weight = 1.0
        stats = algorithm._update_adaptive_ea_weight(
            [0.2, 0.8], [5, 5], (0.0, 0.2)
        )
        self.assertEqual(stats['v3_ea_signal_source'], 'point_upper_partial')
        self.assertGreater(stats['v3_ea_weight'], 1.0)

    def test_v3_penalty_excludes_smooth_worst_term(self):
        algorithm = make_v3()
        variance = torch.tensor(2.0)
        smooth_worst = torch.tensor(100.0)
        floor = torch.tensor(3.0)

        penalty = algorithm._compose_fairness_penalty(
            variance, smooth_worst, floor
        )

        self.assertEqual(float(penalty), 5.0)

    def test_effective_ea_weight_does_not_use_penalty_weight(self):
        left = make_v3()
        right = make_v3()
        left._spuv3_ea_weight = right._spuv3_ea_weight = 3.0
        left.args.penalty_weight = 1.0
        right.args.penalty_weight = 100.0

        self.assertEqual(left._fairness_weight(5), right._fairness_weight(5))

    def test_ea_gradient_magnitude_is_left_for_mgda_normalization(self):
        algorithm = make_v3()
        algorithm._spuv2_safety_gradient = torch.tensor([1.0, -1.0])
        algorithm._spuv3_ea_weight = 0.0

        weighted = algorithm._weighted_fairness_gradient(
            torch.tensor([3.0, -2.0]), epoch=4
        )

        self.assertTrue(torch.equal(weighted, torch.tensor([2.0, -1.0])))

    def test_controller_audit_is_persisted_to_csv(self):
        algorithm = make_v3()
        algorithm.last_spu_stats.update({
            'v2_global_site_dice': [0.2, 0.8],
            'v2_global_worst_dice_lcb': 0.1,
            'v2_floor_target': 0.15,
            'v2_global_residual': 0.03,
            'v2_dual': 0.5,
            'v3_ea_mgda_activation': [0.1, 0.2],
        })
        algorithm.sub_model_list = [object(), object()]
        algorithm._record_mgda_task_weight(0, 0.8, epoch=0)
        algorithm._record_mgda_task_weight(0, 1.0, epoch=0)
        algorithm._record_mgda_task_weight(1, 0.7, epoch=0)
        stats = algorithm._update_adaptive_ea_weight(
            [0.2, 0.8], [6, 9], (0.3, 0.4)
        )
        with tempfile.TemporaryDirectory() as directory:
            algorithm._spuv3_controller_path = (
                Path(directory) / 'v3_controller.csv'
            )

            algorithm._write_controller_record(1, stats)

            with algorithm._spuv3_controller_path.open(
                    newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['audit_round'], '1')
        self.assertAlmostEqual(float(rows[0]['train_ea']), 0.36)
        self.assertEqual(
            json.loads(rows[0]['mgda_task_weight_mean']), [0.9, 0.7]
        )
        self.assertEqual(
            json.loads(rows[0]['mgda_task_only_fraction']), [0.5, 0.0]
        )
        self.assertEqual(rows[0]['has_next_round'], 'True')
        self.assertIsNone(algorithm._spuv3_mgda_round_stats)

    def test_mgda_summary_covers_all_epochs_between_syncs(self):
        algorithm = make_v3()
        algorithm.sub_model_list = [object(), object()]
        algorithm._record_mgda_task_weight(0, 0.8, epoch=0)
        algorithm._record_mgda_task_weight(0, 0.6, epoch=1)
        algorithm._record_mgda_task_weight(1, 1.0, epoch=1)

        summary = algorithm._mgda_round_summary()

        self.assertEqual(summary['mean'], [0.7, 1.0])
        self.assertEqual(summary['min'], [0.6, 1.0])
        self.assertEqual(summary['max'], [0.8, 1.0])


if __name__ == '__main__':
    unittest.main()
