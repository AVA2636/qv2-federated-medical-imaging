import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV22 import (
    SPUFlexFairV22TrainPublic,
)


class _Loader:
    def __init__(self, size=5):
        self.dataset = list(range(size))


def make_v22(site_num=2):
    algorithm = SPUFlexFairV22TrainPublic.__new__(SPUFlexFairV22TrainPublic)
    algorithm.spuv21_gap_target = 0.05
    algorithm.spuv21_gap_hysteresis = 0.01
    algorithm.spuv21_audit_ema_decay = 0.0
    algorithm.spuv21_strong_task_ratio = 0.5
    algorithm.spuv21_min_evidence = 0.2
    algorithm.spuv22_confirm_rounds = 2
    algorithm.spuv22_release_rounds = 2
    algorithm.spuv22_weak_probability = 0.7
    algorithm.spuv22_trust_min = 0.1
    algorithm.spuv22_trust_max = 0.5
    algorithm.spuv22_trust_grow = 1.25
    algorithm.spuv22_trust_shrink = 0.5
    algorithm.spuv22_decline_rounds = 2
    algorithm.spuv22_decline_tolerance = 0.01
    algorithm._spuv21_site_dice_ema = [None] * site_num
    algorithm._spuv21_ea_ema = None
    algorithm._spuv21_ea_lower_ema = None
    algorithm._spuv21_ea_upper_ema = None
    algorithm._spuv21_evidence = 0.0
    algorithm._spuv22_fairness_active = False
    algorithm._spuv22_weak_clients = [False] * site_num
    algorithm._spuv22_weakness = [0.0] * site_num
    algorithm._spuv22_weak_probabilities = [0.0] * site_num
    algorithm._spuv22_pending_weak = None
    algorithm._spuv22_current_weak = None
    algorithm._spuv22_confirm_count = 0
    algorithm._spuv22_release_count = 0
    algorithm._spuv22_decline_count = 0
    algorithm._spuv22_trust_radius = 0.1
    algorithm._spuv22_reliability = 0.0
    algorithm._spuv22_prev_overall = None
    algorithm._spuv22_prev_weak_dice = None
    algorithm._spuv2_safety_gradient = torch.zeros(site_num)
    algorithm.spuv2_audit_bootstrap_samples = 400
    algorithm._spuv2_audit_count = 1
    algorithm.spuv2_audit_seed = 1729
    algorithm.spuv2_audit_confidence = 0.90
    algorithm.spu_grad_clip = 100.0
    algorithm.spu_eps = 1e-8
    algorithm.last_spu_stats = {}
    algorithm.args = type('Args', (), {
        'penalty_weight': 3.0,
        'epoch': 30,
    })()
    algorithm.loader_list = [_Loader() for _ in range(site_num)]
    algorithm.spu_lambda_kappa = 20.0
    algorithm.spu_lambda_warmup = 6
    return algorithm


def audit_stats(means):
    result = []
    for mean in means:
        scores = [mean - 0.01, mean, mean + 0.01, mean]
        result.append({
            'count': len(scores),
            'mean': mean,
            'lcb': min(scores),
            'ucb': max(scores),
            'scores': scores,
        })
    return result


def attach_models(algorithm):
    algorithm.sub_model_list = [
        torch.nn.Linear(1, 1, bias=False),
        torch.nn.Linear(1, 1, bias=False),
    ]
    for model in algorithm.sub_model_list:
        with torch.no_grad():
            model.weight.fill_(1.0)
    algorithm.optimizer_list = [
        torch.optim.SGD(model.parameters(), lr=0.1)
        for model in algorithm.sub_model_list
    ]


class SPUFlexFairV22Tests(unittest.TestCase):
    def test_bootstrap_identifies_reliable_weak_site(self):
        algorithm = make_v22()

        probabilities = algorithm._bootstrap_weak_probabilities(
            audit_stats([0.2, 0.8])
        )

        self.assertGreater(probabilities[0], 0.99)
        self.assertLess(probabilities[1], 0.01)

    def test_requires_consecutive_confirmation(self):
        algorithm = make_v22()
        site_stats = audit_stats([0.2, 0.8])

        algorithm._update_reliable_fairness_gate(site_stats)
        self.assertFalse(algorithm._spuv22_fairness_active)
        self.assertEqual(algorithm._spuv22_confirm_count, 1)

        algorithm._update_reliable_fairness_gate(site_stats)
        self.assertTrue(algorithm._spuv22_fairness_active)
        self.assertEqual(algorithm._spuv22_weak_clients, [True, False])

    def test_weak_identity_change_immediately_falls_back(self):
        algorithm = make_v22()
        algorithm._update_reliable_fairness_gate(audit_stats([0.2, 0.8]))
        algorithm._update_reliable_fairness_gate(audit_stats([0.2, 0.8]))
        algorithm._spuv22_decline_count = 1

        algorithm._update_reliable_fairness_gate(audit_stats([0.8, 0.2]))

        self.assertFalse(algorithm._spuv22_fairness_active)
        self.assertEqual(algorithm._spuv22_weak_clients, [False, False])
        self.assertEqual(algorithm._spuv22_pending_weak, 1)
        self.assertEqual(algorithm._spuv22_confirm_count, 1)
        self.assertEqual(algorithm._spuv22_decline_count, 0)
        self.assertAlmostEqual(algorithm._spuv22_prev_weak_dice, 0.2)

    def test_resolved_ea_requires_release_confirmation(self):
        algorithm = make_v22()
        algorithm._update_reliable_fairness_gate(audit_stats([0.2, 0.8]))
        algorithm._update_reliable_fairness_gate(audit_stats([0.2, 0.8]))

        algorithm._update_reliable_fairness_gate(audit_stats([0.49, 0.51]))
        self.assertTrue(algorithm._spuv22_fairness_active)
        algorithm._update_reliable_fairness_gate(audit_stats([0.49, 0.51]))

        self.assertFalse(algorithm._spuv22_fairness_active)

    def test_reliable_violation_grows_trust_region(self):
        algorithm = make_v22()

        algorithm._update_reliable_fairness_gate(audit_stats([0.2, 0.8]))
        algorithm._update_reliable_fairness_gate(audit_stats([0.2, 0.8]))

        self.assertTrue(algorithm._spuv22_fairness_active)
        self.assertGreater(
            algorithm._spuv22_trust_radius, algorithm.spuv22_trust_min
        )

    def test_two_joint_declines_shrink_trust_region(self):
        algorithm = make_v22()
        algorithm._spuv22_fairness_active = True
        algorithm._spuv22_current_weak = 0
        algorithm._spuv22_trust_radius = 0.4
        algorithm._spuv22_prev_overall = 0.8
        algorithm._spuv22_prev_weak_dice = 0.7

        _, first_shrink = algorithm._update_trust_region(
            0.7, [0.6, 0.8], reliable_violation=True
        )
        _, second_shrink = algorithm._update_trust_region(
            0.6, [0.5, 0.7], reliable_violation=True
        )

        self.assertFalse(first_shrink)
        self.assertTrue(second_shrink)
        self.assertAlmostEqual(algorithm._spuv22_trust_radius, 0.2)

    def test_conflicting_task_is_projected_before_fairness_correction(self):
        algorithm = make_v22()
        attach_models(algorithm)
        algorithm._spuv22_fairness_active = True
        algorithm._spuv22_weak_clients = [True, False]
        algorithm._spuv22_trust_radius = 0.2
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0,
            (value - 2.0).pow(2),
            (value + 2.0).pow(2),
            epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertLess(
            float(algorithm.sub_model_list[0].weight.detach()), 1.0
        )
        self.assertTrue(algorithm.last_spu_stats['v22_task_projected'][0])

    def test_trust_radius_controls_extra_fairness_correction(self):
        def updated_weight(radius):
            algorithm = make_v22()
            attach_models(algorithm)
            algorithm._spuv22_fairness_active = True
            algorithm._spuv22_weak_clients = [True, False]
            algorithm._spuv22_trust_radius = radius
            value = algorithm.sub_model_list[0].weight.squeeze()
            algorithm._fairness_optimizer_step(
                0,
                (value + 1.0).pow(2),
                (value + 2.0).pow(2),
                epoch=0,
                safety_loss=value * 0.0,
            )
            return float(algorithm.sub_model_list[0].weight.detach())

        self.assertLess(updated_weight(0.5), updated_weight(0.1))

    def test_weak_client_keeps_full_task_when_constraint_has_no_gradient(self):
        algorithm = make_v22()
        attach_models(algorithm)
        algorithm._spuv22_fairness_active = True
        algorithm._spuv22_weak_clients = [True, False]
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 2.0).pow(2), value * 0.0, epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertAlmostEqual(
            float(algorithm.sub_model_list[0].weight.detach()), 1.2,
            places=6,
        )
        self.assertEqual(
            algorithm.last_spu_stats['mgda_task_weight'][0], 1.0
        )

    def test_zero_task_gradient_still_allows_radius_limited_fairness_step(self):
        algorithm = make_v22()
        attach_models(algorithm)
        algorithm._spuv22_fairness_active = True
        algorithm._spuv22_weak_clients = [True, False]
        algorithm._spuv22_trust_radius = 0.2
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 1.0).pow(2), (value + 1.0).pow(2), epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertAlmostEqual(
            float(algorithm.sub_model_list[0].weight.detach()), 0.92,
            places=6,
        )
        self.assertEqual(
            algorithm.last_spu_stats['v22_fairness_ratio'][0], 0.2
        )

    def test_strong_client_is_slowed_but_never_frozen(self):
        algorithm = make_v22()
        attach_models(algorithm)
        algorithm._spuv22_fairness_active = True
        algorithm._spuv22_weak_clients = [True, False]
        algorithm._spuv22_trust_radius = 0.5
        algorithm._spuv22_reliability = 1.0
        value = algorithm.sub_model_list[1].weight.squeeze()

        algorithm._fairness_optimizer_step(
            1, (value - 2.0).pow(2), value * 0.0, epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertAlmostEqual(
            float(algorithm.sub_model_list[1].weight.detach()), 1.1,
            places=6,
        )
        self.assertEqual(
            algorithm.last_spu_stats['mgda_task_weight'][1], 0.5
        )

    def test_inactive_optimizer_delegates_to_v2(self):
        algorithm = make_v22()
        calls = []
        original = SPUFlexFairV2TrainPublic._fairness_optimizer_step
        SPUFlexFairV2TrainPublic._fairness_optimizer_step = (
            lambda self, *args, **kwargs: calls.append((args, kwargs))
        )
        try:
            algorithm._fairness_optimizer_step(
                0, torch.tensor(0.0), torch.tensor(0.0), epoch=0
            )
        finally:
            SPUFlexFairV2TrainPublic._fairness_optimizer_step = original

        self.assertEqual(len(calls), 1)

    def test_v22_has_no_rollback_or_freeze_logic(self):
        source = (
            Path(SOURCE_ROOT)
            / 'FedMethods/Fairness/Weighted/Public/SPUFlexFairV22.py'
        ).read_text(encoding='utf-8').lower()

        self.assertNotIn('rollback', source)
        self.assertNotIn('restore_state', source)
        self.assertNotIn('freeze', source)

    def test_public_entry_point_accepts_v22_aliases(self):
        source = (Path(SOURCE_ROOT) / 'FedPublicTrain.py').read_text(
            encoding='utf-8'
        )

        for alias in ('spuflexfairv22', 'spuflexfair_v22', 'spuflexfairv2-2'):
            self.assertIn(alias, source)


if __name__ == '__main__':
    unittest.main()
