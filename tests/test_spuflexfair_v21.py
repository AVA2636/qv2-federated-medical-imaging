import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV21 import (
    SPUFlexFairV21TrainPublic,
)


def make_v21(site_num=2):
    algorithm = SPUFlexFairV21TrainPublic.__new__(SPUFlexFairV21TrainPublic)
    algorithm.spuv21_gap_target = 0.05
    algorithm.spuv21_gap_hysteresis = 0.01
    algorithm.spuv21_audit_ema_decay = 0.0
    algorithm.spuv21_secondary_task_ratio = 0.6
    algorithm.spuv21_strong_task_ratio = 0.5
    algorithm.spuv21_min_evidence = 0.2
    algorithm.spuv21_performance_tolerance = 0.02
    algorithm.spuv21_performance_warmup = 3
    algorithm._spuv21_site_dice_ema = [None] * site_num
    algorithm._spuv21_ea_ema = None
    algorithm._spuv21_ea_lower_ema = None
    algorithm._spuv21_ea_upper_ema = None
    algorithm._spuv21_fairness_active = False
    algorithm._spuv21_weak_clients = [False] * site_num
    algorithm._spuv21_weakness = [0.0] * site_num
    algorithm._spuv21_evidence = 0.0
    algorithm._spuv21_overall_warmup = []
    algorithm._spuv21_overall_target = None
    algorithm._spuv21_performance_pressure = 0.0
    algorithm._spuv2_safety_gradient = torch.zeros(site_num)
    algorithm.spuv2_audit_bootstrap_samples = 0
    algorithm._spuv2_audit_count = 0
    algorithm.spuv2_audit_seed = 1729
    algorithm.spuv2_audit_confidence = 0.90
    algorithm.spu_grad_clip = 100.0
    algorithm.spu_eps = 1e-8
    algorithm.last_spu_stats = {}
    algorithm.args = type('Args', (), {'penalty_weight': 3.0, 'epoch': 30})()
    algorithm.loader_list = [type('Loader', (), {
        'dataset': list(range(5)),
    })() for _ in range(site_num)]
    algorithm.spu_lambda_kappa = 20.0
    algorithm.spu_lambda_warmup = 6
    return algorithm


def stats(means, widths):
    return [
        {
            'mean': mean,
            'lcb': mean - width / 2.0,
            'ucb': mean + width / 2.0,
        }
        for mean, width in zip(means, widths)
    ]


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


class SPUFlexFairV21Tests(unittest.TestCase):
    def test_gate_activates_for_supported_audited_gap(self):
        algorithm = make_v21()

        algorithm._update_fairness_gate(
            stats([0.30, 0.70], [0.02, 0.02])
        )

        self.assertTrue(algorithm._spuv21_fairness_active)
        self.assertEqual(algorithm._spuv21_weak_clients, [True, False])
        self.assertGreaterEqual(
            algorithm._spuv21_evidence, algorithm.spuv21_min_evidence
        )

    def test_gate_stays_inactive_when_gap_is_too_uncertain(self):
        algorithm = make_v21()
        algorithm.spuv21_min_evidence = 0.5

        algorithm._update_fairness_gate(
            stats([0.40, 0.47], [0.50, 0.50])
        )

        self.assertFalse(algorithm._spuv21_fairness_active)
        self.assertEqual(algorithm._spuv21_weak_clients, [False, False])

    def test_point_ea_can_activate_when_small_sample_lower_bound_is_zero(self):
        algorithm = make_v21()

        algorithm._update_fairness_gate(
            stats([0.40, 0.60], [0.20, 0.20])
        )

        self.assertEqual(algorithm._spuv21_ea_lower_ema, 0.0)
        self.assertTrue(algorithm._spuv21_fairness_active)
        self.assertGreaterEqual(
            algorithm._spuv21_evidence, algorithm.spuv21_min_evidence
        )

    def test_hysteresis_deactivates_below_lower_threshold(self):
        algorithm = make_v21()
        algorithm._update_fairness_gate(
            stats([0.30, 0.70], [0.02, 0.02])
        )

        algorithm._update_fairness_gate(
            stats([0.50, 0.53], [0.01, 0.01])
        )

        self.assertFalse(algorithm._spuv21_fairness_active)

    def test_active_gate_deactivates_when_evidence_disappears(self):
        algorithm = make_v21()
        algorithm._update_fairness_gate(
            stats([0.30, 0.70], [0.02, 0.02])
        )

        algorithm._update_fairness_gate(
            stats([0.30, 0.70], [0.80, 0.80])
        )

        self.assertFalse(algorithm._spuv21_fairness_active)

    def test_gate_targets_all_credible_below_overall_sites(self):
        algorithm = make_v21(site_num=3)

        algorithm._update_fairness_gate(
            stats([0.20, 0.30, 0.90], [0.01, 0.01, 0.01])
        )

        self.assertEqual(
            algorithm._spuv21_weak_clients, [True, True, False]
        )
        self.assertGreater(algorithm._spuv21_weakness[0], 0.0)
        self.assertGreater(algorithm._spuv21_weakness[1], 0.0)

    def test_active_gradient_only_targets_audited_weak_client(self):
        algorithm = make_v21()
        algorithm._spuv21_fairness_active = True
        algorithm._spuv21_weak_clients = [True, False]
        algorithm._spuv21_weakness = [1.0, 0.0]
        algorithm._fairness_weight = lambda epoch: 1.0

        weighted = algorithm._weighted_fairness_gradient(
            torch.tensor([2.0, -3.0]), epoch=3
        )

        self.assertTrue(torch.equal(weighted, torch.tensor([1.0, 0.0])))

    def test_audited_weak_client_keeps_one_sided_improvement_signal(self):
        algorithm = make_v21()
        algorithm._spuv21_fairness_active = True
        algorithm._spuv21_weak_clients = [True, False]
        algorithm._spuv21_weakness = [1.0, 0.0]
        algorithm._fairness_weight = lambda epoch: 1.0

        weighted = algorithm._weighted_fairness_gradient(
            torch.tensor([-2.0, 3.0]), epoch=3
        )

        self.assertTrue(torch.equal(weighted, torch.tensor([1.0, 0.0])))

    def test_weak_client_uses_fairness_primary_direction(self):
        algorithm = make_v21()
        attach_models(algorithm)
        algorithm._spuv21_fairness_active = True
        algorithm._spuv21_weak_clients = [True, False]
        algorithm._spuv21_evidence = 1.0
        value = algorithm.sub_model_list[0].weight.squeeze()
        task_loss = (value - 2.0).pow(2)
        fairness_loss = (value + 2.0).pow(2)

        algorithm._fairness_optimizer_step(
            0, task_loss, fairness_loss, epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertLess(
            float(algorithm.sub_model_list[0].weight.detach()), 1.0
        )
        self.assertTrue(algorithm.last_spu_stats['v21_task_projected'][0])

    def test_strong_client_keeps_reduced_task_update(self):
        algorithm = make_v21()
        attach_models(algorithm)
        algorithm._spuv21_fairness_active = True
        algorithm._spuv21_weak_clients = [True, False]
        value = algorithm.sub_model_list[1].weight.squeeze()
        task_loss = (value - 2.0).pow(2)
        fairness_loss = value * 0.0

        algorithm._fairness_optimizer_step(
            1, task_loss, fairness_loss, epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertAlmostEqual(
            float(algorithm.sub_model_list[1].weight.detach()), 1.1,
            places=6,
        )
        self.assertEqual(
            algorithm.last_spu_stats['mgda_task_weight'][1],
            algorithm.spuv21_strong_task_ratio,
        )

    def test_ea_weight_changes_fairness_primary_share(self):
        def fair_share(penalty_weight):
            algorithm = make_v21()
            attach_models(algorithm)
            algorithm.args.penalty_weight = penalty_weight
            algorithm._spuv21_fairness_active = True
            algorithm._spuv21_weak_clients = [True, False]
            algorithm._spuv21_weakness = [1.0, 0.0]
            algorithm._spuv21_evidence = 1.0
            value = algorithm.sub_model_list[0].weight.squeeze()
            algorithm._fairness_optimizer_step(
                0,
                (value - 2.0).pow(2),
                (value + 2.0).pow(2),
                epoch=5,
                safety_loss=value * 0.0,
            )
            return algorithm.last_spu_stats['v21_fair_share'][0]

        self.assertGreater(fair_share(10.0), fair_share(2.0))

    def test_performance_pressure_restores_strong_task_share(self):
        algorithm = make_v21()
        attach_models(algorithm)
        algorithm._spuv21_fairness_active = True
        algorithm._spuv21_weak_clients = [True, False]
        algorithm._spuv21_performance_pressure = 1.0
        value = algorithm.sub_model_list[1].weight.squeeze()

        algorithm._fairness_optimizer_step(
            1, (value - 2.0).pow(2), value * 0.0, epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertAlmostEqual(
            algorithm.last_spu_stats['mgda_task_weight'][1], 1.0
        )
        self.assertAlmostEqual(
            float(algorithm.sub_model_list[1].weight.detach()), 1.2,
            places=6,
        )

    def test_inactive_optimizer_delegates_to_v2(self):
        algorithm = make_v21()
        attach_models(algorithm)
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

    def test_v21_has_no_v6_rollback_or_freeze_logic(self):
        source = (
            Path(SOURCE_ROOT)
            / 'FedMethods/Fairness/Weighted/Public/SPUFlexFairV21.py'
        ).read_text(encoding='utf-8')

        self.assertNotIn('rollback', source.lower())
        self.assertNotIn('restore_state', source.lower())
        self.assertNotIn('freeze', source.lower())

    def test_public_entry_point_accepts_v21_aliases(self):
        source = (Path(SOURCE_ROOT) / 'FedPublicTrain.py').read_text(
            encoding='utf-8'
        )

        for alias in ('spuflexfairv21', 'spuflexfair_v21', 'spuflexfairv2-1'):
            self.assertIn(alias, source)


if __name__ == '__main__':
    unittest.main()
