import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV23 import (
    SPUFlexFairV23TrainPublic,
)


class _Loader:
    def __init__(self, size=6):
        self.dataset = list(range(size))


def make_v23(site_num=2):
    algorithm = SPUFlexFairV23TrainPublic.__new__(SPUFlexFairV23TrainPublic)
    algorithm.spuv21_gap_target = 0.05
    algorithm.spuv21_gap_hysteresis = 0.01
    algorithm.spuv21_audit_ema_decay = 0.0
    algorithm.spuv21_strong_task_ratio = 0.5
    algorithm.spuv23_confirm_rounds = 3
    algorithm.spuv23_release_rounds = 2
    algorithm.spuv23_weak_probability = 0.9
    algorithm.spuv23_audit_folds = 3
    algorithm.spuv23_fold_agreement = 2.0 / 3.0
    algorithm.spuv23_trust_min = 0.05
    algorithm.spuv23_trust_max = 0.2
    algorithm.spuv23_trust_grow = 1.25
    algorithm.spuv23_trust_shrink = 0.5
    algorithm.spuv23_accept_ratio = 0.25
    algorithm.spuv23_grow_ratio = 0.75
    algorithm.spuv23_performance_tolerance = 0.01
    algorithm.spuv23_budget_low = 0.05
    algorithm.spuv23_budget_mid = 0.1
    algorithm.spuv23_budget_high = 0.2
    algorithm._spuv21_site_dice_ema = [None] * site_num
    algorithm._spuv21_ea_ema = None
    algorithm._spuv21_ea_lower_ema = None
    algorithm._spuv21_ea_upper_ema = None
    algorithm._spuv23_fairness_active = False
    algorithm._spuv23_weak_clients = [False] * site_num
    algorithm._spuv23_weakness = [0.0] * site_num
    algorithm._spuv23_weak_probabilities = [0.0] * site_num
    algorithm._spuv23_pending_weak = None
    algorithm._spuv23_current_weak = None
    algorithm._spuv23_confirm_count = 0
    algorithm._spuv23_release_count = 0
    algorithm._spuv23_reliability = 0.0
    algorithm._spuv23_fold_agreement_value = 0.0
    algorithm._spuv23_dispersion_stability = 0.0
    algorithm._spuv23_trust_radius = 0.05
    algorithm._spuv23_budget = 0.0
    algorithm._spuv23_pending_prediction = None
    algorithm._spuv23_acceptance_ratio = None
    algorithm._spuv23_trust_action = 'hold'
    algorithm.spuv2_audit_bootstrap_samples = 500
    algorithm._spuv2_audit_count = 1
    algorithm.spuv2_audit_seed = 1729
    algorithm.spuv2_audit_confidence = 0.90
    algorithm._spuv2_safety_gradient = torch.zeros(site_num)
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


def audit_stats(means, spread=0.01):
    return [{
        'count': 6,
        'mean': mean,
        'lcb': mean - spread,
        'ucb': mean + spread,
        'scores': [
            mean - spread, mean - 0.5 * spread, mean,
            mean, mean + 0.5 * spread, mean + spread,
        ],
    } for mean in means]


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


class SPUFlexFairV23Tests(unittest.TestCase):
    def test_requires_strict_ea_lower_bound_and_three_confirmations(self):
        algorithm = make_v23()
        low_evidence = audit_stats([0.40, 0.48], spread=0.20)

        for _ in range(4):
            algorithm._update_v23_fairness_gate(low_evidence)
        self.assertFalse(algorithm._spuv23_fairness_active)

        strong_evidence = audit_stats([0.20, 0.80])
        for expected in (1, 2):
            algorithm._update_v23_fairness_gate(strong_evidence)
            self.assertFalse(algorithm._spuv23_fairness_active)
            self.assertEqual(algorithm._spuv23_confirm_count, expected)
        algorithm._update_v23_fairness_gate(strong_evidence)
        self.assertTrue(algorithm._spuv23_fairness_active)
        self.assertEqual(algorithm._spuv23_current_weak, 0)

    def test_fold_disagreement_blocks_activation(self):
        algorithm = make_v23()
        stats = audit_stats([0.2, 0.8])
        algorithm._fixed_fold_agreement = lambda *_: 1.0 / 3.0

        for _ in range(4):
            algorithm._update_v23_fairness_gate(stats)

        self.assertFalse(algorithm._spuv23_fairness_active)
        self.assertIsNone(algorithm.last_spu_stats['v23_candidate_weak'])

    def test_exact_two_of_three_fold_agreement_is_accepted(self):
        algorithm = make_v23()
        algorithm._fixed_fold_agreement = lambda *_: 2.0 / 3.0

        algorithm._update_v23_fairness_gate(audit_stats([0.2, 0.8]))

        self.assertEqual(algorithm.last_spu_stats['v23_candidate_weak'], 0)

    def test_reliability_uses_dispersion_not_raw_sample_count(self):
        algorithm = make_v23()
        stable = algorithm._dispersion_stability(
            audit_stats([0.2, 0.8], spread=0.01), 0
        )
        noisy = algorithm._dispersion_stability(
            audit_stats([0.2, 0.8], spread=0.20), 0
        )

        self.assertGreater(stable, noisy)

    def test_budget_is_staged_and_capped_by_trust_radius(self):
        algorithm = make_v23()

        self.assertEqual(algorithm._budget_for_violation(0.055), 0.05)
        self.assertEqual(algorithm._budget_for_violation(0.065), 0.1)
        self.assertEqual(algorithm._budget_for_violation(0.08), 0.2)
        algorithm._spuv23_trust_radius = 0.05
        algorithm._update_v23_fairness_gate(audit_stats([0.2, 0.8]))
        algorithm._update_v23_fairness_gate(audit_stats([0.2, 0.8]))
        algorithm._update_v23_fairness_gate(audit_stats([0.2, 0.8]))
        self.assertLessEqual(
            algorithm._spuv23_budget, algorithm._spuv23_trust_radius
        )

    def test_trust_grows_only_when_realized_improvement_is_accepted(self):
        algorithm = make_v23()
        algorithm._spuv23_fairness_active = True
        algorithm._spuv23_current_weak = 0
        algorithm._spuv23_trust_radius = 0.1
        algorithm._spuv23_pending_prediction = {
            'weak_index': 0,
            'weak_dice': 0.4,
            'overall': 0.6,
            'ea_lower': 0.2,
            'expected_improvement': 0.02,
        }

        algorithm._evaluate_previous_trust_step(
            ea_lower=0.18, overall=0.61, means=[0.41, 0.8], candidate=0
        )

        self.assertEqual(algorithm._spuv23_trust_action, 'grow')
        self.assertAlmostEqual(algorithm._spuv23_trust_radius, 0.125)

    def test_trust_shrinks_when_performance_declines(self):
        algorithm = make_v23()
        algorithm._spuv23_fairness_active = True
        algorithm._spuv23_current_weak = 0
        algorithm._spuv23_trust_radius = 0.2
        algorithm._spuv23_pending_prediction = {
            'weak_index': 0,
            'weak_dice': 0.5,
            'overall': 0.7,
            'ea_lower': 0.2,
            'expected_improvement': 0.01,
        }

        algorithm._evaluate_previous_trust_step(
            ea_lower=0.18, overall=0.65, means=[0.45, 0.8], candidate=0
        )

        self.assertEqual(algorithm._spuv23_trust_action, 'shrink')
        self.assertAlmostEqual(algorithm._spuv23_trust_radius, 0.1)

    def test_identity_change_cannot_grow_old_trust_step(self):
        algorithm = make_v23()
        algorithm._spuv23_fairness_active = True
        algorithm._spuv23_current_weak = 0
        algorithm._spuv23_trust_radius = 0.2
        algorithm._spuv23_pending_prediction = {
            'weak_index': 0,
            'weak_dice': 0.4,
            'overall': 0.6,
            'ea_lower': 0.2,
            'expected_improvement': 0.01,
        }

        algorithm._evaluate_previous_trust_step(
            ea_lower=0.1, overall=0.7, means=[0.6, 0.3], candidate=1
        )

        self.assertEqual(algorithm._spuv23_trust_action, 'shrink')
        self.assertAlmostEqual(algorithm._spuv23_trust_radius, 0.1)

    def test_reliability_directly_discounts_effective_budget(self):
        algorithm = make_v23()
        algorithm._spuv23_fairness_active = True
        algorithm._spuv23_current_weak = 0
        algorithm._spuv23_confirm_count = 3
        algorithm._spuv23_trust_radius = 0.2
        algorithm._bootstrap_weak_probabilities = lambda *_: [0.95, 0.05]
        algorithm._fixed_fold_agreement = lambda *_: 1.0
        algorithm._dispersion_stability = lambda *_: 0.5

        algorithm._update_v23_fairness_gate(audit_stats([0.2, 0.8]))

        self.assertLess(algorithm._spuv23_budget, 0.2)
        self.assertAlmostEqual(
            algorithm._spuv23_budget,
            0.2 * algorithm._spuv23_reliability,
        )

    def test_optimizer_uses_budget_not_full_trust_radius(self):
        algorithm = make_v23()
        attach_models(algorithm)
        algorithm._spuv23_fairness_active = True
        algorithm._spuv23_weak_clients = [True, False]
        algorithm._spuv23_trust_radius = 0.2
        algorithm._spuv23_budget = 0.05
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value + 1.0).pow(2), (value + 2.0).pow(2), epoch=0,
            safety_loss=value * 0.0,
        )

        self.assertEqual(
            algorithm.last_spu_stats['v23_fairness_ratio'][0], 0.05
        )

    def test_inactive_optimizer_delegates_to_v2(self):
        algorithm = make_v23()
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

    def test_audit_scope_does_not_claim_true_oof(self):
        algorithm = make_v23()
        algorithm._update_v23_fairness_gate(audit_stats([0.2, 0.8]))

        self.assertEqual(
            algorithm.last_spu_stats['v23_audit_scope'],
            'fixed_fold_training_stability_not_oof',
        )

    def test_v23_has_no_rollback_or_client_freeze_logic(self):
        source = (
            SOURCE_ROOT
            / 'FedMethods/Fairness/Weighted/Public/SPUFlexFairV23.py'
        ).read_text(encoding='utf-8').lower()

        self.assertNotIn('rollback', source)
        self.assertNotIn('restore_state', source)
        self.assertNotIn('freeze', source)

    def test_public_entry_point_accepts_v23_aliases(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        for alias in ('spuflexfairv23', 'spuflexfair_v23', 'spuflexfairv2-3'):
            self.assertIn(alias, source)


if __name__ == '__main__':
    unittest.main()
