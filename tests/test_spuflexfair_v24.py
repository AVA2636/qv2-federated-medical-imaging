import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV24 import (
    SPUFlexFairV24TrainPublic,
)


class _Loader:
    def __init__(self, size=8):
        self.dataset = list(range(size))


def audit_stats(means, spread=0.01, scores=None):
    result = []
    for index, mean in enumerate(means):
        values = (
            scores[index] if scores is not None else
            [mean - spread, mean - spread / 2, mean, mean,
             mean + spread / 2, mean + spread]
        )
        result.append({
            'count': len(values),
            'mean': mean,
            'lcb': mean - spread,
            'ucb': mean + spread,
            'scores': values,
        })
    return result


def make_v24(site_num=2):
    algorithm = SPUFlexFairV24TrainPublic.__new__(SPUFlexFairV24TrainPublic)
    algorithm.spuv21_gap_target = 0.05
    algorithm.spuv21_gap_hysteresis = 0.01
    algorithm.spuv21_strong_task_ratio = 0.5
    algorithm.spuv23_trust_min = 0.05
    algorithm.spuv23_trust_max = 0.2
    algorithm.spuv23_trust_shrink = 0.5
    algorithm.spuv23_budget_low = 0.05
    algorithm.spuv23_budget_mid = 0.1
    algorithm.spuv23_budget_high = 0.2
    algorithm.spuv23_release_rounds = 2
    algorithm.spuv23_fold_agreement = 2.0 / 3.0
    algorithm.spuv23_trust_grow = 1.25
    algorithm.spuv24_weak_probability = 0.7
    algorithm.spuv24_weak_confirm_rounds = 2
    algorithm.spuv24_min_gap = 0.005
    algorithm.spuv24_gap_scale = 0.02
    algorithm.spuv24_high_probability = 0.7
    algorithm.spuv24_high_confirm_rounds = 2
    algorithm.spuv24_high_restraint_ratio = 0.5
    algorithm.spuv24_overall_tolerance = 0.01
    algorithm.spuv24_worst_tolerance = 0.01
    algorithm.spuv24_rollback_on_violation = True
    algorithm.spuv2_audit_bootstrap_samples = 1000
    algorithm.spuv2_audit_seed = 1729
    algorithm._spuv2_audit_count = 1
    algorithm._spuv2_safety_gradient = torch.zeros(site_num)
    algorithm._spuv21_ea_lower_ema = 0.2
    algorithm._spuv23_fairness_active = True
    algorithm._spuv23_weak_clients = [True] + [False] * (site_num - 1)
    algorithm._spuv23_weakness = [1.0] + [0.0] * (site_num - 1)
    algorithm._spuv23_weak_probabilities = [0.8] + [0.2] * (site_num - 1)
    algorithm._spuv23_fold_agreement_value = 1.0
    algorithm._spuv23_dispersion_stability = 1.0
    algorithm._spuv23_reliability = 1.0
    algorithm._spuv23_trust_radius = 0.2
    algorithm._spuv23_budget = 0.2
    algorithm._spuv23_pending_prediction = None
    algorithm._spuv24_weak_active = True
    algorithm._spuv24_pending_weak = 0
    algorithm._spuv24_current_weak = 0
    algorithm._spuv24_weak_confirm_count = 2
    algorithm._spuv24_weak_release_count = 0
    algorithm._spuv24_weak_reliability = 1.0
    algorithm._spuv24_point_ea = 0.0
    algorithm._spuv24_high_probabilities = [0.0] * site_num
    algorithm._spuv24_high_clients = [False] * site_num
    algorithm._spuv24_highness = [0.0] * site_num
    algorithm._spuv24_pending_high = None
    algorithm._spuv24_current_high = ()
    algorithm._spuv24_high_confirm_count = 0
    algorithm._spuv24_high_reliability = 0.0
    algorithm._spuv24_high_budget = 0.0
    algorithm._spuv24_reference = None
    algorithm._spuv24_pre_sync_state = None
    algorithm._spuv24_pre_sync_controller = None
    algorithm._spuv24_rolled_back = False
    algorithm._spuv24_constraint_action = 'initialize'
    algorithm.loader_list = [_Loader() for _ in range(site_num)]
    algorithm.spu_eps = 1e-8
    algorithm.spu_grad_clip = 100.0
    algorithm.last_spu_stats = {}
    algorithm.args = type('Args', (), {
        'penalty_weight': 3.0,
        'epoch': 30,
    })()
    algorithm._record_mgda_task_weight = lambda *args, **kwargs: None
    return algorithm


def attach_vector_models(algorithm):
    algorithm.sub_model_list = [
        torch.nn.Linear(2, 1, bias=False) for _ in algorithm.loader_list
    ]
    for model in algorithm.sub_model_list:
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 1.0]]))
    algorithm.optimizer_list = [
        torch.optim.SGD(model.parameters(), lr=0.1)
        for model in algorithm.sub_model_list
    ]


class SPUFlexFairV24Tests(unittest.TestCase):
    def test_stable_weak_identity_activates_despite_low_absolute_ea_lcb(self):
        algorithm = make_v24()
        algorithm._reset_weak_gate()
        algorithm._spuv21_ea_lower_ema = 0.0
        algorithm._spuv21_site_dice_ema = [0.40, 0.44]
        algorithm._spuv23_weak_probabilities = [0.8, 0.2]
        stats = audit_stats([0.40, 0.44])

        algorithm._update_weak_gate(stats)
        self.assertFalse(algorithm._spuv24_weak_active)
        algorithm._update_weak_gate(stats)

        self.assertTrue(algorithm._spuv24_weak_active)
        self.assertEqual(algorithm._spuv24_current_weak, 0)
        self.assertGreater(algorithm._spuv23_budget, 0.0)

    def test_uncertain_weak_identity_does_not_activate(self):
        algorithm = make_v24()
        algorithm._reset_weak_gate()
        algorithm._spuv21_site_dice_ema = [0.40, 0.44]
        algorithm._spuv23_weak_probabilities = [0.55, 0.45]

        for _ in range(3):
            algorithm._update_weak_gate(audit_stats([0.40, 0.44]))

        self.assertFalse(algorithm._spuv24_weak_active)

    def test_stable_bootstrap_identifies_high_site(self):
        algorithm = make_v24()

        probabilities = algorithm._bootstrap_high_probabilities(
            audit_stats([0.2, 0.8]), [6, 6]
        )

        self.assertGreaterEqual(probabilities[1], 0.99)
        self.assertLessEqual(probabilities[0], 0.01)

    def test_noisy_evidence_blocks_high_site(self):
        algorithm = make_v24()
        noisy = [
            [0.0, 0.8, 0.1, 0.7, 0.2, 0.6],
            [0.1, 0.7, 0.2, 0.6, 0.3, 0.5],
        ]

        probabilities = algorithm._bootstrap_high_probabilities(
            audit_stats([0.4, 0.4], spread=0.4, scores=noisy), [6, 6]
        )

        self.assertLess(max(probabilities), algorithm.spuv24_high_probability)

    def test_high_gate_requires_two_confirmations(self):
        algorithm = make_v24()
        algorithm._bootstrap_high_probabilities = lambda *_: [0.0, 0.95]
        stats = audit_stats([0.2, 0.8])

        algorithm._update_high_gate(stats)
        self.assertEqual(algorithm._spuv24_high_clients, [False, False])
        algorithm._update_high_gate(stats)
        self.assertEqual(algorithm._spuv24_high_clients, [False, True])

    def test_weak_budget_is_not_smaller_than_high_restraint(self):
        algorithm = make_v24()
        algorithm._spuv23_budget = 0.03
        algorithm._bootstrap_high_probabilities = lambda *_: [0.0, 1.0]

        algorithm._update_high_gate(audit_stats([0.2, 0.8]))
        algorithm._update_high_gate(audit_stats([0.2, 0.8]))

        self.assertLessEqual(
            algorithm._spuv24_high_budget, algorithm._spuv23_budget
        )

    def test_high_projection_preserves_orthogonal_task_component(self):
        algorithm = make_v24()
        attach_vector_models(algorithm)
        algorithm._spuv23_weak_clients = [False, False]
        algorithm._spuv24_high_clients = [False, True]
        algorithm._spuv24_high_budget = 0.5
        weight = algorithm.sub_model_list[1].weight.squeeze(0)
        task_loss = weight[0] + 2.0 * weight[1]
        fairness_loss = weight[0]

        algorithm._fairness_optimizer_step(
            1, task_loss, fairness_loss, epoch=0
        )

        updated = algorithm.sub_model_list[1].weight.detach().squeeze(0)
        self.assertTrue(torch.allclose(updated, torch.tensor([0.95, 0.8])))

    def test_high_handling_never_adds_reverse_risk_gradient(self):
        algorithm = make_v24()
        attach_vector_models(algorithm)
        algorithm._spuv23_weak_clients = [False, False]
        algorithm._spuv24_high_clients = [False, True]
        algorithm._spuv24_high_budget = 0.5
        weight = algorithm.sub_model_list[1].weight.squeeze(0)

        algorithm._fairness_optimizer_step(
            1, weight[0], weight[0], epoch=0
        )

        # Restraint can slow risk descent, but cannot reverse it into ascent.
        self.assertLessEqual(
            algorithm.sub_model_list[1].weight.detach()[0, 0], 1.0
        )

    def _prepare_constraint_models(self, algorithm):
        attach_vector_models(algorithm)
        algorithm.global_model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            algorithm.global_model.weight.fill_(2.0)
            for model in algorithm.sub_model_list:
                model.weight.fill_(2.0)
        checkpoint = torch.ones_like(algorithm.global_model.weight)
        algorithm._spuv24_pre_sync_state = {'weight': checkpoint}
        algorithm._capture_pre_sync_controller()

    def test_credible_overall_decline_rolls_back(self):
        algorithm = make_v24()
        self._prepare_constraint_models(algorithm)
        algorithm._spuv24_reference = algorithm._audit_constraint_values(
            audit_stats([0.7, 0.8]), [6, 6]
        )

        algorithm._apply_nondegradation_constraints(
            audit_stats([0.5, 0.55])
        )

        self.assertTrue(algorithm._spuv24_rolled_back)
        self.assertTrue(torch.allclose(
            algorithm.global_model.weight.detach(), torch.ones(1, 2)
        ))

    def test_credible_worst_site_decline_rolls_back(self):
        algorithm = make_v24()
        self._prepare_constraint_models(algorithm)
        algorithm._spuv24_reference = algorithm._audit_constraint_values(
            audit_stats([0.5, 0.9]), [6, 6]
        )

        algorithm._apply_nondegradation_constraints(
            audit_stats([0.3, 1.0])
        )

        self.assertTrue(algorithm._spuv24_rolled_back)

    def test_uncertain_decline_only_shrinks_trust_radius(self):
        algorithm = make_v24()
        self._prepare_constraint_models(algorithm)
        algorithm._spuv23_trust_radius = 0.2
        algorithm._spuv24_reference = algorithm._audit_constraint_values(
            audit_stats([0.6, 0.8], spread=0.1), [6, 6]
        )
        current = audit_stats([0.55, 0.75], spread=0.1)

        algorithm._apply_nondegradation_constraints(current)

        self.assertFalse(algorithm._spuv24_rolled_back)
        self.assertEqual(algorithm._spuv24_constraint_action, 'shrink')
        self.assertAlmostEqual(algorithm._spuv23_trust_radius, 0.1)
        self.assertAlmostEqual(algorithm._spuv24_reference['overall'], 0.65)

    def test_safe_update_is_accepted(self):
        algorithm = make_v24()
        algorithm._spuv24_reference = algorithm._audit_constraint_values(
            audit_stats([0.5, 0.7]), [6, 6]
        )

        algorithm._apply_nondegradation_constraints(
            audit_stats([0.55, 0.75])
        )

        self.assertEqual(algorithm._spuv24_constraint_action, 'accept')
        self.assertAlmostEqual(algorithm._spuv24_reference['overall'], 0.65)

    def test_inactive_v24_delegates_to_v2(self):
        algorithm = make_v24()
        algorithm._spuv23_fairness_active = False
        algorithm._spuv24_weak_active = False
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

    def test_public_entry_point_accepts_all_v24_aliases(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        for alias in ('spuflexfairv24', 'spuflexfair_v24', 'spuflexfairv2-4'):
            self.assertIn(alias, source)

    def test_audit_uses_training_loaders_not_official_test_feedback(self):
        v2_source = (
            SOURCE_ROOT / 'FedMethods/Fairness/Weighted/Public/SPUFlexFairV2.py'
        ).read_text(encoding='utf-8')
        audit_body = v2_source.split(
            'def _audit_global_soft_dice(self):', 1
        )[1].split('def _after_global_sync', 1)[0]
        v24_source = (
            SOURCE_ROOT / 'FedMethods/Fairness/Weighted/Public/SPUFlexFairV24.py'
        ).read_text(encoding='utf-8')

        self.assertIn('self.loader_list', audit_body)
        self.assertNotIn('RunFedTest', audit_body)
        self.assertNotIn('RunFedTest', v24_source)


if __name__ == '__main__':
    unittest.main()
