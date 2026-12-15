import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV2WeakSite import QV2WeakSite
from tests.test_qv2_audit import make_qv2_audit


def make_qv2_weak():
    algorithm = make_qv2_audit()
    algorithm.__class__ = QV2WeakSite
    algorithm.qv2_weak_q = 2.0
    algorithm.qv2_weak_warmup_rounds = 5
    algorithm.qv2_weak_improvement_target = 0.002
    algorithm.qv2_weak_progress_window = 3
    algorithm.qv2_weak_success_rounds = 2
    algorithm.qv2_weak_min_weak_control = 0.25
    algorithm.qv2_weak_max_risk_gain = 2.0
    algorithm.qv2_weak_min_active_strength = 0.15
    algorithm.qv2_weak_overall_weight = 0.25
    algorithm.qv2_weak_worst_weight = 0.35
    algorithm.qv2_weak_ea_weight = 0.40
    algorithm.qv2_weak_ea_tolerance = 0.01
    algorithm.qv2_weak_score_threshold = -1.0
    algorithm.qv2_weak_score_patience = 2
    algorithm.qv2_weak_rollback_streak_limit = 3
    algorithm.qv2_weak_recovery_rounds = 2
    algorithm._qv2_weak_previous_site_means = None
    algorithm._qv2_weak_progress_history = [[], [], []]
    algorithm._qv2_weak_improvement_rate = [None, None, None]
    algorithm._qv2_weak_success_streak = [0, 0, 0]
    algorithm._qv2_weak_coefficients = [0.0, 0.0, 0.0]
    algorithm._qv2_weak_reference = None
    algorithm._qv2_weak_reference_state = None
    algorithm._qv2_weak_score_streak = 0
    algorithm._qv2_weak_rollback_streak = 0
    algorithm._qv2_weak_recovery_remaining = 0
    algorithm._qv2_weak_max_rollback_streak = 0
    return algorithm


def stats(values, se=0.005):
    return [
        {'mean': value, 'se': se, 'count': 20}
        for value in values
    ]


class QV2WeakSiteTests(unittest.TestCase):
    def test_qrisk_coefficients_apply_only_below_macro_mean(self):
        algorithm = make_qv2_weak()
        current = algorithm._audit_values(stats([0.8, 0.4, 0.7]))

        algorithm._update_weak_coefficients(current)

        self.assertEqual(algorithm._qv2_weak_coefficients[0], 0.0)
        self.assertEqual(algorithm._qv2_weak_coefficients[2], 0.0)
        self.assertEqual(algorithm._qv2_weak_coefficients[1], 1.0)

    def test_fast_improving_weak_site_keeps_minimum_control(self):
        algorithm = make_qv2_weak()
        algorithm._qv2_weak_improvement_rate = [0.0, 0.003, 0.0]
        algorithm._qv2_weak_success_streak = [0, 2, 0]
        current = algorithm._audit_values(stats([0.8, 0.4, 0.5]))

        algorithm._update_weak_coefficients(current)

        self.assertGreater(algorithm._qv2_weak_coefficients[1], 0.0)
        self.assertLess(
            algorithm._qv2_weak_coefficients[1],
            algorithm._qv2_weak_coefficients[2],
        )

    def test_server_qrisk_boosts_only_stalled_weak_site(self):
        algorithm = make_qv2_weak()
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 1.0
        algorithm._qv2_audit_trust = 1.0
        algorithm._qv2_weak_coefficients = [0.0, 1.0, 0.0]

        weights = algorithm._aggregation_weights([40, 35, 25])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], 0.35)
        self.assertLessEqual(max(weights), algorithm.qv2_opt_max_client_weight)
        self.assertAlmostEqual(
            algorithm.last_qv2_opt_stats['qv2_weak_qrisk_weights'][0]
            / algorithm.last_qv2_opt_stats['qv2_weak_qrisk_weights'][2],
            40.0 / 25.0,
        )

    def test_active_weak_control_has_reliability_scaled_floor(self):
        algorithm = make_qv2_weak()
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 0.8
        algorithm._qv2_audit_trust = 0.1
        algorithm._qv2_weak_coefficients = [0.0, 1.0, 0.0]

        self.assertAlmostEqual(algorithm._qv2_weak_control_strength(), 0.12)

    def test_control_floor_is_disabled_without_weak_client(self):
        algorithm = make_qv2_weak()
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 0.8
        algorithm._qv2_audit_trust = 0.1
        algorithm._qv2_weak_coefficients = [0.0, 0.0, 0.0]

        self.assertLess(algorithm._qv2_weak_control_strength(), 0.12)

    def test_warmup_is_task_only_and_refreshes_reference(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]

        algorithm._update_audit_controller(
            stats([0.8, 0.4, 0.7]), audit_round=4
        )

        self.assertFalse(algorithm._qv2_audit_active)
        self.assertEqual(algorithm._qv2_audit_last_audit['action'], 'warmup')
        self.assertIsNotNone(algorithm._qv2_weak_reference)

    def test_rollback_records_failed_progress_and_resets_success(self):
        algorithm = make_qv2_weak()
        algorithm._qv2_weak_previous_site_means = [0.8, 0.6, 0.7]
        algorithm._qv2_weak_success_streak = [2, 2, 2]

        algorithm._record_progress([0.7, 0.55, 0.65], accepted=False)

        self.assertEqual(algorithm._qv2_weak_success_streak, [0, 0, 0])
        self.assertTrue(all(
            value < 0.0 for value in algorithm._qv2_weak_improvement_rate
        ))
        self.assertEqual(
            algorithm._qv2_weak_previous_site_means, [0.8, 0.6, 0.7]
        )

    def test_weak_coefficient_scales_local_fairness_share(self):
        algorithm = make_qv2_weak()
        algorithm._qv2_opt_fairness_active = True
        algorithm._qv2_audit_active = True
        algorithm._qv2_audit_reliability = 1.0
        algorithm._qv2_audit_trust = 1.0
        algorithm._qv2_weak_coefficients = [0.5]
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1
        )]
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 2.0).pow(2), (value + 2.0).pow(2), epoch=5
        )

        self.assertAlmostEqual(
            algorithm.last_qv2_opt_stats['qv2_weak_effective_fairness_share'][0],
            0.375,
        )

    def test_ea_worsening_is_accepted_when_utility_does_not_degrade(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm._update_audit_controller(
            stats([0.7, 0.6, 0.65]), audit_round=4
        )

        algorithm._update_audit_controller(
            stats([0.82, 0.61, 0.72]), audit_round=5
        )

        self.assertFalse(algorithm._qv2_audit_last_audit['rolled_back'])
        self.assertEqual(algorithm._qv2_audit_last_audit['action'], 'accept')

    def test_utility_degradation_restores_paired_reference(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(2.0)
            algorithm.sub_model_list[0].weight.fill_(2.0)
        algorithm._update_audit_controller(
            stats([0.8, 0.7, 0.75]), audit_round=4
        )
        with torch.no_grad():
            algorithm.global_model.weight.fill_(9.0)
            algorithm.sub_model_list[0].weight.fill_(8.0)

        algorithm._update_audit_controller(
            stats([0.5, 0.4, 0.45]), audit_round=5
        )

        self.assertTrue(algorithm._qv2_audit_last_audit['rolled_back'])
        self.assertEqual(
            algorithm._qv2_audit_last_audit['action'], 'rollback_utility'
        )
        self.assertEqual(float(algorithm.global_model.weight.detach()), 2.0)
        self.assertEqual(float(algorithm.sub_model_list[0].weight.detach()), 2.0)
        self.assertTrue(all(
            value <= 0.0 for value in algorithm._qv2_weak_improvement_rate
        ))

    def test_inactive_failure_reactivates_control_without_shrinking_trust(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm._update_audit_controller(
            stats([0.8, 0.7, 0.75]), audit_round=4
        )
        initial_trust = algorithm._qv2_audit_trust
        algorithm._qv2_audit_active = False

        algorithm._update_audit_controller(
            stats([0.6, 0.4, 0.55]), audit_round=5
        )

        self.assertEqual(algorithm._qv2_audit_trust, initial_trust)
        self.assertTrue(algorithm._qv2_audit_active)
        self.assertTrue(any(
            value > 0.0 for value in algorithm._qv2_weak_coefficients
        ))

    def test_small_metric_declines_are_allowed_by_weighted_guard(self):
        algorithm = make_qv2_weak()
        reference = algorithm._audit_values(stats([0.80, 0.70, 0.75]))
        current = algorithm._audit_values(stats([0.795, 0.696, 0.75]))

        overall, worst = algorithm._utility_violations(current, reference)

        self.assertFalse(overall)
        self.assertFalse(worst)
        self.assertGreater(
            algorithm._weighted_rollback_score(current, reference), -1.0
        )

    def test_ea_only_deterioration_needs_two_audits(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm._update_audit_controller(
            stats([0.80, 0.70, 0.75]), audit_round=5
        )
        algorithm.qv2_weak_score_threshold = 0.5
        algorithm._update_audit_controller(
            stats([0.80, 0.70, 0.76]), audit_round=6
        )
        self.assertFalse(algorithm._qv2_audit_last_audit['rolled_back'])
        self.assertEqual(algorithm._qv2_weak_score_streak, 1)

    def test_three_rollbacks_enter_two_accepted_round_recovery(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm._update_audit_controller(
            stats([0.80, 0.70, 0.75]), audit_round=4
        )

        for audit_round in (5, 6, 7):
            algorithm._update_audit_controller(
                stats([0.50, 0.40, 0.45]), audit_round=audit_round
            )

        self.assertEqual(algorithm._qv2_weak_recovery_remaining, 2)
        self.assertEqual(algorithm._qv2_weak_max_rollback_streak, 3)
        self.assertFalse(
            algorithm.last_qv2_opt_stats['qv2_weak_weighted_rollback_enabled']
        )

        algorithm._update_audit_controller(
            stats([0.80, 0.70, 0.75]), audit_round=8
        )
        self.assertEqual(algorithm._qv2_weak_recovery_remaining, 1)
        self.assertEqual(algorithm._qv2_weak_score_streak, 0)

        algorithm._update_audit_controller(
            stats([0.80, 0.70, 0.75]), audit_round=9
        )
        self.assertEqual(algorithm._qv2_weak_recovery_remaining, 0)

    def test_logged_weighted_score_is_decision_score(self):
        algorithm = make_qv2_weak()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm._update_audit_controller(
            stats([0.80, 0.70, 0.75]), audit_round=5
        )
        algorithm._update_audit_controller(
            stats([0.81, 0.705, 0.76]), audit_round=6
        )

        self.assertIsNotNone(
            algorithm.last_qv2_opt_stats['qv2_weak_weighted_score']
        )
        self.assertNotEqual(
            algorithm.last_qv2_opt_stats['qv2_weak_weighted_score'], 0.0
        )

if __name__ == '__main__':
    unittest.main()


