import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.EV12 import EV12TrainPublic
from tests.test_ev11 import make_ev11


def make_ev12():
    algorithm = make_ev11()
    algorithm.__class__ = EV12TrainPublic
    algorithm.ev12_weak_power = 2.0
    algorithm.ev12_max_strong_restraint = 0.5
    algorithm.ev12_ea_scale = 0.05
    algorithm.ev12_ea_acceptance_slack = 0.005
    algorithm.ev12_warmup_rounds = 5
    algorithm._ev12_weakness = [0.0, 0.0, 0.0]
    algorithm._ev12_highness = [0.0, 0.0, 0.0]
    algorithm._ev12_reference = None
    algorithm._ev12_reference_state = None
    algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
    algorithm.sub_model_list = [
        torch.nn.Linear(1, 1, bias=False) for _ in range(3)
    ]
    return algorithm


def stats(values, se=0.005):
    return [
        {'mean': value, 'se': se, 'count': 20} for value in values
    ]


class EV12Tests(unittest.TestCase):
    def test_weakest_site_gets_primary_coefficient(self):
        algorithm = make_ev12()

        algorithm._update_audit_controller(
            stats([0.8, 0.4, 0.7]), audit_round=5
        )

        self.assertEqual(algorithm._ev12_weakness[0], 0.0)
        self.assertEqual(algorithm._ev12_weakness[1], 1.0)
        self.assertGreater(algorithm._ev12_weakness[2], 0.0)
        self.assertLess(algorithm._ev12_weakness[2], 1.0)

    def test_aggregation_focuses_weakest_site(self):
        algorithm = make_ev12()
        algorithm._ev11_audit_risk_ema = [0.2, 0.8, 0.3]
        algorithm._ev11_audit_active = True
        algorithm._ev11_reliability = 1.0
        algorithm._ev11_trust = 1.0
        algorithm._ev12_reference = {'credible_ea': 0.2}
        algorithm._ev12_weakness = [0.0, 1.0, 0.1]

        weights = algorithm._aggregation_weights([40, 35, 25])

        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreater(weights[1], 0.35)
        self.assertLess(weights[0], 0.40)
        self.assertLessEqual(max(weights), algorithm.ev1_max_client_weight)

    def test_strong_client_keeps_positive_but_smaller_task_step(self):
        algorithm = make_ev12()
        algorithm._ev1_fairness_active = True
        algorithm._ev11_audit_active = True
        algorithm._ev11_reliability = 1.0
        algorithm._ev11_trust = 1.0
        algorithm._ev12_reference = {'credible_ea': 0.2}
        algorithm._ev12_highness = [1.0]
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        algorithm.optimizer_list = [torch.optim.SGD(
            algorithm.sub_model_list[0].parameters(), lr=0.1
        )]
        with torch.no_grad():
            algorithm.sub_model_list[0].weight.fill_(1.0)
        value = algorithm.sub_model_list[0].weight.squeeze()

        algorithm._fairness_optimizer_step(
            0, (value - 2.0).pow(2), value * 0.0, epoch=3
        )

        updated = float(algorithm.sub_model_list[0].weight.detach())
        self.assertGreater(updated, 1.0)
        self.assertLess(updated, 1.2)
        self.assertGreater(
            algorithm.last_ev1_stats['ev12_strong_restraint'][0], 0.0
        )

    def test_paired_reference_restores_its_own_model(self):
        algorithm = make_ev12()
        algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
        algorithm.sub_model_list = [torch.nn.Linear(1, 1, bias=False)]
        with torch.no_grad():
            algorithm.global_model.weight.fill_(2.0)
        algorithm._update_audit_controller(
            stats([0.8, 0.7, 0.75]), audit_round=5
        )
        with torch.no_grad():
            algorithm.global_model.weight.fill_(9.0)
            algorithm.sub_model_list[0].weight.fill_(8.0)

        algorithm._update_audit_controller(
            stats([0.5, 0.4, 0.45]), audit_round=6
        )

        self.assertTrue(algorithm._ev11_last_audit['rolled_back'])
        self.assertEqual(float(algorithm.global_model.weight.detach()), 2.0)
        self.assertEqual(
            float(algorithm.sub_model_list[0].weight.detach()), 2.0
        )

    def test_ea_worsening_is_accepted_when_utility_improves(self):
        algorithm = make_ev12()
        algorithm._update_audit_controller(
            stats([0.7, 0.6, 0.65]), audit_round=5
        )

        algorithm._update_audit_controller(
            stats([0.9, 0.7, 0.8]), audit_round=6
        )

        self.assertFalse(algorithm._ev11_last_audit['rolled_back'])
        self.assertEqual(
            algorithm._ev11_last_audit['action'], 'accept_progress'
        )

    def test_warmup_never_activates_fairness_or_rolls_back(self):
        algorithm = make_ev12()
        algorithm._update_audit_controller(
            stats([0.70, 0.60, 0.65], se=0.0), audit_round=1
        )
        algorithm._update_audit_controller(
            stats([0.90, 0.60, 0.70], se=0.0), audit_round=2
        )

        self.assertFalse(algorithm._ev11_last_audit['rolled_back'])
        self.assertFalse(algorithm._ev11_audit_active)
        self.assertEqual(algorithm._ev11_last_audit['action'], 'warmup')

    def test_entry_point_registers_ev1_2(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method in ('ev1-2', 'ev12')", source)
        self.assertIn("args.alg = 'ev12'", source)

    def test_audit_source_does_not_use_formal_test_feedback(self):
        source = (
            SOURCE_ROOT / 'FedMethods/Fairness/Weighted/Public/EV12.py'
        ).read_text(encoding='utf-8')
        self.assertNotIn('RunFedTest', source)


if __name__ == '__main__':
    unittest.main()
