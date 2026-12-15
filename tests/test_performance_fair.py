import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Normal.Public.PerformanceFair import PerformanceFairTrainPublic


def make_algorithm(method):
    algorithm = PerformanceFairTrainPublic.__new__(PerformanceFairTrainPublic)
    algorithm.performance_fair_method = method
    algorithm.latest_client_losses = [0.25, 1.0]
    algorithm.global_model = torch.nn.Linear(1, 1, bias=False)
    algorithm.sub_model_list = [
        torch.nn.Linear(1, 1, bias=False),
        torch.nn.Linear(1, 1, bias=False),
    ]
    with torch.no_grad():
        algorithm.global_model.weight.fill_(0.0)
        algorithm.sub_model_list[0].weight.fill_(-1.0)
        algorithm.sub_model_list[1].weight.fill_(2.0)
    algorithm._afl_mixture = [0.5, 0.5]
    algorithm.afl_eta = 2.0
    algorithm.qffl_q = 2.0
    algorithm.fedmgda_min_weight = 0.1
    algorithm.fcfl_beta = 3.0
    algorithm.fedheal_alignment_floor = 0.05
    algorithm.fedce_offset = 0.5
    return algorithm


class PerformanceFairTests(unittest.TestCase):
    def test_all_adapters_produce_normalized_positive_weights(self):
        for method in ('afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal', 'fedce'):
            with self.subTest(method=method):
                weights = make_algorithm(method)._performance_fair_weights([3, 5])
                self.assertAlmostEqual(sum(weights), 1.0)
                self.assertTrue(all(weight > 0.0 for weight in weights))

    def test_fedmgda_and_fcfl_are_distinct(self):
        mgda = make_algorithm('fedmgda')._performance_fair_weights([3, 5])
        fcfl = make_algorithm('fcfl')._performance_fair_weights([3, 5])
        self.assertNotEqual(mgda, fcfl)

    def test_fedmgda_supports_three_clients(self):
        algorithm = make_algorithm('fedmgda')
        algorithm.global_model = torch.nn.Linear(3, 1, bias=False)
        algorithm.sub_model_list = [
            torch.nn.Linear(3, 1, bias=False) for _ in range(3)
        ]
        with torch.no_grad():
            algorithm.global_model.weight.zero_()
            algorithm.sub_model_list[0].weight.copy_(
                torch.tensor([[-1.0, 0.0, 0.0]])
            )
            algorithm.sub_model_list[1].weight.copy_(
                torch.tensor([[0.0, -2.0, 0.0]])
            )
            algorithm.sub_model_list[2].weight.copy_(
                torch.tensor([[0.0, 0.0, -4.0]])
            )
        weights = algorithm._fedmgda_weights()
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertTrue(all(weight >= 0.1 - 1e-9 for weight in weights))
        self.assertNotEqual(weights, [1 / 3] * 3)

    def test_exposed_parameters_change_adapter_weights(self):
        low_q = make_algorithm('qffl')
        low_q.qffl_q = 0.5
        high_q = make_algorithm('qffl')
        high_q.qffl_q = 4.0
        self.assertGreater(
            high_q._performance_fair_weights([3, 5])[1],
            low_q._performance_fair_weights([3, 5])[1],
        )

    def test_afl_mixture_moves_toward_worst_client(self):
        algorithm = make_algorithm('afl')
        first = algorithm._performance_fair_weights([3, 5])
        second = algorithm._performance_fair_weights([3, 5])
        self.assertGreater(first[1], first[0])
        self.assertGreater(second[1], first[1])

    def test_afl_step_size_changes_mixture(self):
        slow = make_algorithm('afl')
        slow.afl_eta = 0.5
        fast = make_algorithm('afl')
        fast.afl_eta = 8.0
        self.assertGreater(
            fast._performance_fair_weights([3, 5])[1],
            slow._performance_fair_weights([3, 5])[1],
        )

    def test_formal_adapter_uses_matched_budget_and_final_sync(self):
        algorithm = make_algorithm('afl')
        algorithm.args = type('Args', (), {
            'method': 'afl',
            'alg': 'performance_fair',
            'fedavg_match_spuv2_budget': 1,
        })()
        self.assertTrue(algorithm._uses_matched_local_budget())
        self.assertTrue(algorithm._requires_final_sync())


if __name__ == '__main__':
    unittest.main()
