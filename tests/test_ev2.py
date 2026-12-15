import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.EV1 import EV1TrainPublic
from FedMethods.Fairness.Weighted.Public.EV2 import EV2TrainPublic


def make_ev2():
    algorithm = EV2TrainPublic.__new__(EV2TrainPublic)
    algorithm.ev1_aggregation_beta = 0.25
    algorithm.ev1_aggregation_temperature = 0.05
    algorithm.ev1_max_client_weight = 0.5
    algorithm.ev1_eps = 1e-8
    algorithm.ev2_afl_eta = 2.0
    algorithm.ev2_afl_blend = 0.35
    algorithm.ev2_afl_relax = 0.25
    algorithm.ev2_min_weight_ratio = 0.5
    algorithm._ev1_risk_ema = [0.8, 0.2, 0.3]
    algorithm._ev1_fairness_active = True
    algorithm._ev2_afl_mixture = [21 / 56, 20 / 56, 15 / 56]
    algorithm._ev2_weakest_site = None
    algorithm.last_ev1_stats = {}
    return algorithm


class EV2Tests(unittest.TestCase):
    def test_afl_mixture_adds_persistent_weak_site_priority(self):
        algorithm = make_ev2()
        ev1 = EV1TrainPublic._aggregation_weights(
            algorithm, [21, 20, 15]
        )

        first = algorithm._aggregation_weights([21, 20, 15])
        second = algorithm._aggregation_weights([21, 20, 15])

        self.assertAlmostEqual(sum(first), 1.0)
        self.assertGreater(first[0], ev1[0])
        self.assertGreaterEqual(second[0], first[0])
        self.assertLessEqual(second[0], 0.5)
        self.assertTrue(algorithm.last_ev1_stats['ev2_afl_active'])

    def test_relative_floor_prevents_client_starvation(self):
        algorithm = make_ev2()
        weights = algorithm._aggregation_weights([21, 20, 15])
        fedavg = [21 / 56, 20 / 56, 15 / 56]

        for weight, base in zip(weights, fedavg):
            self.assertGreaterEqual(weight + 1e-12, 0.5 * base)

    def test_inactive_gate_relaxes_afl_state_without_blending_it(self):
        algorithm = make_ev2()
        algorithm._ev1_fairness_active = False
        algorithm._ev2_afl_mixture = [0.5, 0.25, 0.25]
        ev1 = EV1TrainPublic._aggregation_weights(
            algorithm, [21, 20, 15]
        )

        weights = algorithm._aggregation_weights([21, 20, 15])

        self.assertEqual(weights, ev1)
        self.assertLess(algorithm._ev2_afl_mixture[0], 0.5)
        self.assertFalse(algorithm.last_ev1_stats['ev2_afl_active'])

    def test_weak_site_change_discards_stale_afl_priority(self):
        algorithm = make_ev2()
        algorithm._ev2_weakest_site = 0
        algorithm._ev2_afl_mixture = [0.5, 0.3, 0.2]
        algorithm._ev1_risk_ema = [0.2, 0.8, 0.3]

        algorithm._aggregation_weights([21, 20, 15])

        self.assertTrue(algorithm.last_ev1_stats['ev2_weakest_changed'])
        self.assertEqual(algorithm._ev2_weakest_site, 1)
        self.assertGreater(
            algorithm._ev2_afl_mixture[1],
            algorithm._ev2_afl_mixture[0],
        )

    def test_public_entry_point_limits_ev2_to_fundus(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(
            encoding='utf-8'
        )

        self.assertIn("args.method == 'ev2'", source)
        self.assertIn("parser.error('EV2 requires fundus", source)


if __name__ == '__main__':
    unittest.main()
