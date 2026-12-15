import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.NV3 import NV3TrainPublic


def make_nv3():
    algorithm = NV3TrainPublic.__new__(NV3TrainPublic)
    algorithm.afl_eta = 2.0
    algorithm.nv3_ea_target = 0.05
    algorithm.nv3_ea_eta = 0.5
    algorithm.nv3_warmup_rounds = 0
    algorithm.nv3_max_client_weight = 0.7
    algorithm.nv3_min_weight_ratio = 0.3
    algorithm._nv3_round = 0
    algorithm._afl_mixture = [1 / 3] * 3
    algorithm.latest_client_losses = [0.3, 0.5, 0.4]
    algorithm.latest_client_scores = [0.8, 0.4, 0.7]
    return algorithm


class NV3Tests(unittest.TestCase):
    def test_weak_site_receives_more_weight_with_ea_correction(self):
        algorithm = make_nv3()
        with_ea = algorithm._performance_fair_weights([17, 16, 12])
        pure_afl = make_nv3()
        pure_afl.nv3_ea_eta = 0.0
        without_ea = pure_afl._performance_fair_weights([17, 16, 12])
        self.assertGreater(with_ea[1], without_ea[1])
        self.assertAlmostEqual(sum(with_ea), 1.0)
        self.assertTrue(all(value <= 0.7 for value in with_ea))

    def test_below_target_uses_only_afl_signal(self):
        algorithm = make_nv3()
        algorithm.latest_client_scores = [0.6, 0.59, 0.61]
        algorithm._performance_fair_weights([17, 16, 12])
        self.assertFalse(algorithm.last_nv3_stats['ea_correction_active'])

    def test_matches_local_budget_and_final_sync(self):
        algorithm = make_nv3()
        self.assertTrue(algorithm._uses_matched_local_budget())
        self.assertTrue(algorithm._requires_final_sync())


if __name__ == '__main__':
    unittest.main()
