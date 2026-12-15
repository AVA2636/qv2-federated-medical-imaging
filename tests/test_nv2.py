import sys
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.NV2 import NV2TrainPublic
from tests.test_nv import make_nv


def make_nv2():
    algorithm = NV2TrainPublic.__new__(NV2TrainPublic)
    algorithm.__dict__.update(make_nv().__dict__)
    algorithm.nv2_min_reliability = 0.5
    algorithm.nv2_ea_tolerance = 0.01
    algorithm.ev1_ea_target = 0.01
    algorithm.ev1_ea_hysteresis = 0.002
    algorithm.ev1_warmup = 0
    algorithm.ev1_temperature = 0.05
    algorithm.ev1_worst_weight = 1.0
    algorithm.ev1_ema_decay = 0.8
    algorithm._ev1_risk_ema = [None, None, None]
    algorithm._ev1_fairness_active = False
    return algorithm


class NV2Tests(unittest.TestCase):
    def test_audit_ea_matches_reported_pairwise_gap(self):
        algorithm = make_nv2()
        stats = [
            {'mean': 0.8, 'se': 0.01, 'fold_means': (0.8, 0.8)},
            {'mean': 0.5, 'se': 0.01, 'fold_means': (0.5, 0.5)},
            {'mean': 0.6, 'se': 0.01, 'fold_means': (0.6, 0.6)},
        ]
        audit = algorithm._audit_values(stats)
        self.assertAlmostEqual(audit['ea'], 0.3)
        self.assertLess(audit['weighted_ea'], audit['ea'])

    def test_client_fairness_requires_reliable_audit(self):
        algorithm = make_nv2()
        risks = torch.tensor([0.2, 0.8, 0.3], requires_grad=True)
        counts = torch.ones(3)
        algorithm._nv_reliability = 0.4
        _, gated = algorithm._fairness_penalty_gradient(risks, counts, True, 6)
        self.assertTrue(torch.equal(gated, torch.zeros_like(risks)))
        algorithm._nv_reliability = 0.8
        _, active = algorithm._fairness_penalty_gradient(risks, counts, True, 6)
        self.assertGreater(float(active[1]), 0.0)
        self.assertEqual(float(active[0]), 0.0)


if __name__ == '__main__':
    unittest.main()
