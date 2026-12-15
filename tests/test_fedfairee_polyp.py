import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPT_ROOT = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPT_ROOT))

from evaluate_fedfairee_polyp_1pct import candidate_ranks, select_thresholds


class FedFaiREEPolypTests(unittest.TestCase):
    def test_candidate_ranks_are_unique_and_bounded(self):
        ranks = candidate_ranks(10, 100)
        self.assertEqual(ranks[0], 1)
        self.assertEqual(ranks[-1], 10)
        self.assertEqual(len(ranks), 10)

    def test_threshold_selection_is_deterministic(self):
        groups = [
            (np.linspace(0.4, 0.9, 50), np.linspace(0.1, 0.6, 70)),
            (np.linspace(0.3, 0.8, 60), np.linspace(0.05, 0.55, 80)),
        ]
        left = select_thresholds(groups, 0.2, 0.8, 200, 17, 7)
        right = select_thresholds(groups, 0.2, 0.8, 200, 17, 7)
        self.assertEqual(left, right)
        self.assertEqual(len(left['thresholds']), 2)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in left['thresholds']))


if __name__ == '__main__':
    unittest.main()
