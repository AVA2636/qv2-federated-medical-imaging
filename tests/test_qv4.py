import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.QV4 import QV4TrainPublic
from tests.test_qv3 import make_qv3


def make_qv4(site_count=3):
    algorithm = make_qv3(site_count)
    algorithm.__class__ = QV4TrainPublic
    algorithm.qv4_consistent_range_mix = 0.5
    algorithm.qv4_conflict_range_mix = 0.9
    algorithm.qv4_mix_ema_decay = 0.8
    algorithm._qv4_effective_range_mix = 0.5
    algorithm._qv4_mix_initialized = False
    return algorithm


class QV4Tests(unittest.TestCase):
    def test_strong_site_dominated_paper_ea_prioritizes_range(self):
        algorithm = make_qv4()
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 1},
            {'mean': 0.6, 'se': 0.01, 'count': 8},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])

        algorithm._update_weak_coefficients(current)

        self.assertNotEqual(current['gap_site'], current['worst_site'])
        self.assertEqual(algorithm.last_ev1_stats[
            'qv4_dominant_site_conflict'], 1.0)
        self.assertAlmostEqual(
            algorithm._qv4_effective_range_mix, 0.9
        )

    def test_weak_site_dominated_ea_uses_balanced_mix(self):
        algorithm = make_qv4()
        current = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 8},
            {'mean': 0.6, 'se': 0.01, 'count': 1},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])

        algorithm._update_weak_coefficients(current)

        self.assertEqual(current['gap_site'], current['worst_site'])
        self.assertLess(
            algorithm._qv4_effective_range_mix,
            algorithm.qv4_conflict_range_mix,
        )
        self.assertGreaterEqual(
            algorithm._qv4_effective_range_mix,
            algorithm.qv4_consistent_range_mix,
        )

    def test_mix_change_is_smoothed_after_initialization(self):
        algorithm = make_qv4()
        conflict = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 1},
            {'mean': 0.6, 'se': 0.01, 'count': 8},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])
        aligned = algorithm._audit_values([
            {'mean': 0.9, 'se': 0.01, 'count': 8},
            {'mean': 0.6, 'se': 0.01, 'count': 1},
            {'mean': 0.5, 'se': 0.01, 'count': 1},
        ])

        algorithm._update_weak_coefficients(conflict)
        previous = algorithm._qv4_effective_range_mix
        algorithm._update_weak_coefficients(aligned)

        self.assertLess(algorithm._qv4_effective_range_mix, previous)
        self.assertGreater(
            algorithm._qv4_effective_range_mix,
            algorithm.last_ev1_stats['qv4_target_range_mix'],
        )

    def test_rollback_uses_adaptive_mix(self):
        algorithm = make_qv4()
        algorithm._qv4_effective_range_mix = 0.9
        reference = algorithm._audit_values([
            {'mean': 0.70, 'se': 0.001, 'count': 10},
            {'mean': 0.65, 'se': 0.001, 'count': 10},
            {'mean': 0.68, 'se': 0.001, 'count': 10},
        ])
        current = algorithm._audit_values([
            {'mean': 0.80, 'se': 0.001, 'count': 10},
            {'mean': 0.55, 'se': 0.001, 'count': 10},
            {'mean': 0.68, 'se': 0.001, 'count': 10},
        ])

        self.assertLess(
            algorithm._weighted_rollback_score(current, reference), 0.0
        )

    def test_entry_point_registers_qv4(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method == 'qv4'", source)
        self.assertIn("args.alg = 'qv4'", source)


if __name__ == '__main__':
    unittest.main()
