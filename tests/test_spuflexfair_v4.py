import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV4 import (
    SPUFlexFairV4TrainPublic,
)


class _Dataset:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class _Loader:
    def __init__(self, size):
        self.dataset = _Dataset(size)


def make_v4():
    algorithm = SPUFlexFairV4TrainPublic.__new__(SPUFlexFairV4TrainPublic)
    algorithm.loader_list = [_Loader(6), _Loader(9)]
    algorithm.spuv4_cka_strength = 0.5
    algorithm.spuv4_cka_ema_decay = 0.8
    algorithm.spuv4_cka_kappa = 20.0
    algorithm.spuv4_cka_warmup = 3
    algorithm.spuv4_cka_max_factor = 1.25
    algorithm.fedlwr_epsilon = 1e-9
    algorithm.spu_eps = 1e-8
    algorithm._spu_aggregation_round = 4
    algorithm._spuv2_dual = 0.0
    algorithm.last_spu_stats = {'v2_global_violation': 0.0}
    algorithm._spuv4_cka_weight_ema = {}
    return algorithm


class SPUFlexFairV4Tests(unittest.TestCase):
    def test_cka_strength_is_shrunk_by_effective_sample_size(self):
        algorithm = make_v4()

        strength, signal = algorithm._effective_cka_strength()

        expected_n_eff = 2.0 / (1.0 / 6.0 + 1.0 / 9.0)
        expected = 0.5 * expected_n_eff / (expected_n_eff + 20.0)
        self.assertEqual(signal, 'active')
        self.assertAlmostEqual(strength, expected)

    def test_cka_is_disabled_during_warmup(self):
        algorithm = make_v4()
        algorithm._spu_aggregation_round = 3

        self.assertEqual(
            algorithm._effective_cka_strength(), (0.0, 'warmup')
        )

    def test_floor_violation_disables_cka_assistance(self):
        algorithm = make_v4()
        algorithm._spuv4_cka_weight_ema = {'layer': [0.8, 0.2]}
        algorithm.last_spu_stats['v2_global_violation'] = 0.01

        self.assertEqual(
            algorithm._effective_cka_strength(),
            (0.0, 'floor_safety_gate'),
        )
        self.assertEqual(algorithm._spuv4_cka_weight_ema, {})

    def test_positive_floor_dual_also_resets_cka_ema(self):
        algorithm = make_v4()
        algorithm._spuv2_dual = 0.2
        algorithm._spuv4_cka_weight_ema = {'layer': [0.8, 0.2]}

        self.assertEqual(
            algorithm._effective_cka_strength(),
            (0.0, 'floor_safety_gate'),
        )
        self.assertEqual(algorithm._spuv4_cka_weight_ema, {})

    def test_cka_weights_are_smoothed_across_rounds(self):
        algorithm = make_v4()
        first = algorithm._update_cka_weight_ema({'layer': [0.8, 0.2]})
        second = algorithm._update_cka_weight_ema({'layer': [0.2, 0.8]})

        self.assertEqual(first['layer'], [0.8, 0.2])
        self.assertAlmostEqual(second['layer'][0], 0.68)
        self.assertAlmostEqual(second['layer'][1], 0.32)

    def test_layer_correction_is_bounded_relative_to_v2(self):
        algorithm = make_v4()

        blended = algorithm._blend_layer_weights(
            [0.1, 0.9], [0.0, 1.0], strength=1.0
        )

        self.assertAlmostEqual(sum(blended), 1.0)
        self.assertGreaterEqual(blended[0], 0.1 / 1.25 - 1e-12)
        self.assertLessEqual(blended[0], 0.1 * 1.25 + 1e-12)
        self.assertGreaterEqual(blended[1], 0.9 / 1.25 - 1e-12)
        self.assertLessEqual(blended[1], 1.0 + 1e-12)

    def test_bounded_projection_preserves_bounds_and_probability_sum(self):
        algorithm = make_v4()

        projected = algorithm._project_with_bounds(
            [0.95, 0.04, 0.01],
            [0.2, 0.2, 0.2],
            [0.5, 0.5, 0.5],
        )

        self.assertAlmostEqual(sum(projected), 1.0)
        for weight in projected:
            self.assertGreaterEqual(weight, 0.2 - 1e-12)
            self.assertLessEqual(weight, 0.5 + 1e-12)


if __name__ == '__main__':
    unittest.main()
