import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.EV3 import EV3TrainPublic


class _Dataset:
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


class _Loader:
    def __init__(self, size):
        self.dataset = _Dataset(size)


def make_ev3(sizes=(21, 20, 15)):
    algorithm = EV3TrainPublic.__new__(EV3TrainPublic)
    algorithm.loader_list = [_Loader(size) for size in sizes]
    algorithm.ev1_eps = 1e-8
    algorithm.fedlwr_epsilon = 1e-9
    algorithm.ev3_cka_strength = 0.5
    algorithm.ev3_cka_ema_decay = 0.8
    algorithm.ev3_cka_kappa = 20.0
    algorithm.ev3_cka_warmup = 3
    algorithm.ev3_cka_max_factor = 1.25
    algorithm.ev3_weak_floor_ratio = 1.0
    algorithm._ev1_aggregation_round = 4
    algorithm._ev1_fairness_active = True
    algorithm._ev2_weakest_site = 2
    algorithm._ev3_cka_weight_ema = {}
    algorithm.last_ev1_stats = {'ev2_weakest_changed': False}
    return algorithm


class EV3Tests(unittest.TestCase):
    def test_reliability_shrinks_cka_in_small_data(self):
        algorithm = make_ev3()
        strength, signal = algorithm._effective_cka_strength()
        n_eff = 3.0 / (1.0 / 21.0 + 1.0 / 20.0 + 1.0 / 15.0)
        expected = 0.5 * n_eff / (n_eff + 20.0)
        self.assertEqual(signal, 'active')
        self.assertAlmostEqual(strength, expected)

    def test_cka_is_off_during_warmup(self):
        algorithm = make_ev3()
        algorithm._ev1_aggregation_round = 3
        self.assertEqual(algorithm._effective_cka_strength(), (0.0, 'warmup'))

    def test_weak_site_change_resets_stale_cka(self):
        algorithm = make_ev3()
        algorithm._ev3_cka_weight_ema = {'layer': [0.2, 0.3, 0.5]}
        algorithm.last_ev1_stats['ev2_weakest_changed'] = True
        self.assertEqual(
            algorithm._effective_cka_strength(), (0.0, 'weak_site_changed')
        )
        self.assertEqual(algorithm._ev3_cka_weight_ema, {})

    def test_weak_site_layer_weight_never_drops_below_ev2(self):
        algorithm = make_ev3()
        base = [0.4, 0.35, 0.25]
        weights = algorithm._blend_layer_weights(
            base, [0.8, 0.19, 0.01], strength=1.0
        )
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreaterEqual(weights[2] + 1e-12, base[2])
        for value, base_value in zip(weights, base):
            self.assertLessEqual(
                value, min(1.0, 1.25 * base_value) + 1e-12
            )

    def test_two_client_polyp_weights_preserve_weak_site_floor(self):
        algorithm = make_ev3((22, 36))
        algorithm._ev2_weakest_site = 0
        strength, signal = algorithm._effective_cka_strength()
        expected_n_eff = 2.0 / (1.0 / 22.0 + 1.0 / 36.0)
        self.assertEqual(signal, 'active')
        self.assertAlmostEqual(
            strength, 0.5 * expected_n_eff / (expected_n_eff + 20.0)
        )
        weights = algorithm._blend_layer_weights(
            [0.45, 0.55], [0.05, 0.95], strength
        )
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertGreaterEqual(weights[0] + 1e-12, 0.45)

    def test_ema_smooths_layer_weights(self):
        algorithm = make_ev3()
        first = algorithm._update_cka_weight_ema(
            {'layer': [0.6, 0.3, 0.1]}
        )
        second = algorithm._update_cka_weight_ema(
            {'layer': [0.1, 0.3, 0.6]}
        )
        self.assertEqual(first['layer'], [0.6, 0.3, 0.1])
        self.assertAlmostEqual(second['layer'][0], 0.5)
        self.assertAlmostEqual(second['layer'][1], 0.3)
        self.assertAlmostEqual(second['layer'][2], 0.2)

    def test_public_entry_allows_registered_polyp_small_protocol(self):
        source = (SOURCE_ROOT / 'FedPublicTrain.py').read_text(encoding='utf-8')
        self.assertIn("args.method == 'ev3'", source)
        self.assertIn("valid_ev3_config", source)
        self.assertIn("args.public_dataset == 'polyp'", source)
        self.assertIn("args.polyp_natural_small_protocol", source)


if __name__ == '__main__':
    unittest.main()
