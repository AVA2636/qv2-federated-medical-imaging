import tempfile
import unittest
from pathlib import Path

import torch


SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'src'
import sys
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Normal.Public.FedLWR import FedLWRTrainPublic


def make_algorithm():
    algorithm = FedLWRTrainPublic.__new__(FedLWRTrainPublic)
    algorithm.fedlwr_similarity_min = 1e-4
    algorithm.fedlwr_similarity_max = 0.99
    algorithm.fedlwr_epsilon = 1e-9
    algorithm._fedlwr_round = 0
    return algorithm


class TinyModel(torch.nn.Module):
    def __init__(self, first, second):
        super().__init__()
        self.first = torch.nn.Linear(1, 1, bias=False)
        self.second = torch.nn.Linear(1, 1, bias=False)
        self.first.weight.data.fill_(first)
        self.second.weight.data.fill_(second)

    def forward(self, value):
        return self.second(self.first(value))


class FedLWRTests(unittest.TestCase):
    def test_linear_cka_is_one_for_identical_representations(self):
        algorithm = make_algorithm()
        features = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
        self.assertAlmostEqual(algorithm._linear_cka(features, features), 1.0)

    def test_lower_similarity_gets_larger_layer_weight(self):
        algorithm = make_algorithm()
        algorithm.sub_model_list = [object(), object()]
        values = iter([
            {'first': 0.2, 'second': 0.8},
            {'first': 0.8, 'second': 0.2},
        ])
        algorithm._client_similarities = lambda _: next(values)

        similarities, weights = algorithm._layer_weights()

        self.assertEqual(similarities[0]['first'], 0.2)
        self.assertGreater(weights['first'][0], weights['first'][1])
        self.assertGreater(weights['second'][1], weights['second'][0])

    def test_layerwise_aggregation_uses_distinct_weights(self):
        algorithm = make_algorithm()
        algorithm.sub_model_list = [TinyModel(1.0, 10.0), TinyModel(3.0, 30.0)]
        algorithm.global_model = TinyModel(0.0, 0.0)
        algorithm._layer_weights = lambda: (
            [{'first': 0.2, 'second': 0.8},
             {'first': 0.8, 'second': 0.2}],
            {'first': [0.75, 0.25], 'second': [0.25, 0.75]},
        )
        with tempfile.TemporaryDirectory() as directory:
            algorithm._fedlwr_audit_path = Path(directory) / 'audit.csv'
            result = algorithm._aggregate_global({}, [1, 1], 2)

        self.assertAlmostEqual(float(result['first.weight']), 1.5)
        self.assertAlmostEqual(float(result['second.weight']), 25.0)

    def test_official_similarity_clipping_avoids_zero_denominator(self):
        algorithm = make_algorithm()
        algorithm.sub_model_list = [object(), object()]
        values = iter([{'first': 1.0}, {'first': 1.0}])
        algorithm._client_similarities = lambda _: next(values)

        _, weights = algorithm._layer_weights()

        self.assertAlmostEqual(weights['first'][0], 0.5)
        self.assertAlmostEqual(weights['first'][1], 0.5)


if __name__ == '__main__':
    unittest.main()
