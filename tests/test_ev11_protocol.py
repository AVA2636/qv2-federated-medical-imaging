import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_ev11_protocol.py'
SPEC = importlib.util.spec_from_file_location('run_ev11_protocol', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class EV11ProtocolTests(unittest.TestCase):
    def test_validation_output_uses_method_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = MODULE.Job('fundus', 'validation', 2.0, 0)
            expected = (
                MODULE.output_root(root, job) / 'ev1-1'
            )

            self.assertEqual(expected.name, 'ev1-1')
            self.assertEqual(expected.parent.name, 'penalty_2')

    def test_candidate_grid_matches_registered_protocol(self):
        self.assertEqual(MODULE.WEIGHTS, (2.0, 4.0, 6.0, 8.0, 10.0))
        self.assertEqual(MODULE.SEEDS, (0, 1, 2, 3, 4))


if __name__ == '__main__':
    unittest.main()
