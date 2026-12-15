import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    path = CODE_ROOT / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SUMMARY = load_script('summarize_small_sample')
REPORT = load_script('report_spu_1pct')
RUNNER = load_script('run_small_sample')
FLEXFAIR_RUNNER = load_script('run_flexfair_formal_1pct')
HUANG_RUNNER = load_script('run_huang_fairness_formal_1pct')


class ResultEpochMappingTests(unittest.TestCase):
    @staticmethod
    def _write_csv(path, count):
        with path.open('w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output)
            for epoch in range(1, count + 1):
                writer.writerow([epoch / 100.0, epoch / 100.0, epoch / 100.0])

    def test_new_30_row_format_selects_last_row_as_epoch_30(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'global.csv'
            self._write_csv(path, 30)
            with path.open(encoding='utf-8') as handle:
                csv_rows = list(csv.reader(handle))

            rows = SUMMARY.load(path, 'spuflexfairv2', 0.01, 0, 2.0)
            final = REPORT.load_final(
                path,
                csv_rows,
                'spuflexfairv2', 0, 2.0,
            )

            self.assertEqual(rows[0]['epoch'], 1)
            self.assertEqual(rows[-1]['epoch'], 30)
            self.assertAlmostEqual(final['dice'], 0.30)

    def test_legacy_29_row_format_still_maps_rows_to_epochs_2_to_30(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'global.csv'
            self._write_csv(path, 29)
            with path.open(encoding='utf-8') as handle:
                csv_rows = list(csv.reader(handle))

            rows = SUMMARY.load(path, 'spuflexfair', 0.01, 0, 2.0)
            final = REPORT.load_final(
                path,
                csv_rows,
                'spuflexfair', 0, 2.0,
            )

            self.assertEqual(rows[0]['epoch'], 2)
            self.assertEqual(rows[-1]['epoch'], 30)
            self.assertAlmostEqual(final['dice'], 0.29)

    def test_runner_does_not_reuse_legacy_fedavg_as_new_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'run' / 'model'
            model.mkdir(parents=True)
            self._write_csv(model / 'global.csv', 29)
            (model / 'epoch_30_PREC.csv').touch()

            self.assertFalse(RUNNER.complete(root, 'fedavg'))
            self.assertTrue(RUNNER.complete(root, 'spuflexfair'))

    def test_runner_requires_all_30_rows_for_new_format(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'run' / 'model'
            model.mkdir(parents=True)
            self._write_csv(model / 'global.csv', 29)
            (model / 'epoch_1_PREC.csv').touch()
            (model / 'epoch_30_PREC.csv').touch()

            self.assertFalse(RUNNER.complete(root, 'spuflexfairv2'))
            self._write_csv(model / 'global.csv', 30)
            self.assertTrue(RUNNER.complete(root, 'spuflexfairv2'))

    def test_report_rejects_new_format_partial_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / 'run' / 'model'
            model.mkdir(parents=True)
            self._write_csv(model / 'global.csv', 29)
            (model / 'epoch_1_PREC.csv').touch()
            (model / 'epoch_30_PREC.csv').touch()

            self.assertIsNone(REPORT.find_complete(root))

    def test_formal_flexfair_rejects_legacy_and_requires_experiment_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'run'
            model = run / 'model'
            model.mkdir(parents=True)
            (model / 'epoch_1_PREC.csv').touch()
            (model / 'epoch_30_PREC.csv').touch()
            (run / 'args.txt').write_text(
                'experiment_id:flexfair_comparison_20261108\n',
                encoding='utf-8',
            )

            self._write_csv(model / 'global.csv', 29)
            self.assertFalse(FLEXFAIR_RUNNER.complete(root))
            self._write_csv(model / 'global.csv', 30)
            self.assertTrue(FLEXFAIR_RUNNER.complete(root))

            (run / 'args.txt').write_text(
                'experiment_id:some_other_experiment\n',
                encoding='utf-8',
            )
            self.assertFalse(FLEXFAIR_RUNNER.complete(root))

    def test_huang_runner_requires_matched_complete_formal_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'run'
            model = run / 'model'
            model.mkdir(parents=True)
            self._write_csv(model / 'global.csv', 30)
            (model / 'epoch_1_PREC.csv').touch()
            (model / 'epoch_30_PREC.csv').touch()
            (run / 'args.txt').write_text(
                'experiment_id:huang_fairness_1pct_20261109\n'
                'method:afl\nseed:0\n'
                'fairness_step:8\n'
                'fedavg_match_spuv2_budget:1\n'
                'sample_ratio:0.01\n'
                'performance_fair_variant:task_adapted_huang2024\n',
                encoding='utf-8',
            )

            self.assertTrue(HUANG_RUNNER.complete(root, 'afl', 0))
            self.assertFalse(HUANG_RUNNER.complete(root, 'qffl', 0))
            self.assertFalse(HUANG_RUNNER.complete(root, 'afl', 1))

            (run / 'args.txt').write_text(
                'experiment_id:huang_fairness_1pct_20261109\n'
                'method:afl\nseed:0\n'
                'fairness_step:0\n'
                'fedavg_match_spuv2_budget:1\n'
                'sample_ratio:0.01\n'
                'performance_fair_variant:task_adapted_huang2024\n',
                encoding='utf-8',
            )
            self.assertFalse(HUANG_RUNNER.complete(root, 'afl', 0))


if __name__ == '__main__':
    unittest.main()
