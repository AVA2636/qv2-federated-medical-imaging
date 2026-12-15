import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = load_module(
    'run_spuv3_formal_1pct', ROOT / 'scripts/run_spuv3_formal_1pct.py'
)
SUMMARY = load_module(
    'summarize_spuv3_formal', ROOT / 'scripts/summarize_spuv3_formal.py'
)


class SPUV3FormalTests(unittest.TestCase):
    def floor_payload(self, checkpoint):
        return {
            'sample_ratio': 0.01,
            'sample_seed': 0,
            'backbone': RUNNER.MODEL_CONFIG['backbone'],
            'use_color_exchange': RUNNER.MODEL_CONFIG['use_color_exchange'],
            **RUNNER.AUDIT_CONFIG,
            'checkpoint': str(checkpoint),
            'spuv2_fixed_floor': 0.2,
        }

    def test_floor_loader_accepts_only_matching_audit_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'seed_0.json'
            checkpoint = Path(directory) / 'model_global-epoch=30'
            checkpoint.touch()
            valid = {checkpoint.resolve()}
            path.write_text(
                json.dumps(self.floor_payload(checkpoint)), encoding='utf-8'
            )
            self.assertEqual(RUNNER.load_floor(path, 0, valid), 0.2)

            payload = self.floor_payload(checkpoint)
            payload['audit_confidence'] = 0.8
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                RUNNER.load_floor(path, 0, valid)

            payload = self.floor_payload(Path(directory) / 'wrong-checkpoint')
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                RUNNER.load_floor(path, 0, valid)

            payload = self.floor_payload(checkpoint)
            payload['spuv2_fixed_floor'] = float('nan')
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaises(ValueError):
                RUNNER.load_floor(path, 0, valid)

    def test_v3_formal_config_is_explicitly_matched(self):
        args = {key: str(value) for key, value in RUNNER.V3_CONFIG.items()}
        self.assertTrue(RUNNER._matches_config(args, RUNNER.V3_CONFIG))
        args['spuv3_ea_target_gap'] = '0.06'
        self.assertFalse(RUNNER._matches_config(args, RUNNER.V3_CONFIG))
        args = {key: str(value) for key, value in RUNNER.V3_CONFIG.items()}
        args['spuv3_ea_point_signal'] = '0.5'
        self.assertFalse(RUNNER._matches_config(args, RUNNER.V3_CONFIG))

    def test_controller_requires_exact_round_sequence(self):
        rows = []
        for value in range(1, 31):
            rows.append({
                'audit_round': str(value),
                'train_ea': '0.1',
                'ea_lower': '0.08',
                'ea_upper': '0.12',
                'ea_ema': '0.1',
                'controller_residual': '0.04',
                'signal_source': 'inside_target_band',
                'ea_weight_previous': '1.0',
                'ea_weight': '1.08',
                'worst_site_dice_lcb': '0.2',
                'floor_residual': '0.0',
                'floor_dual': '0.0',
                'has_next_round': 'True' if value < 30 else 'False',
                'effective_weight_next_round': '0.5' if value < 30 else '',
            })
        self.assertTrue(RUNNER._controller_complete(rows, 30))
        rows[-1]['audit_round'] = '29'
        self.assertFalse(RUNNER._controller_complete(rows, 30))

    def test_controller_rejects_empty_or_unknown_signal_source(self):
        self.assertFalse(RUNNER._controller_complete([], 30))
        rows = []
        for value in range(1, 31):
            rows.append({
                'audit_round': str(value),
                'train_ea': '0.1', 'ea_lower': '0.08',
                'ea_upper': '0.12', 'ea_ema': '0.1',
                'controller_residual': '0.04',
                'signal_source': 'unexpected',
                'ea_weight_previous': '1.0', 'ea_weight': '1.08',
                'worst_site_dice_lcb': '0.2',
                'floor_residual': '0.0', 'floor_dual': '0.0',
                'has_next_round': 'True' if value < 30 else 'False',
                'effective_weight_next_round': '0.5' if value < 30 else '',
            })
        self.assertFalse(RUNNER._controller_complete(rows, 30))

    def test_paired_summary_reports_mean_and_confidence_interval(self):
        rows = []
        for seed in range(5):
            rows.append({
                'baseline_method': 'fedavg',
                'baseline_weight': '0',
                'seed': seed,
                'mean_dice_diff_v3_minus_baseline': 0.2,
                'worst_site_dice_diff_v3_minus_baseline': 0.3,
                'ea_diff_v3_minus_baseline': -0.1,
            })

        summary = SUMMARY.paired_summary_records(rows)

        self.assertEqual(len(summary), 1)
        self.assertAlmostEqual(summary[0]['mean_dice_diff_mean'], 0.2)
        self.assertAlmostEqual(summary[0]['mean_dice_diff_ci_low'], 0.2)
        self.assertAlmostEqual(summary[0]['mean_dice_diff_ci_high'], 0.2)


if __name__ == '__main__':
    unittest.main()
