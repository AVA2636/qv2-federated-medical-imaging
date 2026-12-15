#!/usr/bin/env python3
"""Run the protocol-v4 same-seed reproducibility admission gate."""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'uniform_fundus_full_protocol_v4r1_20261120'
THRESHOLD = 0.0001
CONFIGS = (
    ('qffl', 'qffl_q', 2.0),
    ('fcfl', 'fcfl_beta', 1.0),
    ('qv1', 'penalty_weight', 10.0),
)


def read_metrics(global_csv):
    with global_csv.open(newline='', encoding='utf-8') as handle:
        rows = [row for row in csv.reader(handle) if row]
    row = rows[-1]
    sites = [float(value) for value in row[1:4]]
    return {
        'overall_dice': float(row[0]),
        'worst_site_dice': min(sites),
        'ea': float(row[4]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    report_root = code_root / 'output' / EXPERIMENT_ID
    gate_root = report_root / 'determinism_gate_runs'
    gate_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    report = {'threshold': THRESHOLD, 'configs': {}, 'passed': True}

    for method, parameter, value in CONFIGS:
        repetitions = []
        for repetition in (1, 2):
            run_id = f'{EXPERIMENT_ID}_gate_{method}_r{repetition}'
            output = gate_root / method / f'repetition_{repetition}'
            command = [
                args.python, str(code_root / 'src/FedPublicTrain.py'),
                '--datapath', str(Path(args.data_root).resolve()) + '/',
                '--test_data_path', str(Path(args.data_root).resolve()) + '/',
                '--public_dataset', 'fundus', '--method', method,
                '--sample_ratio', '1', '--sample_seed', '0', '--seed', '0',
                '--epoch', '30', '--num_workers', '0', '--start_test_epoch', '100',
                '--target_GPU', args.gpu, '--fairness_step', '8',
                '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
                '--fundus_train_only', '1', '--fundus_eval_split', 'val',
                '--deterministic_training', '1',
                '--run_output_root', str(output), '--experiment_id', run_id,
                '--penalty_weight', str(value if parameter == 'penalty_weight' else 0),
            ]
            if parameter != 'penalty_weight':
                command += [f'--{parameter}', str(value)]
            subprocess.run(
                command, cwd=code_root / 'src', env=env, check=True,
            )
            files = list(output.rglob('model/global.csv'))
            if len(files) != 1:
                raise RuntimeError(f'expected one result for {run_id}, found {len(files)}')
            repetitions.append(read_metrics(files[0]))

        deltas = {
            metric: abs(repetitions[0][metric] - repetitions[1][metric])
            for metric in ('overall_dice', 'worst_site_dice', 'ea')
        }
        passed = all(delta <= THRESHOLD for delta in deltas.values())
        report['configs'][method] = {
            'parameter': parameter, 'value': value,
            'repetitions': repetitions, 'absolute_deltas': deltas,
            'passed': passed,
        }
        report['passed'] = report['passed'] and passed

    (report_root / 'determinism_gate.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8'
    )
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
