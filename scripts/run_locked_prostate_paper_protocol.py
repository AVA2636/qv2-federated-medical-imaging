#!/usr/bin/env python3
"""Locked FlexFair-paper-style comparison on six-site prostate MRI."""

import csv
import importlib.util
import json
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_prostate_paper_base',
    Path(__file__).with_name('run_flexfair_paper_protocol.py'),
)
protocol = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = protocol
_SPEC.loader.exec_module(protocol)

protocol.PROTOCOL_ID = 'flexfair-paper-v1-prostate-v1'
protocol.EXPERIMENT_ID = 'prostate_flexfair_paper_v1_all_methods_20261121'
protocol.PROSTATE_SITES = ('BIDMC', 'BMC', 'HK', 'I2CVB', 'RUNMC', 'UCL')
protocol.PROSTATE_TEST_COUNTS = (3, 6, 3, 4, 6, 3)
penalty_grid = tuple(float(value) for value in range(1, 11))
protocol.GRIDS = {
    'fedavg': ('none', (0.0,)),
    'flexfair': ('penalty_weight', penalty_grid),
    'afl': ('afl_eta', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'qffl': ('qffl_q', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'fedmgda': ('fedmgda_min_weight', (
        0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15,
    )),
    'fcfl': ('fcfl_beta', (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 16.0)),
    'fedheal': ('fedheal_alignment_floor', (
        0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
    )),
    'fedce': ('fedce_offset', (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedlwr': ('fedlwr_similarity_max', (
        0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 1.0,
    )),
    'ev1': ('penalty_weight', penalty_grid),
    'qv1': ('penalty_weight', penalty_grid),
    'qv2': ('penalty_weight', penalty_grid),
}


def find_run(code_root, job):
    matches = []
    root = protocol.run_root(code_root, job) / job.method
    for global_csv in root.rglob('model/global.csv') if root.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        args = protocol.read_args(args_path)
        expected = {
            'experiment_id': protocol.EXPERIMENT_ID,
            'protocol_id': protocol.PROTOCOL_ID,
            'public_dataset': 'prostate', 'method': job.method,
            'seed': str(job.seed), 'sample_seed': str(job.seed),
            'sample_ratio': '1.0', 'epoch': str(protocol.EPOCHS),
            'fairness_step': '8', 'fedavg_match_spuv2_budget': '1',
            'deterministic_training': '1',
        }
        if any(args.get(key) != value for key, value in expected.items()):
            continue
        if job.parameter != 'none':
            try:
                if abs(float(args.get(job.parameter, 'nan')) - job.value) > 1e-12:
                    continue
            except ValueError:
                continue
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (len(rows) != protocol.EPOCHS
                or any(len(row) < 8 for row in rows)
                or not (global_csv.parent / 'epoch_30_PREC.csv').is_file()):
            continue
        matches.append((global_csv.stat().st_mtime, global_csv, rows))
    return max(matches, default=None, key=lambda item: item[0])


def command(code_root, data_root, job, args):
    result = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'prostate', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(protocol.EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--deterministic_training', '1',
        '--run_output_root', str(protocol.run_root(code_root, job)),
        '--experiment_id', protocol.EXPERIMENT_ID,
        '--protocol_id', protocol.PROTOCOL_ID,
        '--penalty_weight', (
            str(job.value) if job.parameter == 'penalty_weight' else '0'
        ),
    ]
    if job.parameter not in ('none', 'penalty_weight'):
        result += [f'--{job.parameter}', str(job.value)]
    return result


def paper_metrics(row, counts=protocol.PROSTATE_TEST_COUNTS):
    sites = tuple(float(value) for value in row[1:7])
    overall = sum(value * count for value, count in zip(sites, counts)) / sum(counts)
    return {
        'overall_dice': overall,
        'worst_site_dice': min(sites),
        'paper_ea': max(abs(value - overall) for value in sites),
        'site_dice': sites,
    }


def records_for_run(job, source, rows):
    records = []
    for epoch, row in enumerate(rows, start=1):
        item = paper_metrics(row)
        record = {
            'method': job.method, 'parameter': job.parameter,
            'value': job.value, 'seed': job.seed, 'epoch': epoch,
            'overall_dice': item['overall_dice'],
            'worst_site_dice': item['worst_site_dice'],
            'paper_ea': item['paper_ea'], 'source': str(source),
        }
        record.update({
            f'{site}_dice': value for site, value in zip(
                protocol.PROSTATE_SITES, item['site_dice'])
        })
        records.append(record)
    return records


protocol.find_run = find_run
protocol.command = command
protocol.paper_metrics = paper_metrics
protocol.records_for_run = records_for_run


if __name__ == '__main__':
    protocol.main()
