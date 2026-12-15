#!/usr/bin/env python3
"""Locked FlexFair paper protocol for synthetic non-IID ISIC 2018 5%."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import run_flexfair_paper_protocol as base


base.PROTOCOL_ID = 'flexfair-paper-isic5-synthetic-v4-batch16-workers4'
base.EXPERIMENT_ID = 'isic5_flexfair_paper_qv2_b16w4_20261205'
base.FUNDUS_TEST_COUNTS = (250, 250, 250, 250)
penalty_grid = tuple(float(value) for value in range(1, 11))
base.GRIDS = {
    'fedavg': ('none', (0.0,)),
    'flexfair': ('penalty_weight', penalty_grid),
    'afl': ('afl_eta', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'qffl': ('qffl_q', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'fedmgda': (
        'fedmgda_min_weight',
        # With four clients, feasibility requires 4 * min_weight <= 1.
        (0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25),
    ),
    'fcfl': ('fcfl_beta', (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 16.0)),
    'fedheal': (
        'fedheal_alignment_floor',
        (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3),
    ),
    'fedce': ('fedce_offset', (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedlwr': (
        'fedlwr_similarity_max',
        (0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 1.0),
    ),
    'qv2': ('penalty_weight', penalty_grid),
}


def train_root(data_base, job):
    return data_base / f'seed_{job.seed}' / 'formal'


def test_root(data_base):
    return data_base / 'shared'


def find_run(code_root, job):
    matches = []
    root = base.run_root(code_root, job) / job.method
    for global_csv in root.rglob('model/global.csv') if root.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        args = base.read_args(args_path)
        expected = {
            'experiment_id': base.EXPERIMENT_ID,
            'protocol_id': base.PROTOCOL_ID,
            'public_dataset': 'isic',
            'method': job.method,
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(base.EPOCHS),
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
            'deterministic_training': '1',
            'isic_test_batch_size': '16',
            'isic_test_workers': '4',
        }
        if any(args.get(key) != wanted for key, wanted in expected.items()):
            continue
        if job.parameter != 'none':
            try:
                if abs(float(args.get(job.parameter, 'nan')) - job.value) > 1e-12:
                    continue
            except ValueError:
                continue
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (len(rows) != base.EPOCHS or any(len(row) < 5 for row in rows)
                or not (global_csv.parent / f'epoch_{base.EPOCHS}_PREC.csv').is_file()):
            continue
        matches.append((global_csv.stat().st_mtime, global_csv, rows))
    return max(matches, default=None, key=lambda item: item[0])


def command(code_root, data_base, job, args):
    result = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(train_root(data_base, job)) + '/',
        '--test_data_path', str(test_root(data_base)) + '/',
        '--public_dataset', 'isic', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(base.EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--deterministic_training', '1',
        '--isic_test_batch_size', '16',
        '--isic_test_workers', '4',
        '--run_output_root', str(base.run_root(code_root, job)),
        '--experiment_id', base.EXPERIMENT_ID,
        '--protocol_id', base.PROTOCOL_ID,
        '--penalty_weight', (
            str(job.value) if job.parameter == 'penalty_weight' else '0'
        ),
    ]
    if job.parameter not in ('none', 'penalty_weight'):
        result += [f'--{job.parameter}', str(job.value)]
    return result


def paper_metrics(row):
    sites = tuple(float(value) for value in row[1:5])
    overall = sum(sites) / len(sites)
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
        records.append({
            'method': job.method, 'parameter': job.parameter,
            'value': job.value, 'seed': job.seed, 'epoch': epoch,
            'overall_dice': item['overall_dice'],
            'worst_site_dice': item['worst_site_dice'],
            'paper_ea': item['paper_ea'],
            'site_1_dice': item['site_dice'][0],
            'site_2_dice': item['site_dice'][1],
            'site_3_dice': item['site_dice'][2],
            'site_4_dice': item['site_dice'][3],
            'source': str(source),
        })
    return records


base.find_run = find_run
base.command = command
base.paper_metrics = paper_metrics
base.records_for_run = records_for_run


def validate_data(data_root):
    manifest = json.loads((data_root / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('formal_training_ratio') != 0.05:
        raise ValueError('ISIC manifest is not the locked 5% dataset')
    if manifest.get('seeds') != list(base.SEEDS):
        raise ValueError('ISIC manifest seeds do not match the protocol')
    if manifest.get('official_counts', {}).get('test') != 1000:
        raise ValueError('ISIC fixed official test set is incomplete')
    expected = {'site_A': 32, 'site_B': 33, 'site_C': 33, 'site_D': 32}
    if manifest.get('formal_training_counts') != expected:
        raise ValueError('ISIC formal training counts do not match the protocol')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'run', 'summary'), default='all')
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error('--attempts must be positive')
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error('invalid shard index/count')
    if args.stage == 'summary' and args.shard_count != 1:
        parser.error('summary must run without sharding')

    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    validate_data(data_root)
    log_root = code_root / 'logs' / base.EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    jobs = [
        base.Job(method, parameter, value, seed)
        for method, (parameter, values) in base.GRIDS.items()
        for value in values for seed in base.SEEDS
    ]
    if args.stage in ('all', 'run'):
        shard_jobs = [
            job for index, job in enumerate(jobs)
            if index % args.shard_count == args.shard_index
        ]
        print(
            f'PAPER_PROTOCOL total_jobs={len(jobs)} shard_jobs={len(shard_jobs)} '
            f'shard={args.shard_index}/{args.shard_count} gpu={args.gpu}',
            flush=True,
        )
        for job in shard_jobs:
            base.execute(code_root, data_root, job, args, log_root)

    if args.stage in ('all', 'summary'):
        report = base.summarize(code_root)
        print(json.dumps(report['summary'], indent=2), flush=True)
        print('PAPER_PROTOCOL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
