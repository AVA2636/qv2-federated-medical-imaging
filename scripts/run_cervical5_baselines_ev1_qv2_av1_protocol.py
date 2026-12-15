#!/usr/bin/env python3
"""Run the locked full-method paper protocol on stratified cervical 5%."""

import csv

import run_flexfair_paper_protocol as base


base.PROTOCOL_ID = 'flexfair-paper-v1-cervical5-baselines-ev1-qv2-av1-v1'
base.EXPERIMENT_ID = (
    'cervical5_flexfair_paper_v1_baselines_ev1_qv2_av1_20261129'
)
penalty_grid = tuple(float(value) for value in range(1, 11))
base.GRIDS = {
    'fedavg': ('none', (0.0,)),
    'flexfair': ('penalty_weight', penalty_grid),
    'afl': ('afl_eta', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'qffl': ('qffl_q', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'fedmgda': (
        'fedmgda_min_weight',
        # Four clients require 4 * min_weight <= 1. Values above 0.25 are
        # mathematically infeasible and are not valid cervical candidates.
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
    'ev1': ('penalty_weight', penalty_grid),
    'qv2': ('penalty_weight', penalty_grid),
    'av1': ('penalty_weight', penalty_grid),
}


def data_root(data_base, job):
    return data_base / f'seed_{job.seed}' / 'formal'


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
            'public_dataset': 'cervical',
            'method': job.method,
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(base.EPOCHS),
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
            'deterministic_training': '1',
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
    dataset = data_root(data_base, job)
    result = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(dataset) + '/',
        '--test_data_path', str(dataset) + '/',
        '--public_dataset', 'cervical', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(base.EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--deterministic_training', '1',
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
    overall = float(row[0])
    sites = tuple(float(value) for value in row[1:5])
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
            'method': job.method,
            'parameter': job.parameter,
            'value': job.value,
            'seed': job.seed,
            'epoch': epoch,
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


if __name__ == '__main__':
    base.main()
