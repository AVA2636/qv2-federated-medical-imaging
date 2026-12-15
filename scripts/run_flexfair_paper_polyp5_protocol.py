#!/usr/bin/env python3
"""Run the FlexFair paper-style protocol on the frozen 5% polyp datasets."""

import csv

import run_flexfair_paper_protocol as base


base.EXPERIMENT_ID = 'polyp5_flexfair_paper_protocol_20261120'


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
            'public_dataset': 'polyp',
            'method': job.method,
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(base.EPOCHS),
            'polyp_natural_small_protocol': '1',
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
            'deterministic_training': '1',
        }
        if base.PROTOCOL_ID is not None:
            expected['protocol_id'] = base.PROTOCOL_ID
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
        if (len(rows) != base.EPOCHS or any(len(row) < 3 for row in rows)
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
        '--public_dataset', 'polyp', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(base.EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--polyp_natural_small_protocol', '1',
        '--deterministic_training', '1',
        '--run_output_root', str(base.run_root(code_root, job)),
        '--experiment_id', base.EXPERIMENT_ID,
        '--penalty_weight', (
            str(job.value) if job.parameter == 'penalty_weight' else '0'
        ),
    ]
    if job.parameter not in ('none', 'penalty_weight'):
        result += [f'--{job.parameter}', str(job.value)]
    if base.PROTOCOL_ID is not None:
        result += ['--protocol_id', base.PROTOCOL_ID]
    return result


def paper_metrics(row):
    overall = float(row[0])
    sites = (float(row[1]), float(row[2]))
    return {
        'overall_dice': overall,
        'worst_site_dice': min(sites),
        'paper_ea': max(abs(value - overall) for value in sites),
        'site_dice': sites + (float('nan'),),
    }


base.find_run = find_run
base.command = command
base.paper_metrics = paper_metrics


if __name__ == '__main__':
    base.main()
