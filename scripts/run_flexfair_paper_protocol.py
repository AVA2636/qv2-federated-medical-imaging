#!/usr/bin/env python3
"""Run and summarize the FlexFair paper-style full-fundus protocol."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'fundus_flexfair_paper_protocol_20261120'
PROTOCOL_ID = None
EPOCHS = 30
SEEDS = (0, 1, 2, 3, 4)
TOP_K = 20
FUNDUS_TEST_COUNTS = (7, 20, 5)
GRIDS = {
    'fedavg': ('none', (0.0,)),
    'flexfair': ('penalty_weight', (2.0, 4.0, 6.0, 8.0, 10.0)),
    'afl': ('afl_eta', (0.5, 1.0, 2.0, 4.0, 8.0)),
    'qffl': ('qffl_q', (0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedmgda': ('fedmgda_min_weight', (0.0, 0.025, 0.05, 0.1, 0.15)),
    'fcfl': ('fcfl_beta', (0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedheal': ('fedheal_alignment_floor', (0.01, 0.025, 0.05, 0.1, 0.2)),
    'fedce': ('fedce_offset', (0.1, 0.25, 0.5, 1.0, 2.0)),
    'fedlwr': ('fedlwr_similarity_max', (0.90, 0.95, 0.975, 0.99, 0.995)),
    'ev1': ('penalty_weight', (2.0, 4.0, 6.0, 8.0, 10.0)),
    'qv1': ('penalty_weight', (2.0, 4.0, 6.0, 8.0, 10.0)),
}


@dataclass(frozen=True)
class Job:
    method: str
    parameter: str
    value: float
    seed: int


def value_tag(value):
    return f'{value:g}'.replace('.', 'p')


def run_root(code_root, job):
    return (
        code_root / 'output' / EXPERIMENT_ID / 'runs' / job.method
        / f'{job.parameter}_{value_tag(job.value)}' / f'seed_{job.seed}'
    )


def read_args(path):
    return dict(
        line.split(':', 1)
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def find_run(code_root, job):
    matches = []
    root = run_root(code_root, job) / job.method
    for global_csv in root.rglob('model/global.csv') if root.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        args = read_args(args_path)
        expected = {
            'experiment_id': EXPERIMENT_ID,
            'public_dataset': 'fundus',
            'method': job.method,
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(EPOCHS),
            'fundus_train_only': '0',
            'fundus_eval_split': 'test',
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
            'deterministic_training': '1',
        }
        if PROTOCOL_ID is not None:
            expected['protocol_id'] = PROTOCOL_ID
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
        if (len(rows) != EPOCHS or any(len(row) < 5 for row in rows)
                or not (global_csv.parent / f'epoch_{EPOCHS}_PREC.csv').is_file()):
            continue
        matches.append((global_csv.stat().st_mtime, global_csv, rows))
    return max(matches, default=None, key=lambda item: item[0])


def command(code_root, data_root, job, args):
    result = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'fundus', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--fundus_train_only', '0', '--fundus_eval_split', 'test',
        '--deterministic_training', '1',
        '--run_output_root', str(run_root(code_root, job)),
        '--experiment_id', EXPERIMENT_ID,
        '--penalty_weight', (
            str(job.value) if job.parameter == 'penalty_weight' else '0'
        ),
    ]
    if job.parameter not in ('none', 'penalty_weight'):
        result += [f'--{job.parameter}', str(job.value)]
    if PROTOCOL_ID is not None:
        result += ['--protocol_id', PROTOCOL_ID]
    return result


def execute(code_root, data_root, job, args, log_root):
    label = (
        f'{job.method}_{job.parameter}_{value_tag(job.value)}_s{job.seed}'
    )
    if find_run(code_root, job):
        print(f'SKIP {label}', flush=True)
        return
    log_path = log_root / f'{label}.log'
    for attempt in range(1, args.attempts + 1):
        print(f'START {label} attempt={attempt}', flush=True)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            completed = subprocess.run(
                command(code_root, data_root, job, args),
                cwd=code_root / 'src', stdout=log, stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and find_run(code_root, job):
            print(f'DONE {label}', flush=True)
            return
        print(f'RETRY {label} rc={completed.returncode}', flush=True)
    raise RuntimeError(f'failed: {label}')


def paper_metrics(row, counts=FUNDUS_TEST_COUNTS):
    sites = tuple(float(value) for value in row[1:4])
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
        records.append({
            'method': job.method, 'parameter': job.parameter,
            'value': job.value, 'seed': job.seed, 'epoch': epoch,
            'overall_dice': item['overall_dice'],
            'worst_site_dice': item['worst_site_dice'],
            'paper_ea': item['paper_ea'],
            'site_1_dice': item['site_dice'][0],
            'site_2_dice': item['site_dice'][1],
            'site_3_dice': item['site_dice'][2],
            'source': str(source),
        })
    return records


def top_k(records, count=TOP_K):
    if len(records) < count:
        raise ValueError(f'need at least {count} test checkpoints')
    return sorted(records, key=lambda item: (
        -item['overall_dice'], item['paper_ea'], item['value'], item['epoch'],
    ))[:count]


def metric_summary(records):
    result = {'selected_checkpoints': len(records)}
    for metric in ('overall_dice', 'worst_site_dice', 'paper_ea'):
        values = [row[metric] for row in records]
        result[f'{metric}_mean'] = statistics.fmean(values)
        result[f'{metric}_population_sd'] = (
            statistics.pstdev(values) if len(values) > 1 else 0.0
        )
    return result


def pareto_front(config_rows):
    front = []
    for candidate in config_rows:
        dominated = any(
            other['overall_dice_mean'] >= candidate['overall_dice_mean']
            and other['paper_ea_mean'] <= candidate['paper_ea_mean']
            and (
                other['overall_dice_mean'] > candidate['overall_dice_mean']
                or other['paper_ea_mean'] < candidate['paper_ea_mean']
            )
            for other in config_rows if other is not candidate
        )
        if not dominated:
            front.append(candidate)
    return front


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(code_root):
    selected, per_seed, per_config = [], [], []
    run_records = {}
    for method, (parameter, values) in GRIDS.items():
        for value in values:
            for seed in SEEDS:
                job = Job(method, parameter, value, seed)
                found = find_run(code_root, job)
                if not found:
                    raise RuntimeError(f'incomplete run: {job}')
                _, source, rows = found
                run_records[(method, value, seed)] = records_for_run(
                    job, source, rows
                )

        for seed in SEEDS:
            pooled = []
            for value in values:
                pooled.extend(run_records[(method, value, seed)])
            chosen = top_k(pooled)
            selected.extend(chosen)
            per_seed.append({
                'method': method, 'seed': seed,
                'candidate_checkpoints': len(pooled),
                **metric_summary(chosen),
            })

        for value in values:
            chosen = []
            for seed in SEEDS:
                chosen.extend(top_k(run_records[(method, value, seed)]))
            per_config.append({
                'method': method, 'parameter': parameter, 'value': value,
                'seeds': len(SEEDS), **metric_summary(chosen),
            })

    method_summary = []
    for method in GRIDS:
        rows = [row for row in selected if row['method'] == method]
        method_summary.append({
            'method': method, 'seeds': len(SEEDS),
            'top_k_per_seed': TOP_K, **metric_summary(rows),
        })

    pareto = []
    for method in GRIDS:
        rows = [row for row in per_config if row['method'] == method]
        pareto.extend(pareto_front(rows))

    report_root = code_root / 'output' / EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    write_csv(report_root / 'paper_top20_summary.csv', method_summary)
    write_csv(report_root / 'paper_top20_per_seed.csv', per_seed)
    write_csv(report_root / 'paper_top20_selected_rows.csv', selected)
    write_csv(report_root / 'paper_top20_per_config.csv', per_config)
    write_csv(report_root / 'paper_pareto_front.csv', pareto)
    payload = {
        'protocol': 'FlexFair paper-style',
        'protocol_id': PROTOCOL_ID,
        'experiment_id': EXPERIMENT_ID,
        'seeds': list(SEEDS), 'top_k_per_seed': TOP_K,
        'ea_definition': 'max_k abs(site_dice_k - weighted_overall_dice)',
        'selection': 'pool all registered configurations per method and seed; top 20 by test Overall Dice',
        'summary': method_summary, 'per_seed': per_seed,
        'per_config': per_config, 'pareto_front': pareto,
    }
    (report_root / 'paper_protocol_summary.json').write_text(
        json.dumps(payload, indent=2), encoding='utf-8'
    )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'run', 'summary'), default='all')
    args = parser.parse_args()
    if args.workers != 1:
        parser.error('paper protocol requires one process per GPU (--workers 1)')
    if args.attempts < 1:
        parser.error('--attempts must be positive')

    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / 'logs' / EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    if args.stage in ('all', 'run'):
        jobs = [
            Job(method, parameter, value, seed)
            for method, (parameter, values) in GRIDS.items()
            for value in values for seed in SEEDS
        ]
        print(f'PAPER_PROTOCOL jobs={len(jobs)} workers=1', flush=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            futures = [
                pool.submit(
                    execute, code_root, data_root, job, args, log_root
                ) for job in jobs
            ]
            for future in as_completed(futures):
                future.result()

    if args.stage in ('all', 'summary'):
        report = summarize(code_root)
        print(json.dumps(report['summary'], indent=2), flush=True)
        print('PAPER_PROTOCOL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
