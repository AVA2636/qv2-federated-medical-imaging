#!/usr/bin/env python3
"""Uniform validation selection and five-seed full-fundus comparison."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'uniform_fundus_full_remaining_v2_20261118'
EPOCHS = 30
VALIDATION_SEEDS = (0, 1, 2, 3, 4)
FORMAL_SEEDS = (0, 1, 2, 3, 4)
PERFORMANCE_FLOOR_RATIO = 0.95
GRIDS = {
    'flexfair': ('penalty_weight', (2.0, 4.0, 6.0, 8.0, 10.0)),
    'afl': ('afl_eta', (0.5, 1.0, 2.0, 4.0, 8.0)),
    'qffl': ('qffl_q', (0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedmgda': ('fedmgda_min_weight', (0.0, 0.025, 0.05, 0.1, 0.15)),
    'fcfl': ('fcfl_beta', (0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedheal': ('fedheal_alignment_floor', (0.01, 0.025, 0.05, 0.1, 0.2)),
    'fedce': ('fedce_offset', (0.1, 0.25, 0.5, 1.0, 2.0)),
    'fedlwr': ('fedlwr_similarity_max', (0.9, 0.95, 0.975, 0.99, 0.995)),
    'ev1': ('penalty_weight', (2.0, 4.0, 6.0, 8.0, 10.0)),
    'ev2': ('penalty_weight', (2.0, 4.0, 6.0, 8.0, 10.0)),
}
METHODS = ('fedavg',) + tuple(GRIDS)


@dataclass(frozen=True)
class Job:
    stage: str
    method: str
    parameter: str
    value: float
    seed: int


def value_tag(value):
    return f'{value:g}'.replace('.', 'p')


def output_root(code_root, job):
    base = code_root / 'output' / EXPERIMENT_ID / job.stage
    if job.stage == 'validation':
        return base / job.method / f'{job.parameter}_{value_tag(job.value)}'
    return base


def read_args(path):
    return dict(
        line.split(':', 1) for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def metrics(row):
    sites = [float(value) for value in row[1:4]]
    return {
        'overall_dice': float(row[0]),
        'worst_site_dice': min(sites),
        'ea': float(row[4]),
    }


def find_result(code_root, job):
    root = output_root(code_root, job) / job.method
    candidates = []
    for global_csv in root.rglob('model/global.csv') if root.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        expected = {
            'experiment_id': EXPERIMENT_ID,
            'public_dataset': 'fundus',
            'method': job.method,
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(EPOCHS),
            'fundus_train_only': '1' if job.stage == 'validation' else '0',
            'fundus_eval_split': 'val' if job.stage == 'validation' else 'test',
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
        }
        if any(values.get(key) != wanted for key, wanted in expected.items()):
            continue
        if job.parameter != 'none':
            try:
                if abs(float(values.get(job.parameter, 'nan')) - job.value) > 1e-12:
                    continue
            except ValueError:
                continue
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        precision = global_csv.parent / f'epoch_{EPOCHS}_PREC.csv'
        if len(rows) != EPOCHS or len(rows[-1]) < 5 or not precision.is_file():
            continue
        result = metrics(rows[-1])
        if all(0.0 <= value <= 1.0 for value in result.values()):
            candidates.append((global_csv.stat().st_mtime, result, global_csv))
    return max(candidates, default=None, key=lambda item: item[0])


def command(code_root, data_root, job, python, gpu):
    command = [
        python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'fundus', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--fundus_train_only', '1' if job.stage == 'validation' else '0',
        '--fundus_eval_split', 'val' if job.stage == 'validation' else 'test',
        '--run_output_root', str(output_root(code_root, job)),
        '--experiment_id', EXPERIMENT_ID,
        '--penalty_weight', (
            str(job.value) if job.parameter == 'penalty_weight' else '0'
        ),
    ]
    if job.parameter not in ('none', 'penalty_weight'):
        command += [f'--{job.parameter}', str(job.value)]
    return command


def execute(code_root, data_root, job, args, log_root):
    existing = find_result(code_root, job)
    label = f'{job.stage}_{job.method}_{job.parameter}_{value_tag(job.value)}_s{job.seed}'
    if existing:
        print(f'SKIP {label}', flush=True)
        return
    log_path = log_root / f'{label}.log'
    for attempt in range(1, args.attempts + 1):
        print(f'START {label} attempt={attempt}', flush=True)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            log.flush()
            completed = subprocess.run(
                command(code_root, data_root, job, args.python, args.gpu),
                cwd=code_root / 'src', stdout=log, stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and find_result(code_root, job):
            print(f'DONE {label}', flush=True)
            return
        print(f'RETRY {label} rc={completed.returncode}', flush=True)
    raise RuntimeError(f'failed after {args.attempts} attempts: {label}')


def run_jobs(code_root, data_root, jobs, args, log_root):
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(execute, code_root, data_root, job, args, log_root): job
            for job in jobs
        }
        for future in as_completed(futures):
            future.result()


def validation_summary(code_root, method, parameter, value):
    runs = []
    for seed in VALIDATION_SEEDS:
        found = find_result(
            code_root, Job('validation', method, parameter, value, seed)
        )
        if not found:
            raise RuntimeError(f'incomplete validation: {method} {value} seed {seed}')
        runs.append(found[1])
    return {
        key: statistics.fmean(run[key] for run in runs)
        for key in ('overall_dice', 'worst_site_dice', 'ea')
    }


def select_config(code_root, method, parameter, candidates):
    summaries = {
        value: validation_summary(code_root, method, parameter, value)
        for value in candidates
    }
    best_overall = max(item['overall_dice'] for item in summaries.values())
    best_worst = max(item['worst_site_dice'] for item in summaries.values())
    eligible = [
        value for value, item in summaries.items()
        if item['overall_dice'] >= 0.95 * best_overall
        and item['worst_site_dice'] >= 0.95 * best_worst
    ]
    if not eligible:
        raise RuntimeError(f'no eligible validation configuration for {method}')
    selected = min(
        eligible,
        key=lambda value: (
            summaries[value]['ea'],
            -summaries[value]['worst_site_dice'],
            -summaries[value]['overall_dice'],
            value,
        ),
    )
    return selected, summaries, {
        'overall_dice': 0.95 * best_overall,
        'worst_site_dice': 0.95 * best_worst,
    }


def formal_summary(code_root, selections):
    report = {}
    for method in METHODS:
        parameter, value = selections.get(method, ('none', 0.0))
        runs = []
        for seed in FORMAL_SEEDS:
            found = find_result(
                code_root, Job('formal', method, parameter, value, seed)
            )
            if not found:
                raise RuntimeError(f'incomplete formal run: {method} seed {seed}')
            runs.append(found[1])
        report[method] = {'parameter': parameter, 'value': value}
        for metric_name in ('overall_dice', 'worst_site_dice', 'ea'):
            values = [run[metric_name] for run in runs]
            report[method][f'{metric_name}_mean'] = statistics.fmean(values)
            report[method][f'{metric_name}_sd'] = statistics.stdev(values)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'validation', 'formal'), default='all')
    args = parser.parse_args()
    if args.workers < 1 or args.attempts < 1:
        parser.error('workers and attempts must be positive')
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / 'logs' / EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)

    if args.stage in ('all', 'validation'):
        jobs = [
            Job('validation', method, parameter, value, seed)
            for method, (parameter, candidates) in GRIDS.items()
            for value in candidates for seed in VALIDATION_SEEDS
        ]
        print(f'VALIDATION jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_root, jobs, args, log_root)

    selection_report = {}
    selections = {}
    for method, (parameter, candidates) in GRIDS.items():
        selected, summaries, floors = select_config(
            code_root, method, parameter, candidates
        )
        selections[method] = (parameter, selected)
        selection_report[method] = {
            'parameter': parameter, 'selected': selected,
            'performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
            'performance_floors': floors,
            'validation': {str(key): value for key, value in summaries.items()},
        }
        print(f'SELECT {method} {parameter}={selected:g}', flush=True)
    report_root = code_root / 'output' / EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / 'selection.json').write_text(
        json.dumps(selection_report, indent=2), encoding='utf-8'
    )

    if args.stage in ('all', 'formal'):
        jobs = []
        for method in METHODS:
            parameter, value = selections.get(method, ('none', 0.0))
            jobs.extend(
                Job('formal', method, parameter, value, seed)
                for seed in FORMAL_SEEDS
            )
        print(f'FORMAL jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_root, jobs, args, log_root)
        report = formal_summary(code_root, selections)
        (report_root / 'formal_summary.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
        print('FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
