#!/usr/bin/env python3
"""Protocol runner for the lesion-size-stratified natural-small polyp set."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'polyp_natural_small_5val_20261117'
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
    'fedlwr': ('fedlwr_similarity_max', (0.90, 0.95, 0.975, 0.99, 0.995)),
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


def tag(value):
    return f'{value:g}'.replace('.', 'p')


def root(code_root, job):
    base = code_root / 'output' / EXPERIMENT_ID / job.stage
    if job.stage == 'validation':
        return base / job.method / f'{job.parameter}_{tag(job.value)}'
    return base


def data_root(data_base, job):
    return data_base / f'seed_{job.seed}' / job.stage


def read_args(path):
    return dict(line.split(':', 1) for line in path.read_text(encoding='utf-8').splitlines()
                if ':' in line)


def metrics(row):
    cvc, kva = float(row[1]), float(row[2])
    return {'overall_dice': (cvc + kva) / 2.0,
            'worst_site_dice': min(cvc, kva), 'ea': abs(cvc - kva)}


def find_result(code_root, job):
    search = root(code_root, job) / job.method
    found = []
    for global_csv in search.rglob('model/global.csv') if search.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        expected = {
            'experiment_id': EXPERIMENT_ID, 'public_dataset': 'polyp',
            'method': job.method, 'seed': str(job.seed),
            'sample_seed': str(job.seed), 'sample_ratio': '1.0',
            'epoch': str(EPOCHS), 'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
            'polyp_natural_small_protocol': '1',
        }
        if any(values.get(k) != v for k, v in expected.items()):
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
        if len(rows) != EPOCHS or len(rows[-1]) < 3 or not precision.is_file():
            continue
        result = metrics(rows[-1])
        if all(0.0 <= value <= 1.0 for value in result.values()):
            found.append((global_csv.stat().st_mtime, result, global_csv))
    return max(found, default=None, key=lambda item: item[0])


def command(code_root, data_base, job, args):
    return [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root(data_base, job)) + '/',
        '--test_data_path', str(data_root(data_base, job)) + '/',
        '--public_dataset', 'polyp', '--method', job.method,
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--polyp_natural_small_protocol', '1',
        '--run_output_root', str(root(code_root, job)),
        '--experiment_id', EXPERIMENT_ID,
        '--penalty_weight', str(job.value if job.parameter == 'penalty_weight' else 0),
    ] + ([] if job.parameter in ('none', 'penalty_weight')
         else [f'--{job.parameter}', str(job.value)])


def execute(code_root, data_base, job, args, logs):
    if find_result(code_root, job):
        print('SKIP', job, flush=True)
        return
    label = f'{job.stage}_{job.method}_{job.parameter}_{tag(job.value)}_s{job.seed}'
    log = logs / f'{label}.log'
    for attempt in range(1, args.attempts + 1):
        print(f'START {label} attempt={attempt}', flush=True)
        with log.open('a', encoding='utf-8') as handle:
            handle.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            completed = subprocess.run(command(code_root, data_base, job, args),
                                       cwd=code_root / 'src', stdout=handle,
                                       stderr=subprocess.STDOUT)
        if completed.returncode == 0 and find_result(code_root, job):
            print(f'DONE {label}', flush=True)
            return
        print(f'RETRY {label} rc={completed.returncode}', flush=True)
    raise RuntimeError(f'failed: {label}')


def run_jobs(code_root, data_base, jobs, args, logs):
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, code_root, data_base, job, args, logs)
                   for job in jobs]
        for future in as_completed(futures):
            future.result()


def validation_summary(code_root, method, parameter, value):
    runs = [find_result(code_root, Job('validation', method, parameter, value, seed))[1]
            for seed in VALIDATION_SEEDS]
    return {key: statistics.fmean(run[key] for run in runs)
            for key in ('overall_dice', 'worst_site_dice', 'ea')}


def select(code_root, method, parameter, values):
    summaries = {value: validation_summary(code_root, method, parameter, value)
                 for value in values}
    best_overall = max(item['overall_dice'] for item in summaries.values())
    best_worst = max(item['worst_site_dice'] for item in summaries.values())
    eligible = [value for value, item in summaries.items()
                if item['overall_dice'] >= .95 * best_overall
                and item['worst_site_dice'] >= .95 * best_worst]
    chosen = min(eligible, key=lambda value: (summaries[value]['ea'],
                                               -summaries[value]['worst_site_dice'],
                                               -summaries[value]['overall_dice'], value))
    return chosen, summaries, {'overall_dice': .95 * best_overall,
                               'worst_site_dice': .95 * best_worst}


def main():
    global EXPERIMENT_ID
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-base', required=True)
    parser.add_argument('--experiment-id', default=EXPERIMENT_ID)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'validation', 'formal'), default='all')
    args = parser.parse_args()
    EXPERIMENT_ID = args.experiment_id
    if not EXPERIMENT_ID or any(char.isspace() for char in EXPERIMENT_ID):
        parser.error('--experiment-id must be non-empty and contain no whitespace')
    code_root = Path(__file__).resolve().parents[1]
    data_base = Path(args.data_base).resolve()
    logs = code_root / 'logs' / EXPERIMENT_ID
    logs.mkdir(parents=True, exist_ok=True)
    if args.stage in ('all', 'validation'):
        jobs = [Job('validation', method, parameter, value, seed)
                for method, (parameter, values) in GRIDS.items()
                for value in values for seed in VALIDATION_SEEDS]
        jobs += [Job('validation', 'fedavg', 'none', 0.0, seed)
                 for seed in VALIDATION_SEEDS]
        print(f'VALIDATION jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_base, jobs, args, logs)
    selections = {}
    selection_report = {}
    for method, (parameter, values) in GRIDS.items():
        chosen, summaries, floors = select(code_root, method, parameter, values)
        selections[method] = (parameter, chosen)
        selection_report[method] = {'parameter': parameter, 'selected': chosen,
                                    'performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
                                    'performance_floors': floors,
                                    'validation': {str(k): v for k, v in summaries.items()}}
        print(f'SELECT {method} {parameter}={chosen:g}', flush=True)
    report_root = code_root / 'output' / EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / 'selection.json').write_text(json.dumps(selection_report, indent=2), encoding='utf-8')
    if args.stage in ('all', 'formal'):
        jobs = []
        for method in METHODS:
            parameter, value = selections.get(method, ('none', 0.0))
            jobs += [Job('formal', method, parameter, value, seed) for seed in FORMAL_SEEDS]
        print(f'FORMAL jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_base, jobs, args, logs)
        report = {}
        for method in METHODS:
            parameter, value = selections.get(method, ('none', 0.0))
            runs = [find_result(code_root, Job('formal', method, parameter, value, seed))[1]
                    for seed in FORMAL_SEEDS]
            report[method] = {'parameter': parameter, 'value': value}
            for metric in ('overall_dice', 'worst_site_dice', 'ea'):
                values = [run[metric] for run in runs]
                report[method][metric + '_mean'] = statistics.fmean(values)
                report[method][metric + '_sd'] = statistics.stdev(values)
        (report_root / 'formal_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
