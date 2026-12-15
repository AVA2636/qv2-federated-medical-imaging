#!/usr/bin/env python3
"""Joint-parameter EV3 protocol for the stratified 5% polyp dataset."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'polyp_stratified_5pct_ev3_joint25_20261118'
EPOCHS = 30
SEEDS = (0, 1, 2, 3, 4)
PERFORMANCE_FLOOR_RATIO = 0.98
PENALTIES = (2.0, 4.0, 6.0, 8.0, 10.0)
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Job:
    stage: str
    penalty: float
    strength: float
    seed: int


def tag(value):
    return f'{value:g}'.replace('.', 'p')


def output_root(code_root, job):
    base = code_root / 'output' / EXPERIMENT_ID / job.stage
    if job.stage == 'validation':
        return base / f'penalty_{tag(job.penalty)}_cka_{tag(job.strength)}'
    return base


def data_root(data_base, job):
    return data_base / f'seed_{job.seed}' / job.stage


def read_args(path):
    return dict(line.split(':', 1) for line in path.read_text(
        encoding='utf-8').splitlines() if ':' in line)


def metrics(row):
    cvc, kva = float(row[1]), float(row[2])
    return {
        'overall_dice': (cvc + kva) / 2.0,
        'worst_site_dice': min(cvc, kva),
        'ea': abs(cvc - kva),
    }


def find_result(code_root, job):
    search = output_root(code_root, job) / 'ev3'
    found = []
    for global_csv in search.rglob('model/global.csv') if search.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        expected = {
            'experiment_id': EXPERIMENT_ID,
            'public_dataset': 'polyp',
            'method': 'ev3',
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(EPOCHS),
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
            'polyp_natural_small_protocol': '1',
        }
        if any(values.get(key) != wanted for key, wanted in expected.items()):
            continue
        try:
            if abs(float(values.get('penalty_weight', 'nan')) - job.penalty) > 1e-12:
                continue
            if abs(float(values.get('ev3_cka_strength', 'nan')) - job.strength) > 1e-12:
                continue
        except ValueError:
            continue
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        precision = global_csv.parent / f'epoch_{EPOCHS}_PREC.csv'
        audit = global_csv.parent.parent / 'ev3_cka_audit.csv'
        if (len(rows) != EPOCHS or len(rows[-1]) < 3
                or not precision.is_file() or not audit.is_file()):
            continue
        result = metrics(rows[-1])
        if all(0.0 <= value <= 1.0 for value in result.values()):
            found.append((global_csv.stat().st_mtime, result, global_csv))
    return max(found, default=None, key=lambda item: item[0])


def command(code_root, data_base, job, args):
    data = data_root(data_base, job)
    return [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data) + '/', '--test_data_path', str(data) + '/',
        '--public_dataset', 'polyp', '--method', 'ev3',
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(EPOCHS),
        '--num_workers', '0', '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1', '--fairness_amp', '0',
        '--polyp_natural_small_protocol', '1',
        '--run_output_root', str(output_root(code_root, job)),
        '--experiment_id', EXPERIMENT_ID,
        '--penalty_weight', str(job.penalty),
        '--ev3_cka_strength', str(job.strength),
    ]


def execute(code_root, data_base, job, args, logs):
    if find_result(code_root, job):
        print(f'SKIP {job}', flush=True)
        return
    label = (f'{job.stage}_ev3_penalty_{tag(job.penalty)}_'
             f'cka_{tag(job.strength)}_s{job.seed}')
    log_path = logs / f'{label}.log'
    for attempt in range(1, args.attempts + 1):
        print(f'START {label} attempt={attempt}', flush=True)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            completed = subprocess.run(
                command(code_root, data_base, job, args),
                cwd=code_root / 'src', stdout=log, stderr=subprocess.STDOUT,
            )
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


def summarize(code_root, penalty, strength, stage='validation'):
    runs = []
    for seed in SEEDS:
        found = find_result(code_root, Job(stage, penalty, strength, seed))
        if not found:
            raise RuntimeError(
                f'incomplete {stage}: penalty={penalty} strength={strength} seed={seed}'
            )
        runs.append(found[1])
    return {metric: statistics.fmean(run[metric] for run in runs)
            for metric in ('overall_dice', 'worst_site_dice', 'ea')}


def select_candidate(code_root):
    candidates = [(penalty, strength)
                  for penalty in PENALTIES for strength in STRENGTHS]
    summaries = {candidate: summarize(code_root, *candidate)
                 for candidate in candidates}
    best_overall = max(item['overall_dice'] for item in summaries.values())
    best_worst = max(item['worst_site_dice'] for item in summaries.values())
    floors = {'overall_dice': PERFORMANCE_FLOOR_RATIO * best_overall,
              'worst_site_dice': PERFORMANCE_FLOOR_RATIO * best_worst}
    eligible = [candidate for candidate, item in summaries.items()
                if item['overall_dice'] >= floors['overall_dice']
                and item['worst_site_dice'] >= floors['worst_site_dice']]
    selected = min(eligible, key=lambda candidate: (
        summaries[candidate]['ea'], -summaries[candidate]['worst_site_dice'],
        -summaries[candidate]['overall_dice'], candidate,
    ))
    return selected, summaries, floors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-base', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'validation', 'formal'), default='all')
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[1]
    data_base = Path(args.data_base).resolve()
    logs = code_root / 'logs' / EXPERIMENT_ID
    logs.mkdir(parents=True, exist_ok=True)

    if args.stage in ('all', 'validation'):
        jobs = [Job('validation', penalty, strength, seed)
                for penalty in PENALTIES for strength in STRENGTHS for seed in SEEDS]
        print(f'VALIDATION jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_base, jobs, args, logs)

    selected, summaries, floors = select_candidate(code_root)
    report_root = code_root / 'output' / EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    selection = {
        'method': 'ev3',
        'parameter': ['penalty_weight', 'ev3_cka_strength'],
        'selected': {'penalty_weight': selected[0],
                     'ev3_cka_strength': selected[1]},
        'performance_floors': floors,
        'validation': {f'penalty_{p:g}_cka_{s:g}': value
                       for (p, s), value in summaries.items()},
    }
    (report_root / 'selection.json').write_text(
        json.dumps(selection, indent=2), encoding='utf-8')
    print(f'SELECT penalty_weight={selected[0]:g} '
          f'ev3_cka_strength={selected[1]:g}', flush=True)

    if args.stage in ('all', 'formal'):
        jobs = [Job('formal', selected[0], selected[1], seed) for seed in SEEDS]
        print(f'FORMAL jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_base, jobs, args, logs)
        runs = [find_result(code_root, job)[1] for job in jobs]
        summary = {'method': 'ev3', 'penalty_weight': selected[0],
                   'ev3_cka_strength': selected[1]}
        for metric in ('overall_dice', 'worst_site_dice', 'ea'):
            values = [run[metric] for run in runs]
            summary[metric + '_mean'] = statistics.fmean(values)
            summary[metric + '_sd'] = statistics.stdev(values)
            summary[metric + '_per_seed'] = values
        (report_root / 'formal_summary.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
        print('EV3_POLYP_5PCT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
