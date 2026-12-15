#!/usr/bin/env python3
"""Shared runner for the preliminary validation-selected protocol.

The qV2 wrapper imports this module in an isolated namespace so method settings
cannot leak between protocol modules during tests or orchestration.
"""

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

EPOCHS = 30
SEEDS = (0, 1, 2, 3, 4)
VALIDATION_SEEDS = SEEDS
FORMAL_SEEDS = SEEDS
SUPPLEMENTAL_VALIDATION_SEEDS = (10, 11, 12, 13, 14)
WEIGHTS = (2.0, 4.0, 6.0, 8.0, 10.0)
PERFORMANCE_FLOOR_RATIO = 0.98
STABILITY_SELECTION = False
DETERMINISTIC_TRAINING = False
DETERMINISM_GATE_PATH = None
PUBLIC_REFERENCE_SELECTION = None
DETERMINISM_GATE_PATHS = {}
PUBLIC_REFERENCE_SELECTIONS = {}
EXPERIMENT_IDS = {
    'fundus': 'ev11_fundus_full_protocol_v2_20261119',
    'polyp5': 'ev11_polyp_stratified_5pct_protocol_v2_20261119',
}
METHOD = 'ev1-1'
LABEL = 'ev11'


@dataclass(frozen=True)
class Job:
    dataset: str
    stage: str
    weight: float
    seed: int


def tag(value):
    return f'{value:g}'.replace('.', 'p')


def output_root(code_root, job):
    base = code_root / 'output' / EXPERIMENT_IDS[job.dataset] / job.stage
    return base / f'penalty_{tag(job.weight)}' if job.stage == 'validation' else base


def data_root(data_base, job):
    if job.dataset == 'fundus':
        return data_base
    return data_base / f'seed_{job.seed}' / job.stage


def read_args(path):
    return dict(
        line.split(':', 1)
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def metrics(row, dataset):
    site_count = 3 if dataset == 'fundus' else 2
    sites = [float(value) for value in row[1:1 + site_count]]
    return {
        'overall_dice': statistics.fmean(sites),
        'worst_site_dice': min(sites),
        'ea': max(sites) - min(sites),
        'site_dice': sites,
    }


def find_result(code_root, job):
    root = output_root(code_root, job) / METHOD
    found = []
    for global_csv in root.rglob('model/global.csv') if root.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        expected = {
            'experiment_id': EXPERIMENT_IDS[job.dataset],
            'public_dataset': 'fundus' if job.dataset == 'fundus' else 'polyp',
            'method': METHOD,
            'seed': str(job.seed),
            'sample_seed': str(job.seed),
            'sample_ratio': '1.0',
            'epoch': str(EPOCHS),
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
        }
        if job.dataset == 'fundus':
            expected.update({
                'fundus_train_only': '1' if job.stage == 'validation' else '0',
                'fundus_eval_split': 'val' if job.stage == 'validation' else 'test',
            })
        else:
            expected['polyp_natural_small_protocol'] = '1'
        if any(values.get(key) != wanted for key, wanted in expected.items()):
            continue
        try:
            if abs(float(values.get('penalty_weight', 'nan')) - job.weight) > 1e-12:
                continue
        except ValueError:
            continue
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        precision = global_csv.parent / f'epoch_{EPOCHS}_PREC.csv'
        if len(rows) != EPOCHS or not precision.is_file():
            continue
        result = metrics(rows[-1], job.dataset)
        if all(0.0 <= value <= 1.0 for value in result['site_dice']):
            found.append((global_csv.stat().st_mtime, result, global_csv))
    return max(found, default=None, key=lambda item: item[0])


def build_command(code_root, data_base, job, args):
    data = data_root(data_base, job)
    command = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data) + '/', '--test_data_path', str(data) + '/',
        '--public_dataset', 'fundus' if job.dataset == 'fundus' else 'polyp',
        '--method', METHOD, '--sample_ratio', '1',
        '--sample_seed', str(job.seed), '--seed', str(job.seed),
        '--epoch', str(EPOCHS), '--num_workers', '0',
        '--start_test_epoch', '100', '--target_GPU', args.gpu,
        '--fairness_step', '8', '--fedavg_match_spuv2_budget', '1',
        '--fairness_amp', '0', '--run_output_root', str(output_root(code_root, job)),
        '--experiment_id', EXPERIMENT_IDS[job.dataset],
        '--penalty_weight', str(job.weight),
    ]
    if job.dataset == 'fundus':
        command += [
            '--fundus_train_only', '1' if job.stage == 'validation' else '0',
            '--fundus_eval_split', 'val' if job.stage == 'validation' else 'test',
        ]
    else:
        command += ['--polyp_natural_small_protocol', '1']
    if DETERMINISTIC_TRAINING:
        command += ['--deterministic_training', '1']
    return command


def execute(code_root, data_base, job, args, logs):
    if find_result(code_root, job):
        print(f'SKIP {job}', flush=True)
        return
    label = f'{job.stage}_{LABEL}_penalty_{tag(job.weight)}_s{job.seed}'
    log_path = logs / f'{label}.log'
    for attempt in range(1, args.attempts + 1):
        print(f'START {label} attempt={attempt}', flush=True)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            environment = os.environ.copy()
            if DETERMINISTIC_TRAINING:
                environment['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
            completed = subprocess.run(
                build_command(code_root, data_base, job, args),
                cwd=code_root / 'src', stdout=log, stderr=subprocess.STDOUT,
                env=environment,
            )
        if completed.returncode == 0 and find_result(code_root, job):
            print(f'DONE {label}', flush=True)
            return
        print(f'RETRY {label} rc={completed.returncode}', flush=True)
    raise RuntimeError(f'failed: {label}')


def run_jobs(code_root, data_base, jobs, args, logs):
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(execute, code_root, data_base, job, args, logs)
            for job in jobs
        ]
        for future in as_completed(futures):
            future.result()


def summarize(code_root, dataset, weight, stage):
    runs = []
    seeds = VALIDATION_SEEDS if stage == 'validation' else FORMAL_SEEDS
    for seed in seeds:
        found = find_result(code_root, Job(dataset, stage, weight, seed))
        if not found:
            raise RuntimeError(
                f'incomplete {dataset} {stage}: weight={weight} seed={seed}'
            )
        runs.append(found[1])
    return {
        metric: statistics.fmean(run[metric] for run in runs)
        for metric in ('overall_dice', 'worst_site_dice', 'ea')
    }


def select_candidate(code_root, dataset, weights=None, seeds=None,
                     allow_unstable_fallback=False):
    if STABILITY_SELECTION:
        from protocol_v4_selection import select_stable
        weights = WEIGHTS if weights is None else tuple(weights)
        seeds = VALIDATION_SEEDS if seeds is None else tuple(seeds)
        values = {}
        for weight in weights:
            values[weight] = []
            for seed in seeds:
                found = find_result(
                    code_root, Job(dataset, 'validation', weight, seed)
                )
                if not found:
                    raise RuntimeError(
                        f'incomplete validation: {weight=} {seed=}'
                    )
                values[weight].append(found[1])
        public_runs = None
        reference_relative = PUBLIC_REFERENCE_SELECTIONS.get(
            dataset, PUBLIC_REFERENCE_SELECTION
        )
        if reference_relative is not None:
            reference_path = code_root / reference_relative
            reference = json.loads(reference_path.read_text(encoding='utf-8'))
            fedavg = reference['fedavg']['validation']['0.0']
            available = len(fedavg['overall_dice_per_seed'])
            if available < len(seeds):
                raise RuntimeError(
                    f'FedAvg public reference has {available} seeds but '
                    f'{len(seeds)} are required'
                )
            public_runs = [
                {
                    metric: fedavg[f'{metric}_per_seed'][index]
                    for metric in ('overall_dice', 'worst_site_dice', 'ea')
                }
                for index in range(len(seeds))
            ]
        return select_stable(
            values, public_runs=public_runs,
            allow_unstable_fallback=allow_unstable_fallback,
        )
    summaries = {
        weight: summarize(code_root, dataset, weight, 'validation')
        for weight in WEIGHTS
    }
    best_overall = max(item['overall_dice'] for item in summaries.values())
    best_worst = max(item['worst_site_dice'] for item in summaries.values())
    floors = {
        'overall_dice': PERFORMANCE_FLOOR_RATIO * best_overall,
        'worst_site_dice': PERFORMANCE_FLOOR_RATIO * best_worst,
    }
    eligible = [
        weight for weight, item in summaries.items()
        if item['overall_dice'] >= floors['overall_dice']
        and item['worst_site_dice'] >= floors['worst_site_dice']
    ]
    selected = min(eligible, key=lambda weight: (
        summaries[weight]['ea'],
        -summaries[weight]['worst_site_dice'],
        -summaries[weight]['overall_dice'],
        weight,
    ))
    return selected, summaries, floors


def run_protocol(code_root, data_base, dataset, args):
    report_root = code_root / 'output' / EXPERIMENT_IDS[dataset]
    logs = code_root / 'logs' / EXPERIMENT_IDS[dataset]
    logs.mkdir(parents=True, exist_ok=True)
    if args.stage in ('all', 'validation'):
        jobs = [
            Job(dataset, 'validation', weight, seed)
            for weight in WEIGHTS for seed in VALIDATION_SEEDS
        ]
        print(f'{dataset} VALIDATION jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_base, jobs, args, logs)

    initial_audit = None
    supplemental_seeds = None
    if STABILITY_SELECTION:
        from protocol_v4_selection import SelectionUnstable
    else:
        class SelectionUnstable(Exception):
            pass
    try:
        selected, summaries, floors = select_candidate(code_root, dataset)
    except SelectionUnstable as error:
        selected, initial_summaries, initial_floors = select_candidate(
            code_root, dataset, allow_unstable_fallback=True
        )
        initial_audit = {
            'provisional_selected': selected,
            'validation': {str(weight): value
                           for weight, value in initial_summaries.items()},
            'selection_metadata': initial_floors,
        }
        supplemental_seeds = SUPPLEMENTAL_VALIDATION_SEEDS
        supplemental_jobs = [
            Job(dataset, 'validation', weight, seed)
            for weight in error.top_candidates
            for seed in supplemental_seeds
        ]
        print(
            f'{dataset} SUPPLEMENTAL_VALIDATION '
            f'candidates={list(error.top_candidates)} '
            f'jobs={len(supplemental_jobs)}', flush=True
        )
        run_jobs(code_root, data_base, supplemental_jobs, args, logs)
        combined_seeds = tuple(VALIDATION_SEEDS) + tuple(supplemental_seeds)
        selected, summaries, floors = select_candidate(
            code_root, dataset, weights=error.top_candidates,
            seeds=combined_seeds, allow_unstable_fallback=True,
        )
    report_root.mkdir(parents=True, exist_ok=True)
    selection = {
        'method': METHOD, 'dataset': dataset,
        'parameter': 'penalty_weight', 'candidates': list(WEIGHTS),
        'performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
        'selected': {'penalty_weight': selected},
        'performance_floors': floors,
        'validation': {str(weight): value for weight, value in summaries.items()},
    }
    if supplemental_seeds is not None:
        selection['supplemental_seeds'] = list(supplemental_seeds)
        selection['initial_selection_audit'] = initial_audit
    (report_root / 'selection.json').write_text(
        json.dumps(selection, indent=2), encoding='utf-8'
    )
    print(f'{dataset} SELECT penalty_weight={selected:g}', flush=True)

    if args.stage in ('all', 'formal'):
        jobs = [Job(dataset, 'formal', selected, seed) for seed in FORMAL_SEEDS]
        print(f'{dataset} FORMAL jobs={len(jobs)} workers={args.workers}', flush=True)
        run_jobs(code_root, data_base, jobs, args, logs)
        runs = [find_result(code_root, job)[1] for job in jobs]
        summary = {
            'method': METHOD, 'dataset': dataset,
            'penalty_weight': selected,
        }
        for metric in ('overall_dice', 'worst_site_dice', 'ea'):
            values = [run[metric] for run in runs]
            summary[metric + '_mean'] = statistics.fmean(values)
            summary[metric + '_sd'] = statistics.stdev(values)
            summary[metric + '_per_seed'] = values
        summary['site_dice_per_seed'] = [run['site_dice'] for run in runs]
        (report_root / 'formal_summary.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8'
        )
        print(f'{dataset} {LABEL.upper()}_FORMAL_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('fundus', 'polyp5'), required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'validation', 'formal'), default='all')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if DETERMINISTIC_TRAINING and args.workers != 1:
        parser.error('protocol v4 requires --workers 1')
    code_root = Path(__file__).resolve().parents[1]
    if DETERMINISTIC_TRAINING:
        gate_relative = DETERMINISM_GATE_PATHS.get(
            args.dataset, DETERMINISM_GATE_PATH
        )
        gate_path = code_root / gate_relative
        if not gate_path.is_file():
            parser.error(f'determinism gate report missing: {gate_path}')
        gate = json.loads(gate_path.read_text(encoding='utf-8'))
        if not gate.get('passed'):
            parser.error(f'determinism gate failed: {gate_path}')
    run_protocol(code_root, Path(args.data_root).resolve(), args.dataset, args)


if __name__ == '__main__':
    main()
