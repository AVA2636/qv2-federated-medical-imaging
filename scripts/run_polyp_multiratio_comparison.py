#!/usr/bin/env python3
"""Run the matched ten-method polyp comparison at 5%, 10%, and 20%."""

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'polyp_multiratio_5_10_20_20261115'
WEIGHTED_METHODS = ('ev1', 'flexfair', 'spuflexfairv2')
HUANG_METHODS = ('afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal', 'fedce')
ALL_METHODS = ('fedavg',) + WEIGHTED_METHODS + HUANG_METHODS


@dataclass(frozen=True)
class Job:
    method: str
    ratio: float
    seed: int
    weight: float


def ratio_tag(ratio):
    return format(ratio, '.6g').replace('.', 'p')


def weight_tag(job):
    return str(float(job.weight)) if job.method in WEIGHTED_METHODS else '0'


def run_root(code_root, job):
    return (
        code_root / 'output/public_small_sample' / f'r{ratio_tag(job.ratio)}'
        / job.method / f's{job.seed}_w{weight_tag(job)}'
    )


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def matching_runs(code_root, job, epochs):
    root = run_root(code_root, job)
    matches = []
    for global_csv in root.rglob('model/global.csv') if root.exists() else []:
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        try:
            values = read_args(args_path)
            with global_csv.open(newline='', encoding='utf-8') as handle:
                rows = [row for row in csv.reader(handle) if row]
            valid = (
                len(rows) == epochs
                and (global_csv.parent / f'epoch_{epochs}_PREC.csv').is_file()
                and values.get('experiment_id') == EXPERIMENT_ID
                and values.get('public_dataset') == 'polyp'
                and values.get('method') == job.method
                and int(values.get('seed', '-1')) == job.seed
                and int(values.get('sample_seed', '-1')) == job.seed
                and int(values.get('fairness_step', '-1')) == 8
                and int(values.get('fedavg_match_spuv2_budget', '0')) == 1
                and abs(float(values.get('sample_ratio', 'nan')) - job.ratio)
                < 1e-12
                and (
                    job.method not in WEIGHTED_METHODS
                    or abs(float(values.get('penalty_weight', 'nan'))
                           - job.weight) < 1e-12
                )
                and (
                    job.method != 'ev1'
                    or values.get('ev1_final_sync') == 'True'
                )
                and (
                    job.method not in HUANG_METHODS
                    or values.get('performance_fair_variant')
                    == 'task_adapted_huang2024'
                )
            )
        except (OSError, ValueError):
            valid = False
        if valid:
            matches.append((global_csv.stat().st_mtime, global_csv))
    return sorted(matches)


def is_complete(code_root, job, epochs):
    matches = matching_runs(code_root, job, epochs)
    if job.method == 'fedavg':
        return any(
            (global_csv.parent / f'model_global-epoch={epochs}').is_file()
            for _, global_csv in matches
        )
    return bool(matches)


def checkpoint_for(code_root, job, epochs):
    matches = matching_runs(code_root, job, epochs)
    if not matches:
        return None
    path = matches[-1][1].parent / f'model_global-epoch={epochs}'
    return path if path.is_file() else None


def floor_path(code_root, ratio, seed):
    return (
        code_root / 'output/public_small_sample/spuv2_formal_floors'
        / EXPERIMENT_ID / f'r{ratio_tag(ratio)}' / f'seed_{seed}.json'
    )


def valid_floor(path, checkpoint, ratio, seed):
    if not path.is_file() or checkpoint is None:
        return False
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return (
        data.get('checkpoint') == str(checkpoint.resolve())
        and data.get('sample_ratio') == ratio
        and data.get('sample_seed') == seed
        and data.get('backbone') == 'res2net50'
        and data.get('use_color_exchange') == 1
        and data.get('audit_seed') == 1729
        and data.get('audit_batch_size') == 8
        and data.get('audit_repeats') == 2
        and data.get('audit_confidence') == 0.90
        and data.get('audit_bootstrap_samples') == 2000
        and data.get('floor_temperature') == 0.1
    )


def command_for(code_root, data_root, job, args, fixed_floor=None):
    command = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'polyp',
        '--method', job.method,
        '--sample_ratio', str(job.ratio),
        '--sample_seed', str(job.seed),
        '--seed', str(job.seed),
        '--epoch', str(args.epochs),
        '--num_workers', str(args.num_workers),
        '--start_test_epoch', '100',
        '--target_GPU', args.gpu,
        '--fairness_step', '8',
        '--fedavg_match_spuv2_budget', '1',
        '--fairness_amp', '0',
        '--experiment_id', EXPERIMENT_ID,
    ]
    if job.method in WEIGHTED_METHODS:
        command.extend(['--penalty_weight', str(job.weight)])
    if job.method == 'fedavg':
        command.extend(['--save_final_global_checkpoint', '1'])
    if job.method == 'spuflexfairv2':
        if fixed_floor is None:
            raise ValueError('v2 requires a fixed floor')
        command.extend(['--spuv2_fixed_floor', str(fixed_floor)])
    return command


def execute(code_root, data_root, job, args, log_root, fixed_floor=None):
    label = (
        f'r{ratio_tag(job.ratio)}_{job.method}_w{job.weight:g}_s{job.seed}'
    )
    log_path = log_root / f'{label}.log'
    print(f'[polyp-multiratio] START {label}', flush=True)
    for attempt in range(1, args.attempts + 1):
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            log.flush()
            completed = subprocess.run(
                command_for(
                    code_root, data_root, job, args, fixed_floor=fixed_floor
                ),
                cwd=code_root / 'src', stdout=log,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and is_complete(
                code_root, job, args.epochs):
            print(f'[polyp-multiratio] DONE {label}', flush=True)
            return label
        print(
            f'[polyp-multiratio] RETRY {label} '
            f'attempt={attempt} rc={completed.returncode}', flush=True,
        )
    raise RuntimeError(f'failed after {args.attempts} attempts: {label}')


def run_jobs(code_root, data_root, jobs, args, log_root, floors=None):
    pending = [
        job for job in jobs if not is_complete(code_root, job, args.epochs)
    ]
    print(
        f'[polyp-multiratio] STAGE complete={len(jobs) - len(pending)}/'
        f'{len(jobs)} pending={len(pending)}', flush=True,
    )
    if args.audit_only or not pending:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                execute, code_root, data_root, job, args, log_root,
                None if floors is None else floors[(job.ratio, job.seed)],
            ): job
            for job in pending
        }
        for future in as_completed(futures):
            future.result()


def create_floors(code_root, data_root, ratios, seeds, args, log_root):
    floors = {}
    audit_script = code_root / 'scripts/audit_spuv2_fedavg_floor.py'
    for ratio in ratios:
        for seed in seeds:
            job = Job('fedavg', ratio, seed, 0.0)
            checkpoint = checkpoint_for(code_root, job, args.epochs)
            path = floor_path(code_root, ratio, seed)
            if not valid_floor(path, checkpoint, ratio, seed):
                if args.audit_only:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                log_path = log_root / (
                    f'floor_r{ratio_tag(ratio)}_s{seed}.log'
                )
                command = [
                    args.python, str(audit_script),
                    '--checkpoint', str(checkpoint),
                    '--datapath', str(data_root) + '/',
                    '--sample-ratio', str(ratio),
                    '--sample-seed', str(seed),
                    '--device', f'cuda:{args.gpu}',
                    '--audit-seed', '1729',
                    '--audit-batch-size', '8',
                    '--audit-repeats', '2',
                    '--audit-confidence', '0.90',
                    '--audit-bootstrap-samples', '2000',
                    '--floor-temperature', '0.1',
                    '--backbone', 'res2net50',
                    '--use-color-exchange', '1',
                    '--output', str(path),
                ]
                with log_path.open('w', encoding='utf-8') as log:
                    subprocess.run(
                        command, cwd=code_root / 'src', check=True,
                        stdout=log, stderr=subprocess.STDOUT,
                    )
            if valid_floor(path, checkpoint, ratio, seed):
                data = json.loads(path.read_text(encoding='utf-8'))
                floors[(ratio, seed)] = float(data['spuv2_fixed_floor'])
    return floors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--ratios', default='0.05,0.1,0.2')
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument(
        '--sequential-methods', action='store_true',
        help='Finish every job for one method before starting the next method.',
    )
    args = parser.parse_args()
    if args.epochs != 30:
        parser.error('formal multi-ratio comparison requires 30 epochs')
    if args.workers < 1 or args.attempts < 1:
        parser.error('workers and attempts must be positive')

    ratios = tuple(
        float(value) for value in args.ratios.split(',') if value.strip()
    )
    if any(ratio not in (0.05, 0.1, 0.2) for ratio in ratios):
        parser.error('ratios must be selected from 0.05,0.1,0.2')
    weights = tuple(
        float(value) for value in args.weights.split(',') if value.strip()
    )
    seeds = tuple(
        int(value) for value in args.seeds.split(',') if value.strip()
    )
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / 'logs/polyp_multiratio_5_10_20_20261115'
    log_root.mkdir(parents=True, exist_ok=True)

    fedavg_jobs = [
        Job('fedavg', ratio, seed, 0.0)
        for ratio in ratios for seed in seeds
    ]
    weighted_jobs = [
        Job(method, ratio, seed, weight)
        for ratio in ratios for method in WEIGHTED_METHODS
        for weight in weights for seed in seeds
    ]
    huang_jobs = [
        Job(method, ratio, seed, 0.0)
        for ratio in ratios for method in HUANG_METHODS for seed in seeds
    ]
    all_jobs = fedavg_jobs + weighted_jobs + huang_jobs
    complete = sum(
        is_complete(code_root, job, args.epochs) for job in all_jobs
    )
    print(
        f'[polyp-multiratio] AUDIT complete={complete}/{len(all_jobs)} '
        f'pending={len(all_jobs) - complete}', flush=True,
    )
    if args.audit_only:
        return

    run_jobs(code_root, data_root, fedavg_jobs, args, log_root)
    floors = create_floors(
        code_root, data_root, ratios, seeds, args, log_root
    )
    if len(floors) != len(ratios) * len(seeds):
        raise RuntimeError('not all v2 fixed floors were created')
    comparison_jobs = weighted_jobs + huang_jobs
    if args.sequential_methods:
        for method in WEIGHTED_METHODS + HUANG_METHODS:
            method_jobs = [
                job for job in comparison_jobs if job.method == method
            ]
            method_complete = sum(
                is_complete(code_root, job, args.epochs)
                for job in method_jobs
            )
            print(
                f'[polyp-multiratio] METHOD {method} '
                f'complete={method_complete}/{len(method_jobs)}',
                flush=True,
            )
            run_jobs(
                code_root, data_root, method_jobs, args, log_root,
                floors=floors,
            )
    else:
        run_jobs(
            code_root, data_root, comparison_jobs, args, log_root,
            floors=floors,
        )
    print('[polyp-multiratio] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
