#!/usr/bin/env python3
"""Run the formal SPU-FlexFair v2-4 fundus 40% grid."""

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'spuv24_relative_gate_fundus_40pct_20261115'


@dataclass(frozen=True)
class Job:
    weight: float
    seed: int


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def run_root(code_root, job):
    return (
        code_root / 'output/fundus_small_sample/r0p4/spuflexfairv24'
        / f's{job.seed}_w{job.weight}'
    )


def is_complete(code_root, job, epochs):
    root = run_root(code_root, job)
    for global_csv in root.rglob('model/global.csv') if root.exists() else []:
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        try:
            values = read_args(args_path)
            with global_csv.open(newline='', encoding='utf-8') as handle:
                rows = [row for row in csv.reader(handle) if row]
        except (OSError, ValueError):
            continue
        if (
                len(rows) == epochs
                and values.get('experiment_id') == EXPERIMENT_ID
                and values.get('public_dataset') == 'fundus'
                and values.get('method') == 'spuflexfairv24'
                and int(values.get('seed', '-1')) == job.seed
                and int(values.get('sample_seed', '-1')) == job.seed
                and abs(float(values.get('sample_ratio', 'nan')) - 0.4) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan'))
                        - job.weight) < 1e-12):
            return True
    return False


def command_for(code_root, data_root, job, args):
    return [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'fundus',
        '--method', 'spuflexfairv24',
        '--sample_ratio', '0.4',
        '--sample_seed', str(job.seed),
        '--seed', str(job.seed),
        '--penalty_weight', str(job.weight),
        '--epoch', str(args.epochs),
        '--num_workers', str(args.num_workers),
        '--start_test_epoch', '100',
        '--target_GPU', args.gpu,
        '--fairness_amp', '0',
        '--experiment_id', EXPERIMENT_ID,
    ]


def execute(code_root, data_root, job, args, log_root):
    label = f'w{job.weight:g}_s{job.seed}'
    log_path = log_root / f'{label}.log'
    print(f'[v2-4-fundus40] START {label}', flush=True)
    for attempt in range(1, args.attempts + 1):
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            log.flush()
            completed = subprocess.run(
                command_for(code_root, data_root, job, args),
                cwd=code_root / 'src',
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and is_complete(
                code_root, job, args.epochs):
            print(f'[v2-4-fundus40] DONE {label}', flush=True)
            return label
        print(
            f'[v2-4-fundus40] RETRY {label} '
            f'attempt={attempt} rc={completed.returncode}',
            flush=True,
        )
    raise RuntimeError(f'failed after {args.attempts} attempts: {label}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.epochs != 30:
        parser.error('formal v2-4 grid requires 30 epochs')
    if args.workers < 1 or args.attempts < 1:
        parser.error('workers and attempts must be positive')

    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    weights = tuple(
        float(value) for value in args.weights.split(',') if value.strip()
    )
    seeds = tuple(
        int(value) for value in args.seeds.split(',') if value.strip()
    )
    jobs = [Job(weight, seed) for weight in weights for seed in seeds]
    pending = [
        job for job in jobs if not is_complete(code_root, job, args.epochs)
    ]
    print(
        f'[v2-4-fundus40] AUDIT complete={len(jobs) - len(pending)}/'
        f'{len(jobs)} pending={len(pending)}',
        flush=True,
    )
    if args.audit_only or not pending:
        return

    log_root = code_root / 'logs/spuv24_relative_gate_fundus40_20261115'
    log_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                execute, code_root, data_root, job, args, log_root
            ): job
            for job in pending
        }
        for future in as_completed(futures):
            future.result()
    print('[v2-4-fundus40] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
