#!/usr/bin/env python3
"""Run the EV2-1 revision validation grid on full fundus data."""

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'ev21_revision_validation_20261116'
VARIANT = 'global_audit_aligned_gradient_signed_server_trust_v2'


@dataclass(frozen=True)
class Job:
    ratio: float
    seed: int


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def root_for(code_root, job):
    return code_root / 'output/fundus_full/ev2-1' / (
        f's{job.seed}_w{job.ratio}'
    )


def find_complete(code_root, job, epochs):
    matches = []
    root = root_for(code_root, job)
    for path in root.rglob('model/global.csv') if root.exists() else []:
        args_path = path.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        try:
            values = read_args(args_path)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = [row for row in csv.reader(handle) if row]
            valid = (
                len(rows) == epochs
                and values.get('experiment_id') == EXPERIMENT_ID
                and values.get('method') == 'ev2-1'
                and values.get('ev21_variant') == VARIANT
                and int(values.get('seed', '-1')) == job.seed
                and int(values.get('sample_seed', '-1')) == job.seed
                and abs(float(values.get('sample_ratio', 'nan')) - 1.0)
                < 1e-12
                and abs(float(values.get(
                    'ev21_fairness_ratio', 'nan'
                )) - job.ratio) < 1e-12
            )
        except (OSError, ValueError):
            valid = False
        if valid:
            matches.append((path.stat().st_mtime, path))
    return max(matches, default=None)


def command(code_root, data_root, job, args):
    return [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'fundus', '--method', 'ev2-1',
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(args.epochs),
        '--num_workers', str(args.num_workers), '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_amp', '0',
        '--ev21_fairness_ratio', str(job.ratio),
        '--experiment_id', EXPERIMENT_ID,
    ]


def execute(code_root, data_root, job, args, log_root):
    label = f'r{job.ratio:g}_s{job.seed}'
    log_path = log_root / f'{label}.log'
    print(f'[ev21-validation] START {label}', flush=True)
    with log_path.open('a', encoding='utf-8') as log:
        completed = subprocess.run(
            command(code_root, data_root, job, args),
            cwd=code_root / 'src', stdout=log, stderr=subprocess.STDOUT,
        )
    if completed.returncode != 0 or not find_complete(
            code_root, job, args.epochs):
        raise RuntimeError(f'incomplete validation job: {label}')
    print(f'[ev21-validation] DONE {label}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--ratios', default='0.2,0.4,0.6')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.epochs != 30:
        parser.error('EV2-1 validation uses the matched 30-epoch budget')

    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    jobs = [
        Job(float(ratio), int(seed))
        for ratio in args.ratios.split(',') if ratio.strip()
        for seed in args.seeds.split(',') if seed.strip()
    ]
    pending = [
        job for job in jobs
        if not find_complete(code_root, job, args.epochs)
    ]
    print(
        f'[ev21-validation] AUDIT complete={len(jobs)-len(pending)}/'
        f'{len(jobs)} pending={len(pending)}', flush=True,
    )
    if args.audit_only or not pending:
        return

    log_root = code_root / 'logs/ev21_revision_validation_20261116'
    log_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                execute, code_root, data_root, job, args, log_root
            ): job for job in pending
        }
        for future in as_completed(futures):
            future.result()
    print('[ev21-validation] COMPLETE', flush=True)


if __name__ == '__main__':
    main()
