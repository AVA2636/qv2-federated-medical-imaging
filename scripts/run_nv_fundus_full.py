#!/usr/bin/env python3
"""Run the formal NV full-split fundus experiment."""

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


EXPERIMENT_ID = 'nv_fundus_full_20261116'
VARIANT = 'flexfair_hard_dice_target_afl_server_dual_constraints_v1'
PRIORITY = 0.8


@dataclass(frozen=True)
class Job:
    seed: int


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def run_root(code_root, job):
    return code_root / 'output/fundus_full/nv' / f's{job.seed}_w{PRIORITY}'


def find_complete(code_root, job, epochs):
    matches = []
    root = run_root(code_root, job)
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
                and values.get('public_dataset') == 'fundus'
                and values.get('method') == 'nv'
                and values.get('nv_variant') == VARIANT
                and values.get('nv_audit_scope')
                == 'deterministic_client_train_view_no_official_test_predictions'
                and int(values.get('seed', '-1')) == job.seed
                and int(values.get('sample_seed', '-1')) == job.seed
                and abs(float(values.get('sample_ratio', 'nan')) - 1.0)
                < 1e-12
                and abs(float(values.get('nv_fairness_priority', 'nan'))
                        - PRIORITY) < 1e-12
                and int(values.get('nv_warmup_rounds', '-1')) == 5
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
        '--public_dataset', 'fundus', '--method', 'nv',
        '--sample_ratio', '1', '--sample_seed', str(job.seed),
        '--seed', str(job.seed), '--epoch', str(args.epochs),
        '--num_workers', str(args.num_workers), '--start_test_epoch', '100',
        '--target_GPU', args.gpu, '--fairness_amp', '0',
        '--nv_fairness_priority', str(PRIORITY),
        '--nv_dual_eta', '4.0', '--nv_warmup_rounds', '5',
        '--nv_deployment_weights', '7,20,5',
        '--experiment_id', EXPERIMENT_ID,
    ]


def execute(code_root, data_root, job, args, log_root):
    label = f's{job.seed}_p{PRIORITY}'
    log_path = log_root / f'{label}.log'
    print(f'[nv-fundus-full] START {label}', flush=True)
    for attempt in range(1, args.attempts + 1):
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            log.flush()
            completed = subprocess.run(
                command(code_root, data_root, job, args),
                cwd=code_root / 'src', stdout=log,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and find_complete(
                code_root, job, args.epochs):
            print(f'[nv-fundus-full] DONE {label}', flush=True)
            return
        print(
            f'[nv-fundus-full] RETRY {label} '
            f'attempt={attempt} rc={completed.returncode}', flush=True,
        )
    raise RuntimeError(f'failed after {args.attempts} attempts: {label}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.epochs != 30:
        parser.error('formal NV experiment requires 30 epochs')
    if args.workers < 1 or args.attempts < 1:
        parser.error('workers and attempts must be positive')

    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    jobs = [Job(int(value)) for value in args.seeds.split(',') if value.strip()]
    pending = [job for job in jobs if not find_complete(code_root, job, 30)]
    print(
        f'[nv-fundus-full] AUDIT complete={len(jobs)-len(pending)}/'
        f'{len(jobs)} pending={len(pending)}', flush=True,
    )
    if args.audit_only or not pending:
        return

    log_root = code_root / 'logs/nv_fundus_full_20261116'
    log_root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                execute, code_root, data_root, job, args, log_root
            ): job for job in pending
        }
        for future in as_completed(futures):
            future.result()
    print('[nv-fundus-full] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
