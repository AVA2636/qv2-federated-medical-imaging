#!/usr/bin/env python3
"""Run matched cervical small-sample v2-1/FlexFair formal grids."""

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    method: str
    weight: int
    seed: int


def ratio_tag(ratio):
    return format(ratio, '.6g').replace('.', 'p')


def ratio_percent(ratio):
    return int(round(100 * ratio))


def experiment_id(method, ratio):
    prefix = 'spuv21' if method == 'spuflexfairv21' else 'flexfair'
    return f'{prefix}_cervical_{ratio_percent(ratio)}pct_grid_20261115'


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def run_root(code_root, job, ratio):
    return (
        code_root / f'output/cervical_small_sample/r{ratio_tag(ratio)}'
        / job.method
        / f's{job.seed}_w{float(job.weight)}'
    )


def completed_run(code_root, job, args):
    matches = []
    root = run_root(code_root, job, args.ratio)
    for global_csv in root.rglob('model/global.csv') if root.exists() else []:
        run_dir = global_csv.parent.parent
        args_path = run_dir / 'args.txt'
        if not args_path.is_file():
            continue
        try:
            values = read_args(args_path)
            with global_csv.open(newline='', encoding='utf-8') as handle:
                rows = [row for row in csv.reader(handle) if row]
            final_prec = global_csv.parent / f'epoch_{args.epochs}_PREC.csv'
            valid = (
                len(rows) == args.epochs
                and all(len(row) >= 5 for row in rows)
                and final_prec.is_file()
                and values.get('experiment_id') == experiment_id(
                    job.method, args.ratio
                )
                and values.get('public_dataset') == 'cervical'
                and values.get('method') == job.method
                and int(values.get('seed', '-1')) == job.seed
                and int(values.get('sample_seed', '-1')) == job.seed
                and abs(
                    float(values.get('sample_ratio', 'nan')) - args.ratio
                ) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan')) - job.weight) < 1e-12
            )
        except (OSError, ValueError):
            valid = False
        if valid:
            matches.append(run_dir)
    return matches


def command(job, args, code_root):
    return [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(Path(args.data_root).resolve()) + '/',
        '--test_data_path', str(Path(args.data_root).resolve()) + '/',
        '--public_dataset', 'cervical',
        '--method', job.method,
        '--sample_ratio', str(args.ratio),
        '--sample_seed', str(job.seed),
        '--seed', str(job.seed),
        '--penalty_weight', str(job.weight),
        '--epoch', str(args.epochs),
        '--num_workers', str(args.num_workers),
        '--start_test_epoch', '100',
        '--target_GPU', args.gpu,
        '--fairness_amp', '0',
        '--experiment_id', experiment_id(job.method, args.ratio),
    ]


def execute(job, args, code_root, log_root):
    label = (
        f'cervical{ratio_percent(args.ratio)}_'
        f'{job.method}_w{job.weight}_s{job.seed}'
    )
    log_path = log_root / f'{label}.log'
    print(f'[grid] START {label}', flush=True)
    for attempt in range(1, args.attempts + 1):
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            log.flush()
            result = subprocess.run(
                command(job, args, code_root), cwd=code_root / 'src',
                stdout=log, stderr=subprocess.STDOUT,
            )
        if result.returncode == 0 and len(
                completed_run(code_root, job, args)) == 1:
            print(f'[grid] DONE {label}', flush=True)
            return
        print(
            f'[grid] RETRY {label} attempt={attempt} rc={result.returncode}',
            flush=True,
        )
    raise RuntimeError(f'failed after {args.attempts} attempts: {label}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--ratio', type=float, required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.epochs != 30:
        parser.error('formal cervical grids require 30 epochs')
    if not 0 < args.ratio < 1:
        parser.error('cervical small-sample ratio must be in (0, 1)')

    code_root = Path(__file__).resolve().parents[1]
    jobs = [
        Job(method, weight, seed)
        for method in ('spuflexfairv21', 'flexfair')
        for weight in range(2, 11)
        for seed in range(5)
    ]
    pending = []
    for method in ('spuflexfairv21', 'flexfair'):
        selected = [job for job in jobs if job.method == method]
        complete = sum(
            len(completed_run(code_root, job, args)) == 1
            for job in selected
        )
        print(
            f'[grid] AUDIT {method} complete={complete}/{len(selected)} '
            f'pending={len(selected) - complete}', flush=True,
        )
        pending.extend(
            job for job in selected
            if len(completed_run(code_root, job, args)) != 1
        )
    print(
        f'[grid] TOTAL complete={len(jobs) - len(pending)}/{len(jobs)} '
        f'pending={len(pending)}', flush=True,
    )
    if args.audit_only:
        return

    log_root = code_root / (
        f'logs/cervical{ratio_percent(args.ratio)}_'
        'v21_flexfair_20261115'
    )
    log_root.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(execute, job, args, code_root, log_root): job
            for job in pending
        }
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append((futures[future], error))
                print(f'[grid] FAILED {error}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} cervical jobs failed')
    print(
        f'[grid] CERVICAL{ratio_percent(args.ratio)}_COMPLETE', flush=True
    )


if __name__ == '__main__':
    main()
