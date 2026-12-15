#!/usr/bin/env python3
"""Run the requested v2-1 and FlexFair grids with resumable workers."""

import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


POLYP_FLOOR_ID = 'spuv2_v2_20261108'


@dataclass(frozen=True)
class Protocol:
    name: str
    dataset: str
    method: str
    ratio: float
    data_root: Path
    output_root: Path
    experiment_id: str
    weights: tuple


@dataclass(frozen=True)
class Job:
    protocol: Protocol
    weight: float
    seed: int


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def run_root(job):
    return job.protocol.output_root / f's{job.seed}_w{job.weight}'


def is_complete(job, epochs):
    root = run_root(job)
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
                and values.get('public_dataset') == job.protocol.dataset
                and values.get('method') == job.protocol.method
                and int(values.get('seed', '-1')) == job.seed
                and int(values.get('sample_seed', '-1')) == job.seed
                and abs(float(values.get('sample_ratio', 'nan'))
                        - job.protocol.ratio) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan'))
                        - job.weight) < 1e-12):
            return True
    return False


def load_polyp_floor(code_root, seed):
    path = (
        code_root / 'output/public_small_sample/r0p01'
        / 'spuv2_formal_floors' / POLYP_FLOOR_ID / f'seed_{seed}.json'
    )
    data = json.loads(path.read_text(encoding='utf-8'))
    if (
            data.get('sample_seed') != seed
            or data.get('sample_ratio') != 0.01
            or data.get('audit_seed') != 1729
            or data.get('audit_repeats') != 2
            or data.get('audit_confidence') != 0.90):
        raise ValueError(f'incompatible matched v2 floor: {path}')
    return float(data['spuv2_fixed_floor'])


def command_for(job, args, code_root):
    command = [
        args.python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(job.protocol.data_root) + '/',
        '--test_data_path', str(job.protocol.data_root) + '/',
        '--public_dataset', job.protocol.dataset,
        '--method', job.protocol.method,
        '--sample_ratio', str(job.protocol.ratio),
        '--sample_seed', str(job.seed),
        '--seed', str(job.seed),
        '--penalty_weight', str(job.weight),
        '--epoch', str(args.epochs),
        '--num_workers', str(args.num_workers),
        '--start_test_epoch', '100',
        '--target_GPU', args.gpu,
        '--fairness_amp', '0',
        '--experiment_id', job.protocol.experiment_id,
    ]
    if job.protocol.name == 'polyp1_v21':
        command.extend([
            '--spuv2_fixed_floor',
            str(load_polyp_floor(code_root, job.seed)),
        ])
    return command


def execute(job, args, code_root, log_root):
    label = f'{job.protocol.name}_w{job.weight:g}_s{job.seed}'
    log_path = log_root / f'{label}.log'
    print(f'[grid] START {label}', flush=True)
    for attempt in range(1, args.attempts + 1):
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n[attempt {attempt}/{args.attempts}]\n')
            log.flush()
            completed = subprocess.run(
                command_for(job, args, code_root),
                cwd=code_root / 'src',
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if completed.returncode == 0 and is_complete(job, args.epochs):
            print(f'[grid] DONE {label}', flush=True)
            return label
        print(
            f'[grid] RETRY {label} attempt={attempt} '
            f'rc={completed.returncode}',
            flush=True,
        )
    raise RuntimeError(f'failed after {args.attempts} attempts: {label}')


def build_protocols(args, code_root):
    polyp_root = Path(args.polyp_root).resolve()
    fundus_root = Path(args.fundus_root).resolve()
    all_weights = tuple(float(value) for value in range(2, 11))
    return (
        Protocol(
            'polyp1_v21', 'polyp', 'spuflexfairv21', 0.01,
            polyp_root,
            code_root / 'output/public_small_sample/r0p01/spuflexfairv21',
            'spuv21_polyp_1pct_grid_20261115',
            tuple(weight for weight in all_weights if weight != 3.0),
        ),
        Protocol(
            'fundus_full_v21', 'fundus', 'spuflexfairv21', 1.0,
            fundus_root,
            code_root / 'output/fundus_full/spuflexfairv21',
            'spuv21_fundus_full_grid_20261115', all_weights,
        ),
        Protocol(
            'fundus40_v21', 'fundus', 'spuflexfairv21', 0.4,
            fundus_root,
            code_root / 'output/fundus_small_sample/r0p4/spuflexfairv21',
            'spuv21_fundus_40pct_grid_20261115', all_weights,
        ),
        Protocol(
            'fundus40_flexfair', 'fundus', 'flexfair', 0.4,
            fundus_root,
            code_root / 'output/fundus_small_sample/r0p4/flexfair',
            'flexfair_fundus_40pct_grid_20261115', all_weights,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--polyp-root', required=True)
    parser.add_argument('--fundus-root', required=True)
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
        parser.error('formal grids require 30 epochs')
    if args.workers < 1 or args.attempts < 1:
        parser.error('workers and attempts must be positive')

    code_root = Path(__file__).resolve().parents[1]
    protocols = build_protocols(args, code_root)
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())
    all_jobs = [
        Job(protocol, weight, seed)
        for protocol in protocols
        for weight in protocol.weights
        for seed in seeds
    ]
    pending = []
    for protocol in protocols:
        jobs = [job for job in all_jobs if job.protocol == protocol]
        complete = sum(is_complete(job, args.epochs) for job in jobs)
        print(
            f'[grid] AUDIT {protocol.name} complete={complete}/{len(jobs)} '
            f'pending={len(jobs) - complete}',
            flush=True,
        )
        pending.extend(job for job in jobs if not is_complete(job, args.epochs))
    print(
        f'[grid] TOTAL complete={len(all_jobs) - len(pending)}/'
        f'{len(all_jobs)} pending={len(pending)}',
        flush=True,
    )
    if args.audit_only:
        return

    log_root = code_root / 'logs/v21_requested_grids_20261115'
    log_root.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_jobs = {
            executor.submit(execute, job, args, code_root, log_root): job
            for job in pending
        }
        for future in as_completed(future_jobs):
            try:
                future.result()
            except Exception as error:
                failures.append((future_jobs[future], error))
                print(f'[grid] FAILED {error}', flush=True)
    if failures:
        raise RuntimeError(f'{len(failures)} grid jobs failed')
    print('[grid] REQUESTED_GRIDS_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
