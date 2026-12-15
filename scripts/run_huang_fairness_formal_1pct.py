#!/usr/bin/env python3
"""Run task-adapted Huang et al. performance-fair baselines at 1%."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'huang_fairness_1pct_20261109'
METHODS = ('afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal', 'fedce')


def parse_csv(raw, cast):
    return [cast(value.strip()) for value in raw.split(',') if value.strip()]


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if not path.is_file():
        return values
    for line in path.read_text(encoding='utf-8').splitlines():
        key, separator, value = line.partition(':')
        if separator:
            values[key] = value
    return values


def complete(run_root, method, seed):
    if not run_root.exists():
        return False
    for global_csv in run_root.rglob('model/global.csv'):
        run_dir = global_csv.parent.parent
        run_args = read_args(run_dir)
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (
            len(rows) == 30
            and (global_csv.parent / 'epoch_1_PREC.csv').is_file()
            and (global_csv.parent / 'epoch_30_PREC.csv').is_file()
            and run_args.get('experiment_id') == EXPERIMENT_ID
            and run_args.get('method') == method
            and int(run_args.get('seed', '-1')) == seed
            and int(run_args.get('fairness_step', '-1')) == 8
            and int(run_args.get('fedavg_match_spuv2_budget', '0')) == 1
            and float(run_args.get('sample_ratio', '-1')) == 0.01
            and run_args.get('performance_fair_variant') == 'task_adapted_huang2024'
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--max-steps-per-epoch', type=int, default=0)
    args = parser.parse_args()

    methods = parse_csv(args.methods, str)
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        parser.error(f'unknown methods: {unknown}')
    seeds = parse_csv(args.seeds, int)
    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    output_root = code_root / 'output/public_small_sample/r0p01'
    data_root = Path(args.data_root).resolve()

    jobs = [(method, seed) for method in methods for seed in seeds]
    for index, (method, seed) in enumerate(jobs, start=1):
        run_root = output_root / method / f's{seed}_w0'
        if complete(run_root, method, seed):
            print(
                f'[queue] [{index}/{len(jobs)}] skip complete method={method} seed={seed}',
                flush=True,
            )
            continue
        command = [
            args.python, str(train_script),
            '--datapath', str(data_root) + '/',
            '--test_data_path', str(data_root) + '/',
            '--method', method, '--sample_ratio', '0.01',
            '--sample_seed', str(seed), '--seed', str(seed),
            '--epoch', str(args.epochs), '--num_workers', str(args.num_workers),
            '--start_test_epoch', '100', '--target_GPU', args.gpu,
            '--fairness_step', '8',
            '--fedavg_match_spuv2_budget', '1',
            '--max_steps_per_epoch', str(args.max_steps_per_epoch),
            '--experiment_id', EXPERIMENT_ID,
        ]
        print(
            f'[queue] [{index}/{len(jobs)}] method={method} seed={seed}',
            flush=True,
        )
        subprocess.run(command, cwd=source_dir, check=True)

    print('[queue] HUANG_FAIRNESS_FORMAL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
