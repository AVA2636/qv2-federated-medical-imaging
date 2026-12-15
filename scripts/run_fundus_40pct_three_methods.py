#!/usr/bin/env python3
"""Run matched 40% stratified fundus grids for v2, v5, and FlexFair."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'fundus_40pct_three_methods_20261114'
METHODS = ('spuflexfairv2', 'spuflexfairv5', 'flexfair')


def is_complete(run_root, epochs, method, weight, seed):
    for global_csv in run_root.rglob('model/global.csv') if run_root.exists() else []:
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = dict(
            line.partition(':')[::2]
            for line in args_path.read_text(encoding='utf-8').splitlines()
            if ':' in line
        )
        if (
            len(rows) == epochs
            and values.get('experiment_id') == EXPERIMENT_ID
            and values.get('method') == method
            and float(values.get('penalty_weight', 'nan')) == weight
            and int(values.get('seed', '-1')) == seed
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    methods = [value.strip() for value in args.methods.split(',') if value.strip()]
    unknown = set(methods) - set(METHODS)
    if unknown:
        parser.error(f'unsupported methods: {sorted(unknown)}')
    weights = [float(value) for value in args.weights.split(',') if value.strip()]
    seeds = [int(value) for value in args.seeds.split(',') if value.strip()]
    total = len(methods) * len(weights) * len(seeds)
    index = 0
    for method in methods:
        for weight in weights:
            for seed in seeds:
                index += 1
                run_root = (
                    code_root / 'output/fundus_small_sample/r0p4' / method
                    / f's{seed}_w{weight}'
                )
                if is_complete(run_root, args.epochs, method, weight, seed):
                    print(
                        f'[fundus-40pct] [{index}/{total}] skip complete '
                        f'method={method} weight={weight:g} seed={seed}',
                        flush=True,
                    )
                    continue
                command = [
                    args.python, str(train_script),
                    '--datapath', args.data_root,
                    '--test_data_path', args.data_root,
                    '--public_dataset', 'fundus',
                    '--method', method,
                    '--sample_ratio', '0.4',
                    '--sample_seed', str(seed),
                    '--seed', str(seed),
                    '--penalty_weight', str(weight),
                    '--epoch', str(args.epochs),
                    '--num_workers', str(args.num_workers),
                    '--start_test_epoch', '100',
                    '--target_GPU', args.gpu,
                    '--fairness_amp', '0',
                    '--experiment_id', EXPERIMENT_ID,
                ]
                print(
                    f'[fundus-40pct] [{index}/{total}] method={method} '
                    f'weight={weight:g} seed={seed}', flush=True,
                )
                subprocess.run(command, cwd=source_dir, check=True)
    print('[fundus-40pct] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
