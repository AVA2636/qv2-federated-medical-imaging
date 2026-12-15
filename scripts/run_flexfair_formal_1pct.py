#!/usr/bin/env python3
"""Run the fresh 1% FlexFair comparison grid."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'flexfair_comparison_20261108'


def parse_csv(raw, cast):
    return [cast(value.strip()) for value in raw.split(',') if value.strip()]


def read_args(run_dir):
    values = {}
    args_path = run_dir / 'args.txt'
    if not args_path.is_file():
        return values
    for line in args_path.read_text(encoding='utf-8').splitlines():
        key, separator, value = line.partition(':')
        if separator:
            values[key] = value
    return values


def complete(run_root):
    if not run_root.exists():
        return False
    for global_csv in run_root.rglob('model/global.csv'):
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        model_dir = global_csv.parent
        run_dir = model_dir.parent
        if (
            len(rows) == 30
            and (model_dir / 'epoch_1_PREC.csv').is_file()
            and (model_dir / 'epoch_30_PREC.csv').is_file()
            and read_args(run_dir).get('experiment_id') == EXPERIMENT_ID
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    data_root = Path(args.data_root).resolve()
    output_root = code_root / 'output/public_small_sample/r0p01/flexfair'
    seeds = parse_csv(args.seeds, int)
    weights = parse_csv(args.weights, float)

    total = len(seeds) * len(weights)
    index = 0
    for seed in seeds:
        for weight in weights:
            index += 1
            run_root = output_root / f's{seed}_w{weight}'
            if complete(run_root):
                print(
                    f'[queue] [{index}/{total}] skip complete seed={seed} weight={weight}',
                    flush=True,
                )
                continue
            command = [
                args.python, str(train_script),
                '--datapath', str(data_root) + '/',
                '--test_data_path', str(data_root) + '/',
                '--method', 'flexfair', '--sample_ratio', '0.01',
                '--sample_seed', str(seed), '--seed', str(seed),
                '--penalty_weight', str(weight), '--epoch', str(args.epochs),
                '--num_workers', str(args.num_workers), '--start_test_epoch', '100',
                '--target_GPU', args.gpu, '--experiment_id', EXPERIMENT_ID,
            ]
            print(f'[queue] [{index}/{total}] seed={seed} weight={weight}', flush=True)
            subprocess.run(command, cwd=source_dir, check=True)

    print('[queue] FLEXFAIR_FORMAL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
