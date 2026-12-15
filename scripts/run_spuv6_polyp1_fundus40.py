#!/usr/bin/env python3
"""Run formal v6 experiments on polyp 1% and fundus 40% splits."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENTS = (
    {
        'name': 'polyp_1pct',
        'experiment_id': 'spuv6_polyp_1pct_20261114',
        'dataset': 'polyp',
        'ratio': 0.01,
        'output': 'output/public_small_sample/r0p01/spuflexfairv6',
    },
    {
        'name': 'fundus_40pct',
        'experiment_id': 'spuv6_fundus_40pct_20261114',
        'dataset': 'fundus',
        'ratio': 0.4,
        'output': 'output/fundus_small_sample/r0p4/spuflexfairv6',
    },
)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def is_complete(run_root, experiment_id, epochs, seed, weight):
    for global_csv in run_root.rglob('model/global.csv') if run_root.exists() else []:
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (
            len(rows) == epochs
            and values.get('experiment_id') == experiment_id
            and values.get('method') in ('spuflexfairv6', 'spuflexfair_v6')
            and int(values.get('seed', '-1')) == seed
            and values.get('spuv6_weight_mode') == 'manual'
            and float(values.get('penalty_weight', 'nan')) == weight
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--polyp-root', required=True)
    parser.add_argument('--fundus-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--only', choices=('all', 'polyp_1pct', 'fundus_40pct'),
                        default='all')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    roots = {
        'polyp': Path(args.polyp_root).resolve(),
        'fundus': Path(args.fundus_root).resolve(),
    }
    seeds = [int(value) for value in args.seeds.split(',') if value.strip()]
    weights = [float(value) for value in args.weights.split(',') if value.strip()]
    selected = [
        experiment for experiment in EXPERIMENTS
        if args.only == 'all' or experiment['name'] == args.only
    ]
    total = len(selected) * len(seeds) * len(weights)
    index = 0

    for experiment in selected:
        data_root = roots[experiment['dataset']]
        for weight in weights:
            for seed in seeds:
                index += 1
                run_root = (
                    code_root / experiment['output'] / f's{seed}_w{weight}'
                )
                if is_complete(
                    run_root, experiment['experiment_id'], args.epochs,
                    seed, weight,
                ):
                    print(
                        f"[spuv6-formal] [{index}/{total}] skip complete "
                        f"dataset={experiment['name']} weight={weight:g} "
                        f"seed={seed}",
                        flush=True,
                    )
                    continue
                command = [
                    args.python, str(train_script),
                    '--datapath', str(data_root) + '/',
                    '--test_data_path', str(data_root) + '/',
                    '--public_dataset', experiment['dataset'],
                    '--method', 'spuflexfairv6',
                    '--spuv6_weight_mode', 'manual',
                    '--penalty_weight', str(weight),
                    '--sample_ratio', str(experiment['ratio']),
                    '--sample_seed', str(seed),
                    '--seed', str(seed),
                    '--epoch', str(args.epochs),
                    '--num_workers', str(args.num_workers),
                    '--start_test_epoch', '100',
                    '--target_GPU', args.gpu,
                    '--fairness_amp', '0',
                    '--experiment_id', experiment['experiment_id'],
                ]
                print(
                    f"[spuv6-formal] [{index}/{total}] "
                    f"dataset={experiment['name']} weight={weight:g} "
                    f"seed={seed}",
                    flush=True,
                )
                subprocess.run(command, cwd=source_dir, check=True)

    print('[spuv6-formal] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
