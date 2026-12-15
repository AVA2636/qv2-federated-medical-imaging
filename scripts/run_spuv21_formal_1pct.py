#!/usr/bin/env python3
"""Run the pre-registered SPU-FlexFair v2-1 polyp 1% experiment."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'spuv21_polyp_1pct_w3_20261114'
FLOOR_EXPERIMENT_ID = 'spuv2_v2_20261108'


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def complete(run_root, seed, weight, epochs):
    for global_csv in run_root.rglob('model/global.csv') if run_root.exists() else []:
        run_dir = global_csv.parent.parent
        args_path = run_dir / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (
                len(rows) == epochs
                and values.get('experiment_id') == EXPERIMENT_ID
                and values.get('method') == 'spuflexfairv21'
                and int(values.get('seed', '-1')) == seed
                and int(values.get('sample_seed', '-1')) == seed
                and abs(float(values.get('sample_ratio', 'nan')) - 0.01) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan')) - weight) < 1e-12):
            return True
    return False


def load_floor(floor_root, seed):
    floor_path = floor_root / f'seed_{seed}.json'
    if not floor_path.is_file():
        raise FileNotFoundError(f'missing matched v2 floor: {floor_path}')
    data = json.loads(floor_path.read_text(encoding='utf-8'))
    if (
            data.get('sample_seed') != seed
            or data.get('sample_ratio') != 0.01
            or data.get('audit_seed') != 1729
            or data.get('audit_repeats') != 2
            or data.get('audit_confidence') != 0.90):
        raise ValueError(f'incompatible matched v2 floor: {floor_path}')
    return float(data['spuv2_fixed_floor'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--weight', type=float, default=3.0)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()

    if args.epochs != 30:
        raise ValueError('the formal protocol is pre-registered for 30 epochs')
    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    data_root = Path(args.data_root).resolve()
    output_root = code_root / 'output/public_small_sample/r0p01'
    floor_root = (
        output_root / 'spuv2_formal_floors' / FLOOR_EXPERIMENT_ID
    )
    seeds = [int(value) for value in args.seeds.split(',') if value.strip()]

    for index, seed in enumerate(seeds, 1):
        floor = load_floor(floor_root, seed)
        run_root = (
            output_root / 'spuflexfairv21'
            / f's{seed}_w{args.weight}'
        )
        if complete(run_root, seed, args.weight, args.epochs):
            print(
                f'[{index}/{len(seeds)}] skip complete seed={seed}',
                flush=True,
            )
            continue
        command = [
            args.python, str(train_script),
            '--datapath', str(data_root) + '/',
            '--test_data_path', str(data_root) + '/',
            '--public_dataset', 'polyp',
            '--method', 'spuflexfairv21',
            '--sample_ratio', '0.01',
            '--sample_seed', str(seed),
            '--seed', str(seed),
            '--penalty_weight', str(args.weight),
            '--spuv2_fixed_floor', str(floor),
            '--epoch', str(args.epochs),
            '--num_workers', str(args.num_workers),
            '--start_test_epoch', '100',
            '--target_GPU', args.gpu,
            '--fairness_amp', '0',
            '--experiment_id', EXPERIMENT_ID,
        ]
        print(
            f'[{index}/{len(seeds)}] seed={seed} floor={floor:.12f}',
            flush=True,
        )
        subprocess.run(command, cwd=source_dir, check=True)

    print('SPUV21_FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
