#!/usr/bin/env python3
"""Run the full-split, five-seed SPU-FlexFair v2 fundus experiment."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'spuv2_fundus_full_20261113'


def is_complete(run_root, epochs):
    for global_csv in run_root.rglob('model/global.csv') if run_root.exists() else []:
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        run_args = dict(
            line.partition(':')[::2]
            for line in args_path.read_text(encoding='utf-8').splitlines()
            if ':' in line
        )
        if len(rows) == epochs and run_args.get('experiment_id') == EXPERIMENT_ID:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--weight', type=float, default=3.0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--python', default=sys.executable)
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    seeds = [int(value) for value in args.seeds.split(',') if value.strip()]
    for index, seed in enumerate(seeds, 1):
        run_root = code_root / 'output/fundus_full/spuflexfairv2' / f's{seed}_w{args.weight}'
        if is_complete(run_root, args.epochs):
            print(f'[fundus] [{index}/{len(seeds)}] skip complete seed={seed}', flush=True)
            continue
        command = [
            args.python, str(train_script),
            '--datapath', args.data_root,
            '--test_data_path', args.data_root,
            '--public_dataset', 'fundus',
            '--method', 'spuflexfairv2',
            '--sample_ratio', '1',
            '--sample_seed', str(seed),
            '--seed', str(seed),
            '--penalty_weight', str(args.weight),
            '--epoch', str(args.epochs),
            '--num_workers', str(args.num_workers),
            '--start_test_epoch', '100',
            '--target_GPU', args.gpu,
            '--fairness_amp', '0',
            '--experiment_id', EXPERIMENT_ID,
        ]
        print(f'[fundus] [{index}/{len(seeds)}] seed={seed}', flush=True)
        subprocess.run(command, cwd=source_dir, check=True)
    print('[fundus] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
