#!/usr/bin/env python3
"""Run the MICCAI 2024 Fed-LWR baseline on the matched 1% protocol."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'fedlwr_miccai2024_1pct_20261112'
FORMAL_EPOCHS = 30


def parse_csv(raw, cast):
    return [cast(value.strip()) for value in raw.split(',') if value.strip()]


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition(':')
            if separator:
                values[key] = value
    return values


def complete(run_root, seed, epochs=FORMAL_EPOCHS):
    if not run_root.exists():
        return False
    for global_csv in run_root.rglob('model/global.csv'):
        run_dir = global_csv.parent.parent
        audit = run_dir / 'fedlwr_audit.csv'
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if audit.is_file():
            with audit.open(newline='', encoding='utf-8') as handle:
                audit_rows = list(csv.DictReader(handle))
        else:
            audit_rows = []
        args = read_args(run_dir)
        if (
            len(rows) == epochs
            and len(audit_rows) == epochs
            and [int(row['round']) for row in audit_rows]
            == list(range(1, epochs + 1))
            and (global_csv.parent / 'epoch_1_PREC.csv').is_file()
            and (global_csv.parent / f'epoch_{epochs}_PREC.csv').is_file()
            and args.get('experiment_id') == EXPERIMENT_ID
            and args.get('method') == 'fedlwr'
            and args.get('fedlwr_variant')
            == 'official_layerwise_cka_full_sample'
            and int(args.get('seed', '-1')) == seed
            and int(args.get('sample_seed', '-1')) == seed
            and float(args.get('sample_ratio', '-1')) == 0.01
            and int(args.get('epoch', '-1')) == epochs
            and int(args.get('com_round', '-1')) == 1
            and int(args.get('fairness_step', '-1')) == 8
            and int(args.get('fedavg_match_spuv2_budget', '0')) == 1
            and args.get('backbone') == 'res2net50'
        ):
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument(
        '--epochs', type=int, choices=(FORMAL_EPOCHS,), default=FORMAL_EPOCHS
    )
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--max-steps-per-epoch', type=int, default=0)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    data_root = Path(args.data_root).resolve()
    output_root = code_root / 'output/public_small_sample/r0p01/fedlwr'
    seeds = parse_csv(args.seeds, int)

    for index, seed in enumerate(seeds, start=1):
        run_root = output_root / f's{seed}_w0'
        if complete(run_root, seed, args.epochs):
            print(f'[Fed-LWR] [{index}/{len(seeds)}] skip seed={seed}', flush=True)
            continue
        command = [
            args.python, str(train_script),
            '--datapath', str(data_root) + '/',
            '--test_data_path', str(data_root) + '/',
            '--method', 'fedlwr', '--sample_ratio', '0.01',
            '--sample_seed', str(seed), '--seed', str(seed),
            '--epoch', str(args.epochs), '--com_round', '1',
            '--num_workers', str(args.num_workers),
            '--start_test_epoch', '100', '--target_GPU', args.gpu,
            '--fairness_step', '8', '--fedavg_match_spuv2_budget', '1',
            '--max_steps_per_epoch', str(args.max_steps_per_epoch),
            '--backbone', 'res2net50', '--use_color_exchange', '1',
            '--experiment_id', EXPERIMENT_ID,
        ]
        print(f'[Fed-LWR] [{index}/{len(seeds)}] seed={seed}', flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=source_dir, check=True)
    print('[Fed-LWR] FORMAL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
