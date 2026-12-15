#!/usr/bin/env python3
"""Run SPU-FlexFair v4 on the paired v2 weight=3, 1% protocol."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


EXPERIMENT_ID = 'spuv4_cka_ea_grid_1pct_20261112'
V2_EXPERIMENT_ID = 'spuv2_v2_20261108'
FORMAL_EPOCHS = 30


def parse_seeds(raw):
    return [int(value.strip()) for value in raw.split(',') if value.strip()]


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition(':')
            if separator:
                values[key] = value
    return values


def complete(run_root, seed, floor, weight):
    if not run_root.exists():
        return False
    for global_csv in run_root.rglob('model/global.csv'):
        run_dir = global_csv.parent.parent
        audit_path = run_dir / 'v4_cka_audit.csv'
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if audit_path.is_file():
            with audit_path.open(newline='', encoding='utf-8') as handle:
                audit_rows = list(csv.DictReader(handle))
        else:
            audit_rows = []
        args = read_args(run_dir)
        if (
            len(rows) == FORMAL_EPOCHS
            and len(audit_rows) == FORMAL_EPOCHS
            and [int(row['round']) for row in audit_rows]
            == list(range(1, FORMAL_EPOCHS + 1))
            and args.get('experiment_id') == EXPERIMENT_ID
            and args.get('method') == 'spuflexfairv4'
            and args.get('spuv4_variant')
            == 'v2_safeguarded_layerwise_cka'
            and int(args.get('seed', '-1')) == seed
            and int(args.get('sample_seed', '-1')) == seed
            and float(args.get('sample_ratio', '-1')) == 0.01
            and float(args.get('penalty_weight', '-1')) == weight
            and abs(float(args.get('spuv2_fixed_floor', 'nan')) - floor)
            <= 1e-12
        ):
            return True
    return False


def wait_for_gpu(gpu, max_used_mib):
    while max_used_mib > 0:
        output = subprocess.check_output([
            'nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used',
            '--format=csv,noheader,nounits',
        ], text=True)
        used = max(int(line) for line in output.splitlines() if line.strip())
        if used <= max_used_mib:
            return
        print(
            f'[v4] GPU memory used={used} MiB; waiting for '
            f'<= {max_used_mib} MiB',
            flush=True,
        )
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--weight', type=float, required=True)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-gpu-used-mib', type=int, default=7000)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    data_root = Path(args.data_root).resolve()
    output_root = code_root / 'output/public_small_sample/r0p01'
    floor_root = (
        output_root / 'spuv2_formal_floors' / V2_EXPERIMENT_ID
    )
    seeds = parse_seeds(args.seeds)

    for index, seed in enumerate(seeds, start=1):
        floor_path = floor_root / f'seed_{seed}.json'
        if not floor_path.is_file():
            raise RuntimeError(f'missing paired v2 floor: {floor_path}')
        floor_data = json.loads(floor_path.read_text(encoding='utf-8'))
        if (
            floor_data.get('sample_seed') != seed
            or floor_data.get('sample_ratio') != 0.01
        ):
            raise RuntimeError(f'invalid paired v2 floor: {floor_path}')
        floor = float(floor_data['spuv2_fixed_floor'])
        run_root = output_root / 'spuflexfairv4' / f's{seed}_w{args.weight}'
        if complete(run_root, seed, floor, args.weight):
            print(f'[v4] [{index}/{len(seeds)}] skip seed={seed}', flush=True)
            continue

        command = [
            args.python, str(train_script),
            '--datapath', str(data_root) + '/',
            '--test_data_path', str(data_root) + '/',
            '--method', 'spuflexfairv4', '--sample_ratio', '0.01',
            '--sample_seed', str(seed), '--seed', str(seed),
            '--penalty_weight', str(args.weight),
            '--spuv2_fixed_floor', str(floor),
            '--epoch', str(FORMAL_EPOCHS), '--com_round', '1',
            '--num_workers', str(args.num_workers),
            '--start_test_epoch', '100', '--target_GPU', args.gpu,
            '--fairness_amp', '0', '--backbone', 'res2net50',
            '--use_color_exchange', '1', '--experiment_id', EXPERIMENT_ID,
        ]
        print(
            f'[v4] [{index}/{len(seeds)}] seed={seed} floor={floor:.12f}',
            flush=True,
        )
        print('[v4] ' + ' '.join(command), flush=True)
        if not args.dry_run:
            wait_for_gpu(args.gpu, args.max_gpu_used_mib)
            subprocess.run(command, cwd=source_dir, check=True)

    print('[v4] FORMAL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
