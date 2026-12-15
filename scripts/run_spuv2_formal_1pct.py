#!/usr/bin/env python3
"""Run the paired 1% FedAvg baseline and SPU-FlexFair v2 formal grid."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path


EXPERIMENT_ID = 'spuv2_v2_20261108'


def parse_csv(raw, cast):
    return [cast(value.strip()) for value in raw.split(',') if value.strip()]


def wait_for_gpu(gpu, max_used_mib):
    while max_used_mib > 0:
        output = subprocess.check_output([
            'nvidia-smi', f'--id={gpu}', '--query-gpu=memory.used',
            '--format=csv,noheader,nounits',
        ], text=True)
        used = max(int(line.strip()) for line in output.splitlines() if line.strip())
        if used <= max_used_mib:
            return
        print(
            f'[queue] GPU memory used={used} MiB; waiting for <= {max_used_mib} MiB',
            flush=True,
        )
        time.sleep(60)


def read_args(run_dir):
    args_path = run_dir / 'args.txt'
    if not args_path.is_file():
        return {}
    values = {}
    for line in args_path.read_text(encoding='utf-8').splitlines():
        key, separator, value = line.partition(':')
        if separator:
            values[key] = value
    return values


def complete_runs(run_root, expected_floor=None, require_checkpoint=False):
    completed = []
    if not run_root.exists():
        return completed
    for global_csv in run_root.rglob('model/global.csv'):
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        model_dir = global_csv.parent
        run_dir = model_dir.parent
        run_args = read_args(run_dir)
        valid = (
            len(rows) == 30
            and (model_dir / 'epoch_1_PREC.csv').is_file()
            and (model_dir / 'epoch_30_PREC.csv').is_file()
            and run_args.get('experiment_id') == EXPERIMENT_ID
        )
        if expected_floor is not None:
            try:
                actual_floor = float(run_args.get('spuv2_fixed_floor', 'nan'))
            except ValueError:
                actual_floor = float('nan')
            valid = valid and abs(actual_floor - expected_floor) <= 1e-12
        checkpoint = model_dir / 'model_global-epoch=30'
        if require_checkpoint:
            valid = valid and checkpoint.is_file()
        if valid:
            completed.append((global_csv.stat().st_mtime, run_dir, checkpoint))
    return sorted(completed)


def run(command, cwd, gpu, max_used_mib, dry_run):
    print('[queue] ' + ' '.join(map(str, command)), flush=True)
    if dry_run:
        return
    wait_for_gpu(gpu, max_used_mib)
    subprocess.run(command, cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--max-gpu-used-mib', type=int, default=4000)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    audit_script = code_root / 'scripts/audit_spuv2_fedavg_floor.py'
    data_root = Path(args.data_root).resolve()
    output_root = code_root / 'output/public_small_sample/r0p01'
    floor_root = output_root / 'spuv2_formal_floors' / EXPERIMENT_ID
    floor_root.mkdir(parents=True, exist_ok=True)
    seeds = parse_csv(args.seeds, int)
    weights = parse_csv(args.weights, float)

    floors = {}
    for seed in seeds:
        fedavg_root = output_root / 'fedavg' / f's{seed}_w0'
        completed = complete_runs(fedavg_root, require_checkpoint=True)
        if not completed:
            command = [
                args.python, str(train_script),
                '--datapath', str(data_root) + '/',
                '--test_data_path', str(data_root) + '/',
                '--method', 'fedavg', '--sample_ratio', '0.01',
                '--sample_seed', str(seed), '--seed', str(seed),
                '--epoch', str(args.epochs), '--num_workers', str(args.num_workers),
                '--start_test_epoch', '100', '--target_GPU', args.gpu,
                '--save_final_global_checkpoint', '1',
                '--experiment_id', EXPERIMENT_ID,
            ]
            run(
                command, source_dir, args.gpu,
                args.max_gpu_used_mib, args.dry_run,
            )
            if not args.dry_run:
                completed = complete_runs(fedavg_root, require_checkpoint=True)
        if args.dry_run:
            continue
        if not completed:
            raise RuntimeError(f'FedAvg seed {seed} did not produce a complete run')

        checkpoint = completed[-1][2]
        floor_path = floor_root / f'seed_{seed}.json'
        floor_valid = False
        if floor_path.is_file():
            floor_data = json.loads(floor_path.read_text(encoding='utf-8'))
            floor_valid = (
                floor_data.get('checkpoint') == str(checkpoint.resolve())
                and floor_data.get('sample_seed') == seed
                and floor_data.get('sample_ratio') == 0.01
                and floor_data.get('backbone') == 'res2net50'
                and floor_data.get('use_color_exchange') == 1
                and floor_data.get('audit_seed') == 1729
                and floor_data.get('audit_batch_size') == 8
                and floor_data.get('audit_repeats') == 2
                and floor_data.get('audit_confidence') == 0.90
                and floor_data.get('audit_bootstrap_samples') == 2000
                and floor_data.get('floor_temperature') == 0.1
            )
        if not floor_valid:
            command = [
                args.python, str(audit_script), '--checkpoint', str(checkpoint),
                '--datapath', str(data_root) + '/', '--sample-ratio', '0.01',
                '--sample-seed', str(seed), '--device', f'cuda:{args.gpu}',
                '--audit-seed', '1729', '--audit-batch-size', '8',
                '--audit-repeats', '2', '--audit-confidence', '0.90',
                '--audit-bootstrap-samples', '2000',
                '--floor-temperature', '0.1', '--backbone', 'res2net50',
                '--use-color-exchange', '1',
                '--output', str(floor_path),
            ]
            run(
                command, source_dir, args.gpu,
                args.max_gpu_used_mib, args.dry_run,
            )
        floor_data = json.loads(floor_path.read_text(encoding='utf-8'))
        floors[seed] = float(floor_data['spuv2_fixed_floor'])
        print(f'[queue] seed={seed} fixed_floor={floors[seed]:.12f}', flush=True)

    if args.dry_run:
        print('[queue] dry run stops before v2 because floors do not exist yet', flush=True)
        return

    total = len(seeds) * len(weights)
    index = 0
    for seed in seeds:
        for weight in weights:
            index += 1
            floor = floors[seed]
            run_root = output_root / 'spuflexfairv2' / f's{seed}_w{weight}'
            if complete_runs(run_root, expected_floor=floor):
                print(
                    f'[queue] [{index}/{total}] skip complete seed={seed} weight={weight}',
                    flush=True,
                )
                continue
            command = [
                args.python, str(train_script),
                '--datapath', str(data_root) + '/',
                '--test_data_path', str(data_root) + '/',
                '--method', 'spuflexfairv2', '--sample_ratio', '0.01',
                '--sample_seed', str(seed), '--seed', str(seed),
                '--penalty_weight', str(weight), '--spuv2_fixed_floor', str(floor),
                '--epoch', str(args.epochs), '--num_workers', str(args.num_workers),
                '--start_test_epoch', '100', '--target_GPU', args.gpu,
                '--fairness_amp', '0', '--experiment_id', EXPERIMENT_ID,
            ]
            print(f'[queue] [{index}/{total}] seed={seed} weight={weight}', flush=True)
            run(
                command, source_dir, args.gpu,
                args.max_gpu_used_mib, args.dry_run,
            )

    print('[queue] FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
