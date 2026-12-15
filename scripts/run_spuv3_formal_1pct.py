#!/usr/bin/env python3
"""Run SPU-FlexFair v3 at 1% with pre-registered matched FedAvg floors."""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path


EXPERIMENT_ID = 'spuv3_adaptive_ea_partial_1pct_20261111'
FLOOR_EXPERIMENT_ID = 'spuv2_v2_20261108'
FORMAL_EPOCHS = 30
AUDIT_CONFIG = {
    'audit_seed': 1729,
    'audit_batch_size': 8,
    'audit_repeats': 2,
    'audit_confidence': 0.90,
    'audit_bootstrap_samples': 2000,
    'floor_temperature': 0.1,
}
MODEL_CONFIG = {
    'backbone': 'res2net50',
    'use_color_exchange': 1,
    'fairness_amp': 0,
}
V3_CONFIG = {
    'spuv3_ea_target_gap': 0.05,
    'spuv3_ea_hysteresis': 0.01,
    'spuv3_ea_dual_lr': 2.0,
    'spuv3_ea_min_weight': 0.0,
    'spuv3_ea_max_weight': 10.0,
    'spuv3_ea_initial_weight': 1.0,
    'spuv3_ea_ema_decay': 0.8,
    'spuv3_ea_warmup': 1,
    'spuv3_ea_point_signal': 0.25,
}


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
            f'[v3] GPU memory used={used} MiB; '
            f'waiting for <= {max_used_mib} MiB',
            flush=True,
        )
        time.sleep(60)


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition(':')
            if separator:
                values[key] = value
    return values


def _same_float(left, right, tolerance=1e-12):
    return abs(float(left) - float(right)) <= tolerance


def _matches_config(run_args, config):
    for key, expected in config.items():
        actual = run_args.get(key)
        if isinstance(expected, str):
            if actual != expected:
                return False
        elif isinstance(expected, int):
            if int(actual if actual is not None else -1) != expected:
                return False
        elif not _same_float(actual if actual is not None else 'nan', expected):
            return False
    return True


def _controller_complete(rows, epochs):
    if len(rows) != epochs:
        return False
    try:
        rounds = [int(row['audit_round']) for row in rows]
        finite_fields = (
            'train_ea', 'ea_lower', 'ea_upper', 'ea_ema',
            'controller_residual', 'ea_weight_previous', 'ea_weight',
            'worst_site_dice_lcb', 'floor_residual', 'floor_dual',
        )
        finite = all(
            math.isfinite(float(row[field]))
            for row in rows for field in finite_fields
        )
        next_round_flags = [row['has_next_round'] for row in rows]
        signal_sources = [row['signal_source'] for row in rows]
    except (KeyError, TypeError, ValueError):
        return False
    return (
        finite
        and rounds == list(range(1, epochs + 1))
        and next_round_flags == ['True'] * (epochs - 1) + ['False']
        and all(
            source in {
                'warmup', 'confidence_upper_violation',
                'confidence_lower_violation', 'point_upper_partial',
                'point_lower_partial', 'inside_target_band',
            }
            for source in signal_sources
        )
        and rows[-1]['effective_weight_next_round'] == ''
    )


def complete(run_root, seed, floor, epochs):
    if not run_root.exists():
        return False
    for global_csv in run_root.rglob('model/global.csv'):
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        run_args = read_args(global_csv.parent.parent)
        controller_path = global_csv.parent.parent / 'v3_controller.csv'
        if controller_path.is_file():
            with controller_path.open(newline='', encoding='utf-8') as handle:
                controller_rows = list(csv.DictReader(handle))
        else:
            controller_rows = []
        if (
            len(rows) == epochs
            and _controller_complete(controller_rows, epochs)
            and (global_csv.parent / 'epoch_1_PREC.csv').is_file()
            and (global_csv.parent / f'epoch_{epochs}_PREC.csv').is_file()
            and run_args.get('experiment_id') == EXPERIMENT_ID
            and run_args.get('method') in ('spuflexfairv3', 'spuflexfair_v3')
            and int(run_args.get('seed', '-1')) == seed
            and int(run_args.get('sample_seed', '-1')) == seed
            and float(run_args.get('sample_ratio', '-1')) == 0.01
            and int(run_args.get('epoch', '-1')) == epochs
            and int(run_args.get('com_round', '-1')) == 1
            and _matches_config(run_args, MODEL_CONFIG)
            and abs(float(run_args.get('spuv2_fixed_floor', 'nan')) - floor) < 1e-12
            and int(run_args.get('spuv2_audit_seed', '-1'))
            == AUDIT_CONFIG['audit_seed']
            and int(run_args.get('spuv2_audit_repeats', '-1'))
            == AUDIT_CONFIG['audit_repeats']
            and _same_float(
                run_args.get('spuv2_audit_confidence', 'nan'),
                AUDIT_CONFIG['audit_confidence'],
            )
            and int(run_args.get('spuv2_audit_bootstrap_samples', '-1'))
            == AUDIT_CONFIG['audit_bootstrap_samples']
            and _same_float(
                run_args.get('spuv2_floor_temperature', 'nan'),
                AUDIT_CONFIG['floor_temperature'],
            )
            and _matches_config(run_args, V3_CONFIG)
        ):
            return True
    return False


def matched_fedavg_checkpoints(output_root, seed, epochs):
    checkpoints = set()
    run_root = output_root / 'fedavg' / f's{seed}_w0'
    if not run_root.exists():
        return checkpoints
    for global_csv in run_root.rglob('model/global.csv'):
        with global_csv.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        model_dir = global_csv.parent
        run_args = read_args(model_dir.parent)
        checkpoint = model_dir / f'model_global-epoch={epochs}'
        if (
            len(rows) == epochs
            and (model_dir / 'epoch_1_PREC.csv').is_file()
            and (model_dir / f'epoch_{epochs}_PREC.csv').is_file()
            and checkpoint.is_file()
            and run_args.get('experiment_id') == FLOOR_EXPERIMENT_ID
            and run_args.get('method') == 'fedavg'
            and int(run_args.get('seed', '-1')) == seed
            and int(run_args.get('sample_seed', '-1')) == seed
            and _same_float(run_args.get('sample_ratio', -1), 0.01)
            and int(run_args.get('epoch', '-1')) == epochs
            and int(run_args.get('com_round', '-1')) == 1
            and _matches_config(run_args, {
                'backbone': MODEL_CONFIG['backbone'],
                'use_color_exchange': MODEL_CONFIG['use_color_exchange'],
            })
        ):
            checkpoints.add(checkpoint.resolve())
    return checkpoints


def load_floor(path, seed, valid_checkpoints):
    if not path.is_file():
        raise FileNotFoundError(f'missing pre-registered floor: {path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    metadata_valid = (
        data.get('sample_seed') == seed
        and _same_float(data.get('sample_ratio', -1), 0.01)
        and data.get('backbone') == MODEL_CONFIG['backbone']
        and int(data.get('use_color_exchange', -1))
        == MODEL_CONFIG['use_color_exchange']
        and int(data.get('audit_seed', -1)) == AUDIT_CONFIG['audit_seed']
        and int(data.get('audit_batch_size', -1))
        == AUDIT_CONFIG['audit_batch_size']
        and int(data.get('audit_repeats', -1))
        == AUDIT_CONFIG['audit_repeats']
        and _same_float(
            data.get('audit_confidence', 'nan'),
            AUDIT_CONFIG['audit_confidence'],
        )
        and int(data.get('audit_bootstrap_samples', -1))
        == AUDIT_CONFIG['audit_bootstrap_samples']
        and _same_float(
            data.get('floor_temperature', 'nan'),
            AUDIT_CONFIG['floor_temperature'],
        )
        and Path(data.get('checkpoint', '')).resolve() in valid_checkpoints
    )
    if not metadata_valid:
        raise ValueError(f'floor metadata does not match seed {seed}: {path}')
    floor = float(data['spuv2_fixed_floor'])
    if not math.isfinite(floor):
        raise ValueError(f'floor must be finite for seed {seed}: {path}')
    return floor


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
    parser.add_argument('--floor-root', default='')
    parser.add_argument('--max-gpu-used-mib', type=int, default=4000)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    data_root = Path(args.data_root).resolve()
    floor_root = (
        Path(args.floor_root).resolve() if args.floor_root
        else code_root / (
            'output/public_small_sample/r0p01/spuv2_formal_floors/'
            'spuv2_v2_20261108'
        )
    )
    output_root = code_root / 'output/public_small_sample/r0p01/spuflexfairv3'

    required = [
        data_root / 'Public_5/train/image/site_CVC',
        data_root / 'Public_5/train/image/site_KVA',
        data_root / 'Public_5/train/mask/site_CVC',
        data_root / 'Public_5/train/mask/site_KVA',
        data_root / 'Public_5/test/CVC_KVA/images',
        data_root / 'Public_5/test/CVC_KVA/masks',
    ]
    missing = [str(path) for path in required if not path.is_dir()]
    label_file = data_root / 'Public_5/test/test_mean.csv'
    metadata_files = [
        label_file,
        data_root / 'Public_5/train/train_mean_std.csv',
    ]
    missing.extend(str(path) for path in metadata_files if not path.is_file())
    if missing:
        parser.error('missing data directories: ' + ', '.join(missing))

    seeds = parse_csv(args.seeds, int)
    for index, seed in enumerate(seeds, start=1):
        valid_checkpoints = matched_fedavg_checkpoints(
            code_root / 'output/public_small_sample/r0p01',
            seed,
            args.epochs,
        )
        if not valid_checkpoints:
            raise RuntimeError(
                f'missing matched completed FedAvg checkpoint for seed {seed}'
            )
        floor = load_floor(
            floor_root / f'seed_{seed}.json', seed, valid_checkpoints
        )
        run_root = output_root / f's{seed}_wadaptive'
        if complete(run_root, seed, floor, args.epochs):
            print(f'[v3] [{index}/{len(seeds)}] skip complete seed={seed}')
            continue
        command = [
            args.python, str(train_script),
            '--datapath', str(data_root) + '/',
            '--test_data_path', str(data_root) + '/',
            '--method', 'spuflexfairv3',
            '--sample_ratio', '0.01',
            '--sample_seed', str(seed), '--seed', str(seed),
            '--spuv2_fixed_floor', str(floor),
            '--spuv2_audit_seed', str(AUDIT_CONFIG['audit_seed']),
            '--spuv2_audit_batch_size',
            str(AUDIT_CONFIG['audit_batch_size']),
            '--spuv2_audit_repeats', str(AUDIT_CONFIG['audit_repeats']),
            '--spuv2_audit_confidence', str(AUDIT_CONFIG['audit_confidence']),
            '--spuv2_audit_bootstrap_samples',
            str(AUDIT_CONFIG['audit_bootstrap_samples']),
            '--spuv2_floor_temperature',
            str(AUDIT_CONFIG['floor_temperature']),
            '--spuv3_ea_target_gap', str(V3_CONFIG['spuv3_ea_target_gap']),
            '--spuv3_ea_hysteresis', str(V3_CONFIG['spuv3_ea_hysteresis']),
            '--spuv3_ea_dual_lr', str(V3_CONFIG['spuv3_ea_dual_lr']),
            '--spuv3_ea_min_weight', str(V3_CONFIG['spuv3_ea_min_weight']),
            '--spuv3_ea_max_weight', str(V3_CONFIG['spuv3_ea_max_weight']),
            '--spuv3_ea_initial_weight',
            str(V3_CONFIG['spuv3_ea_initial_weight']),
            '--spuv3_ea_ema_decay', str(V3_CONFIG['spuv3_ea_ema_decay']),
            '--spuv3_ea_warmup', str(V3_CONFIG['spuv3_ea_warmup']),
            '--spuv3_ea_point_signal',
            str(V3_CONFIG['spuv3_ea_point_signal']),
            '--epoch', str(args.epochs),
            '--com_round', '1',
            '--num_workers', str(args.num_workers),
            '--start_test_epoch', '100', '--target_GPU', args.gpu,
            '--backbone', MODEL_CONFIG['backbone'],
            '--use_color_exchange', str(MODEL_CONFIG['use_color_exchange']),
            '--fairness_amp', str(MODEL_CONFIG['fairness_amp']),
            '--experiment_id', EXPERIMENT_ID,
        ]
        print(
            f'[v3] [{index}/{len(seeds)}] seed={seed} floor={floor:.12f}',
            flush=True,
        )
        if not args.dry_run:
            wait_for_gpu(args.gpu, args.max_gpu_used_mib)
            subprocess.run(command, cwd=source_dir, check=True)

    print('[v3] SPUV3_FORMAL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
