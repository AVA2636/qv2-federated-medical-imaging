#!/usr/bin/env python3
"""Run paired FedAvg/FlexFair experiments over client-local data fractions."""

import argparse
import subprocess
import sys
import time
from pathlib import Path


def parse_csv(raw, cast):
    return [cast(value.strip()) for value in raw.split(',') if value.strip()]


def complete(result_root, method):
    new_format_method = method in (
        'fedavg', 'spuflexfairv2', 'spuflexfair_v2',
        'spuflexfairv3', 'spuflexfair_v3',
    )
    for global_csv in result_root.rglob('global.csv'):
        with global_csv.open(encoding='utf-8') as handle:
            rows = sum(1 for line in handle if line.strip())
        has_epoch_1 = (global_csv.parent / 'epoch_1_PREC.csv').is_file()
        has_epoch_30 = (global_csv.parent / 'epoch_30_PREC.csv').is_file()
        if new_format_method:
            is_complete = rows >= 30 and has_epoch_1 and has_epoch_30
        else:
            is_complete = rows >= 29 and has_epoch_30
        if is_complete:
            return True
    return False


def wait_for_gpu_capacity(max_used_mib):
    if max_used_mib <= 0:
        return
    while True:
        output = subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.used',
            '--format=csv,noheader,nounits',
        ], text=True)
        used_mib = int(output.splitlines()[0].strip())
        if used_mib <= max_used_mib:
            return
        print(f'GPU memory used={used_mib} MiB; waiting for <= {max_used_mib} MiB', flush=True)
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True,
                        help='Directory containing Public_5/')
    parser.add_argument('--ratios', default='0.01,0.05,0.1,0.25,0.5,1.0')
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--weights', default='2,3,4,5,6,7,8,9,10')
    parser.add_argument('--methods', default='fedavg,flexfair,spuflexfair')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--max-gpu-used-mib', type=int, default=0,
                        help='Wait before each job until GPU memory usage is at or below this value')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    code_root = Path(__file__).resolve().parents[1]
    source_dir = code_root / 'src'
    train_script = source_dir / 'FedPublicTrain.py'
    data_root = Path(args.data_root).resolve()
    required = [
        data_root / 'Public_5/train/image/site_CVC',
        data_root / 'Public_5/train/image/site_KVA',
        data_root / 'Public_5/test/CVC_KVA/images',
    ]
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        parser.error('missing data directories: ' + ', '.join(missing))

    ratios = parse_csv(args.ratios, float)
    seeds = parse_csv(args.seeds, int)
    weights = parse_csv(args.weights, float)
    methods = [value.strip() for value in args.methods.split(',') if value.strip()]
    jobs = []
    for ratio in ratios:
        ratio_tag = format(ratio, '.6g').replace('.', 'p')
        for seed in seeds:
            for method in methods:
                method_weights = weights if method in (
                    'flexfair', 'spuflexfair', 'spuflexfairv2', 'spuflexfair_v2'
                ) else [0.0]
                for weight in method_weights:
                    jobs.append((method, ratio, seed, weight, ratio_tag))

    for index, (method, ratio, seed, weight, ratio_tag) in enumerate(jobs, start=1):
        # FedPublicTrain stores FedAvg's integer zero as "w0" and argparse
        # FlexFair weights as floats such as "w2.0".
        if method in ('spuflexfairv3', 'spuflexfair_v3'):
            weight_tag = 'adaptive'
        elif method in (
            'flexfair', 'spuflexfair', 'spuflexfairv2', 'spuflexfair_v2'
        ):
            weight_tag = str(float(weight))
        else:
            weight_tag = '0'
        result_root = (code_root / 'output/public_small_sample' / f'r{ratio_tag}' /
                       method / f's{seed}_w{weight_tag}')
        if complete(result_root, method):
            print(f'[{index}/{len(jobs)}] SKIP complete {method=} {ratio=} {seed=} {weight=}')
            continue
        command = [
            args.python, str(train_script), '--datapath', str(data_root) + '/',
            '--test_data_path', str(data_root) + '/', '--method', method,
            '--sample_ratio', str(ratio), '--sample_seed', str(seed),
            '--seed', str(seed), '--epoch', str(args.epochs),
            '--num_workers', str(args.num_workers), '--start_test_epoch', '100',
            '--target_GPU', args.gpu,
        ]
        if method in ('flexfair', 'spuflexfair', 'spuflexfairv2', 'spuflexfair_v2'):
            command.extend(['--penalty_weight', str(weight)])
        if method == 'fedavg':
            command.extend(['--save_final_global_checkpoint', '1'])
        print(f'[{index}/{len(jobs)}] RUN {method=} {ratio=} {seed=} {weight=}', flush=True)
        if not args.dry_run:
            wait_for_gpu_capacity(args.max_gpu_used_mib)
            subprocess.run(command, cwd=source_dir, check=True)


if __name__ == '__main__':
    main()
