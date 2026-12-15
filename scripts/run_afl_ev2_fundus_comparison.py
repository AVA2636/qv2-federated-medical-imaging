#!/usr/bin/env python3
"""Select AFL/EV2 hyperparameters on held-out fundus validation, then retrain."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


EXPERIMENT_ID = 'afl_ev2_heldout_20261116'
AFL_ETAS = (0.5, 1.0, 2.0, 4.0, 8.0)
EV2_WEIGHTS = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
TUNING_SEEDS = (0, 1, 2)
FORMAL_SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 30


def run_root(code_root, stage, method, value, seed):
    label = f'eta{value:g}' if method == 'afl' else f'weight{value:g}'
    return code_root / 'output' / EXPERIMENT_ID / stage / label / method / f's{seed}_w{0 if method == "afl" else value}'


def find_result(code_root, stage, method, value, seed):
    root = run_root(code_root, stage, method, value, seed)
    for global_csv in root.rglob('model/global.csv') if root.exists() else ():
        args_path = global_csv.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        args = dict(line.split(':', 1) for line in args_path.read_text().splitlines() if ':' in line)
        expected = {
            'experiment_id': EXPERIMENT_ID,
            'public_dataset': 'fundus',
            'method': method,
            'seed': str(seed),
            'sample_seed': str(seed),
            'epoch': str(EPOCHS),
            'fundus_train_only': '1' if stage == 'validation' else '0',
            'fundus_eval_split': 'val' if stage == 'validation' else 'test',
            'batch_size': '32',
            'fairness_step': '8',
            'fedavg_match_spuv2_budget': '1',
        }
        if any(args.get(key) != wanted for key, wanted in expected.items()):
            continue
        parameter = 'afl_eta' if method == 'afl' else 'penalty_weight'
        if abs(float(args.get(parameter, 'nan')) - value) > 1e-12:
            continue
        with global_csv.open(newline='') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if len(rows) != EPOCHS or len(rows[-1]) < 5:
            continue
        if not (global_csv.parent / f'epoch_{EPOCHS}_PREC.csv').is_file():
            continue
        scores = [float(item) for item in rows[-1][:5]]
        if not all(0 <= item <= 1 for item in scores):
            continue
        return {'dice': scores[0], 'worst': min(scores[1:4]), 'ea': scores[4]}
    return None


def command(code_root, data_root, stage, method, value, seed, python):
    output_root = run_root(code_root, stage, method, value, seed).parents[1]
    cmd = [
        python, str(code_root / 'src/FedPublicTrain.py'),
        '--datapath', str(data_root) + '/',
        '--test_data_path', str(data_root) + '/',
        '--public_dataset', 'fundus', '--method', method,
        '--sample_ratio', '1', '--sample_seed', str(seed), '--seed', str(seed),
        '--epoch', str(EPOCHS), '--batch_size', '32',
        '--num_workers', '0', '--start_test_epoch', '100',
        '--fairness_step', '8', '--fedavg_match_spuv2_budget', '1',
        '--fairness_amp', '0', '--target_GPU', '0',
        '--fundus_train_only', '1' if stage == 'validation' else '0',
        '--fundus_eval_split', 'val' if stage == 'validation' else 'test',
        '--run_output_root', str(output_root), '--experiment_id', EXPERIMENT_ID,
    ]
    if method == 'afl':
        cmd += ['--penalty_weight', '0', '--afl_eta', str(value)]
    else:
        cmd += ['--penalty_weight', str(value)]
    return cmd


def run_job(code_root, data_root, stage, method, value, seed, python):
    if find_result(code_root, stage, method, value, seed):
        print(f'SKIP {stage} {method} {value:g} seed={seed}', flush=True)
        return
    log_root = code_root / 'logs' / EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)
    label = f'{stage}_{method}_{value:g}_s{seed}'
    print(f'START {label}', flush=True)
    with (log_root / f'{label}.log').open('a', encoding='utf-8') as log:
        result = subprocess.run(
            command(code_root, data_root, stage, method, value, seed, python),
            cwd=code_root / 'src', stdout=log, stderr=subprocess.STDOUT,
        )
    if result.returncode or not find_result(code_root, stage, method, value, seed):
        raise RuntimeError(f'{label} failed (exit {result.returncode}); see {log_root / (label + ".log")}')
    print(f'DONE {label}', flush=True)


def summarize(code_root, stage, method, value, seeds):
    runs = [find_result(code_root, stage, method, value, seed) for seed in seeds]
    if any(run is None for run in runs):
        raise RuntimeError(f'incomplete {stage} {method} {value:g}')
    return {metric: statistics.mean(run[metric] for run in runs)
            for metric in ('dice', 'worst', 'ea')}


def select(code_root, method, values):
    scores = {value: summarize(code_root, 'validation', method, value, TUNING_SEEDS)
              for value in values}
    # Predeclared rule: minimize EA among models retaining at least 95% of
    # this method's best validation Dice; use worst-site Dice as a tie-breaker.
    dice_floor = 0.95 * max(score['dice'] for score in scores.values())
    eligible = [value for value in values if scores[value]['dice'] >= dice_floor]
    choice = min(eligible, key=lambda value: (
        scores[value]['ea'], -scores[value]['worst'], -scores[value]['dice'], value
    ))
    print(f'SELECT {method} {choice:g} validation={scores[choice]} floor={dice_floor:.4f}', flush=True)
    return choice, scores, dice_floor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--stage', choices=('all', 'validation', 'formal'), default='all')
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    grids = {'afl': AFL_ETAS, 'ev2': EV2_WEIGHTS}

    if args.stage in ('all', 'validation'):
        for method, values in grids.items():
            for value in values:
                for seed in TUNING_SEEDS:
                    run_job(code_root, data_root, 'validation', method, value, seed, args.python)

    selections = {method: select(code_root, method, values)
                  for method, values in grids.items()}
    report_path = code_root / 'output' / EXPERIMENT_ID / 'selection.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        method: {'selected': selected, 'validation': scores, 'dice_floor': floor}
        for method, (selected, scores, floor) in selections.items()
    }, indent=2), encoding='utf-8')

    if args.stage in ('all', 'formal'):
        for method, (selected, _, _) in selections.items():
            for seed in FORMAL_SEEDS:
                run_job(code_root, data_root, 'formal', method, selected, seed, args.python)
        report = {method: summarize(code_root, 'formal', method, selected, FORMAL_SEEDS)
                  for method, (selected, _, _) in selections.items()}
        (report_path.parent / 'formal_summary.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
        print(f'FORMAL_COMPLETE {report}', flush=True)


if __name__ == '__main__':
    main()
