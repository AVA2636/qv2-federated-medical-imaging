#!/usr/bin/env python3
"""Summarize v3 and append it to the matched nine-method 1% results."""

import argparse
import csv
import math
import statistics
from pathlib import Path


EXPERIMENT_ID = 'spuv3_adaptive_ea_partial_1pct_20261111'
FORMAL_EPOCHS = 30
METRICS = ('mean_dice', 'worst_site_dice', 'ea')
T95_DF4 = 2.776
EXPECTED_FLOAT_ARGS = {
    'spuv2_audit_confidence': 0.90,
    'spuv2_floor_temperature': 0.1,
    'spuv3_ea_target_gap': 0.05,
    'spuv3_ea_hysteresis': 0.01,
    'spuv3_ea_dual_lr': 2.0,
    'spuv3_ea_min_weight': 0.0,
    'spuv3_ea_max_weight': 10.0,
    'spuv3_ea_initial_weight': 1.0,
    'spuv3_ea_ema_decay': 0.8,
}
EXPECTED_INT_ARGS = {
    'epoch': FORMAL_EPOCHS,
    'com_round': 1,
    'spuv2_audit_seed': 1729,
    'spuv2_audit_batch_size': 8,
    'spuv2_audit_repeats': 2,
    'spuv2_audit_bootstrap_samples': 2000,
    'spuv3_ea_warmup': 1,
    'use_color_exchange': 1,
    'fairness_amp': 0,
}
EXPECTED_STRING_ARGS = {'backbone': 'res2net50'}
EXPECTED_FLOAT_ARGS['spuv3_ea_point_signal'] = 0.25


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition(':')
            if separator:
                values[key] = value
    return values


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames=None):
    if not rows:
        raise ValueError(f'cannot write empty CSV: {path}')
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames or list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def formal_config_matches(args, controller_rows):
    if len(controller_rows) != FORMAL_EPOCHS:
        return False
    try:
        float_matches = all(
            abs(float(args[key]) - expected) <= 1e-12
            for key, expected in EXPECTED_FLOAT_ARGS.items()
        )
        int_matches = all(
            int(args[key]) == expected
            for key, expected in EXPECTED_INT_ARGS.items()
        )
        string_matches = all(
            args[key] == expected
            for key, expected in EXPECTED_STRING_ARGS.items()
        )
        rounds = [int(row['audit_round']) for row in controller_rows]
        finite_floor = math.isfinite(float(args['spuv2_fixed_floor']))
        finite_controller = all(
            math.isfinite(float(row[field]))
            for row in controller_rows
            for field in (
                'train_ea', 'ea_lower', 'ea_upper', 'ea_ema',
                'controller_residual', 'ea_weight_previous', 'ea_weight',
                'worst_site_dice_lcb', 'floor_residual', 'floor_dual',
            )
        )
        next_round_flags = [row['has_next_round'] for row in controller_rows]
        signal_sources = [row['signal_source'] for row in controller_rows]
    except (KeyError, TypeError, ValueError):
        return False
    return (
        float_matches and int_matches and string_matches
        and finite_floor and finite_controller
        and rounds == list(range(1, FORMAL_EPOCHS + 1))
        and next_round_flags == ['True'] * (FORMAL_EPOCHS - 1) + ['False']
        and all(
            source in {
                'warmup', 'confidence_upper_violation',
                'confidence_lower_violation', 'point_upper_partial',
                'point_lower_partial', 'inside_target_band',
            }
            for source in signal_sources
        )
        and controller_rows[-1]['effective_weight_next_round'] == ''
    )


def find_v3_run(run_root, seed):
    candidates = []
    for path in run_root.rglob('model/global.csv'):
        args = read_args(path.parent.parent)
        controller_path = path.parent.parent / 'v3_controller.csv'
        controller_rows = (
            read_csv(controller_path) if controller_path.is_file() else []
        )
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (
            len(rows) == FORMAL_EPOCHS
            and formal_config_matches(args, controller_rows)
            and (path.parent / 'epoch_1_PREC.csv').is_file()
            and (path.parent / f'epoch_{FORMAL_EPOCHS}_PREC.csv').is_file()
            and args.get('experiment_id') == EXPERIMENT_ID
            and args.get('method') in ('spuflexfairv3', 'spuflexfair_v3')
            and int(args.get('seed', '-1')) == seed
            and int(args.get('sample_seed', '-1')) == seed
            and float(args.get('sample_ratio', '-1')) == 0.01
        ):
            candidates.append((path.stat().st_mtime, path, rows))
    return max(candidates, default=None)


def final_record(seed, path, rows):
    overall, cvc, kvasir = map(float, rows[-1][:3])
    return {
        'method': 'spuflexfairv3',
        'weight': 'adaptive',
        'seed': seed,
        'mean_dice': overall,
        'worst_site_dice': min(cvc, kvasir),
        'ea': max(abs(cvc - overall), abs(kvasir - overall)),
        'source': str(path),
    }


def summary_record(rows):
    item = {'method': 'spuflexfairv3', 'weight': 'adaptive', 'seeds': 5}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        item[f'{metric}_mean'] = statistics.fmean(values)
        item[f'{metric}_sd'] = statistics.stdev(values)
    return item


def paired_summary_records(rows):
    grouped = {}
    for row in rows:
        key = (row['baseline_method'], row['baseline_weight'])
        grouped.setdefault(key, []).append(row)

    summary = []
    for (method, weight), group in sorted(grouped.items()):
        if sorted(int(row['seed']) for row in group) != list(range(5)):
            raise RuntimeError(
                f'unmatched paired seeds for {method} weight={weight}'
            )
        item = {
            'baseline_method': method,
            'baseline_weight': weight,
            'seeds': 5,
        }
        for metric in METRICS:
            key = f'{metric}_diff_v3_minus_baseline'
            values = [float(row[key]) for row in group]
            mean = statistics.fmean(values)
            sd = statistics.stdev(values)
            margin = T95_DF4 * sd / math.sqrt(len(values))
            item[f'{metric}_diff_mean'] = mean
            item[f'{metric}_diff_sd'] = sd
            item[f'{metric}_diff_ci_low'] = mean - margin
            item[f'{metric}_diff_ci_high'] = mean + margin
        summary.append(item)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True,
                        help='output/public_small_sample/r0p01 directory')
    parser.add_argument('--baseline-results', required=True,
                        help='nine_method_1pct_20261109 results directory')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    root = Path(args.root)
    baseline = Path(args.baseline_results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    v3_rows = []
    for seed in range(5):
        found = find_v3_run(
            root / 'spuflexfairv3' / f's{seed}_wadaptive', seed
        )
        if found is None:
            raise RuntimeError(f'missing formal v3 result for seed {seed}')
        _, path, rows = found
        v3_rows.append(final_record(seed, path, rows))

    v3_summary = summary_record(v3_rows)
    write_csv(out / 'spuv3_runs_epoch30.csv', v3_rows)
    write_csv(out / 'spuv3_summary_epoch30.csv', [v3_summary])

    baseline_runs = read_csv(baseline / 'nine_method_runs_epoch30.csv')
    baseline_summary = read_csv(baseline / 'nine_method_summary_epoch30.csv')
    write_csv(
        out / 'ten_method_runs_epoch30.csv',
        baseline_runs + v3_rows,
        fieldnames=list(baseline_runs[0]),
    )
    write_csv(
        out / 'ten_method_summary_epoch30.csv',
        baseline_summary + [v3_summary],
        fieldnames=list(baseline_summary[0]),
    )

    v3_by_seed = {row['seed']: row for row in v3_rows}
    paired = []
    for row in baseline_runs:
        seed = int(row['seed'])
        item = {
            'baseline_method': row['method'],
            'baseline_weight': row['weight'],
            'seed': seed,
        }
        for metric in METRICS:
            item[f'{metric}_diff_v3_minus_baseline'] = (
                float(v3_by_seed[seed][metric]) - float(row[metric])
            )
        paired.append(item)
    write_csv(out / 'v3_paired_vs_nine.csv', paired)
    write_csv(
        out / 'v3_paired_vs_nine_summary.csv',
        paired_summary_records(paired),
    )
    print(f'v3_runs=5 combined_runs={len(baseline_runs) + 5} out={out}')


if __name__ == '__main__':
    main()
