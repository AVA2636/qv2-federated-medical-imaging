#!/usr/bin/env python3
"""Summarize the matched nine-method polyp 1% formal comparison."""

import argparse
import csv
import math
import statistics
from pathlib import Path


T95_DF4 = 2.776
HUANG_METHODS = ('afl', 'qffl', 'fedmgda', 'fcfl', 'fedheal', 'fedce')
EXPERIMENTS = {
    'fedavg': 'spuv2_v2_20261108',
    'flexfair': 'flexfair_comparison_20261108',
    'spuflexfairv2': 'spuv2_v2_20261108',
    **{method: 'huang_fairness_1pct_20261109' for method in HUANG_METHODS},
}


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition(':')
            if separator:
                values[key] = value
    return values


def find_formal_run(run_root, method):
    candidates = []
    for path in run_root.rglob('model/global.csv'):
        run_args = read_args(path.parent.parent)
        if run_args.get('experiment_id') != EXPERIMENTS[method]:
            continue
        if run_args.get('method') not in (method, 'spuflexfair_v2'):
            continue
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        requires_epoch_1 = method != 'flexfair'
        if (
            len(rows) != 30
            or not (path.parent / 'epoch_30_PREC.csv').is_file()
            or (requires_epoch_1 and not (path.parent / 'epoch_1_PREC.csv').is_file())
        ):
            continue
        if method in HUANG_METHODS and not (
            run_args.get('performance_fair_variant') == 'task_adapted_huang2024'
            and run_args.get('fairness_step') == '8'
            and run_args.get('fedavg_match_spuv2_budget') == '1'
        ):
            continue
        candidates.append((path.stat().st_mtime, path, rows, run_args))
    return max(candidates, default=None)


def final_record(method, weight, path, rows, run_args):
    overall, cvc, kvasir = map(float, rows[-1][:3])
    client_center = statistics.fmean((cvc, kvasir))
    return {
        'method': method,
        'weight': weight,
        'seed': int(run_args['seed']),
        'mean_dice': overall,
        'worst_site_dice': min(cvc, kvasir),
        'ea': max(abs(cvc - overall), abs(kvasir - overall)),
        'client_ea': max(
            abs(cvc - client_center), abs(kvasir - client_center)
        ),
        'source': str(path),
    }


def mean_sd(values):
    return statistics.fmean(values), statistics.stdev(values)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for method in EXPERIMENTS:
        for run_root in sorted((root / method).glob('s[0-4]_w*')):
            found = find_formal_run(run_root, method)
            if found is None:
                continue
            _, path, rows, run_args = found
            weight = 0.0 if method == 'fedavg' or method in HUANG_METHODS else float(
                run_args['penalty_weight']
            )
            records.append(final_record(method, weight, path, rows, run_args))

    expected = {'fedavg': 5, 'flexfair': 45, 'spuflexfairv2': 45}
    expected.update({method: 5 for method in HUANG_METHODS})
    actual = {
        method: sum(row['method'] == method for row in records)
        for method in expected
    }
    if actual != expected:
        raise RuntimeError(f'incomplete formal results: expected={expected}, actual={actual}')

    records.sort(key=lambda row: (row['method'], row['weight'], row['seed']))
    write_csv(out / 'nine_method_runs_epoch30.csv', records)

    grouped = {}
    for row in records:
        grouped.setdefault((row['method'], row['weight']), []).append(row)
    summary = []
    for (method, weight), rows in sorted(grouped.items()):
        if sorted(row['seed'] for row in rows) != list(range(5)):
            raise RuntimeError(f'unmatched seeds for {method} weight={weight}')
        item = {'method': method, 'weight': weight, 'seeds': 5}
        for metric in ('mean_dice', 'worst_site_dice', 'ea', 'client_ea'):
            item[f'{metric}_mean'], item[f'{metric}_sd'] = mean_sd(
                [row[metric] for row in rows]
            )
        summary.append(item)
    write_csv(out / 'nine_method_summary_epoch30.csv', summary)

    indexed = {
        (row['method'], row['weight'], row['seed']): row for row in records
    }
    paired = []
    for method in HUANG_METHODS:
        for weight in range(2, 11):
            item = {
                'huang_method': method,
                'v2_weight': weight,
                'seeds': 5,
            }
            for metric in ('mean_dice', 'worst_site_dice', 'ea', 'client_ea'):
                differences = [
                    indexed[(method, 0.0, seed)][metric]
                    - indexed[('spuflexfairv2', float(weight), seed)][metric]
                    for seed in range(5)
                ]
                mean, sd = mean_sd(differences)
                half = T95_DF4 * sd / math.sqrt(5)
                item[f'{metric}_diff_huang_minus_v2'] = mean
                item[f'{metric}_ci_low'] = mean - half
                item[f'{metric}_ci_high'] = mean + half
            paired.append(item)
    write_csv(out / 'huang_paired_vs_v2.csv', paired)
    print(f'runs={len(records)} configurations={len(summary)} out={out}')


if __name__ == '__main__':
    main()
