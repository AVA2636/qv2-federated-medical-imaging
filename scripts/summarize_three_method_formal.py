#!/usr/bin/env python3
"""Summarize the matched FedAvg, FlexFair, and SPU-FlexFair v2 study."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


EXPERIMENTS = {
    'fedavg': 'spuv2_v2_20261108',
    'flexfair': 'flexfair_comparison_20261108',
    'spuflexfairv2': 'spuv2_v2_20261108',
}
T95_DF4 = 2.776
METRICS = ('dice', 'cvc', 'kvasir', 'worst_site', 'ea', 'site_gap')


def read_args(run_dir):
    values = {}
    path = run_dir / 'args.txt'
    if not path.is_file():
        return values
    for line in path.read_text(encoding='utf-8').splitlines():
        key, separator, value = line.partition(':')
        if separator:
            values[key] = value
    return values


def complete_candidates(run_root, experiment_id):
    candidates = []
    for path in run_root.rglob('model/global.csv'):
        run_dir = path.parent.parent
        args = read_args(run_dir)
        if args.get('experiment_id') != experiment_id:
            continue
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if len(rows) != 30 or not (path.parent / 'epoch_30_PREC.csv').is_file():
            continue
        candidates.append((path.stat().st_mtime, path, rows, args))
    return sorted(candidates)


def final_record(method, seed, weight, path, rows):
    overall, cvc, kvasir = map(float, rows[-1][:3])
    return {
        'method': method,
        'seed': seed,
        'weight': weight,
        'dice': overall,
        'cvc': cvc,
        'kvasir': kvasir,
        'worst_site': min(cvc, kvasir),
        'ea': max(abs(cvc - overall), abs(kvasir - overall)),
        'site_gap': abs(cvc - kvasir),
        'source': str(path),
    }


def mean_sd(values):
    return statistics.fmean(values), statistics.stdev(values)


def paired_stats(values):
    mean, sd = mean_sd(values)
    half = T95_DF4 * sd / math.sqrt(len(values))
    return mean, sd, mean - half, mean + half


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
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for method, experiment_id in EXPERIMENTS.items():
        method_root = root / method
        for run_root in sorted(method_root.glob('s*_w*')):
            candidates = complete_candidates(run_root, experiment_id)
            if not candidates:
                continue
            _, path, rows, run_args = candidates[-1]
            seed = int(run_args['seed'])
            weight = 0.0 if method == 'fedavg' else float(run_args['penalty_weight'])
            records.append(final_record(method, seed, weight, path, rows))

    expected = {'fedavg': 5, 'flexfair': 45, 'spuflexfairv2': 45}
    actual = {
        method: sum(row['method'] == method for row in records)
        for method in expected
    }
    if actual != expected:
        raise RuntimeError(f'incomplete formal results: expected={expected}, actual={actual}')

    records.sort(key=lambda row: (row['method'], row['weight'], row['seed']))
    write_csv(out / 'runs_epoch30.csv', records)

    grouped = {}
    for row in records:
        grouped.setdefault((row['method'], row['weight']), []).append(row)

    summary = []
    for (method, weight), rows in sorted(grouped.items()):
        if sorted(row['seed'] for row in rows) != list(range(5)):
            raise RuntimeError(f'unmatched seeds for {method} weight={weight}')
        item = {'method': method, 'weight': weight, 'seeds': len(rows)}
        for metric in METRICS:
            item[f'{metric}_mean'], item[f'{metric}_sd'] = mean_sd(
                [row[metric] for row in rows]
            )
        summary.append(item)
    write_csv(out / 'summary_epoch30.csv', summary)

    indexed = {
        (row['method'], row['weight'], row['seed']): row for row in records
    }
    paired = []
    comparisons = []
    for weight in range(2, 11):
        comparisons.extend([
            ('flexfair', float(weight), 'fedavg', 0.0),
            ('spuflexfairv2', float(weight), 'fedavg', 0.0),
            ('spuflexfairv2', float(weight), 'flexfair', float(weight)),
        ])
    for left_method, left_weight, right_method, right_weight in comparisons:
        item = {
            'left_method': left_method,
            'left_weight': left_weight,
            'right_method': right_method,
            'right_weight': right_weight,
            'seeds': 5,
        }
        for metric in ('dice', 'worst_site', 'ea', 'site_gap'):
            differences = [
                indexed[(left_method, left_weight, seed)][metric]
                - indexed[(right_method, right_weight, seed)][metric]
                for seed in range(5)
            ]
            mean, sd, low, high = paired_stats(differences)
            item[f'{metric}_diff'] = mean
            item[f'{metric}_diff_sd'] = sd
            item[f'{metric}_ci_low'] = low
            item[f'{metric}_ci_high'] = high
        paired.append(item)
    write_csv(out / 'paired_comparisons.csv', paired)

    summary_index = {
        (row['method'], row['weight']): row for row in summary
    }
    highlights = {}
    for method in ('flexfair', 'spuflexfairv2'):
        rows = [row for row in summary if row['method'] == method]
        highlights[method] = {
            'highest_dice_weight': max(rows, key=lambda row: row['dice_mean'])['weight'],
            'highest_worst_site_weight': max(rows, key=lambda row: row['worst_site_mean'])['weight'],
            'lowest_ea_weight': min(rows, key=lambda row: row['ea_mean'])['weight'],
            'lowest_site_gap_weight': min(rows, key=lambda row: row['site_gap_mean'])['weight'],
        }

    payload = {
        'experiment_ids': EXPERIMENTS,
        'counts': actual,
        'summary': summary,
        'highlights_exploratory_only': highlights,
    }
    (out / 'summary.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print(json.dumps({
        'counts': actual,
        'groups': len(summary),
        'out': str(out),
        'highlights_exploratory_only': highlights,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
