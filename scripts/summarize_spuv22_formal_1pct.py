#!/usr/bin/env python3
"""Summarize v2-2 and compare it with matched v2/v2-1 1% runs."""

import csv
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
V22_DIR = RESULTS / 'spuv22_polyp_1pct_w3_20261114'
METRICS = ('dice', 'worst_site', 'ea')


def load_rows(path, method=None, weight=None):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    selected = []
    for row in rows:
        if method is not None and row['method'] != method:
            continue
        if weight is not None and not math.isclose(
                float(row['weight']), weight, abs_tol=1e-12):
            continue
        selected.append({
            **row,
            'seed': int(row['seed']),
            **{key: float(row[key]) for key in (
                'dice', 'cvc', 'kvasir', 'worst_site', 'ea', 'site_gap'
            )},
        })
    return sorted(selected, key=lambda item: item['seed'])


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def ci95(values):
    mean = statistics.mean(values)
    half = 2.7764451051977987 * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def main():
    v2 = load_rows(
        RESULTS / 'formal_three_method_1pct_20261109' / 'runs_epoch30.csv',
        'spuflexfairv2', 3.0,
    )
    v21 = load_rows(
        RESULTS / 'spuv21_polyp_1pct_w3_20261114' / 'runs_epoch30.csv',
        'spuflexfairv21', 3.0,
    )
    v22 = load_rows(V22_DIR / 'runs_epoch30.csv', 'spuflexfairv22', 3.0)
    groups = {'v2 权重 3': v2, 'v2-1 权重 3': v21, 'v2-2 权重 3': v22}
    if any([row['seed'] for row in rows] != list(range(5)) for rows in groups.values()):
        raise ValueError('comparison requires matched seeds 0-4')

    summary_path = V22_DIR / 'summary.csv'
    with summary_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method', 'metric', 'mean', 'sd'])
        for method, rows in groups.items():
            for metric in METRICS:
                mean, sd = mean_sd([row[metric] for row in rows])
                writer.writerow([method, metric, f'{mean:.10f}', f'{sd:.10f}'])

    paired_path = V22_DIR / 'paired_comparisons.csv'
    with paired_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'comparison', 'metric', 'mean_difference',
            'ci95_low', 'ci95_high',
        ])
        for baseline_name, baseline in (
                ('v2', v2), ('v2-1', v21)):
            for metric in METRICS:
                differences = [
                    current[metric] - reference[metric]
                    for current, reference in zip(v22, baseline)
                ]
                mean, low, high = ci95(differences)
                writer.writerow([
                    f'v2-2 - {baseline_name}', metric,
                    f'{mean:.10f}', f'{low:.10f}', f'{high:.10f}',
                ])

    for method, rows in groups.items():
        values = []
        for metric in METRICS:
            mean, sd = mean_sd([row[metric] for row in rows])
            values.append(f'{metric}={mean:.4f}+/-{sd:.4f}')
        print(method + ': ' + ', '.join(values))
    print(f'wrote {summary_path}')
    print(f'wrote {paired_path}')


if __name__ == '__main__':
    main()
