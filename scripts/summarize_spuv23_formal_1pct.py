#!/usr/bin/env python3
"""Summarize v2-3 against matched v2, v2-1, and v2-2 runs."""

import csv
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
V23_DIR = RESULTS / 'spuv23_polyp_1pct_w3_20261115'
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
    groups = {
        'v2 权重 3': load_rows(
            RESULTS / 'formal_three_method_1pct_20261109' / 'runs_epoch30.csv',
            'spuflexfairv2', 3.0,
        ),
        'v2-1 权重 3': load_rows(
            RESULTS / 'spuv21_polyp_1pct_w3_20261114' / 'runs_epoch30.csv',
            'spuflexfairv21', 3.0,
        ),
        'v2-2 权重 3': load_rows(
            RESULTS / 'spuv22_polyp_1pct_w3_20261114' / 'runs_epoch30.csv',
            'spuflexfairv22', 3.0,
        ),
        'v2-3 权重 3': load_rows(
            V23_DIR / 'runs_epoch30.csv', 'spuflexfairv23', 3.0,
        ),
    }
    if any([row['seed'] for row in rows] != list(range(5)) for rows in groups.values()):
        raise ValueError('comparison requires matched seeds 0-4')

    with (V23_DIR / 'summary.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method', 'metric', 'mean', 'sd'])
        for method, rows in groups.items():
            for metric in METRICS:
                mean, sd = mean_sd([row[metric] for row in rows])
                writer.writerow([method, metric, f'{mean:.10f}', f'{sd:.10f}'])

    v23 = groups['v2-3 权重 3']
    with (V23_DIR / 'paired_comparisons.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow([
            'comparison', 'metric', 'mean_difference',
            'ci95_low', 'ci95_high',
        ])
        for baseline_name in ('v2 权重 3', 'v2-1 权重 3', 'v2-2 权重 3'):
            baseline = groups[baseline_name]
            for metric in METRICS:
                differences = [
                    current[metric] - reference[metric]
                    for current, reference in zip(v23, baseline)
                ]
                mean, low, high = ci95(differences)
                writer.writerow([
                    f'v2-3 - {baseline_name.split()[0]}', metric,
                    f'{mean:.10f}', f'{low:.10f}', f'{high:.10f}',
                ])

    for method, rows in groups.items():
        values = []
        for metric in METRICS:
            mean, sd = mean_sd([row[metric] for row in rows])
            values.append(f'{metric}={mean:.4f}+/-{sd:.4f}')
        print(method + ': ' + ', '.join(values))


if __name__ == '__main__':
    main()
