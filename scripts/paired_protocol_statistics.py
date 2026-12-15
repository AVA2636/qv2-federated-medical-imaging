#!/usr/bin/env python3
"""Paired five-seed statistics for the fixed fundus comparison protocol."""

import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path


METRICS = ('overall_dice', 'worst_site_dice', 'ea')
DEFAULT_OURS_METHOD = 'qv2'


def read_args(path):
    return dict(
        line.split(':', 1) for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def row_metrics(row, public_dataset):
    site_count = 2 if public_dataset == 'polyp' else 3
    sites = [float(value) for value in row[1:1 + site_count]]
    return {
        'overall_dice': statistics.fmean(sites),
        'worst_site_dice': min(sites),
        'ea': max(sites) - min(sites),
    }


def load_runs(root):
    runs = {}
    for path in root.rglob('model/global.csv'):
        args_path = path.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        args = read_args(args_path)
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if len(rows) != 30:
            continue
        method = args['method']
        seed = int(args['seed'])
        runs[(method, seed)] = row_metrics(
            rows[-1], args.get('public_dataset', 'fundus')
        )
    return runs


def ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for index in order[start:end]:
            result[index] = rank
        start = end
    return result


def exact_wilcoxon(differences):
    nonzero = [value for value in differences if value != 0]
    if not nonzero:
        return 1.0
    ranked = ranks([abs(value) for value in nonzero])
    observed = abs(sum(
        rank if value > 0 else -rank
        for rank, value in zip(ranked, nonzero)
    ))
    totals = [
        abs(sum(sign * rank for sign, rank in zip(signs, ranked)))
        for signs in itertools.product((-1, 1), repeat=len(ranked))
    ]
    return sum(total >= observed - 1e-12 for total in totals) / len(totals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--formal-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ours', default=DEFAULT_OURS_METHOD)
    parser.add_argument('--baselines', default='fedavg,flexfair,afl')
    args = parser.parse_args()
    baselines = [value.strip() for value in args.baselines.split(',') if value.strip()]
    runs = load_runs(args.formal_root)
    records = []
    t_critical_df4 = 2.7764451051977987
    for baseline in baselines:
        for metric in METRICS:
            differences = []
            for seed in range(5):
                ours = runs[(args.ours, seed)][metric]
                other = runs[(baseline, seed)][metric]
                differences.append(
                    other - ours if metric == 'ea' else ours - other
                )
            mean = statistics.fmean(differences)
            sd = statistics.stdev(differences)
            margin = t_critical_df4 * sd / math.sqrt(len(differences))
            records.append({
                'comparison': f'{args.ours}_vs_{baseline}',
                'metric': metric,
                'positive_means_ours_better': True,
                'differences': differences,
                'mean_difference': mean,
                'difference_sd': sd,
                'ci95_low': mean - margin,
                'ci95_high': mean + margin,
                'wilcoxon_p': exact_wilcoxon(differences),
            })

    order = sorted(range(len(records)), key=lambda index: records[index]['wilcoxon_p'])
    running = 0.0
    total = len(records)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (total - rank) * records[index]['wilcoxon_p'])
        running = max(running, adjusted)
        records[index]['holm_p'] = running
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps(records, indent=2))


if __name__ == '__main__':
    main()
