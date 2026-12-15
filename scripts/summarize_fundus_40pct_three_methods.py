#!/usr/bin/env python3
"""Summarize matched 40% fundus runs for v2, v5, and FlexFair."""

import argparse
import csv
import statistics
from pathlib import Path


EXPERIMENT_ID = 'fundus_40pct_three_methods_20261114'
METHODS = ('spuflexfairv2', 'spuflexfairv5', 'flexfair')
SITE_COUNTS = (7, 20, 5)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def mean_sd(values):
    return statistics.fmean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    output_root = args.code_root / 'output/fundus_small_sample/r0p4'
    results = {}
    for method in METHODS:
        for weight in range(2, 11):
            rows = []
            for seed in range(5):
                run_root = output_root / method / f's{seed}_w{float(weight)}'
                matches = []
                for global_csv in run_root.rglob('model/global.csv'):
                    run_dir = global_csv.parent.parent
                    args_path = run_dir / 'args.txt'
                    if not args_path.is_file():
                        continue
                    run_args = read_args(args_path)
                    with global_csv.open(newline='', encoding='utf-8') as handle:
                        csv_rows = [row for row in csv.reader(handle) if row]
                    if (
                        run_args.get('experiment_id') == EXPERIMENT_ID
                        and len(csv_rows) == args.epochs
                    ):
                        matches.append((global_csv.stat().st_mtime, csv_rows[-1]))
                if len(matches) != 1:
                    raise RuntimeError(
                        f'Expected one run for {method} w={weight} s={seed}, '
                        f'found {len(matches)}'
                    )
                final = matches[0][1]
                site_dice = [float(value) for value in final[1:4]]
                overall = sum(
                    score * count for score, count in zip(site_dice, SITE_COUNTS)
                ) / sum(SITE_COUNTS)
                client_overall = statistics.fmean(site_dice)
                rows.append({
                    'overall': overall,
                    'worst': min(site_dice),
                    'ea': max(abs(score - overall) for score in site_dice),
                    'client_ea': max(
                        abs(score - client_overall) for score in site_dice
                    ),
                })
            results[(method, weight)] = rows

    print(
        'method,weight,overall_mean,overall_sd,worst_mean,worst_sd,'
        'ea_mean,ea_sd,client_ea_mean,client_ea_sd'
    )
    for (method, weight), rows in results.items():
        values = []
        for metric in ('overall', 'worst', 'ea', 'client_ea'):
            values.extend(mean_sd([row[metric] for row in rows]))
        print(
            f'{method},{weight},' + ','.join(f'{value:.6f}' for value in values)
        )


if __name__ == '__main__':
    main()
