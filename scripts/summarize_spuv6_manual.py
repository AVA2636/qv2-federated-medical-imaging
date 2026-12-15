#!/usr/bin/env python3
"""Summarize completed formal manual-weight SPU-FlexFair v6 runs."""

import argparse
import csv
import statistics
from pathlib import Path


EXPERIMENTS = {
    'polyp_1pct': {
        'id': 'spuv6_polyp_1pct_20261114',
        'root': 'output/public_small_sample/r0p01/spuflexfairv6',
    },
    'fundus_40pct': {
        'id': 'spuv6_fundus_40pct_20261114',
        'root': 'output/fundus_small_sample/r0p4/spuflexfairv6',
    },
}
FUNDUS_COUNTS = (7, 20, 5)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def metrics(dataset, final):
    if dataset == 'polyp_1pct':
        overall = float(final[0])
        sites = [float(final[1]), float(final[2])]
    else:
        sites = [float(value) for value in final[1:4]]
        overall = sum(
            value * count for value, count in zip(sites, FUNDUS_COUNTS)
        ) / sum(FUNDUS_COUNTS)
    client_center = statistics.fmean(sites)
    return {
        'overall': overall,
        'worst': min(sites),
        'client_ea': max(abs(value - client_center) for value in sites),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    print('dataset,weight,seeds,overall_mean,overall_sd,worst_mean,worst_sd,client_ea_mean,client_ea_sd')
    for dataset, experiment in EXPERIMENTS.items():
        root = args.code_root / experiment['root']
        for weight in range(2, 11):
            rows = []
            for seed in range(5):
                run_root = root / f's{seed}_w{float(weight)}'
                matches = []
                for global_csv in run_root.rglob('model/global.csv') if run_root.exists() else []:
                    args_path = global_csv.parent.parent / 'args.txt'
                    if not args_path.is_file():
                        continue
                    run_args = read_args(args_path)
                    with global_csv.open(newline='', encoding='utf-8') as handle:
                        values = [row for row in csv.reader(handle) if row]
                    if (
                        len(values) == args.epochs
                        and run_args.get('experiment_id') == experiment['id']
                        and run_args.get('spuv6_weight_mode') == 'manual'
                        and float(run_args.get('penalty_weight', 'nan')) == weight
                        and int(run_args.get('seed', '-1')) == seed
                    ):
                        matches.append((global_csv.stat().st_mtime, values[-1]))
                if matches:
                    rows.append(metrics(dataset, max(matches)[1]))
            if not rows:
                continue
            values = []
            for name in ('overall', 'worst', 'client_ea'):
                metric = [row[name] for row in rows]
                values.extend((
                    statistics.fmean(metric),
                    statistics.stdev(metric) if len(metric) > 1 else 0.0,
                ))
            print(
                f'{dataset},{weight},{len(rows)},'
                + ','.join(f'{value:.6f}' for value in values)
            )


if __name__ == '__main__':
    main()
