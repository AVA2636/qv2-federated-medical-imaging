#!/usr/bin/env python3
"""Summarize the completed EV1 grids for three formal protocols."""

import argparse
import csv
import statistics
from pathlib import Path


PROTOCOLS = (
    ('polyp_1pct', 'polyp', 0.01,
     'output/public_small_sample/r0p01/ev1',
     'ev1_polyp_1pct_finalsync_grid_20261115'),
    ('fundus_full', 'fundus', 1.0,
     'output/fundus_full/ev1',
     'ev1_fundus_full_finalsync_grid_20261115'),
    ('fundus_40pct', 'fundus', 0.4,
     'output/fundus_small_sample/r0p4/ev1',
     'ev1_fundus_40pct_finalsync_grid_20261115'),
)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def metrics(dataset, row):
    if dataset == 'polyp':
        overall = float(row[0])
        sites = [float(row[1]), float(row[2])]
    else:
        sites = [float(value) for value in row[1:4]]
        # Match the paper: macro Dice across hospitals and max gap.
        overall = float(row[0])
        return overall, min(sites), float(row[4])
    return overall, min(sites), max(abs(score - overall) for score in sites)


def find_run(root, dataset, ratio, experiment_id, weight, seed, epochs):
    run_root = root / f's{seed}_w{float(weight)}'
    matches = []
    for path in run_root.rglob('model/global.csv') if run_root.exists() else []:
        args_path = path.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        try:
            valid = (
                len(rows) == epochs
                and values.get('experiment_id') == experiment_id
                and values.get('public_dataset') == dataset
                and values.get('method') == 'ev1'
                and values.get('ev1_final_sync') == 'True'
                and int(values.get('seed', '-1')) == seed
                and int(values.get('sample_seed', '-1')) == seed
                and abs(float(values.get('sample_ratio', 'nan')) - ratio) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan')) - weight) < 1e-12
            )
        except ValueError:
            valid = False
        if valid:
            matches.append((path.stat().st_mtime, rows[-1]))
    if not matches:
        raise RuntimeError(
            f'missing EV1 result: {dataset=} {ratio=} {weight=} {seed=}'
        )
    return max(matches, key=lambda item: item[0])[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    print(
        'protocol,weight,seeds,overall_dice_mean,overall_dice_sd,'
        'worst_site_dice_mean,worst_site_dice_sd,ea_mean,ea_sd'
    )
    for name, dataset, ratio, relative_root, experiment_id in PROTOCOLS:
        summaries = []
        for weight in range(2, 11):
            runs = [
                metrics(
                    dataset,
                    find_run(
                        args.code_root / relative_root, dataset, ratio,
                        experiment_id, float(weight), seed, args.epochs,
                    ),
                )
                for seed in range(5)
            ]
            values = [name, weight, 5]
            for index in range(3):
                metric_values = [run[index] for run in runs]
                values.extend((
                    statistics.fmean(metric_values),
                    statistics.stdev(metric_values),
                ))
            summaries.append(values)
        selected = max(summaries, key=lambda row: row[3])
        print(','.join(str(value) for value in selected))


if __name__ == '__main__':
    main()
