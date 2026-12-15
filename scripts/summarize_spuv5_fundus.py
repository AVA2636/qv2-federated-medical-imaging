#!/usr/bin/env python3
"""Validate and summarize completed SPU-FlexFair v5 fundus runs."""

import argparse
import csv
import statistics
from pathlib import Path


SITES = ('CHASEDB1', 'DRIVE', 'STARE')
EXPERIMENT_ID = 'spuv5_fundus_full_20261114'


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--seeds', default='0,1,2,3,4')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    counts = [
        sum(1 for line in (args.data_root / site / 'test.txt').read_text(
            encoding='utf-8'
        ).splitlines() if line.strip())
        for site in SITES
    ]
    total = sum(counts)
    rows = []
    for seed in [int(value) for value in args.seeds.split(',') if value.strip()]:
        run_root = args.code_root / 'output/fundus_full/spuflexfairv5' / (
            f's{seed}_wadaptive'
        )
        matches = []
        for global_csv in run_root.rglob('model/global.csv'):
            run_dir = global_csv.parent.parent
            args_path = run_dir / 'args.txt'
            if not args_path.is_file():
                continue
            run_args = read_args(args_path)
            with global_csv.open(newline='', encoding='utf-8') as handle:
                result_rows = [row for row in csv.reader(handle) if row]
            if (
                run_args.get('experiment_id') == EXPERIMENT_ID
                and len(result_rows) == args.epochs
            ):
                matches.append((
                    global_csv.stat().st_mtime, result_rows[-1], run_dir
                ))
        if not matches:
            raise RuntimeError(f'No complete v5 run found for seed {seed}')
        _, final, run_dir = max(matches, key=lambda item: item[0])
        controller_path = run_dir / 'v5_controller.csv'
        if not controller_path.is_file():
            raise RuntimeError(f'Missing v5 controller log for seed {seed}')
        with controller_path.open(newline='', encoding='utf-8') as handle:
            controller_rows = list(csv.DictReader(handle))
        max_duals = {
            key: max(float(row[key]) for row in controller_rows)
            for key in ('ea_dual', 'overall_dual', 'worst_dual')
        }
        rollback_count = sum(
            float(row['rollback_alpha']) < 1.0 for row in controller_rows
        )
        site_dice = [float(value) for value in final[1:4]]
        overall = sum(
            score * count for score, count in zip(site_dice, counts)
        ) / total
        row = {
            'seed': seed,
            'overall': overall,
            'worst': min(site_dice),
            'ea': max(abs(score - overall) for score in site_dice),
            **dict(zip(SITES, site_dice)),
            **{f'max_{key}': value for key, value in max_duals.items()},
            'rollback_count': rollback_count,
        }
        rows.append(row)
        print(
            f"seed={seed} overall={row['overall']:.6f} "
            f"worst={row['worst']:.6f} EA={row['ea']:.6f} "
            + ' '.join(f'{site}={row[site]:.6f}' for site in SITES)
            + f" max_duals={max_duals} rollbacks={rollback_count}"
        )

    print(f'test_counts={dict(zip(SITES, counts))}')
    for metric in ('overall', 'worst', 'ea'):
        values = [row[metric] for row in rows]
        print(
            f'{metric}={statistics.fmean(values):.6f}'
            f'+-{statistics.stdev(values):.6f}'
        )


if __name__ == '__main__':
    main()
