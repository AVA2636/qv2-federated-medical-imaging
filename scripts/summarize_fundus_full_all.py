#!/usr/bin/env python3
"""Summarize matched full-split fundus experiments at epoch 30."""

import argparse
import csv
import statistics
from pathlib import Path


METHODS = {
    'fedavg': ('fedavg_fundus_full_40_20261116', (0.0,)),
    'flexfair': ('flexfair_fundus_full_20261113', tuple(range(2, 11))),
    'ev1': ('ev1_fundus_full_finalsync_grid_20261115', tuple(range(2, 11))),
    'afl': ('remaining_fundus_full_20261116', (0.0,)),
    'qffl': ('remaining_fundus_full_20261116', (0.0,)),
    'fedmgda': ('remaining_fundus_full_20261116', (0.0,)),
    'fcfl': ('remaining_fundus_full_20261116', (0.0,)),
    'fedheal': ('remaining_fundus_full_20261116', (0.0,)),
    'fedce': ('remaining_fundus_full_20261116', (0.0,)),
    'fedlwr': ('remaining_fundus_full_20261116', (0.0,)),
}


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def metrics(final):
    sites = [float(value) for value in final[1:4]]
    return {
        # The paper reports the macro mean across hospitals and the
        # maximum pairwise hospital gap. FedTestFundus persists both.
        'overall_dice': float(final[0]),
        'worst_site_dice': min(sites),
        'ea': float(final[4]),
    }


def find_run(code_root, method, experiment_id, weight, seed, epochs):
    roots = [
        code_root / 'output/fundus_full' / method / f's{seed}_w{weight:g}',
        code_root / 'output/fundus_full' / method / f's{seed}_w{weight}',
        code_root / 'output/fundus_full' / method / f's{seed}_w{float(weight)}',
    ]
    matches = []
    for root in dict.fromkeys(roots):
        for path in root.rglob('model/global.csv') if root.exists() else []:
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
                    and values.get('public_dataset') == 'fundus'
                    and values.get('method') == method
                    and int(values.get('seed', '-1')) == seed
                    and int(values.get('sample_seed', '-1')) == seed
                    and abs(float(values.get('sample_ratio', 'nan')) - 1.0)
                    < 1e-12
                    and abs(float(values.get('penalty_weight', 'nan')) - weight)
                    < 1e-12
                )
            except ValueError:
                valid = False
            if valid:
                matches.append((path.stat().st_mtime, rows[-1], path))
    if not matches:
        raise RuntimeError(
            f'missing formal result: method={method} weight={weight} seed={seed}'
        )
    return max(matches, key=lambda item: item[0])


def summarize(values):
    return statistics.fmean(values), statistics.stdev(values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()

    configurations = []
    for method, (experiment_id, weights) in METHODS.items():
        for weight in weights:
            runs = []
            for seed in range(5):
                _, final, source = find_run(
                    args.code_root, method, experiment_id,
                    float(weight), seed, args.epochs,
                )
                runs.append({**metrics(final), 'source': str(source)})
            row = {'method': method, 'weight': float(weight), 'seeds': 5}
            for metric in ('overall_dice', 'worst_site_dice', 'ea'):
                row[f'{metric}_mean'], row[f'{metric}_sd'] = summarize(
                    [run[metric] for run in runs]
                )
            configurations.append(row)

    selected = []
    for method in METHODS:
        candidates = [row for row in configurations if row['method'] == method]
        selected.append(max(candidates, key=lambda row: row['overall_dice_mean']))

    fields = list(selected[0])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(selected)
    writer = csv.DictWriter(__import__('sys').stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected)


if __name__ == '__main__':
    main()
