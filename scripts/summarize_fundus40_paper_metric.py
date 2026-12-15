#!/usr/bin/env python3
"""Summarize fundus 40% runs using the paper's macro Dice and max gap."""

import argparse
import csv
import statistics
from pathlib import Path


METHODS = {
    'fedavg': ('fedavg_fundus_full_40_20261116', (0.0,)),
    'flexfair': ('fundus_40pct_three_methods_20261114', tuple(range(2, 11))),
    'ev1': ('ev1_fundus_40pct_finalsync_grid_20261115', tuple(range(2, 11))),
}


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def run(code_root, method, experiment_id, weight, seed):
    base = code_root / 'output/fundus_small_sample/r0p4' / method
    roots = (
        base / f's{seed}_w{weight:g}',
        base / f's{seed}_w{float(weight)}',
    )
    matches = []
    for root in dict.fromkeys(roots):
        for path in root.rglob('model/global.csv') if root.exists() else []:
            args_path = path.parent.parent / 'args.txt'
            if not args_path.is_file():
                continue
            values = read_args(args_path)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = [row for row in csv.reader(handle) if row]
            if (
                len(rows) == 30
                and values.get('experiment_id') == experiment_id
                and values.get('method') == method
                and int(values.get('seed', '-1')) == seed
                and abs(float(values.get('sample_ratio', 'nan')) - 0.4) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan')) - weight) < 1e-12
            ):
                matches.append((path.stat().st_mtime, rows[-1]))
    if not matches:
        raise RuntimeError(f'missing {method=} {weight=} {seed=}')
    final = max(matches, key=lambda item: item[0])[1]
    sites = [float(value) for value in final[1:4]]
    return float(final[0]), min(sites), float(final[4])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    args = parser.parse_args()
    print('method,weight,seeds,dice_mean,dice_sd,worst_mean,worst_sd,ea_mean,ea_sd')
    for method, (experiment_id, weights) in METHODS.items():
        rows = []
        for weight in weights:
            values = [
                run(args.code_root, method, experiment_id, float(weight), seed)
                for seed in range(5)
            ]
            summary = [method, weight, 5]
            for index in range(3):
                metric = [value[index] for value in values]
                summary.extend((statistics.fmean(metric), statistics.stdev(metric)))
            rows.append(summary)
        # EV1 is fairness-first: select the lowest mean paper EA. Use
        # higher Dice only as a deterministic tie-breaker.
        selected = min(rows, key=lambda row: (row[7], -row[3]))
        print(','.join(str(value) for value in selected))


if __name__ == '__main__':
    main()
