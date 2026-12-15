#!/usr/bin/env python3
"""Summarize the EV2-1 persistence validation."""

import argparse
import csv
import statistics
from pathlib import Path

from run_ev21_persistence_validation import CONFIGS, EXPERIMENT_ID


COUNTS = (7, 20, 5)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def find_run(code_root, config, seed):
    root = code_root / 'output/fundus_full/ev2-1' / f's{seed}_w0.4'
    matches = []
    for path in root.rglob('model/global.csv') if root.exists() else []:
        args_path = path.parent.parent / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (
                len(rows) == 30
                and values.get('experiment_id') == EXPERIMENT_ID
                and int(values.get('seed', '-1')) == seed
                and abs(float(values.get('ev21_mixture_decay', 'nan'))
                        - config.decay) < 1e-12
                and abs(float(values.get('ev2_min_weight_ratio', 'nan'))
                        - config.floor) < 1e-12):
            matches.append((path.stat().st_mtime, rows))
    return max(matches, default=None)


def metric(row):
    sites = [float(value) for value in row[1:4]]
    overall = sum(
        value * count for value, count in zip(sites, COUNTS)
    ) / sum(COUNTS)
    return overall, min(sites), max(abs(value - overall) for value in sites), *sites


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--seeds', default='0,1,2')
    args = parser.parse_args()
    for config in CONFIGS:
        selected = []
        seeds = 0
        for seed in (int(value) for value in args.seeds.split(',')):
            match = find_run(args.code_root, config, seed)
            if match is None:
                continue
            seeds += 1
            rows = [metric(row) for row in match[1]]
            selected.extend(sorted(rows, reverse=True)[:20])
        if not selected:
            continue
        print({
            'config': config.name,
            'seeds': seeds,
            'overall': statistics.fmean(row[0] for row in selected),
            'overall_sd': statistics.pstdev(row[0] for row in selected),
            'worst': statistics.fmean(row[1] for row in selected),
            'worst_sd': statistics.pstdev(row[1] for row in selected),
            'ea': statistics.fmean(row[2] for row in selected),
            'ea_sd': statistics.pstdev(row[2] for row in selected),
            'site_means': [
                statistics.fmean(row[index] for row in selected)
                for index in range(3, 6)
            ],
        })


if __name__ == '__main__':
    main()
