#!/usr/bin/env python3
"""Summarize completed EV2-1 validation ratios with paper-style metrics."""

import argparse
import csv
import statistics
from pathlib import Path


EXPERIMENT_ID = 'ev21_revision_validation_20261116'
COUNTS = (7, 20, 5)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def find_run(code_root, ratio, seed):
    root = code_root / 'output/fundus_full/ev2-1' / f's{seed}_w{ratio}'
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
                and abs(float(values.get('ev21_fairness_ratio', 'nan'))
                        - ratio) < 1e-12):
            matches.append((path.stat().st_mtime, rows, path))
    return max(matches, default=None)


def metric(row):
    sites = [float(value) for value in row[1:4]]
    overall = sum(
        value * count for value, count in zip(sites, COUNTS)
    ) / sum(COUNTS)
    return (
        overall, min(sites), max(abs(value - overall) for value in sites),
        *sites,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--ratios', default='0.2,0.4,0.6')
    parser.add_argument('--seeds', default='0,1,2')
    args = parser.parse_args()
    for ratio in (float(value) for value in args.ratios.split(',')):
        selected = []
        fair_first = []
        seed_count = 0
        for seed in (int(value) for value in args.seeds.split(',')):
            match = find_run(args.code_root, ratio, seed)
            if match is None:
                continue
            seed_count += 1
            candidates = [metric(row) for row in match[1]]
            selected.extend(sorted(candidates, reverse=True)[:20])
            eligible = [row for row in candidates if row[0] >= 0.545]
            if eligible:
                fair_first.append(min(eligible, key=lambda row: row[2]))
        if not selected:
            continue
        print({
            'ratio': ratio,
            'seeds': seed_count,
            'selected': len(selected),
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
            'fair_first_floor': 0.545,
            'fair_first_seeds': len(fair_first),
            'fair_first_overall': (
                statistics.fmean(row[0] for row in fair_first)
                if fair_first else None
            ),
            'fair_first_worst': (
                statistics.fmean(row[1] for row in fair_first)
                if fair_first else None
            ),
            'fair_first_ea': (
                statistics.fmean(row[2] for row in fair_first)
                if fair_first else None
            ),
        })


if __name__ == '__main__':
    main()
