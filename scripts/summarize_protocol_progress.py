#!/usr/bin/env python3
"""Summarize completed formal runs without modifying experiment outputs."""

import argparse
import csv
import json
import statistics
from pathlib import Path


METRICS = ('overall_dice', 'worst_site_dice', 'ea')


def read_completed(global_csv):
    precision = global_csv.parent / 'epoch_30_PREC.csv'
    if not precision.is_file():
        return None
    with global_csv.open(newline='', encoding='utf-8') as handle:
        rows = [row for row in csv.reader(handle) if len(row) >= 5]
    if len(rows) != 30:
        return None
    row = [float(value) for value in rows[-1]]
    sites = row[1:4]
    return {
        'overall_dice': row[0],
        'worst_site_dice': min(sites),
        'ea': row[4],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('formal_root')
    args = parser.parse_args()
    root = Path(args.formal_root).resolve()
    runs = {}
    for global_csv in root.glob('*/**/model/global.csv'):
        result = read_completed(global_csv)
        if result is None:
            continue
        method = global_csv.relative_to(root).parts[0]
        runs.setdefault(method, []).append(result)
    report = {}
    for method, items in sorted(runs.items()):
        report[method] = {'n': len(items)}
        for metric in METRICS:
            values = [item[metric] for item in items]
            report[method][metric + '_mean'] = statistics.fmean(values)
            report[method][metric + '_sd'] = (
                statistics.stdev(values) if len(values) > 1 else 0.0
            )
            report[method][metric + '_per_seed'] = values
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
