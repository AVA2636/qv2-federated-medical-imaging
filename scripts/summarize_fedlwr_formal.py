#!/usr/bin/env python3
"""Summarize matched Fed-LWR 1% runs and compare with SPU-FlexFair v2 w=3."""

import argparse
import csv
import math
import statistics
from pathlib import Path


EXPERIMENT_ID = 'fedlwr_miccai2024_1pct_20261112'
EPOCHS = 30
METRICS = ('mean_dice', 'worst_site_dice', 'ea')
T95_DF4 = 2.776


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def read_args(run_dir):
    values = {}
    for line in (run_dir / 'args.txt').read_text(encoding='utf-8').splitlines():
        key, separator, value = line.partition(':')
        if separator:
            values[key] = value
    return values


def find_run(root, seed):
    candidates = []
    for path in (root / f's{seed}_w0').rglob('model/global.csv'):
        run_dir = path.parent.parent
        args = read_args(run_dir)
        audit_path = run_dir / 'fedlwr_audit.csv'
        if not audit_path.is_file():
            continue
        audit = read_csv(audit_path)
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        if (
            len(rows) == EPOCHS
            and len(audit) == EPOCHS
            and [int(row['round']) for row in audit] == list(range(1, EPOCHS + 1))
            and args.get('experiment_id') == EXPERIMENT_ID
            and args.get('method') == 'fedlwr'
            and args.get('fedlwr_variant')
            == 'official_layerwise_cka_full_sample'
            and int(args.get('seed', '-1')) == seed
            and int(args.get('sample_seed', '-1')) == seed
            and float(args.get('sample_ratio', '-1')) == 0.01
        ):
            candidates.append((path.stat().st_mtime, path, rows[-1]))
    if not candidates:
        raise RuntimeError(f'missing complete Fed-LWR run for seed {seed}')
    return max(candidates)


def record(seed, path, final_row):
    overall, cvc, kva = map(float, final_row[:3])
    return {
        'method': 'fedlwr', 'weight': 'layerwise', 'seed': seed,
        'mean_dice': overall,
        'worst_site_dice': min(cvc, kva),
        'ea': max(abs(cvc - overall), abs(kva - overall)),
        'source': str(path),
    }


def summarize(method, weight, rows):
    output = {'method': method, 'weight': weight, 'seeds': len(rows)}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows]
        output[f'{metric}_mean'] = statistics.fmean(values)
        output[f'{metric}_sd'] = statistics.stdev(values)
    return output


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--baseline-runs', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fedlwr = []
    for seed in range(5):
        _, path, final_row = find_run(root, seed)
        fedlwr.append(record(seed, path, final_row))
    baseline = [
        row for row in read_csv(Path(args.baseline_runs))
        if row['method'] == 'spuflexfairv2' and float(row['weight']) == 3.0
    ]
    if sorted(int(row['seed']) for row in baseline) != list(range(5)):
        raise RuntimeError('v2 weight=3 baseline does not contain seeds 0..4')
    baseline.sort(key=lambda row: int(row['seed']))

    summaries = [
        summarize('fedlwr', 'layerwise', fedlwr),
        summarize('spuflexfairv2', '3.0', baseline),
    ]
    paired = []
    paired_summary = {'comparison': 'fedlwr_minus_spuflexfairv2_w3', 'seeds': 5}
    for fedlwr_row, baseline_row in zip(fedlwr, baseline):
        row = {'seed': fedlwr_row['seed']}
        for metric in METRICS:
            row[f'{metric}_diff'] = (
                float(fedlwr_row[metric]) - float(baseline_row[metric])
            )
        paired.append(row)
    for metric in METRICS:
        values = [row[f'{metric}_diff'] for row in paired]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values)
        margin = T95_DF4 * sd / math.sqrt(len(values))
        paired_summary[f'{metric}_diff_mean'] = mean
        paired_summary[f'{metric}_diff_ci_low'] = mean - margin
        paired_summary[f'{metric}_diff_ci_high'] = mean + margin

    write_csv(out / 'fedlwr_runs_epoch30.csv', fedlwr)
    write_csv(out / 'fedlwr_vs_v2w3_summary.csv', summaries)
    write_csv(out / 'fedlwr_vs_v2w3_paired.csv', paired)
    write_csv(out / 'fedlwr_vs_v2w3_paired_summary.csv', [paired_summary])
    print(f'fedlwr_runs={len(fedlwr)} baseline_runs={len(baseline)} out={out}')


if __name__ == '__main__':
    main()
