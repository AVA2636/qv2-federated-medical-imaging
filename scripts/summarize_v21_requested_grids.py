#!/usr/bin/env python3
"""Summarize the matched v2-1/FlexFair grids requested on 2026-11-15."""

import argparse
import csv
import statistics
from pathlib import Path


FUNDUS_COUNTS = (7, 20, 5)
PROTOCOLS = (
    {
        'group': 'polyp1_v21',
        'dataset': 'polyp',
        'method': 'spuflexfairv21',
        'ratio': 0.01,
        'root': 'output/public_small_sample/r0p01/spuflexfairv21',
        'experiment_ids': {
            2: 'spuv21_polyp_1pct_grid_20261115',
            3: 'spuv21_polyp_1pct_w3_20261114',
            4: 'spuv21_polyp_1pct_grid_20261115',
            5: 'spuv21_polyp_1pct_grid_20261115',
            6: 'spuv21_polyp_1pct_grid_20261115',
            7: 'spuv21_polyp_1pct_grid_20261115',
            8: 'spuv21_polyp_1pct_grid_20261115',
            9: 'spuv21_polyp_1pct_grid_20261115',
            10: 'spuv21_polyp_1pct_grid_20261115',
        },
    },
    {
        'group': 'fundus_full_v21',
        'dataset': 'fundus',
        'method': 'spuflexfairv21',
        'ratio': 1.0,
        'root': 'output/fundus_full/spuflexfairv21',
        'experiment_id': 'spuv21_fundus_full_grid_20261115',
    },
    {
        'group': 'fundus_full_flexfair',
        'dataset': 'fundus',
        'method': 'flexfair',
        'ratio': 1.0,
        'root': 'output/fundus_full/flexfair',
        'experiment_id': 'flexfair_fundus_full_20261113',
    },
    {
        'group': 'fundus40_v21',
        'dataset': 'fundus',
        'method': 'spuflexfairv21',
        'ratio': 0.4,
        'root': 'output/fundus_small_sample/r0p4/spuflexfairv21',
        'experiment_id': 'spuv21_fundus_40pct_grid_20261115',
    },
    {
        'group': 'fundus40_flexfair',
        'dataset': 'fundus',
        'method': 'flexfair',
        'ratio': 0.4,
        'root': 'output/fundus_small_sample/r0p4/flexfair',
        'experiment_id': 'fundus_40pct_three_methods_20261114',
    },
)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def metrics(dataset, final):
    if dataset == 'polyp':
        overall = float(final[0])
        sites = [float(final[1]), float(final[2])]
    else:
        sites = [float(value) for value in final[1:4]]
        overall = sum(
            value * count for value, count in zip(sites, FUNDUS_COUNTS)
        ) / sum(FUNDUS_COUNTS)
    return {
        'overall_dice': overall,
        'worst_site_dice': min(sites),
        'ea': max(abs(value - overall) for value in sites),
    }


def find_run(code_root, protocol, weight, seed, epochs):
    root = code_root / protocol['root'] / f's{seed}_w{float(weight)}'
    expected_id = protocol.get('experiment_id') or protocol['experiment_ids'][weight]
    matches = []
    for path in root.rglob('model/global.csv') if root.exists() else []:
        run_dir = path.parent.parent
        args_path = run_dir / 'args.txt'
        if not args_path.is_file():
            continue
        values = read_args(args_path)
        with path.open(newline='', encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        try:
            valid = (
                len(rows) == epochs
                and values.get('experiment_id') == expected_id
                and values.get('public_dataset') == protocol['dataset']
                and values.get('method') == protocol['method']
                and int(values.get('seed', '-1')) == seed
                and int(values.get('sample_seed', '-1')) == seed
                and abs(float(values.get('sample_ratio', 'nan')) - protocol['ratio']) < 1e-12
                and abs(float(values.get('penalty_weight', 'nan')) - weight) < 1e-12
            )
        except ValueError:
            valid = False
        if valid:
            matches.append((path.stat().st_mtime, rows[-1], run_dir))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one run for {protocol['group']} weight={weight} seed={seed}; "
            f'found {len(matches)}'
        )
    return max(matches, key=lambda item: item[0])


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    runs = []
    for protocol in PROTOCOLS:
        for weight in range(2, 11):
            for seed in range(5):
                _, final, run_dir = find_run(
                    args.code_root, protocol, weight, seed, args.epochs
                )
                runs.append({
                    'group': protocol['group'],
                    'method': protocol['method'],
                    'weight': weight,
                    'seed': seed,
                    **metrics(protocol['dataset'], final),
                    'run_dir': str(run_dir),
                })

    summary = []
    for protocol in PROTOCOLS:
        for weight in range(2, 11):
            selected = [
                row for row in runs
                if row['group'] == protocol['group'] and row['weight'] == weight
            ]
            item = {
                'group': protocol['group'],
                'method': protocol['method'],
                'weight': weight,
                'seeds': len(selected),
            }
            for metric in ('overall_dice', 'worst_site_dice', 'ea'):
                values = [row[metric] for row in selected]
                item[f'{metric}_mean'] = statistics.fmean(values)
                item[f'{metric}_sd'] = statistics.stdev(values)
            summary.append(item)

    write_csv(args.out / 'runs_epoch30.csv', runs)
    write_csv(args.out / 'summary_epoch30.csv', summary)
    for row in summary:
        print(
            f"{row['group']},w={row['weight']},n={row['seeds']},"
            f"Dice={row['overall_dice_mean']:.4f}+/-{row['overall_dice_sd']:.4f},"
            f"Worst={row['worst_site_dice_mean']:.4f}+/-{row['worst_site_dice_sd']:.4f},"
            f"EA={row['ea_mean']:.4f}+/-{row['ea_sd']:.4f}"
        )


if __name__ == '__main__':
    main()
