#!/usr/bin/env python3
"""Create matched paper-style top-20 summaries for three protocols."""

import argparse
import csv
import statistics
from pathlib import Path


PROTOCOLS = {
    'polyp_1pct': {
        'dataset': 'polyp',
        'ratio': 0.01,
        'root': 'output/public_small_sample/r0p01',
        'methods': {
            'fedavg': ('spuv2_v2_20261108', (0.0,)),
            'flexfair': ('flexfair_comparison_20261108', tuple(range(2, 11))),
            'afl': ('huang_fairness_1pct_20261109', (0.0,)),
            'qffl': ('huang_fairness_1pct_20261109', (0.0,)),
            'fedmgda': ('huang_fairness_1pct_20261109', (0.0,)),
            'fcfl': ('huang_fairness_1pct_20261109', (0.0,)),
            'fedheal': ('huang_fairness_1pct_20261109', (0.0,)),
            'fedce': ('huang_fairness_1pct_20261109', (0.0,)),
            'fedlwr': ('fedlwr_miccai2024_1pct_20261112', (0.0,)),
            'spuflexfairv2': ('spuv2_v2_20261108', tuple(range(2, 11))),
            'ev1': ('ev1_polyp_1pct_finalsync_grid_20261115', tuple(range(2, 11))),
        },
    },
    'fundus_full': {
        'dataset': 'fundus',
        'ratio': 1.0,
        'root': 'output/fundus_full',
        'methods': {
            'fedavg': ('fedavg_fundus_full_40_20261116', (0.0,)),
            'flexfair': ('flexfair_fundus_full_20261113', tuple(range(2, 11))),
            'afl': ('remaining_fundus_full_20261116', (0.0,)),
            'qffl': ('remaining_fundus_full_20261116', (0.0,)),
            'fedmgda': ('remaining_fundus_full_20261116', (0.0,)),
            'fcfl': ('remaining_fundus_full_20261116', (0.0,)),
            'fedheal': ('remaining_fundus_full_20261116', (0.0,)),
            'fedce': ('remaining_fundus_full_20261116', (0.0,)),
            'fedlwr': ('remaining_fundus_full_20261116', (0.0,)),
            'ev1': ('ev1_fundus_full_finalsync_grid_20261115', tuple(range(2, 11))),
            'ev2': ('ev2_fundus_full_grid_20261116', tuple(range(2, 11))),
            'ev2-1': ('ev21_fundus_full_r07_20261116', (0.7,)),
            'nv': ('nv_fundus_full_20261116', (0.8,)),
        },
    },
    'fundus_40pct': {
        'dataset': 'fundus',
        'ratio': 0.4,
        'root': 'output/fundus_small_sample/r0p4',
        'methods': {
            'fedavg': ('fedavg_fundus_full_40_20261116', (0.0,)),
            'flexfair': ('fundus_40pct_three_methods_20261114', tuple(range(2, 11))),
            'ev1': ('ev1_fundus_40pct_finalsync_grid_20261115', tuple(range(2, 11))),
        },
    },
}
FUNDUS_COUNTS = (7, 20, 5)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


def weight_roots(root, seed, weight):
    return tuple(dict.fromkeys((
        root / f's{seed}_w{weight:g}',
        root / f's{seed}_w{float(weight)}',
    )))


def find_run(root, method, experiment_id, ratio, weight, seed):
    matches = []
    for weight_root in weight_roots(root / method, seed, weight):
        for path in weight_root.rglob('model/global.csv') if weight_root.exists() else []:
            args_path = path.parent.parent / 'args.txt'
            if not args_path.is_file():
                continue
            values = read_args(args_path)
            with path.open(newline='', encoding='utf-8') as handle:
                rows = [row for row in csv.reader(handle) if row]
            try:
                valid = (
                    len(rows) == 30
                    and values.get('experiment_id') == experiment_id
                    and values.get('method') in (method, 'spuflexfair_v2')
                    and int(values.get('seed', '-1')) == seed
                    and int(values.get('sample_seed', '-1')) == seed
                    and abs(float(values.get('sample_ratio', 'nan')) - ratio) < 1e-12
                    and (
                        (
                            method in ('ev2-1', 'nv')
                            and abs(float(values.get(
                                (
                                    'ev21_fairness_ratio'
                                    if method == 'ev2-1'
                                    else 'nv_fairness_priority'
                                ), 'nan'
                            )) - weight) < 1e-12
                        )
                        or (
                            method not in ('ev2-1', 'nv')
                            and (
                                method not in (
                                    'flexfair', 'spuflexfairv2', 'ev1', 'ev2'
                                )
                                or abs(float(values.get(
                                    'penalty_weight', 'nan'
                                )) - weight) < 1e-12
                            )
                        )
                    )
                )
            except ValueError:
                valid = False
            if valid:
                matches.append((path.stat().st_mtime, path, rows))
    if not matches:
        raise RuntimeError(
            f'missing formal run: {method=} {weight=} {seed=} {ratio=}'
        )
    return max(matches, key=lambda item: item[0])


def record(dataset, protocol, method, seed, weight, epoch, row, source):
    if dataset == 'polyp':
        overall = float(row[0])
        sites = [float(row[1]), float(row[2])]
    else:
        sites = [float(value) for value in row[1:4]]
        # Paper Eq. (1): Dice is computed over all test samples, so the
        # hospital means are weighted by their test-set counts.
        overall = sum(
            site * count for site, count in zip(sites, FUNDUS_COUNTS)
        ) / sum(FUNDUS_COUNTS)
    ea = max(abs(site - overall) for site in sites)
    return {
        'protocol': protocol,
        'method': method,
        'seed': seed,
        'weight': weight,
        'epoch': epoch,
        'overall_dice': overall,
        'worst_site_dice': min(sites),
        'ea': ea,
        'source': str(source),
    }


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    selected = []
    per_seed = []
    for protocol, config in PROTOCOLS.items():
        protocol_root = args.code_root / config['root']
        for method, (experiment_id, weights) in config['methods'].items():
            for seed in range(5):
                candidates = []
                for weight in weights:
                    _, source, rows = find_run(
                        protocol_root, method, experiment_id,
                        config['ratio'], float(weight), seed,
                    )
                    candidates.extend(
                        record(
                            config['dataset'], protocol, method, seed,
                            float(weight), epoch, row, source,
                        )
                        for epoch, row in enumerate(rows, start=1)
                    )
                chosen = sorted(
                    candidates,
                    key=lambda item: (-item['overall_dice'], item['epoch'], item['weight']),
                )[:20]
                if len(chosen) != 20:
                    raise RuntimeError(
                        f'top-20 incomplete: {protocol=} {method=} {seed=}'
                    )
                selected.extend(chosen)
                per_seed.append({
                    'protocol': protocol,
                    'method': method,
                    'seed': seed,
                    'candidate_count': len(candidates),
                    'selected_count': len(chosen),
                    'dice_mean': statistics.fmean(
                        row['overall_dice'] for row in chosen
                    ),
                    'worst_mean': statistics.fmean(
                        row['worst_site_dice'] for row in chosen
                    ),
                    'ea_mean': statistics.fmean(row['ea'] for row in chosen),
                })

    summary = []
    for protocol, config in PROTOCOLS.items():
        for method in config['methods']:
            rows = [
                row for row in selected
                if row['protocol'] == protocol and row['method'] == method
            ]
            if len(rows) != 100:
                raise RuntimeError(
                    f'expected 100 selected rows: {protocol=} {method=}'
                )
            item = {
                'protocol': protocol,
                'method': method,
                'seeds': 5,
                'selected_checkpoints': 100,
            }
            for metric in ('overall_dice', 'worst_site_dice', 'ea'):
                values = [row[metric] for row in rows]
                item[f'{metric}_mean'] = statistics.fmean(values)
                item[f'{metric}_population_sd'] = statistics.pstdev(values)
            summary.append(item)

    write_csv(args.out / 'paper_top20_summary.csv', summary)
    write_csv(args.out / 'paper_top20_per_seed.csv', per_seed)
    write_csv(args.out / 'paper_top20_selected_rows.csv', selected)
    writer = csv.DictWriter(__import__('sys').stdout, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)


if __name__ == '__main__':
    main()
