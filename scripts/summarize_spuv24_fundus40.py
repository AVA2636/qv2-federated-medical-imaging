#!/usr/bin/env python3
"""Validate and summarize the formal SPU-FlexFair v2-4 fundus 40% grid."""

import argparse
import csv
import statistics
from pathlib import Path


EXPERIMENT_ID = 'spuv24_relative_gate_fundus_40pct_20261115'
SITE_COUNTS = (7, 20, 5)


def read_args(path):
    return dict(
        line.partition(':')[::2]
        for line in path.read_text(encoding='utf-8').splitlines()
        if ':' in line
    )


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
    root = (
        args.code_root
        / 'output/fundus_small_sample/r0p4/spuflexfairv24'
    )

    runs = []
    for weight in range(2, 11):
        for seed in range(5):
            run_root = root / f's{seed}_w{float(weight)}'
            matches = []
            for global_csv in run_root.rglob('model/global.csv'):
                run_dir = global_csv.parent.parent
                args_path = run_dir / 'args.txt'
                if not args_path.is_file():
                    continue
                values = read_args(args_path)
                with global_csv.open(newline='', encoding='utf-8') as handle:
                    rows = [row for row in csv.reader(handle) if row]
                try:
                    valid = (
                        len(rows) == args.epochs
                        and values.get('experiment_id') == EXPERIMENT_ID
                        and values.get('public_dataset') == 'fundus'
                        and values.get('method') == 'spuflexfairv24'
                        and int(values.get('seed', '-1')) == seed
                        and int(values.get('sample_seed', '-1')) == seed
                        and abs(float(values.get('sample_ratio', 'nan')) - 0.4)
                        < 1e-12
                        and abs(float(values.get('penalty_weight', 'nan'))
                                - weight) < 1e-12
                    )
                except ValueError:
                    valid = False
                if valid:
                    matches.append((global_csv.stat().st_mtime, rows[-1]))
            if len(matches) != 1:
                raise RuntimeError(
                    f'Expected one run for weight={weight} seed={seed}; '
                    f'found {len(matches)}'
                )
            final = matches[0][1]
            sites = [float(value) for value in final[1:4]]
            overall = sum(
                score * count for score, count in zip(sites, SITE_COUNTS)
            ) / sum(SITE_COUNTS)
            runs.append({
                'weight': weight,
                'seed': seed,
                'overall_dice': overall,
                'worst_site_dice': min(sites),
                'ea': max(abs(score - overall) for score in sites),
                'site_0_dice': sites[0],
                'site_1_dice': sites[1],
                'site_2_dice': sites[2],
            })

    summary = []
    for weight in range(2, 11):
        selected = [row for row in runs if row['weight'] == weight]
        item = {'weight': weight, 'seeds': len(selected)}
        for metric in ('overall_dice', 'worst_site_dice', 'ea'):
            values = [row[metric] for row in selected]
            item[f'{metric}_mean'] = statistics.fmean(values)
            item[f'{metric}_sd'] = statistics.stdev(values)
        summary.append(item)

    write_csv(args.out / 'runs_epoch30.csv', runs)
    write_csv(args.out / 'summary_epoch30.csv', summary)
    print('weight,n,overall_mean,overall_sd,worst_mean,worst_sd,ea_mean,ea_sd')
    for row in summary:
        print(
            f"{row['weight']},{row['seeds']},"
            f"{row['overall_dice_mean']:.6f},"
            f"{row['overall_dice_sd']:.6f},"
            f"{row['worst_site_dice_mean']:.6f},"
            f"{row['worst_site_dice_sd']:.6f},"
            f"{row['ea_mean']:.6f},{row['ea_sd']:.6f}"
        )


if __name__ == '__main__':
    main()
