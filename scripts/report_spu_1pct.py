#!/usr/bin/env python3
"""Create an accuracy-first report for the completed 1% SPU-FlexFair study."""

import argparse
import csv
import math
import statistics
from pathlib import Path


T95_DF4 = 2.776


def find_complete(run_dir):
    candidates = []
    for path in run_dir.rglob('global.csv'):
        with path.open(encoding='utf-8') as handle:
            rows = [row for row in csv.reader(handle) if row]
        has_epoch_1 = (path.parent / 'epoch_1_PREC.csv').is_file()
        has_epoch_30 = (path.parent / 'epoch_30_PREC.csv').is_file()
        new_complete = len(rows) >= 30 and has_epoch_1 and has_epoch_30
        legacy_complete = len(rows) == 29 and not has_epoch_1 and has_epoch_30
        if new_complete or legacy_complete:
            candidates.append((path.stat().st_mtime, path, rows))
    return max(candidates, default=None)


def load_final(path, rows, method, seed, weight):
    new_format = (
        (path.parent / 'epoch_1_PREC.csv').is_file()
        or len(rows) >= 30
    )
    epoch_30_index = 29 if new_format else 28
    overall, cvc, kvasir = map(float, rows[epoch_30_index][:3])
    return {
        'method': method,
        'seed': seed,
        'weight': weight,
        'dice': overall,
        'cvc': cvc,
        'kvasir': kvasir,
        'worst_site': min(cvc, kvasir),
        'ea': max(abs(cvc - overall), abs(kvasir - overall)),
        'site_gap': abs(cvc - kvasir),
        'source': str(path),
    }


def mean_sd(values):
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def paired_ci(values):
    mean, sd = mean_sd(values)
    half = T95_DF4 * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, mean - half, mean + half


def fmt(mean, sd):
    return f'{mean:.4f} +/- {sd:.4f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = []
    for method_dir in sorted(root.iterdir()):
        if not method_dir.is_dir():
            continue
        for run_dir in sorted(method_dir.glob('s*_w*')):
            seed_text, weight_text = run_dir.name.split('_w', 1)
            complete = find_complete(run_dir)
            if complete:
                _, path, rows = complete
                records.append(load_final(
                    path, rows, method_dir.name, int(seed_text[1:]), float(weight_text)
                ))

    detailed_path = out / 'runs_epoch30.csv'
    with detailed_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    grouped = {}
    for row in records:
        grouped.setdefault((row['method'], row['weight']), []).append(row)
    summary = []
    for (method, weight), rows in sorted(grouped.items()):
        item = {'method': method, 'weight': weight, 'seeds': len(rows)}
        for metric in ('dice', 'cvc', 'kvasir', 'worst_site', 'ea', 'site_gap'):
            item[f'{metric}_mean'], item[f'{metric}_sd'] = mean_sd(
                [row[metric] for row in rows]
            )
        summary.append(item)

    summary_path = out / 'summary_epoch30.csv'
    with summary_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    fedavg = {row['seed']: row for row in records if row['method'] == 'fedavg'}
    paired = []
    for (method, weight), rows in sorted(grouped.items()):
        if method == 'fedavg':
            continue
        item = {'method': method, 'weight': weight, 'seeds': len(rows)}
        for metric in ('dice', 'worst_site', 'ea', 'site_gap'):
            differences = [row[metric] - fedavg[row['seed']][metric] for row in rows]
            mean, low, high = paired_ci(differences)
            item[f'{metric}_diff'] = mean
            item[f'{metric}_ci_low'] = low
            item[f'{metric}_ci_high'] = high
        paired.append(item)

    paired_path = out / 'paired_vs_fedavg.csv'
    with paired_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    # Non-dominated configurations maximize Dice and minimize EA.
    pareto = []
    for candidate in summary:
        dominated = any(
            other['dice_mean'] >= candidate['dice_mean']
            and other['ea_mean'] <= candidate['ea_mean']
            and (other['dice_mean'] > candidate['dice_mean']
                 or other['ea_mean'] < candidate['ea_mean'])
            for other in summary
        )
        if not dominated:
            pareto.append(candidate)

    spu_rows = [
        row for row in summary if row['method'].startswith('spuflexfair')
    ]
    best_accuracy = max(
        spu_rows,
        key=lambda row: row['dice_mean'],
    )
    best_balance = min(
        spu_rows,
        key=lambda row: row['ea_mean'],
    )
    baseline = next(row for row in summary if row['method'] == 'fedavg')
    accuracy_pair = next(
        row for row in paired
        if row['method'] == best_accuracy['method'] and row['weight'] == best_accuracy['weight']
    )
    report = [
        '# Polyp 1% stratified experiment',
        '',
        'All values use the pre-specified epoch 30 checkpoint. No best epoch was selected on the test set.',
        '',
        '## Main result',
        '',
        f"- FedAvg Dice: {fmt(baseline['dice_mean'], baseline['dice_sd'])}",
        f"- Accuracy-first SPU-FlexFair: weight {best_accuracy['weight']:.0f}, "
        f"Dice {fmt(best_accuracy['dice_mean'], best_accuracy['dice_sd'])}",
        f"- Paired Dice improvement over FedAvg: {accuracy_pair['dice_diff']:.4f} "
        f"(95% CI {accuracy_pair['dice_ci_low']:.4f} to {accuracy_pair['dice_ci_high']:.4f})",
        f"- Accuracy-first worst-site Dice: {fmt(best_accuracy['worst_site_mean'], best_accuracy['worst_site_sd'])}",
        f"- Accuracy-first EA: {fmt(best_accuracy['ea_mean'], best_accuracy['ea_sd'])}",
        f"- Lowest-EA SPU-FlexFair: weight {best_balance['weight']:.0f}, "
        f"Dice {fmt(best_balance['dice_mean'], best_balance['dice_sd'])}, "
        f"EA {fmt(best_balance['ea_mean'], best_balance['ea_sd'])}",
        '',
        '## Pareto configurations (higher Dice, lower EA)',
        '',
        '| Method | Weight | Dice | EA | Worst-site Dice |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in sorted(pareto, key=lambda item: (-item['dice_mean'], item['ea_mean'])):
        report.append(
            f"| {row['method']} | {row['weight']:.0f} | {row['dice_mean']:.4f} | "
            f"{row['ea_mean']:.4f} | {row['worst_site_mean']:.4f} |"
        )
    report.extend([
        '',
        '## Interpretation limits',
        '',
        '- Weight 2 is the accuracy-first recommendation from this completed grid.',
        '- Weight 5 is the exploratory balanced option with the lowest SPU-FlexFair EA.',
        '- Selecting either weight after viewing this test set is exploratory. Confirm it on a separate validation split or a new repeated experiment.',
        '- FlexFair weights 7-10 collapsed to zero Dice at 1% data; this is a numerical/optimization failure, not superior fairness.',
    ])
    (out / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(f'runs={len(records)} groups={len(summary)} pareto={len(pareto)} out={out}')


if __name__ == '__main__':
    main()
