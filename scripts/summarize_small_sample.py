#!/usr/bin/env python3
"""Summarize small-sample runs without reducing fairness to accuracy alone."""

import argparse
import csv
import json
import statistics
from pathlib import Path


def load(global_csv, method, ratio, seed, weight):
    rows = []
    with global_csv.open(newline='', encoding='utf-8') as handle:
        raw_rows = [
            values for values in csv.reader(handle) if len(values) >= 3
        ]
    new_format = (
        (global_csv.parent / 'epoch_1_PREC.csv').is_file()
        or len(raw_rows) >= 30
    )
    first_epoch = 1 if new_format else 2
    for epoch, values in enumerate(raw_rows, start=first_epoch):
        overall, cvc, kvasir = map(float, values[:3])
        rows.append({
            'method': method, 'ratio': ratio, 'seed': seed, 'weight': weight,
            'epoch': epoch, 'dice': overall, 'cvc': cvc, 'kvasir': kvasir,
            'ea': max(abs(cvc - overall), abs(kvasir - overall)),
            'site_gap': abs(cvc - kvasir),
        })
    return rows


def find_complete(root):
    candidates = []
    for path in root.rglob('global.csv'):
        rows = sum(1 for line in path.open(encoding='utf-8') if line.strip())
        has_epoch_1 = (path.parent / 'epoch_1_PREC.csv').is_file()
        has_epoch_30 = (path.parent / 'epoch_30_PREC.csv').is_file()
        new_complete = rows >= 30 and has_epoch_1 and has_epoch_30
        legacy_complete = rows == 29 and not has_epoch_1 and has_epoch_30
        if new_complete or legacy_complete:
            candidates.append(path)
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def mean(values):
    return statistics.fmean(values)


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', default=None)
    parser.add_argument('--selection-epoch', type=int, default=30,
                        help='Pre-specified checkpoint epoch; avoids selecting on the test set')
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[1]
    output_root = Path(args.output_root) if args.output_root else code_root / 'output/public_small_sample'
    records = []
    for ratio_dir in sorted(output_root.glob('r*')):
        ratio = float(ratio_dir.name[1:].replace('p', '.'))
        for method_dir in ratio_dir.iterdir():
            if not method_dir.is_dir():
                continue
            for run_dir in method_dir.glob('s*_w*'):
                seed_text, weight_text = run_dir.name.split('_w', 1)
                path = find_complete(run_dir)
                if path:
                    rows = load(path, method_dir.name, ratio, int(seed_text[1:]), float(weight_text))
                    chosen = next((row for row in rows if row['epoch'] == args.selection_epoch), None)
                    if chosen:
                        records.append(chosen)

    # For each ratio/seed, report every weight. This keeps tuning visible instead of
    # silently choosing the best FlexFair result on the test set.
    grouped = {}
    for row in records:
        key = (row['ratio'], row['method'], row['weight'])
        grouped.setdefault(key, []).append(row)
    summary = []
    for (ratio, method, weight), rows in sorted(grouped.items()):
        summary.append({
            'ratio': ratio, 'method': method, 'weight': weight, 'seeds': len(rows),
            'dice_mean': mean(row['dice'] for row in rows),
            'dice_sd': sd([row['dice'] for row in rows]),
            'cvc_mean': mean(row['cvc'] for row in rows),
            'kvasir_mean': mean(row['kvasir'] for row in rows),
            'ea_mean': mean(row['ea'] for row in rows),
            'ea_sd': sd([row['ea'] for row in rows]),
            'site_gap_mean': mean(row['site_gap'] for row in rows),
        })
    result_dir = code_root / 'results/small_sample'
    result_dir.mkdir(parents=True, exist_ok=True)
    json_path = result_dir / 'summary.json'
    csv_path = result_dir / 'summary.csv'
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    if summary:
        with csv_path.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    print(json.dumps({'runs': len(records), 'groups': len(summary), 'summary': str(csv_path)}, indent=2))


if __name__ == '__main__':
    main()
