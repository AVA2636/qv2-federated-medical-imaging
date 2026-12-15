#!/usr/bin/env python3
"""Compare completed v1 runs with the existing 1% method outputs."""

import argparse
import csv
import statistics
from pathlib import Path


def complete_global(run_root):
    candidates = []
    for path in run_root.rglob("global.csv") if run_root.exists() else []:
        rows = [row for row in csv.reader(path.open(encoding="utf-8")) if row]
        if len(rows) >= 29 and (path.parent / "epoch_30_PREC.csv").is_file():
            candidates.append(path)
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def final_row(path):
    rows = [row for row in csv.reader(path.open(encoding="utf-8")) if len(row) >= 3]
    values = list(map(float, rows[29 if len(rows) >= 30 else 28][:3]))
    dice, cvc, kvasir = values
    return dice, cvc, kvasir, max(abs(cvc - dice), abs(kvasir - dice)), abs(cvc - kvasir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--v1-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    roots = {"v1": Path(args.v1_root)}
    baseline = Path(args.baseline_root)
    for method in ("afl", "qffl", "fedmgda", "fcfl", "fedheal", "fedce"):
        roots[method] = baseline / method

    records = []
    for method, root in roots.items():
        for seed in range(5):
            run_root = root / f"s{seed}_w0" if method != "v1" else root / f"s{seed}_w5.0"
            global_csv = complete_global(run_root)
            if global_csv is None:
                continue
            dice, cvc, kvasir, ea, site_gap = final_row(global_csv)
            records.append({
                "method": method, "seed": seed, "dice": dice,
                "cvc": cvc, "kvasir": kvasir, "ea": ea,
                "site_gap": site_gap,
            })

    summary = []
    for method in roots:
        rows = [row for row in records if row["method"] == method]
        if not rows:
            continue
        summary.append({
            "method": method, "seeds": len(rows),
            "dice_mean": statistics.fmean(row["dice"] for row in rows),
            "dice_sd": statistics.stdev(row["dice"] for row in rows) if len(rows) > 1 else 0.0,
            "cvc_mean": statistics.fmean(row["cvc"] for row in rows),
            "kvasir_mean": statistics.fmean(row["kvasir"] for row in rows),
            "ea_mean": statistics.fmean(row["ea"] for row in rows),
            "ea_sd": statistics.stdev(row["ea"] for row in rows) if len(rows) > 1 else 0.0,
            "site_gap_mean": statistics.fmean(row["site_gap"] for row in rows),
        })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(output)
    for row in summary:
        print("{method}: n={seeds} Dice={dice_mean:.4f}+/-{dice_sd:.4f} EA={ea_mean:.4f}+/-{ea_sd:.4f} CVC={cvc_mean:.4f} Kvasir={kvasir_mean:.4f}".format(**row))


if __name__ == "__main__":
    main()
