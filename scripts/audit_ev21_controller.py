#!/usr/bin/env python3
"""Summarize EV2-1 controller behavior from appended run logs."""

import argparse
import ast
import statistics
from pathlib import Path


def parse_payload(line, prefix):
    return ast.literal_eval(line[len(prefix):].strip())


def latest_run(path, rounds):
    ev1 = []
    audits = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('[EV1] '):
            ev1.append(parse_payload(line, '[EV1] '))
        elif line.startswith('[EV2-1 audit] '):
            audits.append(parse_payload(line, '[EV2-1 audit] '))
    return ev1[-rounds:], audits[-rounds:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log-root', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=30)
    parser.add_argument('--pattern', default='s*_r0.7.log')
    args = parser.parse_args()

    all_rows = []
    for path in sorted(args.log_root.glob(args.pattern)):
        ev1, audits = latest_run(path, args.rounds)
        paired = list(zip(ev1, audits))
        mismatch = sum(
            int(row.get('weakest_site') != audit.get('worst_site'))
            for row, audit in paired
        )
        active = sum(bool(row.get('fairness_active')) for row, _ in paired)
        rollbacks = sum(bool(audit.get('rolled_back')) for _, audit in paired)
        blends = [row.get('ev21_effective_afl_blend', 0.0) for row, _ in paired]
        trusts = [row.get('ev21_trust', 0.0) for row, _ in paired]
        reliabilities = [audit.get('reliability', 0.0) for _, audit in paired]
        weights = [row.get('aggregation_weights') for row, _ in paired]
        weights = [value for value in weights if value]
        summary = {
            'seed': path.stem.split('_')[0],
            'rounds': len(paired),
            'active_rate': active / max(len(paired), 1),
            'weak_site_mismatch_rate': mismatch / max(len(paired), 1),
            'rollbacks': rollbacks,
            'mean_reliability': statistics.fmean(reliabilities),
            'mean_effective_blend': statistics.fmean(blends),
            'mean_trust': statistics.fmean(trusts),
            'mean_weights': [
                statistics.fmean(row[index] for row in weights)
                for index in range(len(weights[0]))
            ],
        }
        all_rows.append(summary)
        print(summary)

    print({
        'seeds': len(all_rows),
        'mean_active_rate': statistics.fmean(
            row['active_rate'] for row in all_rows
        ),
        'mean_weak_site_mismatch_rate': statistics.fmean(
            row['weak_site_mismatch_rate'] for row in all_rows
        ),
        'total_rollbacks': sum(row['rollbacks'] for row in all_rows),
        'mean_effective_blend': statistics.fmean(
            row['mean_effective_blend'] for row in all_rows
        ),
    })


if __name__ == '__main__':
    main()
