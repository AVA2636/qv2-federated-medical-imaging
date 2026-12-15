#!/usr/bin/env python3
"""Summarize only qV3 configurations complete for every formal seed."""

import importlib.util
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    '_qv3_fundus_runner', ROOT / 'scripts' / 'run_qv3_fundus_paper_protocol.py'
)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)
protocol = runner.protocol


complete = []
records = {}
parameter, values = protocol.GRIDS['qv3']
for value in values:
    jobs = [protocol.Job('qv3', parameter, value, seed)
            for seed in protocol.SEEDS]
    found = [protocol.find_run(ROOT, job) for job in jobs]
    if all(found):
        complete.append(value)
        for job, (_, source, rows) in zip(jobs, found):
            records[(value, job.seed)] = protocol.records_for_run(
                job, source, rows
            )

print('complete_values=' + ','.join(f'{value:g}' for value in complete))
print('complete_jobs=' + str(len(complete) * len(protocol.SEEDS)))
if not complete:
    raise SystemExit(0)

selected = []
for seed in protocol.SEEDS:
    pooled = []
    for value in complete:
        pooled.extend(records[(value, seed)])
    selected.extend(protocol.top_k(pooled))

for metric in ('overall_dice', 'worst_site_dice', 'paper_ea'):
    values = [row[metric] for row in selected]
    print(f'{metric}_mean={statistics.fmean(values):.17g}')
    print(f'{metric}_population_sd={statistics.pstdev(values):.17g}')

for value in complete:
    rows = []
    for seed in protocol.SEEDS:
        rows.extend(protocol.top_k(records[(value, seed)]))
    summary = protocol.metric_summary(rows)
    print(
        f'weight={value:g} '
        f'overall={summary["overall_dice_mean"]:.17g} '
        f'worst={summary["worst_site_dice_mean"]:.17g} '
        f'ea={summary["paper_ea_mean"]:.17g}'
    )
