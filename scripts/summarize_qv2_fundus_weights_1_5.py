#!/usr/bin/env python3
"""Recompute qV2 weights 1-5 with the locked pooled Top-20 rule."""

import importlib.util
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    '_locked_fundus', ROOT / 'scripts' / 'run_locked_fundus_paper_protocol.py'
)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)
protocol = runner.protocol

selected = []
for seed in protocol.SEEDS:
    pooled = []
    for value in (1.0, 2.0, 3.0, 4.0, 5.0):
        job = protocol.Job('qv2', 'penalty_weight', value, seed)
        found = protocol.find_run(ROOT, job)
        if not found:
            raise RuntimeError(f'incomplete run: {job}')
        _, source, rows = found
        pooled.extend(protocol.records_for_run(job, source, rows))
    selected.extend(protocol.top_k(pooled))

for metric in ('overall_dice', 'worst_site_dice', 'paper_ea'):
    values = [row[metric] for row in selected]
    print(f'{metric}_mean={statistics.fmean(values):.17g}')
    print(f'{metric}_population_sd={statistics.pstdev(values):.17g}')
