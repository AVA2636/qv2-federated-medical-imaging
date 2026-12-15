#!/usr/bin/env python3
"""Seed-0 exploration followed by fixed-configuration polyp5 runs."""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_flexfair_paper_polyp5_protocol as base

base.EXPERIMENT_ID = 'polyp5_seed0_selected_paper_protocol_20261121'
EXPLORATION_SEED = 0
REMAINING_SEEDS = (1, 2, 3, 4)
ALL_SEEDS = (0, 1, 2, 3, 4)
PERFORMANCE_FLOOR_RATIO = 0.95


def run_jobs(code_root, data_root, jobs, args, log_root):
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = [pool.submit(base.base.execute, code_root, data_root, job, args, log_root) for job in jobs]
        for future in as_completed(futures):
            future.result()


def load_records(code_root, job):
    found = base.find_run(code_root, job)
    if not found:
        raise RuntimeError(f'incomplete run: {job}')
    _, source, rows = found
    return base.base.records_for_run(job, source, rows)


def explore_and_select(code_root):
    selections, audit = {}, {}
    for method, (parameter, values) in base.base.GRIDS.items():
        summaries = {}
        for value in values:
            job = base.base.Job(method, parameter, value, EXPLORATION_SEED)
            summaries[value] = base.base.metric_summary(base.base.top_k(load_records(code_root, job)))
        best_overall = max(row['overall_dice_mean'] for row in summaries.values())
        best_worst = max(row['worst_site_dice_mean'] for row in summaries.values())
        floors = {'overall_dice': PERFORMANCE_FLOOR_RATIO * best_overall,
                  'worst_site_dice': PERFORMANCE_FLOOR_RATIO * best_worst}
        eligible = [value for value, row in summaries.items()
                    if row['overall_dice_mean'] >= floors['overall_dice']
                    and row['worst_site_dice_mean'] >= floors['worst_site_dice']]
        selected = min(eligible, key=lambda value: (summaries[value]['paper_ea_mean'],
                                                      -summaries[value]['worst_site_dice_mean'],
                                                      -summaries[value]['overall_dice_mean'], value))
        selections[method] = (parameter, selected)
        audit[method] = {'parameter': parameter, 'selected': selected,
                         'selection_seed': EXPLORATION_SEED,
                         'performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
                         'performance_floors': floors, 'eligible': eligible,
                         'configurations': {str(key): value for key, value in summaries.items()}}
        print(f'SELECT {method} {parameter}={selected:g}', flush=True)
    return selections, audit


def summarize(code_root, selections, audit):
    selected_rows, per_seed, summary = [], [], []
    for method, (parameter, value) in selections.items():
        for seed in ALL_SEEDS:
            chosen = base.base.top_k(load_records(code_root, base.base.Job(method, parameter, value, seed)))
            selected_rows.extend(chosen)
            per_seed.append({'method': method, 'parameter': parameter,
                             'selected_value': value, 'seed': seed,
                             **base.base.metric_summary(chosen)})
        rows = [row for row in selected_rows if row['method'] == method]
        summary.append({'method': method, 'parameter': parameter,
                        'selected_value': value, 'seeds': len(ALL_SEEDS),
                        'top_k_per_seed': base.base.TOP_K,
                        **base.base.metric_summary(rows)})
    report_root = code_root / 'output' / base.EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    base.base.write_csv(report_root / 'paper_top20_summary.csv', summary)
    base.base.write_csv(report_root / 'paper_top20_per_seed.csv', per_seed)
    base.base.write_csv(report_root / 'paper_top20_selected_rows.csv', selected_rows)
    payload = {'protocol': 'seed-0 selected FlexFair paper-style',
               'experiment_id': base.EXPERIMENT_ID,
               'selection_seed': EXPLORATION_SEED,
               'remaining_seeds': list(REMAINING_SEEDS),
               'performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
               'selection_audit': audit, 'summary': summary, 'per_seed': per_seed}
    (report_root / 'selection.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    (report_root / 'paper_protocol_summary.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'exploration', 'remaining', 'summary'), default='all')
    args = parser.parse_args()
    if args.workers != 1:
        parser.error('protocol requires one process per GPU (--workers 1)')
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / 'logs' / base.EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if args.stage in ('all', 'exploration'):
        jobs = [base.base.Job(method, parameter, value, EXPLORATION_SEED)
                for method, (parameter, values) in base.base.GRIDS.items() for value in values]
        print(f'EXPLORATION jobs={len(jobs)} workers=1', flush=True)
        run_jobs(code_root, data_root, jobs, args, log_root)
    selections, audit = explore_and_select(code_root)
    report_root = code_root / 'output' / base.EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / 'selection.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    if args.stage in ('all', 'remaining'):
        jobs = [base.base.Job(method, parameter, value, seed)
                for method, (parameter, value) in selections.items() for seed in REMAINING_SEEDS]
        print(f'REMAINING jobs={len(jobs)} workers=1', flush=True)
        run_jobs(code_root, data_root, jobs, args, log_root)
    if args.stage in ('all', 'summary'):
        report = summarize(code_root, selections, audit)
        print(json.dumps(report['summary'], indent=2), flush=True)
        print('POLYP5_SEED0_SELECTED_PROTOCOL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
