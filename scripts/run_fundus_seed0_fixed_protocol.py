#!/usr/bin/env python3
"""Explore configurations on seed 0, freeze one, then run seeds 1-4."""

import argparse
import csv
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_flexfair_paper_protocol as base


base.EXPERIMENT_ID = 'fundus_seed0_fixed_top20_20261120'
EXPLORATION_SEED = 0
EVALUATION_SEEDS = (1, 2, 3, 4)
ALL_SEEDS = (EXPLORATION_SEED,) + EVALUATION_SEEDS
PERFORMANCE_FLOOR_RATIO = 0.95


def config_top20(code_root, method, parameter, value, seed):
    job = base.Job(method, parameter, value, seed)
    found = base.find_run(code_root, job)
    if not found:
        raise RuntimeError(f'incomplete run: {job}')
    _, source, rows = found
    selected = base.top_k(base.records_for_run(job, source, rows))
    summary = base.metric_summary(selected)
    summary['selected_epochs'] = [row['epoch'] for row in selected]
    return summary


def choose_config(configs):
    best_overall = max(item['overall_dice_mean'] for item in configs.values())
    floor = PERFORMANCE_FLOOR_RATIO * best_overall
    eligible = [
        value for value, item in configs.items()
        if item['overall_dice_mean'] >= floor
    ]
    selected = min(eligible, key=lambda value: (
        configs[value]['paper_ea_mean'],
        -configs[value]['worst_site_dice_mean'],
        -configs[value]['overall_dice_mean'],
        value,
    ))
    return selected, floor, eligible


def explore_and_select(code_root):
    report = {}
    selections = {}
    for method, (parameter, values) in base.GRIDS.items():
        configs = {
            value: config_top20(
                code_root, method, parameter, value, EXPLORATION_SEED
            ) for value in values
        }
        selected, floor, eligible = choose_config(configs)
        selections[method] = (parameter, selected)
        report[method] = {
            'parameter': parameter,
            'selected': selected,
            'exploration_seed': EXPLORATION_SEED,
            'overall_performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
            'overall_performance_floor': floor,
            'eligible': eligible,
            'configs': {str(value): item for value, item in configs.items()},
        }
        print(f'SELECT {method} {parameter}={selected:g}', flush=True)

    root = code_root / 'output' / base.EXPERIMENT_ID
    root.mkdir(parents=True, exist_ok=True)
    destination = root / 'selection.json'
    temporary = root / 'selection.json.tmp'
    temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temporary.replace(destination)
    return selections, report


def load_selection(code_root):
    path = code_root / 'output' / base.EXPERIMENT_ID / 'selection.json'
    if not path.is_file():
        raise RuntimeError(f'selection manifest missing: {path}')
    report = json.loads(path.read_text(encoding='utf-8'))
    expected = set(base.GRIDS)
    if set(report) != expected:
        raise RuntimeError('selection manifest method set does not match protocol')
    selections = {
        method: (item['parameter'], float(item['selected']))
        for method, item in report.items()
    }
    return selections, report


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_fixed(code_root, selections):
    selected_rows = []
    per_seed = []
    for method, (parameter, value) in selections.items():
        for seed in ALL_SEEDS:
            job = base.Job(method, parameter, value, seed)
            found = base.find_run(code_root, job)
            if not found:
                raise RuntimeError(f'incomplete fixed-config run: {job}')
            _, source, rows = found
            chosen = base.top_k(base.records_for_run(job, source, rows))
            selected_rows.extend(chosen)
            per_seed.append({
                'method': method, 'parameter': parameter, 'value': value,
                'seed': seed,
                'seed_role': 'selection' if seed == 0 else 'evaluation',
                **base.metric_summary(chosen),
            })

    summary = []
    evaluation_only = []
    for method, (parameter, value) in selections.items():
        rows = [row for row in selected_rows if row['method'] == method]
        evaluation_rows = [row for row in rows if row['seed'] in EVALUATION_SEEDS]
        summary.append({
            'method': method, 'parameter': parameter, 'value': value,
            'seeds': len(ALL_SEEDS), 'top_k_per_seed': base.TOP_K,
            **base.metric_summary(rows),
        })
        evaluation_only.append({
            'method': method, 'parameter': parameter, 'value': value,
            'seeds': len(EVALUATION_SEEDS), 'top_k_per_seed': base.TOP_K,
            **base.metric_summary(evaluation_rows),
        })

    root = code_root / 'output' / base.EXPERIMENT_ID
    write_csv(root / 'fixed_top20_summary_all5.csv', summary)
    write_csv(root / 'fixed_top20_summary_evaluation4.csv', evaluation_only)
    write_csv(root / 'fixed_top20_per_seed.csv', per_seed)
    write_csv(root / 'fixed_top20_selected_rows.csv', selected_rows)
    payload = {
        'protocol': 'seed-0 selection plus frozen seeds 1-4',
        'experiment_id': base.EXPERIMENT_ID,
        'selection_seed': EXPLORATION_SEED,
        'evaluation_seeds': list(EVALUATION_SEEDS),
        'performance_floor_ratio': PERFORMANCE_FLOOR_RATIO,
        'summary_all5': summary,
        'summary_evaluation4': evaluation_only,
        'per_seed': per_seed,
    }
    (root / 'fixed_protocol_summary.json').write_text(
        json.dumps(payload, indent=2), encoding='utf-8'
    )
    return payload


def run_jobs(code_root, data_root, jobs, args, log_root):
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = [
            pool.submit(base.execute, code_root, data_root, job, args, log_root)
            for job in jobs
        ]
        for future in as_completed(futures):
            future.result()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument(
        '--stage', choices=('all', 'explore', 'evaluate', 'summary'),
        default='all',
    )
    args = parser.parse_args()
    if args.workers != 1:
        parser.error('protocol requires one process per GPU (--workers 1)')
    if args.attempts < 1:
        parser.error('--attempts must be positive')
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / 'logs' / base.EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    selections = None
    if args.stage in ('all', 'explore'):
        jobs = [
            base.Job(method, parameter, value, EXPLORATION_SEED)
            for method, (parameter, values) in base.GRIDS.items()
            for value in values
        ]
        print(f'EXPLORATION jobs={len(jobs)} seed=0 workers=1', flush=True)
        run_jobs(code_root, data_root, jobs, args, log_root)
        selections, _ = explore_and_select(code_root)
        print('EXPLORATION_COMPLETE', flush=True)

    if args.stage in ('all', 'evaluate'):
        if selections is None:
            selections, _ = load_selection(code_root)
        jobs = [
            base.Job(method, parameter, value, seed)
            for method, (parameter, value) in selections.items()
            for seed in EVALUATION_SEEDS
        ]
        print(f'FIXED_EVALUATION jobs={len(jobs)} seeds=1-4 workers=1', flush=True)
        run_jobs(code_root, data_root, jobs, args, log_root)
        print('FIXED_EVALUATION_COMPLETE', flush=True)

    if args.stage in ('all', 'summary'):
        if selections is None:
            selections, _ = load_selection(code_root)
        report = summarize_fixed(code_root, selections)
        print(json.dumps(report['summary_all5'], indent=2), flush=True)
        print('SEED0_FIXED_PROTOCOL_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
