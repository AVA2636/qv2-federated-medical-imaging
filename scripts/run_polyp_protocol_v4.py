#!/usr/bin/env python3
"""Deterministic, stability-aware v4 stratified-polyp protocol runner."""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import run_polyp_natural_small_protocol as base
from protocol_v4_selection import SelectionUnstable, select_stable


base.EXPERIMENT_ID = 'polyp5_all_methods_protocol_v4r1_20261120'
base.PERFORMANCE_FLOOR_RATIO = 0.98
base.FORMAL_SEEDS = (5, 6, 7, 8, 9)
base.GRIDS = {'fedavg': ('none', (0.0,)), **base.GRIDS}
GATE_REPORT = 'determinism_gate.json'
SUPPLEMENTAL_VALIDATION_SEEDS = (10, 11, 12, 13, 14)


base._v4_original_command = base.command


def command(code_root, data_base, job, args):
    result = base._v4_original_command(code_root, data_base, job, args)
    return result + ['--deterministic_training', '1']


base.command = command


def candidate_runs(code_root, method, parameter, value, seeds=None):
    seeds = base.VALIDATION_SEEDS if seeds is None else seeds
    runs = []
    for seed in seeds:
        found = base.find_result(
            code_root, base.Job('validation', method, parameter, value, seed)
        )
        if not found:
            raise RuntimeError(
                f'incomplete validation: {method} {value} seed {seed}'
            )
        runs.append(found[1])
    return runs


def select(code_root, method, parameter, values, seeds=None,
           allow_unstable_fallback=False):
    candidates = {
        value: candidate_runs(
            code_root, method, parameter, value, seeds=seeds
        )
        for value in values
    }
    public_runs = None
    if method != 'fedavg':
        public_runs = candidate_runs(
            code_root, 'fedavg', 'none', 0.0, seeds=seeds
        )
    try:
        return select_stable(
            candidates, public_runs=public_runs,
            allow_unstable_fallback=allow_unstable_fallback,
        )
    except SelectionUnstable:
        raise
    except RuntimeError as error:
        raise RuntimeError(f'{method}: {error}') from error


base.select = select


def write_selection(code_root, report):
    report_root = code_root / 'output' / base.EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    destination = report_root / 'selection.json'
    temporary = report_root / 'selection.json.tmp'
    temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-base', required=True)
    parser.add_argument('--experiment-id', default=base.EXPERIMENT_ID)
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--stage', choices=('all', 'validation', 'formal'),
                        default='all')
    args = parser.parse_args()
    if args.workers != 1:
        parser.error('protocol v4.1 requires --workers 1')
    if args.attempts < 1:
        parser.error('--attempts must be positive')
    base.EXPERIMENT_ID = args.experiment_id
    code_root = Path(__file__).resolve().parents[1]
    data_base = Path(args.data_base).resolve()
    logs = code_root / 'logs' / base.EXPERIMENT_ID
    logs.mkdir(parents=True, exist_ok=True)
    gate_path = code_root / 'output' / base.EXPERIMENT_ID / GATE_REPORT
    if not gate_path.is_file():
        raise SystemExit(f'determinism gate report missing: {gate_path}')
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    required = {'qffl', 'fcfl', 'qv1'}
    configs = gate.get('configs', {})
    if (not gate.get('passed') or set(configs) != required
            or not all(configs[name].get('passed') for name in required)):
        raise SystemExit(f'determinism gate failed or incomplete: {gate_path}')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    if args.stage in ('all', 'validation'):
        jobs = [
            base.Job('validation', method, parameter, value, seed)
            for method, (parameter, values) in base.GRIDS.items()
            for value in values for seed in base.VALIDATION_SEEDS
        ]
        print(f'VALIDATION jobs={len(jobs)} workers=1', flush=True)
        base.run_jobs(code_root, data_base, jobs, args, logs)

    pending = {}
    initial_audits = {}
    selections = {}
    selection_report = {}
    for method, (parameter, values) in base.GRIDS.items():
        try:
            chosen, summaries, metadata = select(
                code_root, method, parameter, values
            )
        except SelectionUnstable as error:
            pending[method] = (parameter, error.top_candidates)
            chosen, summaries, metadata = select(
                code_root, method, parameter, values,
                allow_unstable_fallback=True,
            )
            initial_audits[method] = {
                'provisional_selected': chosen,
                'validation': {str(key): value
                               for key, value in summaries.items()},
                'selection_metadata': metadata,
            }
            print(
                f'SUPPLEMENT_REQUIRED {method} candidates='
                f'{list(error.top_candidates)}', flush=True
            )
            continue
        selections[method] = (parameter, chosen)
        selection_report[method] = {
            'protocol_version': '4.1', 'parameter': parameter,
            'selected': chosen, 'selection_metadata': metadata,
            'validation': {str(key): value for key, value in summaries.items()},
        }
        write_selection(code_root, selection_report)
        print(f'SELECT {method} {parameter}={chosen:g}', flush=True)

    if not pending:
        public_jobs = [
            base.Job('validation', 'fedavg', 'none', 0.0, seed)
            for seed in SUPPLEMENTAL_VALIDATION_SEEDS
        ]
        print('PUBLIC_REFERENCE_RESERVE jobs=5 workers=1', flush=True)
        base.run_jobs(code_root, data_base, public_jobs, args, logs)
        combined_seeds = (
            tuple(base.VALIDATION_SEEDS) + SUPPLEMENTAL_VALIDATION_SEEDS
        )
        fedavg_chosen, fedavg_summaries, fedavg_metadata = select(
            code_root, 'fedavg', 'none', (0.0,), seeds=combined_seeds,
            allow_unstable_fallback=True,
        )
        selections['fedavg'] = ('none', fedavg_chosen)
        selection_report['fedavg'] = {
            'protocol_version': '4.1', 'parameter': 'none',
            'selected': fedavg_chosen,
            'supplemental_seeds': list(SUPPLEMENTAL_VALIDATION_SEEDS),
            'selection_metadata': fedavg_metadata,
            'validation': {str(key): value
                           for key, value in fedavg_summaries.items()},
        }
        write_selection(code_root, selection_report)

    if pending:
        supplemental_jobs = [
            base.Job('validation', 'fedavg', 'none', 0.0, seed)
            for seed in SUPPLEMENTAL_VALIDATION_SEEDS
        ]
        for method, (parameter, candidates) in pending.items():
            supplemental_jobs.extend(
                base.Job('validation', method, parameter, value, seed)
                for value in candidates
                for seed in SUPPLEMENTAL_VALIDATION_SEEDS
            )
        print(
            f'SUPPLEMENTAL_VALIDATION jobs={len(supplemental_jobs)} workers=1',
            flush=True,
        )
        base.run_jobs(code_root, data_base, supplemental_jobs, args, logs)
        combined_seeds = (
            tuple(base.VALIDATION_SEEDS) + SUPPLEMENTAL_VALIDATION_SEEDS
        )
        fedavg_chosen, fedavg_summaries, fedavg_metadata = select(
            code_root, 'fedavg', 'none', (0.0,), seeds=combined_seeds,
            allow_unstable_fallback=True,
        )
        selections['fedavg'] = ('none', fedavg_chosen)
        selection_report['fedavg'] = {
            'protocol_version': '4.1', 'parameter': 'none',
            'selected': fedavg_chosen,
            'supplemental_seeds': list(SUPPLEMENTAL_VALIDATION_SEEDS),
            'selection_metadata': fedavg_metadata,
            'validation': {str(key): value
                           for key, value in fedavg_summaries.items()},
        }
        write_selection(code_root, selection_report)
        for method, (parameter, candidates) in pending.items():
            chosen, summaries, metadata = select(
                code_root, method, parameter, candidates,
                seeds=combined_seeds, allow_unstable_fallback=True,
            )
            selections[method] = (parameter, chosen)
            selection_report[method] = {
                'protocol_version': '4.1', 'parameter': parameter,
                'selected': chosen,
                'supplemental_seeds': list(SUPPLEMENTAL_VALIDATION_SEEDS),
                'initial_selection_audit': initial_audits[method],
                'selection_metadata': metadata,
                'validation': {str(key): value
                               for key, value in summaries.items()},
            }
            write_selection(code_root, selection_report)
            print(
                f'SELECT_AFTER_SUPPLEMENT {method} {parameter}={chosen:g}',
                flush=True,
            )

    if args.stage in ('all', 'formal'):
        jobs = []
        for method in base.METHODS:
            parameter, value = selections.get(method, ('none', 0.0))
            jobs.extend(
                base.Job('formal', method, parameter, value, seed)
                for seed in base.FORMAL_SEEDS
            )
        print(f'FORMAL jobs={len(jobs)} workers=1', flush=True)
        base.run_jobs(code_root, data_base, jobs, args, logs)
        report = {}
        for method in base.METHODS:
            parameter, value = selections.get(method, ('none', 0.0))
            runs = [
                base.find_result(
                    code_root,
                    base.Job('formal', method, parameter, value, seed),
                )[1]
                for seed in base.FORMAL_SEEDS
            ]
            report[method] = {'parameter': parameter, 'value': value}
            for metric in ('overall_dice', 'worst_site_dice', 'ea'):
                metric_values = [run[metric] for run in runs]
                report[method][metric + '_mean'] = statistics.fmean(metric_values)
                report[method][metric + '_sd'] = statistics.stdev(metric_values)
        report_root = code_root / 'output' / base.EXPERIMENT_ID
        (report_root / 'formal_summary.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
        print('FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
