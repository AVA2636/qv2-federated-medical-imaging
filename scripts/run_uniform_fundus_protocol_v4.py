#!/usr/bin/env python3
"""Deterministic, stability-aware v4 full-fundus protocol runner."""

import argparse
import json
import os
import sys
from pathlib import Path

import run_uniform_fundus_full_20261117 as base
from protocol_v4_selection import SelectionUnstable, select_stable


base.EXPERIMENT_ID = 'uniform_fundus_full_protocol_v4r1_20261120'
base.PERFORMANCE_FLOOR_RATIO = 0.98
base.FORMAL_SEEDS = (5, 6, 7, 8, 9)
base.GRIDS = {'fedavg': ('none', (0.0,)), **base.GRIDS}

GATE_REPORT = 'determinism_gate.json'
SUPPLEMENTAL_VALIDATION_SEEDS = (10, 11, 12, 13, 14)


def _command(code_root, data_root, job, python, gpu):
    command = base._v4_original_command(code_root, data_root, job, python, gpu)
    command += ['--deterministic_training', '1']
    return command


base._v4_original_command = base.command
base.command = _command


def _candidate_runs(code_root, method, parameter, value, seeds=None):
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


def select_config(code_root, method, parameter, candidates, seeds=None,
                  allow_unstable_fallback=False):
    values = {
        candidate: _candidate_runs(
            code_root, method, parameter, candidate, seeds=seeds
        )
        for candidate in candidates
    }
    public_runs = None
    if method != 'fedavg':
        public_runs = _candidate_runs(
            code_root, 'fedavg', 'none', 0.0, seeds=seeds
        )
    try:
        return select_stable(
            values, public_runs=public_runs,
            allow_unstable_fallback=allow_unstable_fallback,
        )
    except SelectionUnstable:
        raise
    except RuntimeError as error:
        raise RuntimeError(f'{method}: {error}') from error


base.select_config = select_config


def _write_selection(code_root, report):
    report_root = code_root / 'output' / base.EXPERIMENT_ID
    report_root.mkdir(parents=True, exist_ok=True)
    destination = report_root / 'selection.json'
    temporary = report_root / 'selection.json.tmp'
    temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', required=True)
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
    code_root = Path(__file__).resolve().parents[1]
    data_root = Path(args.data_root).resolve()
    log_root = code_root / 'logs' / base.EXPERIMENT_ID
    log_root.mkdir(parents=True, exist_ok=True)
    gate_path = code_root / 'output' / base.EXPERIMENT_ID / GATE_REPORT
    if not gate_path.is_file():
        raise SystemExit(f'determinism gate report missing: {gate_path}')
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    if not gate.get('passed'):
        raise SystemExit(f'determinism gate failed: {gate_path}')
    required = {'qffl', 'fcfl', 'qv1'}
    configs = gate.get('configs', {})
    if set(configs) != required or not all(
            configs[name].get('passed') for name in required):
        raise SystemExit(f'incomplete determinism gate report: {gate_path}')

    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

    if args.stage in ('all', 'validation'):
        jobs = [
            base.Job('validation', method, parameter, value, seed)
            for method, (parameter, candidates) in base.GRIDS.items()
            for value in candidates for seed in base.VALIDATION_SEEDS
        ]
        print(f'VALIDATION jobs={len(jobs)} workers=1', flush=True)
        base.run_jobs(code_root, data_root, jobs, args, log_root)

    pending = {}
    initial_audits = {}
    selections = {}
    selection_report = {}
    for method, (parameter, candidates) in base.GRIDS.items():
        try:
            selected, summaries, metadata = select_config(
                code_root, method, parameter, candidates
            )
        except SelectionUnstable as error:
            pending[method] = (parameter, error.top_candidates)
            selected, summaries, metadata = select_config(
                code_root, method, parameter, candidates,
                allow_unstable_fallback=True,
            )
            initial_audits[method] = {
                'provisional_selected': selected,
                'validation': {str(key): value
                               for key, value in summaries.items()},
                'selection_metadata': metadata,
            }
            print(
                f'SUPPLEMENT_REQUIRED {method} candidates='
                f'{list(error.top_candidates)}', flush=True
            )
            continue
        selections[method] = (parameter, selected)
        selection_report[method] = {
            'protocol_version': '4.1', 'parameter': parameter,
            'selected': selected, 'selection_metadata': metadata,
            'validation': {str(key): value for key, value in summaries.items()},
        }
        _write_selection(code_root, selection_report)
        print(f'SELECT {method} {parameter}={selected:g}', flush=True)

    if not pending:
        public_jobs = [
            base.Job('validation', 'fedavg', 'none', 0.0, seed)
            for seed in SUPPLEMENTAL_VALIDATION_SEEDS
        ]
        print('PUBLIC_REFERENCE_RESERVE jobs=5 workers=1', flush=True)
        base.run_jobs(code_root, data_root, public_jobs, args, log_root)
        combined_seeds = (
            tuple(base.VALIDATION_SEEDS) + SUPPLEMENTAL_VALIDATION_SEEDS
        )
        fedavg_selected, fedavg_summaries, fedavg_metadata = select_config(
            code_root, 'fedavg', 'none', (0.0,), seeds=combined_seeds,
            allow_unstable_fallback=True,
        )
        selections['fedavg'] = ('none', fedavg_selected)
        selection_report['fedavg'] = {
            'protocol_version': '4.1', 'parameter': 'none',
            'selected': fedavg_selected,
            'supplemental_seeds': list(SUPPLEMENTAL_VALIDATION_SEEDS),
            'selection_metadata': fedavg_metadata,
            'validation': {str(key): value
                           for key, value in fedavg_summaries.items()},
        }
        _write_selection(code_root, selection_report)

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
        base.run_jobs(
            code_root, data_root, supplemental_jobs, args, log_root
        )
        combined_seeds = (
            tuple(base.VALIDATION_SEEDS) + SUPPLEMENTAL_VALIDATION_SEEDS
        )
        fedavg_selected, fedavg_summaries, fedavg_metadata = select_config(
            code_root, 'fedavg', 'none', (0.0,), seeds=combined_seeds,
            allow_unstable_fallback=True,
        )
        selections['fedavg'] = ('none', fedavg_selected)
        selection_report['fedavg'] = {
            'protocol_version': '4.1', 'parameter': 'none',
            'selected': fedavg_selected,
            'supplemental_seeds': list(SUPPLEMENTAL_VALIDATION_SEEDS),
            'selection_metadata': fedavg_metadata,
            'validation': {str(key): value
                           for key, value in fedavg_summaries.items()},
        }
        _write_selection(code_root, selection_report)
        for method, (parameter, candidates) in pending.items():
            selected, summaries, metadata = select_config(
                code_root, method, parameter, candidates,
                seeds=combined_seeds, allow_unstable_fallback=True,
            )
            selections[method] = (parameter, selected)
            selection_report[method] = {
                'protocol_version': '4.1', 'parameter': parameter,
                'selected': selected,
                'supplemental_seeds': list(SUPPLEMENTAL_VALIDATION_SEEDS),
                'initial_selection_audit': initial_audits[method],
                'selection_metadata': metadata,
                'validation': {str(key): value
                               for key, value in summaries.items()},
            }
            _write_selection(code_root, selection_report)
            print(
                f'SELECT_AFTER_SUPPLEMENT {method} {parameter}={selected:g}',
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
        base.run_jobs(code_root, data_root, jobs, args, log_root)
        report = base.formal_summary(code_root, selections)
        report_root = code_root / 'output' / base.EXPERIMENT_ID
        (report_root / 'formal_summary.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
        print('FORMAL_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
