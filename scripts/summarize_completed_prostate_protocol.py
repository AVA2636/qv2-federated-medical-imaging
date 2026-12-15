#!/usr/bin/env python3
"""Read-only paper-protocol summary for complete prostate methods."""

import importlib.util
import json
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_prostate_rerun_for_completed_summary',
    Path(__file__).with_name('run_locked_prostate_paper_protocol_rerun.py'),
)
rerun = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = rerun
_SPEC.loader.exec_module(rerun)

protocol = rerun.runner.protocol


def main():
    code_root = Path(__file__).resolve().parents[1]
    complete, incomplete = [], []
    for method, (parameter, values) in protocol.GRIDS.items():
        pooled_by_seed = {seed: [] for seed in protocol.SEEDS}
        missing = []
        for value in values:
            for seed in protocol.SEEDS:
                job = protocol.Job(method, parameter, value, seed)
                found = protocol.find_run(code_root, job)
                if not found:
                    missing.append({
                        'parameter': parameter, 'value': value, 'seed': seed,
                    })
                    continue
                _, source, rows = found
                pooled_by_seed[seed].extend(
                    protocol.records_for_run(job, source, rows)
                )
        if missing:
            incomplete.append({
                'method': method,
                'completed_jobs': len(values) * len(protocol.SEEDS) - len(missing),
                'expected_jobs': len(values) * len(protocol.SEEDS),
                'missing': missing,
            })
            continue
        selected = []
        for seed in protocol.SEEDS:
            selected.extend(protocol.top_k(pooled_by_seed[seed]))
        complete.append({
            'method': method,
            'seeds': len(protocol.SEEDS),
            'top_k_per_seed': protocol.TOP_K,
            **protocol.metric_summary(selected),
        })
    print(json.dumps({
        'experiment_id': protocol.EXPERIMENT_ID,
        'protocol_id': protocol.PROTOCOL_ID,
        'complete': complete,
        'incomplete': incomplete,
    }, indent=2))


if __name__ == '__main__':
    main()
