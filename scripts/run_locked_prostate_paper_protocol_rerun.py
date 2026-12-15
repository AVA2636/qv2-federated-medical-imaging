#!/usr/bin/env python3
"""Fresh rerun of the locked six-site prostate comparison protocol."""

import importlib.util
import sys
from pathlib import Path


_SPEC = importlib.util.spec_from_file_location(
    '_locked_prostate_protocol',
    Path(__file__).with_name('run_locked_prostate_paper_protocol.py'),
)
runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = runner
_SPEC.loader.exec_module(runner)

runner.protocol.EXPERIMENT_ID = (
    'prostate_flexfair_paper_v1_all_methods_rerun_20261123'
)


if __name__ == '__main__':
    runner.protocol.main()
