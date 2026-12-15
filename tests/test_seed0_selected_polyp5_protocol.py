import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'run_seed0_selected_polyp5_protocol.py'
SPEC = importlib.util.spec_from_file_location('seed0_polyp5', SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = protocol
SPEC.loader.exec_module(protocol)


def test_seed_roles_are_fixed():
    assert protocol.EXPLORATION_SEED == 0
    assert protocol.REMAINING_SEEDS == (1, 2, 3, 4)
    assert protocol.ALL_SEEDS == (0, 1, 2, 3, 4)


def test_job_budget_and_exclusions():
    grids = protocol.base.base.GRIDS
    assert sum(len(values) for _, values in grids.values()) == 51
    assert len(grids) * len(protocol.REMAINING_SEEDS) == 44
    assert not {'ev2', 'ev1-1', 'ev1-2'} & set(grids)
