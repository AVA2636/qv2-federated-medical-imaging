import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'run_seed0_selected_fundus_protocol.py'
SPEC = importlib.util.spec_from_file_location('seed0_protocol', SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = protocol
SPEC.loader.exec_module(protocol)


def test_seed_roles_are_fixed_and_disjoint():
    assert protocol.EXPLORATION_SEED == 0
    assert protocol.REMAINING_SEEDS == (1, 2, 3, 4)
    assert protocol.ALL_SEEDS == (0, 1, 2, 3, 4)


def test_job_budget_is_one_grid_seed_plus_four_fixed_seeds():
    exploration = sum(len(values) for _, values in protocol.base.GRIDS.values())
    remaining = len(protocol.base.GRIDS) * len(protocol.REMAINING_SEEDS)
    assert exploration == 51
    assert remaining == 44


def test_development_methods_remain_excluded():
    assert not {'ev2', 'ev1-1', 'ev1-2'} & set(protocol.base.GRIDS)
