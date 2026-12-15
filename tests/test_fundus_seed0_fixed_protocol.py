import importlib.util
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / 'run_fundus_seed0_fixed_protocol.py'
SPEC = importlib.util.spec_from_file_location('seed0_fixed', SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = protocol
SPEC.loader.exec_module(protocol)


def summary(overall, worst, ea):
    return {
        'overall_dice_mean': overall,
        'worst_site_dice_mean': worst,
        'paper_ea_mean': ea,
    }


def test_selects_lowest_ea_inside_95_percent_overall_floor():
    configs = {
        1.0: summary(1.0, 0.8, 0.20),
        2.0: summary(0.96, 0.7, 0.10),
        3.0: summary(0.94, 0.9, 0.01),
    }
    selected, floor, eligible = protocol.choose_config(configs)
    assert floor == 0.95
    assert eligible == [1.0, 2.0]
    assert selected == 2.0


def test_tie_breaks_by_worst_then_overall_then_smaller_value():
    configs = {
        1.0: summary(0.98, 0.80, 0.10),
        2.0: summary(0.99, 0.81, 0.10),
        3.0: summary(1.00, 0.81, 0.10),
    }
    selected, _, _ = protocol.choose_config(configs)
    assert selected == 3.0


def test_job_budget_and_exclusions_are_fixed():
    exploration = sum(len(values) for _, values in protocol.base.GRIDS.values())
    evaluation = len(protocol.base.GRIDS) * len(protocol.EVALUATION_SEEDS)
    assert exploration == 51
    assert evaluation == 44
    assert exploration + evaluation == 95
    assert not {'ev2', 'ev1-1', 'ev1-2'} & set(protocol.base.GRIDS)
