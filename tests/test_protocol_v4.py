import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'run_uniform_fundus_protocol_v4.py'
SCRIPTS = str(SCRIPT.parent)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
SPEC = importlib.util.spec_from_file_location('protocol_v4_under_test', SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)
from protocol_v4_selection import eligible_candidates, select_stable


def run(overall, worst, ea):
    return {
        'overall_dice': overall,
        'worst_site_dice': worst,
        'ea': ea,
    }


def test_formal_seeds_are_independent_from_validation_seeds():
    assert protocol.base.VALIDATION_SEEDS == (0, 1, 2, 3, 4)
    assert protocol.base.FORMAL_SEEDS == (5, 6, 7, 8, 9)


def test_four_of_five_uses_paired_fedavg_not_candidate_oracle():
    fedavg = [run(0.80, 0.70, 0.10) for _ in range(5)]
    candidate = [run(0.80, 0.70, 0.08) for _ in range(4)]
    candidate += [run(0.73, 0.65, 0.08)]
    competing = [run(0.81, 0.71, 0.09), run(0.79, 0.69, 0.09),
                 run(0.81, 0.71, 0.09), run(0.79, 0.69, 0.09),
                 run(0.81, 0.71, 0.09)]
    values = {1.0: candidate, 2.0: competing}

    _, _, eligible = eligible_candidates(
        values, tuple(range(5)), public_runs=fedavg
    )

    assert 1.0 in eligible


def test_paired_fedavg_floor_rejects_three_of_five_candidate():
    fedavg = [run(0.80, 0.70, 0.10) for _ in range(5)]
    candidate = [run(0.80, 0.70, 0.08) for _ in range(3)]
    candidate += [run(0.70, 0.60, 0.08) for _ in range(2)]

    _, _, eligible = eligible_candidates(
        {1.0: candidate}, tuple(range(5)), public_runs=fedavg
    )

    assert eligible == []


def test_command_enables_deterministic_training():
    job = protocol.base.Job('validation', 'qffl', 'qffl_q', 2.0, 0)
    command = protocol.base.command(
        Path('/code'), Path('/data'), job, 'python', '0'
    )

    assert command[-2:] == ['--deterministic_training', '1']


def test_public_fedavg_floor_rejects_globally_weak_candidate():
    candidate = [run(0.70, 0.60, 0.01) for _ in range(5)]
    fedavg = [run(0.80, 0.70, 0.10) for _ in range(5)]

    _, _, eligible = eligible_candidates(
        {1.0: candidate}, tuple(range(5)), public_runs=fedavg
    )

    assert eligible == []


def test_globally_weak_method_is_reported_as_public_floor_infeasible():
    candidate = [run(0.70, 0.60, 0.01) for _ in range(5)]
    fedavg = [run(0.80, 0.70, 0.10) for _ in range(5)]

    selected, _, metadata = protocol.select_stable(
        {1.0: candidate}, public_runs=fedavg
    )

    assert selected == 1.0
    assert metadata['public_floor_feasible'] is False


def test_bootstrap_uses_fixed_eligible_set():
    fedavg = [run(0.80, 0.70, 0.10) for _ in range(5)]
    first = [run(0.80, 0.70, 0.08) for _ in range(5)]
    second = [run(0.80, 0.70, 0.09) for _ in range(5)]

    selected, summaries, metadata = select_stable(
        {1.0: first, 2.0: second}, public_runs=fedavg
    )

    assert selected == 1.0
    assert summaries[1.0]['selection_frequency'] == 1.0
    assert summaries[2.0]['selection_frequency'] == 0.0
    assert metadata['bootstrap_eligibility'] == 'fixed_before_resampling'
