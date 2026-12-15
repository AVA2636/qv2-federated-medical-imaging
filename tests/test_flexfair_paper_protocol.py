import importlib.util
import sys
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / 'scripts' / 'run_flexfair_paper_protocol.py'
)
SPEC = importlib.util.spec_from_file_location('paper_protocol', SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = protocol
SPEC.loader.exec_module(protocol)


def test_paper_ea_is_max_deviation_from_weighted_overall():
    result = protocol.paper_metrics(['ignored', '0.8', '0.5', '0.7', 'ignored'])
    expected_overall = (0.8 * 7 + 0.5 * 20 + 0.7 * 5) / 32
    assert result['overall_dice'] == expected_overall
    assert result['paper_ea'] == max(
        abs(value - expected_overall) for value in (0.8, 0.5, 0.7)
    )
    assert result['paper_ea'] != 0.8 - 0.5


def test_top20_is_selected_after_pooling_configurations():
    records = []
    for value in (2.0, 4.0):
        for epoch in range(1, 31):
            records.append({
                'overall_dice': value / 10 + epoch / 1000,
                'paper_ea': 0.1, 'value': value, 'epoch': epoch,
            })
    selected = protocol.top_k(records)
    assert len(selected) == 20
    assert {row['value'] for row in selected} == {4.0}
    assert [row['epoch'] for row in selected] == list(range(30, 10, -1))


def test_pareto_front_keeps_tradeoff_and_removes_dominated_config():
    rows = [
        {'overall_dice_mean': 0.8, 'paper_ea_mean': 0.2, 'value': 1},
        {'overall_dice_mean': 0.8, 'paper_ea_mean': 0.1, 'value': 2},
        {'overall_dice_mean': 0.7, 'paper_ea_mean': 0.05, 'value': 3},
    ]
    front = protocol.pareto_front(rows)
    assert {row['value'] for row in front} == {2, 3}


def test_protocol_has_no_validation_or_formal_seed_split():
    assert protocol.SEEDS == (0, 1, 2, 3, 4)
    assert not hasattr(protocol, 'VALIDATION_SEEDS')
    assert not hasattr(protocol, 'FORMAL_SEEDS')


def test_excluded_development_methods_are_not_scheduled():
    assert 'ev2' not in protocol.GRIDS
    assert 'ev1-1' not in protocol.GRIDS
    assert 'ev1-2' not in protocol.GRIDS
    assert {'ev1', 'qv1'} <= set(protocol.GRIDS)
