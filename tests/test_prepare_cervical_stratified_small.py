import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'prepare_cervical_stratified_small.py'
SPEC = importlib.util.spec_from_file_location('prepare_cervical_small', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def records(count):
    return [
        {
            'name': f'{index:03d}.png',
            'foreground_fraction': float(index),
        }
        for index in range(count)
    ]


def test_expected_five_percent_counts_and_allocations():
    source_counts = {'A': 1041, 'B': 940, 'C': 242, 'D': 197}
    selected = {
        site: int(round(count * 0.05))
        for site, count in source_counts.items()
    }
    assert selected == {'A': 52, 'B': 47, 'C': 12, 'D': 10}
    assert MODULE.allocate(52, 4) == [13, 13, 13, 13]
    assert MODULE.allocate(47, 4) == [12, 12, 12, 11]
    assert MODULE.allocate(12, 4) == [3, 3, 3, 3]
    assert MODULE.allocate(10, 4) == [3, 3, 2, 2]


def test_ranked_strata_are_equal_frequency_and_ordered():
    parts = MODULE.ranked_strata(records(11))
    assert [len(part) for part in parts] == [3, 3, 3, 2]
    assert [item['name'] for item in parts[0]] == [
        '000.png', '001.png', '002.png'
    ]
    assert parts[0][-1]['foreground_fraction'] < parts[1][0][
        'foreground_fraction'
    ]


def test_selection_is_deterministic_balanced_and_seeded():
    parts = MODULE.ranked_strata(records(100))
    first = MODULE.select_site(parts, seed=0, site_index=2, sample_count=12)
    repeated = MODULE.select_site(parts, seed=0, site_index=2, sample_count=12)
    other = MODULE.select_site(parts, seed=1, site_index=2, sample_count=12)
    assert [item['name'] for item in first] == [
        item['name'] for item in repeated
    ]
    assert [item['name'] for item in first] != [
        item['name'] for item in other
    ]
    assert [
        sum(item['stratum'] == index for item in first)
        for index in range(4)
    ] == [3, 3, 3, 3]


def test_selection_digest_is_stable_and_site_sensitive():
    selected = {
        site: [{'name': f'{site}.png'}]
        for site in MODULE.SITES
    }
    assert MODULE.selection_digest(selected) == MODULE.selection_digest(
        selected
    )
    changed = {site: list(values) for site, values in selected.items()}
    changed['D'] = [{'name': 'other.png'}]
    assert MODULE.selection_digest(selected) != MODULE.selection_digest(changed)
