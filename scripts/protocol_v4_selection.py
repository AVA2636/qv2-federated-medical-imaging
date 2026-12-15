"""Shared candidate selection for comparison protocol v4.1."""

import math
import random


BOOTSTRAP_SEED = 20261120
BOOTSTRAP_SAMPLES = 10_000
STABILITY_FREQUENCY = 0.70
PERFORMANCE_FLOOR_RATIO = 0.98
PAIRED_PASS_RATIO = 0.80


class SelectionUnstable(RuntimeError):
    """Request one pre-registered supplemental validation pass."""

    def __init__(self, top_candidates, frequencies):
        self.top_candidates = tuple(top_candidates)
        self.frequencies = dict(frequencies)
        super().__init__(
            "selection_unstable; supplemental seeds required for "
            f"{list(self.top_candidates)}; frequencies={self.frequencies}"
        )


def mean(values):
    return sum(values) / len(values)


def sample_sd(values):
    if len(values) < 2:
        return 0.0
    average = mean(values)
    return (sum((value - average) ** 2 for value in values) /
            (len(values) - 1)) ** 0.5


def _summaries(values, indices):
    return {
        candidate: {
            metric: mean([runs[index][metric] for index in indices])
            for metric in ('overall_dice', 'worst_site_dice', 'ea')
        }
        for candidate, runs in values.items()
    }


def _paired_public_passes(runs, public_runs, indices):
    return sum(
        runs[index]['overall_dice'] >= (
            PERFORMANCE_FLOOR_RATIO * public_runs[index]['overall_dice']
        )
        and runs[index]['worst_site_dice'] >= (
            PERFORMANCE_FLOOR_RATIO * public_runs[index]['worst_site_dice']
        )
        for index in indices
    )


def eligible_candidates(values, indices, public_runs=None):
    """Filter once using mean floors and paired same-seed FedAvg floors."""
    means = _summaries(values, indices)
    best_overall = max(item['overall_dice'] for item in means.values())
    best_worst = max(item['worst_site_dice'] for item in means.values())
    floors = (
        PERFORMANCE_FLOOR_RATIO * best_overall,
        PERFORMANCE_FLOOR_RATIO * best_worst,
    )
    public_floors = None
    if public_runs is not None:
        public_floors = (
            PERFORMANCE_FLOOR_RATIO * mean([
                public_runs[index]['overall_dice'] for index in indices
            ]),
            PERFORMANCE_FLOOR_RATIO * mean([
                public_runs[index]['worst_site_dice'] for index in indices
            ]),
        )
    paired_required = math.ceil(PAIRED_PASS_RATIO * len(indices))
    eligible = []
    for candidate, runs in values.items():
        paired_passes = (
            len(indices) if public_runs is None
            else _paired_public_passes(runs, public_runs, indices)
        )
        if (means[candidate]['overall_dice'] >= floors[0]
                and means[candidate]['worst_site_dice'] >= floors[1]
                and (public_floors is None
                     or (means[candidate]['overall_dice'] >= public_floors[0]
                         and means[candidate]['worst_site_dice'] >= public_floors[1]))
                and paired_passes >= paired_required):
            eligible.append(candidate)
    return means, floors, eligible


def _compromise_candidate(means):
    best_overall = max(
        max(item['overall_dice'] for item in means.values()), 1e-12
    )
    best_worst = max(
        max(item['worst_site_dice'] for item in means.values()), 1e-12
    )
    return max(means, key=lambda candidate: (
        min(
            means[candidate]['overall_dice'] / best_overall,
            means[candidate]['worst_site_dice'] / best_worst,
        ),
        -means[candidate]['ea'],
        means[candidate]['worst_site_dice'],
        means[candidate]['overall_dice'],
        -candidate,
    ))


def select_stable(values, public_runs=None, allow_unstable_fallback=False):
    """Select from a fixed eligible set; bootstrap never changes eligibility."""
    seed_count = len(next(iter(values.values())))
    if seed_count < 5 or any(len(runs) != seed_count for runs in values.values()):
        raise ValueError('protocol v4.1 requires equal-length runs for at least five seeds')
    indices = tuple(range(seed_count))
    if public_runs is not None and len(public_runs) != seed_count:
        raise ValueError('public reference must use the same paired seeds')

    means, floors, internal_eligible = eligible_candidates(values, indices)
    _, _, public_eligible = eligible_candidates(values, indices, public_runs)
    internal_floor_feasible = bool(internal_eligible)
    public_floor_feasible = public_runs is None or bool(public_eligible)
    if not internal_eligible:
        internal_eligible = [_compromise_candidate(means)]
    eligible = public_eligible if public_floor_feasible else internal_eligible

    rng = random.Random(BOOTSTRAP_SEED)
    counts = {candidate: 0 for candidate in values}
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = tuple(rng.randrange(seed_count) for _ in indices)
        sample_means = _summaries(values, sample)
        winner = min(eligible, key=lambda candidate: (
            sample_means[candidate]['ea'],
            -sample_means[candidate]['worst_site_dice'],
            -sample_means[candidate]['overall_dice'],
            candidate,
        ))
        counts[winner] += 1

    frequencies = {
        candidate: counts[candidate] / BOOTSTRAP_SAMPLES
        for candidate in values
    }
    stable = [
        candidate for candidate in eligible
        if frequencies[candidate] >= STABILITY_FREQUENCY
    ]
    ranking = sorted(eligible, key=lambda candidate: (
        -frequencies[candidate], means[candidate]['ea'],
        -means[candidate]['worst_site_dice'],
        -means[candidate]['overall_dice'], candidate,
    ))
    selection_unstable = not stable
    if selection_unstable and not allow_unstable_fallback:
        raise SelectionUnstable(ranking[:2], frequencies)
    selectable = stable if stable else ranking[:1]

    selected = min(selectable, key=lambda candidate: (
        means[candidate]['ea'],
        sample_sd([run['ea'] for run in values[candidate]]),
        -means[candidate]['worst_site_dice'],
        -means[candidate]['overall_dice'],
        candidate,
    ))
    paired_required = math.ceil(PAIRED_PASS_RATIO * seed_count)
    summaries = {}
    for candidate, runs in values.items():
        summaries[candidate] = dict(means[candidate])
        for metric in ('overall_dice', 'worst_site_dice', 'ea'):
            raw = [run[metric] for run in runs]
            summaries[candidate][f'{metric}_sd'] = sample_sd(raw)
            summaries[candidate][f'{metric}_per_seed'] = raw
        summaries[candidate]['selection_frequency'] = frequencies[candidate]
        summaries[candidate]['stable'] = candidate in stable
        summaries[candidate]['internal_floor_eligible'] = (
            candidate in internal_eligible if internal_floor_feasible else False
        )
        summaries[candidate]['public_floor_eligible'] = (
            candidate in public_eligible
        )
        summaries[candidate]['paired_public_passes'] = (
            seed_count if public_runs is None
            else _paired_public_passes(runs, public_runs, indices)
        )

    metadata = {
        'protocol_version': '4.1',
        'ratio': PERFORMANCE_FLOOR_RATIO,
        'overall_dice': floors[0],
        'worst_site_dice': floors[1],
        'paired_seed_required': paired_required,
        'paired_seed_total': seed_count,
        'bootstrap_samples': BOOTSTRAP_SAMPLES,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'minimum_selection_frequency': STABILITY_FREQUENCY,
        'bootstrap_eligibility': 'fixed_before_resampling',
        'internal_floor_feasible': internal_floor_feasible,
        'selection_unstable': selection_unstable,
        'confirmatory_eligible': (
            internal_floor_feasible
            and public_floor_feasible
            and not selection_unstable
        ),
    }
    if public_runs is not None:
        metadata['public_reference'] = 'FedAvg'
        metadata['public_floor_feasible'] = public_floor_feasible
        metadata['public_overall_dice'] = (
            PERFORMANCE_FLOOR_RATIO
            * mean([run['overall_dice'] for run in public_runs])
        )
        metadata['public_worst_site_dice'] = (
            PERFORMANCE_FLOOR_RATIO
            * mean([run['worst_site_dice'] for run in public_runs])
        )
    return selected, summaries, metadata
