#!/usr/bin/env python3
"""Locked qV2 experiment matrix for the three verified datasets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetRun:
    dataset: str
    sample_design: str
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    epochs: int = 30


RUNS = {
    'fundus': DatasetRun('fundus', 'natural_small_full_training'),
    'polyp5': DatasetRun('polyp', 'fixed_stratified_5_percent'),
    'isic5': DatasetRun('isic', 'fixed_stratified_5_percent_non_iid'),
}


def main():
    for name, run in RUNS.items():
        print(name, run)


if __name__ == '__main__':
    main()
