#!/usr/bin/env python3
"""v3 wrapper for the shared full-fundus comparison runner."""

import run_uniform_fundus_full_20261117 as base


base.EXPERIMENT_ID = 'uniform_fundus_full_protocol_v3_20261120'
base.PERFORMANCE_FLOOR_RATIO = 0.98


def select_config(code_root, method, parameter, candidates):
    summaries = {
        value: base.validation_summary(code_root, method, parameter, value)
        for value in candidates
    }
    best_overall = max(item['overall_dice'] for item in summaries.values())
    best_worst = max(item['worst_site_dice'] for item in summaries.values())
    ratio = 0.98
    floors = {
        'overall_dice': ratio * best_overall,
        'worst_site_dice': ratio * best_worst,
    }
    eligible = [
        value for value, item in summaries.items()
        if item['overall_dice'] >= floors['overall_dice']
        and item['worst_site_dice'] >= floors['worst_site_dice']
    ]
    if not eligible:
        raise RuntimeError(f'no eligible validation configuration for {method}')
    selected = min(eligible, key=lambda value: (
        summaries[value]['ea'],
        -summaries[value]['worst_site_dice'],
        -summaries[value]['overall_dice'],
        value,
    ))
    return selected, summaries, floors


base.select_config = select_config


if __name__ == '__main__':
    base.main()
