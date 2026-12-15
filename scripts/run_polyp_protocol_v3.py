#!/usr/bin/env python3
"""v3 98%-floor wrapper for stratified polyp 5% comparisons."""

import run_polyp_natural_small_protocol as base

base.PERFORMANCE_FLOOR_RATIO = 0.98


def select(code_root, method, parameter, values):
    summaries = {
        value: base.validation_summary(code_root, method, parameter, value)
        for value in values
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
    chosen = min(eligible, key=lambda value: (
        summaries[value]['ea'],
        -summaries[value]['worst_site_dice'],
        -summaries[value]['overall_dice'],
        value,
    ))
    return chosen, summaries, floors


base.select = select


if __name__ == '__main__':
    base.main()
