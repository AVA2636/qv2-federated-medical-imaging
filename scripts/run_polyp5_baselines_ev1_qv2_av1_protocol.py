#!/usr/bin/env python3
"""Run the locked full-method 5% stratified polyp protocol."""

import run_flexfair_paper_polyp5_protocol as polyp


polyp.base.PROTOCOL_ID = 'flexfair-paper-v1-polyp5-baselines-ev1-qv2-av1-v1'
polyp.base.EXPERIMENT_ID = (
    'polyp5_flexfair_paper_v1_baselines_ev1_qv2_av1_20261127'
)
penalty_grid = tuple(float(value) for value in range(1, 11))
polyp.base.GRIDS = {
    'fedavg': ('none', (0.0,)),
    'flexfair': ('penalty_weight', penalty_grid),
    'afl': ('afl_eta', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'qffl': ('qffl_q', (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)),
    'fedmgda': (
        'fedmgda_min_weight',
        (0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3,
         1.0 / 3.0),
    ),
    'fcfl': ('fcfl_beta', (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 16.0)),
    'fedheal': (
        'fedheal_alignment_floor',
        (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3),
    ),
    'fedce': ('fedce_offset', (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)),
    'fedlwr': (
        'fedlwr_similarity_max',
        (0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99, 0.995, 1.0),
    ),
    'ev1': ('penalty_weight', penalty_grid),
    'qv2': ('penalty_weight', penalty_grid),
    'av1': ('penalty_weight', penalty_grid),
}


if __name__ == '__main__':
    polyp.base.main()
