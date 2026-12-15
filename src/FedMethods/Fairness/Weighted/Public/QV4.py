"""qV4: conflict-aware weak-site-priority qV3."""

import math

from FedMethods.Fairness.Weighted.Public.QV1 import QV1TrainPublic
from FedMethods.Fairness.Weighted.Public.QV3 import QV3TrainPublic


class QV4TrainPublic(QV3TrainPublic):
    """Adapt the fairness mix without using a dataset-specific branch."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv4_consistent_range_mix = float(
            args.qv4_consistent_range_mix
        )
        self.qv4_conflict_range_mix = float(args.qv4_conflict_range_mix)
        self.qv4_mix_ema_decay = float(args.qv4_mix_ema_decay)
        self._qv4_effective_range_mix = self.qv4_consistent_range_mix
        self._qv4_mix_initialized = False
        super().__init__(DataList, FedAvgModel, args)
        self.args.qv4_variant = (
            'qv3_conflict_aware_weak_site_priority_adaptive_mix'
        )
        self.args.qv4_objective = (
            'adapt_range_vs_paper_ea_subject_to_overall_and_worst_dice'
        )

    @staticmethod
    def _direction_alignment(left, right, eps):
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm <= eps or right_norm <= eps:
            return 1.0
        return max(-1.0, min(1.0, dot / (left_norm * right_norm)))

    def _update_weak_coefficients(self, current):
        super()._update_weak_coefficients(current)
        paper = list(self.last_ev1_stats['qv3_paper_ea_coefficients'])
        site_range = list(self.last_ev1_stats['qv3_range_coefficients'])
        alignment = self._direction_alignment(
            paper, site_range, self.ev1_eps
        )
        direction_conflict = 0.5 * (1.0 - alignment)
        dominant_site_conflict = float(
            current['gap_site'] != current['worst_site']
        )
        conflict = max(direction_conflict, dominant_site_conflict)
        target_mix = (
            self.qv4_consistent_range_mix
            + conflict * (
                self.qv4_conflict_range_mix
                - self.qv4_consistent_range_mix
            )
        )
        if self._qv4_mix_initialized:
            decay = self.qv4_mix_ema_decay
            effective = (
                decay * self._qv4_effective_range_mix
                + (1.0 - decay) * target_mix
            )
        else:
            effective = target_mix
            self._qv4_mix_initialized = True
        self._qv4_effective_range_mix = effective
        self._qv2_gap_coefficients = [
            effective * range_value + (1.0 - effective) * paper_value
            for range_value, paper_value in zip(site_range, paper)
        ]
        self.last_ev1_stats.update({
            'qv2_gap_coefficients': list(self._qv2_gap_coefficients),
            'qv4_direction_alignment': alignment,
            'qv4_direction_conflict': direction_conflict,
            'qv4_dominant_site_conflict': dominant_site_conflict,
            'qv4_conflict_score': conflict,
            'qv4_target_range_mix': target_mix,
            'qv4_effective_range_mix': effective,
        })

    def _weighted_rollback_score(self, current, reference):
        base = QV1TrainPublic._weighted_rollback_score(
            self, current, reference
        )
        paper_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        range_delta = (
            current['credible_range'] - reference['credible_range']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        mix = self._qv4_effective_range_mix
        hybrid_delta = (
            (1.0 - mix) * paper_delta + mix * range_delta
        )
        return base - self.qv2_gap_weight * hybrid_delta
