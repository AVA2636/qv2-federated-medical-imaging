"""qV2 weak-site-priority aggregation with signed deviation control.

The method combines progress-aware weak-site support, bounded restraint of
dominant sites, reliability gating, and utility-safe rollback.
"""

from FedMethods.Fairness.Weighted.Public.QV2WeakSite import QV2WeakSite


class QV2Trainer(QV2WeakSite):
    """Reduce the maximum site deviation without sacrificing Dice floors."""

    def __init__(self, DataList, SegmentationModel, args):
        self.qv2_gap_gain = float(args.qv2_gap_gain)
        self.qv2_gap_weight = float(args.qv2_gap_weight)
        self.qv2_min_site_factor = float(args.qv2_min_site_factor)
        super().__init__(DataList, SegmentationModel, args)
        self._qv2_gap_coefficients = [0.0] * int(args.site_num)
        self.args.qv2_variant = 'qv2_weak_signed_macro_deviation_control'
        self.args.qv2_objective = (
            'reduce_signed_macro_deviation_with_overall_and_worst_dice_guards'
        )

    def _weighted_rollback_score(self, current, reference):
        base = super()._weighted_rollback_score(current, reference)
        gap_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv2_weak_ea_tolerance, self.qv2_opt_eps)
        return base - self.qv2_gap_weight * gap_delta

    def _update_weak_coefficients(self, current):
        super()._update_weak_coefficients(current)
        means = list(current['site_means'])
        overall = sum(means) / max(len(means), 1)
        deviations = [value - overall for value in means]
        max_gap = max((abs(value) for value in deviations), default=0.0)
        if max_gap <= self.qv2_opt_eps:
            coefficients = [0.0] * len(means)
        else:
            # Positive values boost below-mean sites; negative values restrain
            # above-mean sites. The magnitude is bounded by one.
            coefficients = [
                max(-1.0, min(1.0, -value / max_gap))
                for value in deviations
            ]
        self._qv2_gap_coefficients = coefficients
        self.last_qv2_opt_stats.update({
            'qv2_site_deviations': deviations,
            'qv2_gap_coefficients': list(coefficients),
            'qv2_max_site_gap': max_gap,
        })

    def _aggregation_weights(self, dataset_size):
        total = max(sum(dataset_size), self.qv2_opt_eps)
        base_weights = [size / total for size in dataset_size]
        if not self._qv2_audit_active:
            return base_weights
        raw = []
        for base, weak, gap in zip(
                base_weights, self._qv2_weak_coefficients,
                self._qv2_gap_coefficients):
            factor = (
                1.0
                + self.qv2_weak_max_risk_gain * weak
                + self.qv2_gap_gain * gap
            )
            factor = max(self.qv2_min_site_factor, factor)
            raw.append(base * factor)
        candidate = self._normalize_capped(
            raw, self.qv2_opt_max_client_weight, self.qv2_opt_eps
        )
        strength = self._qv2_weak_control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(base_weights, candidate)
        ]
        self.last_qv2_opt_stats.update({
            'qv2_base_weights_weights': base_weights,
            'qv2_gap_adjusted_weights': candidate,
            'qv2_aggregation_strength': strength,
        })
        return weights

