"""qV2: qV1 with signed site-deviation aggregation control.

qV2 keeps qV1's weak-site progress controller, and adds a signed
site-deviation controller. Sites below the macro mean receive a bounded boost;
sites above it receive a bounded restraint. Its rollback score retains qV1's
confidence-adjusted best-to-worst site-gap term.
"""

from FedMethods.Fairness.Weighted.Public.QV1 import QV1TrainPublic


class QV2TrainPublic(QV1TrainPublic):
    """Reduce the maximum site deviation without sacrificing Dice floors."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv2_gap_gain = float(args.qv2_gap_gain)
        self.qv2_gap_weight = float(args.qv2_gap_weight)
        self.qv2_min_site_factor = float(args.qv2_min_site_factor)
        super().__init__(DataList, FedAvgModel, args)
        self._qv2_gap_coefficients = [0.0] * int(args.site_num)
        self.args.qv2_variant = 'qv1_signed_macro_deviation_control'
        self.args.qv2_objective = (
            'reduce_signed_macro_deviation_with_overall_and_worst_dice_guards'
        )

    def _weighted_rollback_score(self, current, reference):
        base = super()._weighted_rollback_score(current, reference)
        gap_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        return base - self.qv2_gap_weight * gap_delta

    def _update_weak_coefficients(self, current):
        super()._update_weak_coefficients(current)
        means = list(current['site_means'])
        overall = sum(means) / max(len(means), 1)
        deviations = [value - overall for value in means]
        max_gap = max((abs(value) for value in deviations), default=0.0)
        if max_gap <= self.ev1_eps:
            coefficients = [0.0] * len(means)
        else:
            # Positive values boost below-mean sites; negative values restrain
            # above-mean sites. The magnitude is bounded by one.
            coefficients = [
                max(-1.0, min(1.0, -value / max_gap))
                for value in deviations
            ]
        self._qv2_gap_coefficients = coefficients
        self.last_ev1_stats.update({
            'qv2_site_deviations': deviations,
            'qv2_gap_coefficients': list(coefficients),
            'qv2_max_site_gap': max_gap,
        })

    def _aggregation_weights(self, dataset_size):
        total = max(sum(dataset_size), self.ev1_eps)
        fedavg = [size / total for size in dataset_size]
        if not self._ev11_audit_active:
            return fedavg
        raw = []
        for base, weak, gap in zip(
                fedavg, self._qv1_weak_coefficients,
                self._qv2_gap_coefficients):
            factor = (
                1.0
                + self.qv1_max_risk_gain * weak
                + self.qv2_gap_gain * gap
            )
            factor = max(self.qv2_min_site_factor, factor)
            raw.append(base * factor)
        candidate = self._normalize_capped(
            raw, self.ev1_max_client_weight, self.ev1_eps
        )
        strength = self._qv1_control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(fedavg, candidate)
        ]
        self.last_ev1_stats.update({
            'qv2_fedavg_weights': fedavg,
            'qv2_gap_adjusted_weights': candidate,
            'qv2_aggregation_strength': strength,
        })
        return weights

