"""qV2-R2: paper-EA-aligned stabilization of qV2.

qV2-R2 preserves qV2's weak-site/progress mechanism, safety floors,
rollback, and local projection.  It changes only the server audit/control
layer: the audit uses the paper's case-weighted Overall Dice and maximum
absolute site deviation, uncertainty is assessed per site, stale reversed
controls decay toward zero, and the final composed aggregation weights are
smoothed in a small trust region.
"""

import math

from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic


class QV2R2TrainPublic(QV2TrainPublic):
    """qV2 with a paper-metric-aligned, end-to-end stable controller."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv2r2_gap_ema_decay = float(args.qv2r2_gap_ema_decay)
        self.qv2r2_gap_step_limit = float(args.qv2r2_gap_step_limit)
        self.qv2r2_gap_confirm_rounds = int(args.qv2r2_gap_confirm_rounds)
        self.qv2r2_uncertainty_ratio = float(args.qv2r2_uncertainty_ratio)
        self.qv2r2_weight_ema_decay = float(args.qv2r2_weight_ema_decay)
        self.qv2r2_weight_step_limit = float(args.qv2r2_weight_step_limit)
        super().__init__(DataList, FedAvgModel, args)
        site_count = int(args.site_num)
        self._qv2r2_smoothed_deviations = None
        self._qv2r2_pending_directions = [0] * site_count
        self._qv2r2_direction_streaks = [0] * site_count
        self._qv2r2_aggregation_weights = None
        self.args.qv2r2_variant = (
            'qv2_paper_ea_site_uncertainty_composed_weight_trust_region'
        )
        self.args.qv2r2_objective = (
            'minimize_paper_ea_subject_to_overall_and_worst_site_dice'
        )

    def _audit_values(self, site_stats):
        """Return the same weighted Overall Dice and EA used in reporting."""
        means = [stats['mean'] for stats in site_stats]
        counts = [max(0, int(stats.get('count', 0))) for stats in site_stats]
        total = sum(counts)
        if total <= 0:
            weights = [1.0 / max(len(means), 1)] * len(means)
        else:
            weights = [count / total for count in counts]

        overall = sum(weight * mean for weight, mean in zip(weights, means))
        overall_se = math.sqrt(sum(
            (weight * stats['se']) ** 2
            for weight, stats in zip(weights, site_stats)
        ))
        signed_deviations = [mean - overall for mean in means]
        deviation_ses = []
        for index, (weight, stats) in enumerate(zip(weights, site_stats)):
            variance = ((1.0 - weight) * stats['se']) ** 2
            variance += sum(
                (other_weight * other_stats['se']) ** 2
                for other_index, (other_weight, other_stats) in enumerate(
                    zip(weights, site_stats)
                )
                if other_index != index
            )
            deviation_ses.append(math.sqrt(max(variance, 0.0)))

        ea_site = max(
            range(len(means)),
            key=lambda index: abs(signed_deviations[index]),
        )
        point_ea = abs(signed_deviations[ea_site])
        ea_se = deviation_ses[ea_site]
        credible_ea = max(
            0.0, point_ea - self.ev11_confidence_z * ea_se
        )
        reliability = credible_ea / max(point_ea, self.ev1_eps)
        best_site = max(range(len(means)), key=means.__getitem__)
        worst_site = min(range(len(means)), key=means.__getitem__)
        return {
            'site_means': means,
            'site_counts': counts,
            'site_weights': weights,
            'site_deviations': signed_deviations,
            'site_deviation_ses': deviation_ses,
            'overall': overall,
            'overall_se': overall_se,
            'worst': means[worst_site],
            'worst_se': site_stats[worst_site]['se'],
            'best_site': best_site,
            'worst_site': worst_site,
            'ea_site': ea_site,
            'ea': point_ea,
            'ea_se': ea_se,
            'credible_ea': credible_ea,
            'reliability': min(1.0, max(0.0, reliability)),
        }

    @staticmethod
    def _direction(value, eps):
        if value > eps:
            return 1
        if value < -eps:
            return -1
        return 0

    def _update_weak_coefficients(self, current):
        # Keep qV2's q-risk/progress controller, but define weakness relative
        # to the same case-weighted Overall Dice used by the paper metric.
        means = list(current['site_means'])
        overall = current['overall']
        risks = [max(self.ev1_eps, 1.0 - value) for value in means]
        max_risk = max(risks, default=self.ev1_eps)
        deficits = [max(0.0, overall - value) for value in means]
        max_deficit = max(deficits, default=0.0)
        weak_coefficients = []
        stagnation = []
        for index, (risk, deficit) in enumerate(zip(risks, deficits)):
            improvement = self._qv1_improvement_rate[index]
            confirmed = (
                self._qv1_success_streak[index] >= self.qv1_success_rounds
            )
            if improvement is None or not confirmed:
                stalled = 1.0
            else:
                stalled = 1.0 - max(0.0, improvement) / max(
                    self.qv1_improvement_target, self.ev1_eps
                )
                stalled = min(1.0, max(
                    self.qv1_min_weak_control, stalled
                ))
            stagnation.append(stalled)
            weak_deficit = (
                deficit / max(max_deficit, self.ev1_eps)
                if deficit > 0.0 else 0.0
            )
            q_risk = (risk / max(max_risk, self.ev1_eps)) ** self.qv1_q
            weak_coefficients.append(weak_deficit * q_risk * stalled)
        self._qv1_weak_coefficients = weak_coefficients
        self._ev11_audit_coefficients = list(weak_coefficients)

        previous = list(self._qv2_gap_coefficients)
        deviations = list(current['site_deviations'])
        if self._qv2r2_smoothed_deviations is None:
            smoothed = list(deviations)
        else:
            decay = self.qv2r2_gap_ema_decay
            smoothed = [
                decay * old + (1.0 - decay) * new
                for old, new in zip(
                    self._qv2r2_smoothed_deviations, deviations
                )
            ]
        self._qv2r2_smoothed_deviations = smoothed
        max_gap = max((abs(value) for value in smoothed), default=0.0)
        if max_gap <= self.ev1_eps:
            raw = [0.0] * len(smoothed)
        else:
            raw = [
                max(-1.0, min(1.0, -value / max_gap))
                for value in smoothed
            ]

        uncertainties = [
            self.ev11_confidence_z * value
            for value in current['site_deviation_ses']
        ]
        unreliable = [
            abs(gap) <= self.ev1_eps
            or uncertainty > self.qv2r2_uncertainty_ratio * abs(gap)
            for gap, uncertainty in zip(smoothed, uncertainties)
        ]

        targets = []
        for index, (value, old, is_unreliable) in enumerate(zip(
                raw, previous, unreliable)):
            new_direction = self._direction(value, self.ev1_eps)
            old_direction = self._direction(old, self.ev1_eps)
            if is_unreliable or new_direction == 0:
                # An uncertain or vanished signal is not evidence to preserve
                # an old intervention.  Decay it safely toward no control.
                target = 0.0
                self._qv2r2_pending_directions[index] = 0
                self._qv2r2_direction_streaks[index] = 0
            elif old_direction == 0 or new_direction == old_direction:
                target = value
                self._qv2r2_pending_directions[index] = new_direction
                self._qv2r2_direction_streaks[index] = 0
            else:
                if self._qv2r2_pending_directions[index] == new_direction:
                    self._qv2r2_direction_streaks[index] += 1
                else:
                    self._qv2r2_pending_directions[index] = new_direction
                    self._qv2r2_direction_streaks[index] = 1
                if (self._qv2r2_direction_streaks[index]
                        >= self.qv2r2_gap_confirm_rounds):
                    target = value
                else:
                    target = 0.0
            targets.append(target)

        limit = self.qv2r2_gap_step_limit
        coefficients = [
            old + max(-limit, min(limit, target - old))
            for old, target in zip(previous, targets)
        ]
        self._qv2_gap_coefficients = coefficients
        self.last_ev1_stats.update({
            'qv1_site_improvement_rate': list(self._qv1_improvement_rate),
            'qv1_success_streak': list(self._qv1_success_streak),
            'qv1_stagnation': stagnation,
            'qv1_weak_coefficients': list(weak_coefficients),
            'qv2r2_raw_gap_coefficients': list(raw),
            'qv2r2_gap_targets': list(targets),
            'qv2r2_smoothed_deviations': list(smoothed),
            'qv2r2_site_uncertainties': uncertainties,
            'qv2r2_site_unreliable': unreliable,
            'qv2r2_direction_streaks': list(
                self._qv2r2_direction_streaks
            ),
            'qv2_gap_coefficients': list(coefficients),
            'qv2_max_site_gap': max_gap,
        })

    def _aggregation_weights(self, dataset_size):
        """Stabilize the final weights after both qV1 and qV2 controls."""
        target = super()._aggregation_weights(dataset_size)
        total = max(sum(dataset_size), self.ev1_eps)
        fedavg = [size / total for size in dataset_size]
        previous = (
            list(self._qv2r2_aggregation_weights)
            if self._qv2r2_aggregation_weights is not None
            else fedavg
        )
        decay = self.qv2r2_weight_ema_decay
        smoothed = [
            decay * old + (1.0 - decay) * new
            for old, new in zip(previous, target)
        ]
        limit = self.qv2r2_weight_step_limit
        bounded = [
            old + max(-limit, min(limit, new - old))
            for old, new in zip(previous, smoothed)
        ]
        bounded = [max(0.0, value) for value in bounded]
        normalizer = max(sum(bounded), self.ev1_eps)
        weights = [value / normalizer for value in bounded]
        self._qv2r2_aggregation_weights = list(weights)
        self.last_ev1_stats.update({
            'qv2r2_target_aggregation_weights': list(target),
            'qv2r2_previous_aggregation_weights': list(previous),
            'qv2r2_final_aggregation_weights': list(weights),
        })
        return weights
