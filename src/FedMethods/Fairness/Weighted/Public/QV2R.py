"""qV2-R: trust-region stabilization of qV2 gap control.

qV2-R keeps qV2's fairness objective, weak-site controller, aggregation,
projection, safety gate, and rollback logic.  It stabilizes only the signed
site-gap signal: site deviations are smoothed, coefficient changes are
bounded, direction reversals require confirmation, and an unreliable audit
keeps the previous controller state.
"""

from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic


class QV2RTrainPublic(QV2TrainPublic):
    """qV2 with a small trust-region around the gap controller."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv2r_gap_ema_decay = float(args.qv2r_gap_ema_decay)
        self.qv2r_gap_step_limit = float(args.qv2r_gap_step_limit)
        self.qv2r_gap_confirm_rounds = int(args.qv2r_gap_confirm_rounds)
        self.qv2r_uncertainty_ratio = float(args.qv2r_uncertainty_ratio)
        super().__init__(DataList, FedAvgModel, args)
        site_count = int(args.site_num)
        self._qv2r_smoothed_deviations = None
        self._qv2r_pending_directions = [0] * site_count
        self._qv2r_direction_streaks = [0] * site_count
        self._qv2r_initialized = False
        self.args.qv2r_variant = (
            'qv2_gap_ema_trust_region_direction_hysteresis'
        )
        self.args.qv2r_objective = self.args.qv2_objective

    def _update_weak_coefficients(self, current):
        # Preserve qV2's weak-site risk/progress controller exactly.
        previous = list(self._qv2_gap_coefficients)
        super()._update_weak_coefficients(current)

        means = list(current['site_means'])
        overall = sum(means) / max(len(means), 1)
        deviations = [value - overall for value in means]
        if self._qv2r_smoothed_deviations is None:
            smoothed = list(deviations)
        else:
            decay = self.qv2r_gap_ema_decay
            smoothed = [
                decay * old + (1.0 - decay) * new
                for old, new in zip(
                    self._qv2r_smoothed_deviations, deviations
                )
            ]
        self._qv2r_smoothed_deviations = smoothed

        max_gap = max((abs(value) for value in smoothed), default=0.0)
        uncertainty = self.ev11_confidence_z * current['ea_se']
        unreliable = (
            max_gap > self.ev1_eps
            and uncertainty > self.qv2r_uncertainty_ratio * max_gap
        )
        if max_gap <= self.ev1_eps:
            raw = [0.0] * len(smoothed)
        else:
            raw = [
                max(-1.0, min(1.0, -value / max_gap))
                for value in smoothed
            ]

        directions = []
        for index, value in enumerate(raw):
            direction = 1 if value > self.ev1_eps else (
                -1 if value < -self.ev1_eps else 0
            )
            old_direction = 1 if previous[index] > self.ev1_eps else (
                -1 if previous[index] < -self.ev1_eps else 0
            )
            if direction == 0 or old_direction == 0 or direction == old_direction:
                self._qv2r_pending_directions[index] = direction
                self._qv2r_direction_streaks[index] = 0
                directions.append(direction)
                continue
            if self._qv2r_pending_directions[index] == direction:
                self._qv2r_direction_streaks[index] += 1
            else:
                self._qv2r_pending_directions[index] = direction
                self._qv2r_direction_streaks[index] = 1
            if self._qv2r_direction_streaks[index] >= self.qv2r_gap_confirm_rounds:
                directions.append(direction)
            else:
                directions.append(old_direction)

        if unreliable and self._qv2r_initialized:
            coefficients = previous
            action = 'hold_unreliable_audit'
        elif not self._qv2r_initialized:
            coefficients = raw
            self._qv2r_initialized = True
            action = 'initialize'
        else:
            candidate = []
            for value, accepted_direction, old in zip(
                    raw, directions, previous):
                raw_direction = 1 if value > self.ev1_eps else (
                    -1 if value < -self.ev1_eps else 0
                )
                if raw_direction == 0:
                    candidate.append(0.0)
                elif accepted_direction == raw_direction:
                    candidate.append(value)
                else:
                    # A direction reversal is not confirmed yet; retain the
                    # previous coefficient instead of moving toward zero.
                    candidate.append(old)
            limit = self.qv2r_gap_step_limit
            coefficients = [
                old + max(-limit, min(limit, new - old))
                for old, new in zip(previous, candidate)
            ]
            action = 'update_trust_region'

        self._qv2_gap_coefficients = coefficients
        self.last_ev1_stats.update({
            'qv2r_raw_gap_coefficients': list(raw),
            'qv2r_smoothed_deviations': list(smoothed),
            'qv2r_gap_uncertainty': uncertainty,
            'qv2r_gap_unreliable': unreliable,
            'qv2r_direction_streaks': list(self._qv2r_direction_streaks),
            'qv2r_controller_action': action,
            'qv2_gap_coefficients': list(coefficients),
            'qv2_max_site_gap': max_gap,
        })
