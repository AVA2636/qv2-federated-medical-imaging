"""qV2-S: minimally stabilized qV2 gap control.

qV2-S preserves qV2's objective, weak-site controller, aggregation,
projection, safety gate, and rollback logic.  It only makes the signed
site-gap coefficient less sensitive to noisy small-sample audits by adding
the existing EA uncertainty to the normalization denominator and smoothing
the coefficient across audit rounds.
"""

from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic


class QV2STrainPublic(QV2TrainPublic):
    """qV2 with uncertainty-scaled and EMA-smoothed gap coefficients."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv2s_gap_ema_decay = float(args.qv2s_gap_ema_decay)
        super().__init__(DataList, FedAvgModel, args)
        self.args.qv2s_variant = (
            'qv2_uncertainty_scaled_ema_gap_control'
        )
        self.args.qv2s_objective = self.args.qv2_objective

    def _update_weak_coefficients(self, current):
        previous = list(self._qv2_gap_coefficients)
        super()._update_weak_coefficients(current)

        means = list(current['site_means'])
        overall = sum(means) / max(len(means), 1)
        deviations = [value - overall for value in means]
        max_gap = max((abs(value) for value in deviations), default=0.0)
        uncertainty = self.ev11_confidence_z * current['ea_se']
        denominator = max_gap + uncertainty + self.ev1_eps
        raw = [
            max(-1.0, min(1.0, -value / denominator))
            for value in deviations
        ]

        decay = self.qv2s_gap_ema_decay
        coefficients = [
            decay * old + (1.0 - decay) * new
            for old, new in zip(previous, raw)
        ]
        self._qv2_gap_coefficients = coefficients
        self.last_ev1_stats.update({
            'qv2s_gap_uncertainty': uncertainty,
            'qv2s_gap_denominator': denominator,
            'qv2s_raw_gap_coefficients': list(raw),
            'qv2_gap_coefficients': list(coefficients),
        })
