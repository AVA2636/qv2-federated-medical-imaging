"""EV2: EV1 with guarded AFL-style cumulative client reweighting."""

import math

from FedMethods.Fairness.Weighted.Public.EV1 import EV1TrainPublic


class EV2TrainPublic(EV1TrainPublic):
    """Add persistent worst-client emphasis without starving strong sites."""

    def __init__(self, DataList, FedAvgModel, args):
        self.ev2_afl_eta = float(args.ev2_afl_eta)
        self.ev2_afl_blend = float(args.ev2_afl_blend)
        self.ev2_afl_relax = float(args.ev2_afl_relax)
        self.ev2_min_weight_ratio = float(args.ev2_min_weight_ratio)
        self._ev2_afl_mixture = None
        self._ev2_weakest_site = None
        super().__init__(DataList, FedAvgModel, args)
        sizes = [len(loader.dataset) for loader in self.loader_list]
        total = max(sum(sizes), self.ev1_eps)
        self._ev2_afl_mixture = [size / total for size in sizes]
        self.args.ev2_variant = (
            'ev1_guarded_afl_cumulative_risk_reweighting'
        )
        self.args.ev2_final_sync = True

    @staticmethod
    def _normalize(values, eps):
        total = max(sum(values), eps)
        return [max(float(value), 0.0) / total for value in values]

    def _relax_afl_mixture(self, fedavg):
        if self._ev2_afl_mixture is None:
            self._ev2_afl_mixture = list(fedavg)
            return
        rate = self.ev2_afl_relax
        self._ev2_afl_mixture = [
            (1.0 - rate) * current + rate * base
            for current, base in zip(self._ev2_afl_mixture, fedavg)
        ]
        self._ev2_afl_mixture = self._normalize(
            self._ev2_afl_mixture, self.ev1_eps
        )

    def _update_afl_mixture(self, fedavg):
        risks = [float(value) for value in self._ev1_risk_ema]
        weakest = max(range(len(risks)), key=risks.__getitem__)
        weakest_changed = (
            self._ev2_weakest_site is not None
            and weakest != self._ev2_weakest_site
        )
        if weakest_changed:
            self._ev2_afl_mixture = list(fedavg)
        if self._ev2_afl_mixture is None:
            self._ev2_afl_mixture = [1.0 / len(risks)] * len(risks)
        maximum = max(risks)
        raw = [
            weight * math.exp(self.ev2_afl_eta * (risk - maximum))
            for weight, risk in zip(self._ev2_afl_mixture, risks)
        ]
        self._ev2_afl_mixture = self._normalize_capped(
            raw, self.ev1_max_client_weight, self.ev1_eps
        )
        self._ev2_weakest_site = weakest
        return weakest_changed

    def _guard_downweighting(self, candidate, fedavg):
        # Pull the whole vector toward FedAvg just enough to satisfy every
        # relative floor. This preserves a valid simplex without ad-hoc
        # per-client clipping and renormalization.
        scale = 1.0
        for proposed, base in zip(candidate, fedavg):
            floor = self.ev2_min_weight_ratio * base
            if proposed < floor and base > proposed:
                scale = min(scale, (base - floor) / (base - proposed))
        guarded = [
            scale * proposed + (1.0 - scale) * base
            for proposed, base in zip(candidate, fedavg)
        ]
        return self._normalize_capped(
            guarded, self.ev1_max_client_weight, self.ev1_eps
        )

    def _aggregation_weights(self, dataset_size):
        fedavg = self._normalize(dataset_size, self.ev1_eps)
        ev1_weights = super()._aggregation_weights(dataset_size)
        risks_ready = not any(
            value is None for value in self._ev1_risk_ema
        )
        if not risks_ready or not self._ev1_fairness_active:
            self._relax_afl_mixture(fedavg)
            self.last_ev1_stats.update({
                'ev2_afl_active': False,
                'ev2_afl_mixture': list(self._ev2_afl_mixture),
                'ev2_ev1_weights': list(ev1_weights),
                'ev2_aggregation_weights': list(ev1_weights),
            })
            return ev1_weights

        weakest_changed = self._update_afl_mixture(fedavg)
        blend = self.ev2_afl_blend
        candidate = [
            (1.0 - blend) * ev1 + blend * afl
            for ev1, afl in zip(ev1_weights, self._ev2_afl_mixture)
        ]
        weights = self._guard_downweighting(candidate, fedavg)
        self.last_ev1_stats.update({
            'ev2_afl_active': True,
            'ev2_afl_mixture': list(self._ev2_afl_mixture),
            'ev2_ev1_weights': list(ev1_weights),
            'ev2_aggregation_weights': list(weights),
            'ev2_min_weight_ratio': self.ev2_min_weight_ratio,
            'ev2_weakest_changed': weakest_changed,
        })
        return weights
