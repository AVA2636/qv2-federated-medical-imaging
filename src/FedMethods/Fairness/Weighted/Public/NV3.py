"""NV3: AFL loss dual with a guarded Dice-EA correction."""

import math

from FedMethods.Normal.Public.PerformanceFair import PerformanceFairTrainPublic


class NV3TrainPublic(PerformanceFairTrainPublic):
    def __init__(self, DataList, FedAvgModel, args):
        self.nv3_ea_target = float(args.nv3_ea_target)
        self.nv3_ea_eta = float(args.nv3_ea_eta)
        self.nv3_warmup_rounds = int(args.nv3_warmup_rounds)
        self.nv3_max_client_weight = float(args.nv3_max_client_weight)
        self.nv3_min_weight_ratio = float(args.nv3_min_weight_ratio)
        self.latest_client_scores = [0.5] * int(args.site_num)
        self.latest_client_score_variances = [0.0] * int(args.site_num)
        self._nv3_round = 0
        self.last_nv3_stats = {}
        super().__init__(DataList, FedAvgModel, args)
        self.args.nv_variant = 'afl_loss_dual_dice_ea_correction_v3'

    def _uses_matched_local_budget(self):
        return True

    def _requires_final_sync(self):
        return True

    def _bounded_weights(self, proposed, fedavg):
        cap = self.nv3_max_client_weight
        raw = self._normalize(proposed)
        fixed = [False] * len(raw)
        for _ in raw:
            over = [index for index, value in enumerate(raw)
                    if not fixed[index] and value > cap]
            if not over:
                break
            for index in over:
                fixed[index] = True
                raw[index] = cap
            remaining = 1.0 - sum(raw[index] for index in range(len(raw)) if fixed[index])
            free_total = sum(proposed[index] for index in range(len(raw)) if not fixed[index])
            for index in range(len(raw)):
                if not fixed[index]:
                    raw[index] = remaining * proposed[index] / max(free_total, 1e-12)

        scale = 1.0
        for candidate, base in zip(raw, fedavg):
            floor = self.nv3_min_weight_ratio * base
            if candidate < floor:
                scale = min(scale, (base - floor) / (base - candidate))
        return [scale * candidate + (1.0 - scale) * base
                for candidate, base in zip(raw, fedavg)]

    def _performance_fair_weights(self, dataset_size):
        self._nv3_round += 1
        fedavg = self._normalize(dataset_size)
        losses = [max(float(value), 1e-6) for value in self.latest_client_losses]
        scores = [min(1.0, max(0.0, float(value)))
                  for value in self.latest_client_scores]
        ea = max(scores) - min(scores)
        active = self._nv3_round > self.nv3_warmup_rounds and ea > self.nv3_ea_target
        peak_loss = max(losses)
        peak_score = max(scores)
        exponents = [
            self.afl_eta * (loss - peak_loss)
            + (self.nv3_ea_eta * (peak_score - score) / max(ea, 1e-12)
               if active else 0.0)
            for loss, score in zip(losses, scores)
        ]
        peak_exponent = max(exponents)
        proposed = [
            weight * math.exp(exponent - peak_exponent)
            for weight, exponent in zip(self._afl_mixture, exponents)
        ]
        self._afl_mixture = self._bounded_weights(proposed, fedavg)
        self.last_nv3_stats = {
            'round': self._nv3_round,
            'client_losses': losses,
            'client_dice_proxy': scores,
            'dice_ea_proxy': ea,
            'ea_correction_active': active,
            'aggregation_weights': list(self._afl_mixture),
        }
        print('[NV3] ' + str(self.last_nv3_stats))
        return self._afl_mixture
