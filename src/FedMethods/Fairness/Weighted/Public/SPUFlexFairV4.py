"""SPU-FlexFair v4 with safeguarded Fed-LWR feature-shift assistance."""

import csv
import json
import math
from pathlib import Path

import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Normal.Public.FedLWR import FedLWRTrainPublic


class SPUFlexFairV4TrainPublic(SPUFlexFairV2TrainPublic):
    """Keep v2 as the primary method and cautiously refine weights with CKA."""

    _parameter_group = staticmethod(FedLWRTrainPublic._parameter_group)
    _make_audit_loader = FedLWRTrainPublic._make_audit_loader
    _layer_modules = FedLWRTrainPublic._layer_modules
    _centered_gram = staticmethod(FedLWRTrainPublic._centered_gram)
    _capture_layer_grams = FedLWRTrainPublic._capture_layer_grams
    _linear_cka = FedLWRTrainPublic._linear_cka
    _client_similarities = FedLWRTrainPublic._client_similarities
    _layer_weights = FedLWRTrainPublic._layer_weights

    def __init__(self, DataList, FedAvgModel, args):
        self.fedlwr_similarity_min = float(args.fedlwr_similarity_min)
        self.fedlwr_similarity_max = float(args.fedlwr_similarity_max)
        self.fedlwr_epsilon = float(args.fedlwr_epsilon)
        self.spuv4_cka_strength = float(args.spuv4_cka_strength)
        self.spuv4_cka_ema_decay = float(args.spuv4_cka_ema_decay)
        self.spuv4_cka_kappa = float(args.spuv4_cka_kappa)
        self.spuv4_cka_warmup = int(args.spuv4_cka_warmup)
        self.spuv4_cka_max_factor = float(args.spuv4_cka_max_factor)
        self._spuv4_cka_weight_ema = {}
        super().__init__(DataList, FedAvgModel, args)
        self.args.spuv4_variant = 'v2_safeguarded_layerwise_cka'
        self._fedlwr_audit_loaders = [
            self._make_audit_loader(loader.dataset)
            for loader in self.loader_list
        ]
        self._spuv4_audit_path = (
            Path(self.args.savepath) / self.local_time / 'v4_cka_audit.csv'
        )

    def _update_cka_weight_ema(self, layer_weights):
        decay = self.spuv4_cka_ema_decay
        smoothed = {}
        for group, current in layer_weights.items():
            previous = self._spuv4_cka_weight_ema.get(group)
            if previous is None:
                value = list(current)
            else:
                value = [
                    decay * old + (1.0 - decay) * new
                    for old, new in zip(previous, current)
                ]
            total = max(sum(value), self.fedlwr_epsilon)
            smoothed[group] = [item / total for item in value]
        self._spuv4_cka_weight_ema = smoothed
        return smoothed

    def _effective_cka_strength(self):
        if self._spu_aggregation_round <= self.spuv4_cka_warmup:
            return 0.0, 'warmup'
        if (
            float(self.last_spu_stats.get('v2_global_violation', 0.0)) > 0.0
            or self._spuv2_dual > 0.0
        ):
            # A reopened gate must use current CKA evidence, not stale EMA
            # state collected before the floor violation.
            self._spuv4_cka_weight_ema = {}
            return 0.0, 'floor_safety_gate'
        n_eff = self._effective_sample_size()
        reliability = n_eff / (
            n_eff + max(self.spuv4_cka_kappa, self.spu_eps)
        )
        return self.spuv4_cka_strength * reliability, 'active'

    def _blend_layer_weights(self, base_weights, cka_weights, strength):
        candidate = [
            (1.0 - strength) * base + strength * cka
            for base, cka in zip(base_weights, cka_weights)
        ]
        lower_bounds = [
            base / self.spuv4_cka_max_factor
            for base in base_weights
        ]
        upper_bounds = [
            min(1.0, self.spuv4_cka_max_factor * base)
            for base in base_weights
        ]
        return self._project_with_bounds(
            candidate, lower_bounds, upper_bounds
        )

    def _project_with_bounds(self, raw, lower_bounds, upper_bounds):
        if not (len(raw) == len(lower_bounds) == len(upper_bounds)):
            raise ValueError('v4 layer-weight bounds have mismatched lengths')
        if not raw:
            raise ValueError('v4 cannot project empty layer weights')

        values = [float(value) for value in raw]
        lower = [float(value) for value in lower_bounds]
        upper = [float(value) for value in upper_bounds]
        if not all(math.isfinite(value) for value in values + lower + upper):
            raise ValueError('v4 layer-weight projection requires finite values')
        if any(lo < 0.0 or lo > hi for lo, hi in zip(lower, upper)):
            raise ValueError('v4 layer-weight bounds are invalid')
        if sum(lower) > 1.0 + self.spu_eps:
            raise ValueError('v4 layer-weight lower bounds exceed one')
        if sum(upper) < 1.0 - self.spu_eps:
            raise ValueError('v4 layer-weight upper bounds sum below one')

        # Euclidean projection: w_i = clip(raw_i - lambda, lo_i, hi_i).
        left = min(value - hi for value, hi in zip(values, upper))
        right = max(value - lo for value, lo in zip(values, lower))
        for _ in range(100):
            shift = (left + right) / 2.0
            weights = [
                min(hi, max(lo, value - shift))
                for value, lo, hi in zip(values, lower, upper)
            ]
            if sum(weights) > 1.0:
                left = shift
            else:
                right = shift

        shift = (left + right) / 2.0
        weights = [
            min(hi, max(lo, value - shift))
            for value, lo, hi in zip(values, lower, upper)
        ]
        total = sum(weights)
        if not math.isfinite(total) or abs(total - 1.0) > 10 * self.spu_eps:
            raise ValueError('v4 produced invalid layer weights')
        return weights

    def _write_v4_audit(self, record):
        self._spuv4_audit_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self._spuv4_audit_path.is_file()
        with self._spuv4_audit_path.open(
                'a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        self._spu_aggregation_round += 1
        if self._spu_aggregation_round <= self.spu_aggregation_warmup:
            base_weights = [size / dataset_total_size for size in dataset_size]
        else:
            base_weights = self._aggregation_weights(dataset_size)

        strength, signal = self._effective_cka_strength()
        similarities = []
        raw_cka_weights = {}
        smoothed_cka_weights = {}
        if strength > 0.0:
            client_states = [model.state_dict() for model in self.sub_model_list]
            anchor = {}
            for key, value in client_states[0].items():
                if value.is_floating_point():
                    anchor[key] = sum(
                        state[key] / len(client_states)
                        for state in client_states
                    )
                else:
                    anchor[key] = value.detach().clone()
            self.global_model.load_state_dict(anchor)
            similarities, raw_cka_weights = self._layer_weights()
            smoothed_cka_weights = self._update_cka_weight_ema(
                raw_cka_weights
            )

        groups = []
        for key in global_para:
            group = self._parameter_group(key)
            if group not in groups:
                groups.append(group)
        final_weights = {}
        for group in groups:
            if strength > 0.0:
                final_weights[group] = self._blend_layer_weights(
                    base_weights, smoothed_cka_weights[group], strength
                )
            else:
                final_weights[group] = list(base_weights)

        aggregated = {}
        client_states = [model.state_dict() for model in self.sub_model_list]
        for key, global_value in global_para.items():
            weights = final_weights[self._parameter_group(key)]
            if torch.is_floating_point(global_value):
                aggregated[key] = sum(
                    weight * state[key]
                    for weight, state in zip(weights, client_states)
                )
            else:
                dominant = max(range(len(weights)), key=weights.__getitem__)
                aggregated[key] = client_states[dominant][key].detach().clone()

        record = {
            'round': self._spu_aggregation_round,
            'signal': signal,
            'effective_strength': strength,
            'base_weights': json.dumps(base_weights),
            'similarities': json.dumps(similarities, sort_keys=True),
            'raw_cka_weights': json.dumps(raw_cka_weights, sort_keys=True),
            'smoothed_cka_weights': json.dumps(
                smoothed_cka_weights, sort_keys=True
            ),
            'final_layer_weights': json.dumps(final_weights, sort_keys=True),
        }
        self._write_v4_audit(record)
        self.last_spu_stats.update({
            'aggregation_round': self._spu_aggregation_round,
            'aggregation_weights': base_weights,
            'v4_cka_signal': signal,
            'v4_cka_effective_strength': strength,
            'v4_layer_weights': final_weights,
        })
        print('[SPU-FlexFair-v4] ' + str(self.last_spu_stats))
        return aggregated
