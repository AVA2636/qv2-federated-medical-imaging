"""EV3: EV2 with reliability-gated, weak-site-safe layer-wise CKA."""

import copy
import csv
import json
import math
from pathlib import Path

import albumentations as A
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from FedMethods.Fairness.Weighted.Public.EV2 import EV2TrainPublic
from FedMethods.Normal.Public.FedLWR import FedLWRTrainPublic


class EV3TrainPublic(EV2TrainPublic):
    """Use Fed-LWR as a bounded layer correction around EV2 weights."""

    _parameter_group = staticmethod(FedLWRTrainPublic._parameter_group)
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
        self.ev3_cka_strength = float(args.ev3_cka_strength)
        self.ev3_cka_ema_decay = float(args.ev3_cka_ema_decay)
        self.ev3_cka_kappa = float(args.ev3_cka_kappa)
        self.ev3_cka_warmup = int(args.ev3_cka_warmup)
        self.ev3_cka_max_factor = float(args.ev3_cka_max_factor)
        self.ev3_weak_floor_ratio = float(args.ev3_weak_floor_ratio)
        self._ev3_cka_weight_ema = {}
        super().__init__(DataList, FedAvgModel, args)
        self.args.ev3_variant = (
            'ev2_reliability_gated_weak_safe_layerwise_cka'
        )
        self.args.ev3_final_sync = True
        self._fedlwr_audit_loaders = [
            self._make_audit_loader(loader.dataset)
            for loader in self.loader_list
        ]
        self._ev3_audit_path = (
            Path(self.args.savepath) / self.local_time / 'ev3_cka_audit.csv'
        )

    @staticmethod
    def _make_audit_loader(dataset):
        audit_dataset = copy.deepcopy(dataset)
        audit_dataset.args = copy.copy(dataset.args)
        audit_dataset.args.use_color_exchange = 0
        audit_dataset.transform = A.Compose([
            A.Normalize(), A.Resize(352, 352), ToTensorV2(),
        ])
        return DataLoader(
            audit_dataset, batch_size=max(1, len(audit_dataset)),
            shuffle=False, pin_memory=True, num_workers=0,
        )

    def _effective_sample_size(self):
        sizes = [max(len(loader.dataset), 1) for loader in self.loader_list]
        return len(sizes) / sum(1.0 / size for size in sizes)

    def _effective_cka_strength(self):
        if self._ev1_aggregation_round <= self.ev3_cka_warmup:
            return 0.0, 'warmup'
        if not self._ev1_fairness_active or self._ev2_weakest_site is None:
            self._ev3_cka_weight_ema = {}
            return 0.0, 'fairness_inactive'
        if self.last_ev1_stats.get('ev2_weakest_changed', False):
            self._ev3_cka_weight_ema = {}
            return 0.0, 'weak_site_changed'
        n_eff = self._effective_sample_size()
        reliability = n_eff / (
            n_eff + max(self.ev3_cka_kappa, self.ev1_eps)
        )
        return self.ev3_cka_strength * reliability, 'active'

    def _update_cka_weight_ema(self, layer_weights):
        decay = self.ev3_cka_ema_decay
        smoothed = {}
        for group, current in layer_weights.items():
            previous = self._ev3_cka_weight_ema.get(group)
            values = list(current) if previous is None else [
                decay * old + (1.0 - decay) * new
                for old, new in zip(previous, current)
            ]
            total = max(sum(values), self.fedlwr_epsilon)
            smoothed[group] = [value / total for value in values]
        self._ev3_cka_weight_ema = smoothed
        return smoothed

    def _project_with_bounds(self, raw, lower, upper):
        values = [float(value) for value in raw]
        lower = [float(value) for value in lower]
        upper = [float(value) for value in upper]
        if not values or not (len(values) == len(lower) == len(upper)):
            raise ValueError('EV3 layer-weight vectors have invalid lengths')
        if not all(math.isfinite(value) for value in values + lower + upper):
            raise ValueError('EV3 layer weights must be finite')
        if any(lo < 0.0 or lo > hi for lo, hi in zip(lower, upper)):
            raise ValueError('EV3 layer-weight bounds are invalid')
        if sum(lower) > 1.0 + self.ev1_eps:
            raise ValueError('EV3 lower bounds exceed the simplex')
        if sum(upper) < 1.0 - self.ev1_eps:
            raise ValueError('EV3 upper bounds do not cover the simplex')
        left = min(value - hi for value, hi in zip(values, upper))
        right = max(value - lo for value, lo in zip(values, lower))
        for _ in range(100):
            shift = (left + right) / 2.0
            projected = [
                min(hi, max(lo, value - shift))
                for value, lo, hi in zip(values, lower, upper)
            ]
            if sum(projected) > 1.0:
                left = shift
            else:
                right = shift
        shift = (left + right) / 2.0
        return [
            min(hi, max(lo, value - shift))
            for value, lo, hi in zip(values, lower, upper)
        ]

    def _blend_layer_weights(self, base, cka, strength):
        candidate = [
            (1.0 - strength) * base_value + strength * cka_value
            for base_value, cka_value in zip(base, cka)
        ]
        weak = self._ev2_weakest_site
        lower = [
            (self.ev3_weak_floor_ratio * value
             if index == weak else value / self.ev3_cka_max_factor)
            for index, value in enumerate(base)
        ]
        upper = [
            min(1.0, value * self.ev3_cka_max_factor)
            for value in base
        ]
        return self._project_with_bounds(candidate, lower, upper)

    def _write_ev3_audit(self, record):
        self._ev3_audit_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self._ev3_audit_path.is_file()
        with self._ev3_audit_path.open(
                'a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        self._ev1_aggregation_round += 1
        if self._ev1_aggregation_round <= self.ev1_aggregation_warmup:
            base_weights = [size / dataset_total_size for size in dataset_size]
        else:
            base_weights = self._aggregation_weights(dataset_size)

        strength, signal = self._effective_cka_strength()
        similarities, raw_cka, smoothed_cka = [], {}, {}
        client_states = [model.state_dict() for model in self.sub_model_list]
        if strength > 0.0:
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
            similarities, raw_cka = self._layer_weights()
            smoothed_cka = self._update_cka_weight_ema(raw_cka)

        groups = {self._parameter_group(key) for key in global_para}
        final_weights = {
            group: (
                self._blend_layer_weights(
                    base_weights, smoothed_cka[group], strength
                ) if strength > 0.0 else list(base_weights)
            )
            for group in groups
        }
        aggregated = {}
        for key, global_value in global_para.items():
            weights = final_weights[self._parameter_group(key)]
            if global_value.is_floating_point():
                aggregated[key] = sum(
                    weight * state[key]
                    for weight, state in zip(weights, client_states)
                )
            else:
                dominant = max(range(len(weights)), key=weights.__getitem__)
                aggregated[key] = client_states[dominant][key].detach().clone()

        record = {
            'round': self._ev1_aggregation_round,
            'signal': signal,
            'effective_strength': strength,
            'weakest_site': self._ev2_weakest_site,
            'base_weights': json.dumps(base_weights),
            'similarities': json.dumps(similarities, sort_keys=True),
            'raw_cka_weights': json.dumps(raw_cka, sort_keys=True),
            'smoothed_cka_weights': json.dumps(smoothed_cka, sort_keys=True),
            'final_layer_weights': json.dumps(final_weights, sort_keys=True),
        }
        self._write_ev3_audit(record)
        self.last_ev1_stats.update({
            'ev3_cka_signal': signal,
            'ev3_cka_effective_strength': strength,
            'ev3_layer_weights': final_weights,
        })
        print('[EV3] ' + str(self.last_ev1_stats))
        return aggregated
