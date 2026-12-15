"""Fed-LWR layer-wise reweighting adapted to the public segmentation model.

The aggregation follows the official MICCAI 2024 implementation: build an
equal-weight anchor, measure local/anchor representation CKA, then aggregate
each parameter group in proportion to one minus its CKA similarity.
"""

import copy
import csv
import json
import math
from pathlib import Path

import albumentations as A
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader

from FedMethods.Normal.Public.FedAvg import FedAvgTrainPublic


class FedLWRTrainPublic(FedAvgTrainPublic):
    def __init__(self, DataList, FedAvgModel, args):
        self.fedlwr_similarity_min = float(args.fedlwr_similarity_min)
        self.fedlwr_similarity_max = float(args.fedlwr_similarity_max)
        self.fedlwr_epsilon = float(args.fedlwr_epsilon)
        super().__init__(DataList, FedAvgModel, args)
        self.args.fedlwr_variant = (
            'official_layerwise_cka_deterministic_chunked_full_client'
        )
        self._fedlwr_audit_loaders = [
            self._make_audit_loader(loader.dataset)
            for loader in self.loader_list
        ]
        self._fedlwr_round = 0
        self._fedlwr_audit_path = (
            Path(self.args.savepath) / self.local_time / 'fedlwr_audit.csv'
        )

    def _uses_matched_local_budget(self):
        return True

    def _requires_final_sync(self):
        return True

    @staticmethod
    def _parameter_group(key):
        parts = key.split('.')
        return '.'.join(parts[:2]) if len(parts) > 2 else parts[0]

    def _make_audit_loader(self, dataset):
        audit_dataset = copy.deepcopy(dataset)
        audit_dataset.args = copy.copy(dataset.args)
        audit_dataset.args.use_color_exchange = 0
        transforms = [A.Resize(352, 352), ToTensorV2()]
        if getattr(dataset.args, 'public_dataset', 'polyp') != 'prostate':
            transforms.insert(0, A.Normalize())
        audit_dataset.transform = A.Compose(transforms)
        return DataLoader(
            audit_dataset,
            batch_size=min(8, max(1, len(audit_dataset))),
            shuffle=False,
            pin_memory=True,
            num_workers=0,
        )

    def _layer_modules(self, model):
        modules = dict(model.named_modules())
        groups = []
        for key in model.state_dict():
            group = self._parameter_group(key)
            if group not in groups:
                if group not in modules:
                    raise KeyError(f'Fed-LWR has no module for group {group}')
                groups.append(group)
        return {group: modules[group] for group in groups}

    @staticmethod
    def _centered_gram(output):
        if isinstance(output, (tuple, list)):
            output = output[-1]
        features = output.detach().float().flatten(1)
        gram = features @ features.t()
        gram = gram / max(features.shape[1], 1)
        return (
            gram
            - gram.mean(dim=0, keepdim=True)
            - gram.mean(dim=1, keepdim=True)
            + gram.mean()
        )

    def _capture_layer_grams(self, model, images):
        grams = {}
        handles = []
        for name, module in self._layer_modules(model).items():
            def capture(_, __, output, group=name):
                grams[group] = self._centered_gram(output)
            handles.append(module.register_forward_hook(capture))
        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                model(images)
        finally:
            for handle in handles:
                handle.remove()
            model.train(was_training)
        return grams

    def _linear_cka(self, left, right):
        numerator = (left * right).sum()
        denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
        if not torch.isfinite(numerator) or not torch.isfinite(denominator):
            return 1.0
        if float(denominator) <= self.fedlwr_epsilon:
            return 1.0
        value = float((numerator / denominator).detach().cpu())
        return min(1.0, max(0.0, value))

    def _client_similarities(self, client_index):
        weighted = {}
        sample_total = 0
        for images, _ in self._fedlwr_audit_loaders[client_index]:
            images = images.cuda(non_blocking=True).float()
            anchor_grams = self._capture_layer_grams(self.global_model, images)
            local_grams = self._capture_layer_grams(
                self.sub_model_list[client_index], images
            )
            count = len(images)
            for group in anchor_grams:
                value = self._linear_cka(
                    anchor_grams[group], local_grams[group]
                )
                weighted[group] = weighted.get(group, 0.0) + count * value
            sample_total += count
        if sample_total <= 0:
            raise RuntimeError('Fed-LWR audit client is empty')
        return {
            group: total / sample_total for group, total in weighted.items()
        }

    def _layer_weights(self):
        by_client = [
            self._client_similarities(index)
            for index in range(len(self.sub_model_list))
        ]
        weights = {}
        for group in by_client[0]:
            similarities = [item[group] for item in by_client]
            clipped = [
                min(self.fedlwr_similarity_max,
                    max(self.fedlwr_similarity_min, value))
                for value in similarities
            ]
            raw = [1.0 - value for value in clipped]
            total = sum(raw)
            if not math.isfinite(total) or total <= self.fedlwr_epsilon:
                weights[group] = [1.0 / len(raw)] * len(raw)
            else:
                weights[group] = [value / total for value in raw]
        return by_client, weights

    def _write_audit(self, similarities, weights):
        self._fedlwr_audit_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            'round': self._fedlwr_round,
            'similarities': json.dumps(similarities, sort_keys=True),
            'weights': json.dumps(weights, sort_keys=True),
        }
        write_header = not self._fedlwr_audit_path.is_file()
        with self._fedlwr_audit_path.open(
                'a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        del dataset_size, dataset_total_size
        client_states = [model.state_dict() for model in self.sub_model_list]

        # The paper and official code use an equal-weight temporary anchor.
        anchor = {}
        for key, value in client_states[0].items():
            if value.is_floating_point():
                anchor[key] = sum(
                    state[key] / len(client_states) for state in client_states
                )
            else:
                anchor[key] = value.detach().clone()
        self.global_model.load_state_dict(anchor)

        similarities, layer_weights = self._layer_weights()
        aggregated = {}
        for key, value in client_states[0].items():
            weights = layer_weights[self._parameter_group(key)]
            if value.is_floating_point():
                aggregated[key] = sum(
                    weight * state[key]
                    for weight, state in zip(weights, client_states)
                )
            else:
                dominant = max(range(len(weights)), key=weights.__getitem__)
                aggregated[key] = client_states[dominant][key].detach().clone()

        self._fedlwr_round += 1
        self._write_audit(similarities, layer_weights)
        print('[Fed-LWR] ' + str({
            'round': self._fedlwr_round,
            'similarities': similarities,
            'weights': layer_weights,
        }))
        return aggregated
