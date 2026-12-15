"""C-SAGE-FL: sample-aware client-performance-fair aggregation."""

import math

import torch
import torch.nn as nn

from FedMethods.Normal.Public.FedAvg import FedAvgTrainPublic


class CSAGETrainPublic(FedAvgTrainPublic):
    """Client fairness with risk shrinkage and small-client update shrinkage."""

    def __init__(self, DataList, FedAvgModel, args):
        self.csage_kappa = float(args.csage_kappa)
        self.csage_gamma = float(args.csage_gamma)
        self.csage_beta = float(args.csage_beta)
        self.csage_z_clip = float(args.csage_z_clip)
        self.csage_eps = float(args.csage_eps)
        self.csage_update_shrink = bool(args.csage_update_shrink)
        self.csage_use_dice = bool(args.csage_use_dice)
        self.csage_ema_decay = float(args.csage_ema_decay)
        self.csage_freeze_bn = bool(args.csage_freeze_bn)
        self.csage_grad_clip = float(args.csage_grad_clip)
        self.csage_warmup_rounds = int(args.csage_warmup_rounds)
        self.csage_min_weight = float(args.csage_min_weight)
        self.csage_max_weight = float(args.csage_max_weight)
        self.csage_fedbn = bool(args.csage_fedbn)
        self.csage_round = 0
        self.latest_client_loss_variances = [0.0 for _ in range(args.site_num)]
        self.latest_client_scores = [0.5 for _ in range(args.site_num)]
        self.latest_client_score_variances = [0.0 for _ in range(args.site_num)]
        self._ema_deficits = [None for _ in range(args.site_num)]
        self.last_csage_stats = {}
        super().__init__(DataList, FedAvgModel, args)
        if self.csage_freeze_bn:
            self._freeze_batchnorm()

    @staticmethod
    def _bn_buffer_keys(model):
        keys = set()
        for name, module in model.named_modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                prefix = name + '.' if name else ''
                keys.update({prefix + 'running_mean', prefix + 'running_var',
                             prefix + 'num_batches_tracked'})
        return keys

    def _sync_global_to_clients(self, global_para):
        if not self.csage_fedbn:
            for model in self.sub_model_list:
                model.load_state_dict(global_para)
            return
        for model in self.sub_model_list:
            local_para = model.state_dict()
            bn_buffers = self._bn_buffer_keys(model)
            synced = {key: (local_para[key] if key in bn_buffers else value)
                      for key, value in global_para.items()}
            model.load_state_dict(synced)

    def _freeze_batchnorm(self):
        for model in [self.global_model, *self.sub_model_list]:
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
                    if module.weight is not None:
                        module.weight.requires_grad = True
                    if module.bias is not None:
                        module.bias.requires_grad = True

    def _prepare_optimizer_step(self, model_index):
        parameters = [parameter for parameter in self.sub_model_list[model_index].parameters()
                      if parameter.grad is not None]
        if not parameters:
            return False
        if any(not torch.isfinite(parameter.grad).all() for parameter in parameters):
            return False
        torch.nn.utils.clip_grad_norm_(parameters, self.csage_grad_clip)
        return all(torch.isfinite(parameter.grad).all() for parameter in parameters)

    @staticmethod
    def _median(values):
        ordered = sorted(float(value) for value in values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return 0.5 * (ordered[middle - 1] + ordered[middle])

    def _csage_statistics(self, dataset_size):
        if self.csage_use_dice:
            raw_deficits = [1.0 - max(0.0, min(1.0, float(value)))
                            for value in self.latest_client_scores]
            variances = [max(float(value), 0.0)
                         for value in self.latest_client_score_variances]
        else:
            raw_deficits = [max(float(value), self.csage_eps)
                            for value in self.latest_client_losses]
            variances = [max(float(value), 0.0)
                         for value in self.latest_client_loss_variances]
        deficits = []
        for index, deficit in enumerate(raw_deficits):
            if not math.isfinite(deficit):
                deficit = self._ema_deficits[index]
                deficit = 0.5 if deficit is None else deficit
            previous = self._ema_deficits[index]
            smoothed = deficit if previous is None else (
                self.csage_ema_decay * previous + (1.0 - self.csage_ema_decay) * deficit
            )
            self._ema_deficits[index] = smoothed
            deficits.append(smoothed)
        kappa = max(self.csage_kappa, self.csage_eps)
        alpha = [size / (size + kappa) for size in dataset_size]
        center = self._median(deficits)
        shrunk = [a * deficit + (1.0 - a) * center
                  for a, deficit in zip(alpha, deficits)]
        total_size = max(sum(dataset_size), 1)
        mean = sum(size * value for size, value in zip(dataset_size, shrunk)) / total_size
        uncertainty = [a * a * variance / max(size, 1) + (1.0 - a) ** 2 * self.csage_eps
                       for a, variance, size in zip(alpha, variances, dataset_size)]
        z = [(value - mean) / math.sqrt(u + self.csage_eps)
             for value, u in zip(shrunk, uncertainty)]
        z = [max(-self.csage_z_clip, min(self.csage_z_clip, value)) for value in z]
        raw = [((size + kappa) ** self.csage_gamma) * math.exp(self.csage_beta * max(value, 0.0))
               for size, value in zip(dataset_size, z)]
        normalizer = max(sum(raw), self.csage_eps)
        weights = [value / normalizer for value in raw]
        fedavg_weights = [size / max(sum(dataset_size), 1) for size in dataset_size]
        if self.csage_round <= self.csage_warmup_rounds:
            weights = fedavg_weights
        else:
            weights = [max(self.csage_min_weight,
                           min(self.csage_max_weight, value)) for value in weights]
            normalizer = max(sum(weights), self.csage_eps)
            weights = [value / normalizer for value in weights]
        self.last_csage_stats = {
            'deficit_center': center,
            'smoothed_deficit': deficits,
            'shrunk_deficit': shrunk,
            'uncertainty': uncertainty,
            'z_score': z,
            'weights': weights,
        }
        return alpha, weights

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        self.csage_round += 1
        alpha, weights = self._csage_statistics(dataset_size)
        reference = {}
        for key, global_value in global_para.items():
            if not torch.is_floating_point(global_value):
                continue
            deltas = [model.state_dict()[key].detach() - global_value.detach()
                      for model in self.sub_model_list]
            stacked = torch.stack(deltas, dim=0)
            if stacked.shape[0] >= 3:
                sorted_values, _ = torch.sort(stacked, dim=0)
                reference[key] = sorted_values[1:-1].mean(dim=0)
            else:
                reference[key] = stacked.mean(dim=0)

        aggregated = {}
        for key, global_value in global_para.items():
            if not torch.is_floating_point(global_value) or not self.csage_update_shrink:
                aggregated[key] = sum(weight * model.state_dict()[key]
                                       for weight, model in zip(weights, self.sub_model_list))
                continue
            value = global_value.detach().clone()
            for a, weight, model in zip(alpha, weights, self.sub_model_list):
                delta = model.state_dict()[key].detach() - global_value.detach()
                value = value + weight * (a * delta + (1.0 - a) * reference[key])
            aggregated[key] = value
        if any(torch.is_floating_point(value) and not torch.isfinite(value).all()
               for value in aggregated.values()):
            print('*** C-SAGE rollback: non-finite aggregated parameters ***')
            return {key: value.detach().clone() for key, value in global_para.items()}
        return aggregated
