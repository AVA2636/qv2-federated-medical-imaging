"""Small-sample-prioritized, uncertainty-aware FlexFair."""

import math

import torch

from FedMethods.Fairness.Weighted.Public.FedAvgOOD_Weighted_Public_REx import (
    FedAvgOOD_Weighted_Public_REx,
)


class SPUFlexFairTrainPublic(FedAvgOOD_Weighted_Public_REx):
    """FlexFair with shrinkage, smooth worst-group risk, MGDA, and capped reweighting."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spu_tau = float(args.spu_tau)
        self.spu_ucb_z = float(args.spu_ucb_z)
        self.spu_rho = float(args.spu_rho)
        self.spu_temperature = float(args.spu_temperature)
        self.spu_ema_decay = float(args.spu_ema_decay)
        self.spu_lambda_kappa = float(args.spu_lambda_kappa)
        self.spu_lambda_warmup = int(args.spu_lambda_warmup)
        self.spu_a_small = float(args.spu_a_small)
        self.spu_a_large = float(args.spu_a_large)
        self.spu_a_kappa = float(args.spu_a_kappa)
        self.spu_sample_power = float(args.spu_sample_power)
        self.spu_aggregation_beta = float(args.spu_aggregation_beta)
        self.spu_score_clip = float(args.spu_score_clip)
        self.spu_max_weight_factor = float(args.spu_max_weight_factor)
        self.spu_aggregation_warmup = int(args.spu_aggregation_warmup)
        self.spu_grad_clip = float(args.spu_grad_clip)
        self.spu_eps = float(args.spu_eps)
        self._spu_loss_ema = [None for _ in range(args.site_num)]
        self._spu_loss_variance = [0.0 for _ in range(args.site_num)]
        self._spu_aggregation_round = 0
        self.last_spu_stats = {}
        super().__init__(DataList, FedAvgModel, args)

    @staticmethod
    def _median(values):
        ordered = sorted(float(value) for value in values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return 0.5 * (ordered[middle - 1] + ordered[middle])

    def _dataset_sizes(self):
        return [len(loader.dataset) for loader in self.loader_list]

    def _effective_sample_size(self):
        sizes = self._dataset_sizes()
        return len(sizes) / sum(1.0 / max(size, 1) for size in sizes)

    def _update_loss_statistics(self, values):
        decay = self.spu_ema_decay
        for index, value in enumerate(values):
            value = float(value)
            previous = self._spu_loss_ema[index]
            if previous is None:
                self._spu_loss_ema[index] = value
                self._spu_loss_variance[index] = 0.0
                continue
            delta = value - previous
            self._spu_loss_ema[index] = decay * previous + (1.0 - decay) * value
            self._spu_loss_variance[index] = (
                decay * self._spu_loss_variance[index]
                + decay * (1.0 - decay) * delta * delta
            )

    def _fairness_weight(self, epoch):
        n_eff = self._effective_sample_size()
        sample_factor = n_eff / (n_eff + max(self.spu_lambda_kappa, self.spu_eps))
        if self.spu_lambda_warmup <= 0:
            warmup_factor = 1.0
        else:
            warmup_factor = 1.0 - math.exp(-(epoch + 1) / self.spu_lambda_warmup)
        return float(self.args.penalty_weight) * sample_factor * warmup_factor

    def _fairness_penalty_gradient(self, probe_losses, sample_counts, full_batch, epoch):
        if not full_batch:
            return probe_losses.new_zeros(()), torch.zeros_like(probe_losses)

        self._update_loss_statistics(probe_losses.detach().cpu().tolist())
        dataset_sizes = probe_losses.new_tensor(self._dataset_sizes())
        confidence = dataset_sizes / (dataset_sizes + max(self.spu_tau, self.spu_eps))

        center = (probe_losses * dataset_sizes).sum() / dataset_sizes.sum()
        shrunk = confidence * probe_losses + (1.0 - confidence) * center
        shrunk_mean = (shrunk * dataset_sizes).sum() / dataset_sizes.sum()
        variance_penalty = (
            confidence * (shrunk - shrunk_mean).pow(2)
        ).sum() / confidence.sum().clamp_min(self.spu_eps)

        uncertainty = probe_losses.new_tensor([
            self.spu_ucb_z
            * math.sqrt(max(variance, 0.0) / max(size, 1) + self.spu_eps)
            for variance, size in zip(self._spu_loss_variance, self._dataset_sizes())
        ])
        temperature = max(self.spu_temperature, self.spu_eps)
        gaps = shrunk + uncertainty - shrunk_mean
        smooth_worst = temperature * (
            torch.logsumexp(gaps / temperature, dim=0) - math.log(len(gaps))
        )
        extra_penalty = self._extra_fairness_penalty(
            probe_losses, shrunk, uncertainty, epoch
        )
        penalty = self._compose_fairness_penalty(
            variance_penalty, smooth_worst, extra_penalty
        )
        penalty_grad = torch.autograd.grad(penalty, probe_losses)[0].detach()
        self.last_spu_stats.update({
            'confidence': confidence.detach().cpu().tolist(),
            'shrunk_probe_loss': shrunk.detach().cpu().tolist(),
            'uncertainty': uncertainty.detach().cpu().tolist(),
            'lambda': self._fairness_weight(epoch),
        })
        return penalty.detach(), penalty_grad

    def _compose_fairness_penalty(
            self, variance_penalty, smooth_worst, extra_penalty):
        return variance_penalty + self.spu_rho * smooth_worst + extra_penalty

    def _extra_fairness_penalty(
            self, raw_risks, shrunk_risks, uncertainty, epoch):
        return shrunk_risks.new_zeros(())

    def _mgda_task_floor(self):
        n_eff = self._effective_sample_size()
        return self.spu_a_large + (
            self.spu_a_small - self.spu_a_large
        ) * math.exp(-n_eff / max(self.spu_a_kappa, self.spu_eps))

    @staticmethod
    def _dot(left, right):
        return sum(
            float((a * b).sum().detach().cpu())
            for a, b in zip(left, right)
            if a is not None and b is not None
        )

    def _fairness_optimizer_step(
            self, site_index, task_loss, fairness_loss, epoch,
            safety_loss=None):
        model = self.sub_model_list[site_index]
        optimizer = self.optimizer_list[site_index]
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer.zero_grad()

        task_grads = torch.autograd.grad(
            task_loss, parameters, retain_graph=True, allow_unused=True
        )
        fair_grads = torch.autograd.grad(
            fairness_loss, parameters, retain_graph=safety_loss is not None,
            allow_unused=True
        )
        task_norm_sq = self._dot(task_grads, task_grads)
        fair_norm_sq = self._dot(fair_grads, fair_grads)
        if task_norm_sq <= self.spu_eps or fair_norm_sq <= self.spu_eps:
            combined = task_grads
            coefficient = 1.0
        else:
            scale = math.sqrt(task_norm_sq / fair_norm_sq)
            scaled_fair = tuple(
                None if grad is None else grad * scale for grad in fair_grads
            )
            difference = tuple(
                None if task is None else task - (fair if fair is not None else 0.0)
                for task, fair in zip(task_grads, scaled_fair)
            )
            denominator = self._dot(difference, difference)
            numerator = self._dot(scaled_fair, scaled_fair) - self._dot(
                task_grads, scaled_fair
            )
            lower = min(max(self._mgda_task_floor(), 0.0), 1.0)
            coefficient = 1.0 if denominator <= self.spu_eps else numerator / denominator
            coefficient = min(1.0, max(lower, coefficient))
            coefficient = self._adjust_mgda_task_weight(
                coefficient, lower, epoch, site_index
            )
            candidate = tuple(
                None if task is None else (
                    coefficient * task
                    + (1.0 - coefficient) * (fair if fair is not None else 0.0)
                )
                for task, fair in zip(task_grads, scaled_fair)
            )
            common_task_descent = self._dot(candidate, task_grads) > 0.0
            common_fair_descent = self._dot(candidate, scaled_fair) > 0.0
            if common_task_descent and common_fair_descent:
                combined = candidate
            else:
                combined = task_grads
                coefficient = 1.0

        if safety_loss is not None:
            safety_grads = torch.autograd.grad(
                safety_loss, parameters, allow_unused=True
            )
            combined = tuple(
                None if task is None and safety is None else (
                    (task if task is not None else 0.0)
                    + (safety if safety is not None else 0.0)
                )
                for task, safety in zip(combined, safety_grads)
            )

        for parameter, gradient in zip(parameters, combined):
            parameter.grad = None if gradient is None else gradient.detach().clone()
        torch.nn.utils.clip_grad_norm_(parameters, self.spu_grad_clip)
        if all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in parameters
        ):
            optimizer.step()
        else:
            optimizer.zero_grad()
        self._record_mgda_task_weight(site_index, coefficient, epoch)

    def _record_mgda_task_weight(self, site_index, coefficient, epoch):
        self.last_spu_stats.setdefault(
            'mgda_task_weight', [0.0] * len(self.sub_model_list)
        )
        self.last_spu_stats['mgda_task_weight'][site_index] = coefficient

    def _adjust_mgda_task_weight(
            self, coefficient, lower, epoch, site_index):
        return coefficient

    @staticmethod
    def _normalize_with_caps(raw, caps, eps):
        weights = [value / max(sum(raw), eps) for value in raw]
        fixed = [False] * len(weights)
        for _ in weights:
            changed = False
            for index, (weight, cap) in enumerate(zip(weights, caps)):
                if not fixed[index] and weight > cap:
                    weights[index] = cap
                    fixed[index] = True
                    changed = True
            if not changed:
                break
            remaining = 1.0 - sum(
                weight for weight, is_fixed in zip(weights, fixed) if is_fixed
            )
            free_raw = sum(value for value, is_fixed in zip(raw, fixed) if not is_fixed)
            for index, is_fixed in enumerate(fixed):
                if not is_fixed:
                    weights[index] = remaining * raw[index] / max(free_raw, eps)
        normalizer = max(sum(weights), eps)
        return [weight / normalizer for weight in weights]

    def _aggregation_weights(self, dataset_size):
        fedavg = [size / max(sum(dataset_size), 1) for size in dataset_size]
        if any(value is None for value in self._spu_loss_ema):
            return fedavg

        center = self._median(self._spu_loss_ema)
        upper_risks = [
            loss + self.spu_ucb_z * math.sqrt(
                max(variance, 0.0) / max(size, 1) + self.spu_eps
            )
            for loss, variance, size in zip(
                self._spu_loss_ema, self._spu_loss_variance, dataset_size
            )
        ]
        scores = [
            max(-self.spu_score_clip, min(self.spu_score_clip, value - center))
            for value in upper_risks
        ]
        raw = [
            (size + self.spu_eps) ** self.spu_sample_power
            * math.exp(self.spu_aggregation_beta * score)
            for size, score in zip(dataset_size, scores)
        ]
        caps = [
            min(1.0, self.spu_max_weight_factor * weight) for weight in fedavg
        ]
        return self._normalize_with_caps(raw, caps, self.spu_eps)

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        self._spu_aggregation_round += 1
        if self._spu_aggregation_round <= self.spu_aggregation_warmup:
            weights = [size / dataset_total_size for size in dataset_size]
        else:
            weights = self._aggregation_weights(dataset_size)
        aggregated = {}
        dominant = max(range(len(weights)), key=weights.__getitem__)
        for key, global_value in global_para.items():
            if not torch.is_floating_point(global_value):
                aggregated[key] = self.sub_model_list[dominant].state_dict()[key].detach().clone()
                continue
            aggregated[key] = sum(
                weight * model.state_dict()[key]
                for weight, model in zip(weights, self.sub_model_list)
            )
        self.last_spu_stats.update({
            'aggregation_round': self._spu_aggregation_round,
            'aggregation_weights': weights,
        })
        print('[SPU-FlexFair] ' + str(self.last_spu_stats))
        return aggregated
