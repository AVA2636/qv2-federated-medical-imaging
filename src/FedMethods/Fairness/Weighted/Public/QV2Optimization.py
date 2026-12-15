"""QV2Optimization: fairness-first qV2 fairness controller for full or stratified fundus data."""

import math

import torch

from FedMethods.Fairness.Weighted.Public.QV2TrainingEngine import (
    QV2TrainingEngine,
)


class QV2Optimization(QV2TrainingEngine):
    """Use one-sided qV2 fairness controller gradients with worst-site-aware aggregation."""

    def __init__(self, DataList, SegmentationModel, args):
        self.qv2_opt_ea_target = float(args.qv2_opt_ea_target)
        self.qv2_opt_ea_hysteresis = float(args.qv2_opt_ea_hysteresis)
        self.qv2_opt_warmup = int(args.qv2_opt_warmup)
        self.qv2_opt_worst_weight = float(args.qv2_opt_worst_weight)
        self.qv2_opt_temperature = float(args.qv2_opt_temperature)
        self.qv2_opt_secondary_task_ratio = float(
            args.qv2_opt_secondary_task_ratio
        )
        self.qv2_opt_aggregation_beta = float(args.qv2_opt_aggregation_beta)
        self.qv2_opt_aggregation_temperature = float(
            args.qv2_opt_aggregation_temperature
        )
        self.qv2_opt_max_client_weight = float(args.qv2_opt_max_client_weight)
        self.qv2_opt_aggregation_warmup = int(args.qv2_opt_aggregation_warmup)
        self.qv2_opt_ema_decay = float(args.qv2_opt_ema_decay)
        self.qv2_opt_grad_clip = float(args.qv2_opt_grad_clip)
        self.qv2_opt_eps = float(args.qv2_opt_eps)
        self._qv2_opt_fairness_active = False
        self._qv2_opt_risk_ema = [None] * int(args.site_num)
        self._qv2_opt_aggregation_round = 0
        self.last_qv2_opt_stats = {}
        super().__init__(DataList, SegmentationModel, args)
        self.args.qv2_opt_variant = (
            'qv2_controller_variance_worst_site_lexicographic_risk_reweighting'
        )
        self.args.qv2_opt_final_sync = True

    def _requires_final_sync(self):
        """Evaluate the global model after all requested local epochs."""
        return True

    def _fairness_risk(self, loss_ce, loss_dice):
        # qV2 fairness controller explicitly uses Dice loss for segmentation fairness.
        return loss_dice

    def _fairness_weight(self, epoch):
        return float(self.args.penalty_weight)

    def _update_risk_ema(self, risks):
        decay = self.qv2_opt_ema_decay
        for index, value in enumerate(risks):
            value = float(value)
            previous = self._qv2_opt_risk_ema[index]
            self._qv2_opt_risk_ema[index] = (
                value if previous is None
                else decay * previous + (1.0 - decay) * value
            )

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        if not full_batch:
            return probe_losses.new_zeros(()), torch.zeros_like(probe_losses)

        weights = sample_counts / sample_counts.sum().clamp_min(self.qv2_opt_eps)
        mean_risk = (weights * probe_losses).sum()
        deviations = probe_losses - mean_risk

        # Equation (9) of qV2 fairness controller remains the main objective.
        variance_penalty = deviations.pow(2).sum()
        temperature = max(self.qv2_opt_temperature, self.qv2_opt_eps)
        smooth_worst = temperature * torch.logsumexp(
            deviations / temperature, dim=0
        )
        penalty = variance_penalty + self.qv2_opt_worst_weight * smooth_worst
        raw_gradient = torch.autograd.grad(penalty, probe_losses)[0].detach()

        # AFL-inspired weak-site priority: improve high-risk sites without
        # deliberately increasing risk at already strong sites.
        fairness_gradient = raw_gradient.clamp_min(0.0)
        point_gap = float(deviations.detach().abs().max().cpu())
        upper = self.qv2_opt_ea_target + self.qv2_opt_ea_hysteresis
        lower = max(0.0, self.qv2_opt_ea_target - self.qv2_opt_ea_hysteresis)
        if epoch < self.qv2_opt_warmup:
            self._qv2_opt_fairness_active = False
        elif self._qv2_opt_fairness_active:
            self._qv2_opt_fairness_active = point_gap > lower
        else:
            self._qv2_opt_fairness_active = point_gap > upper
        if not self._qv2_opt_fairness_active:
            fairness_gradient = torch.zeros_like(fairness_gradient)

        self._update_risk_ema(probe_losses.detach().cpu().tolist())
        weakest = int(torch.argmax(probe_losses.detach()).cpu())
        self.last_qv2_opt_stats.update({
            'fairness_active': self._qv2_opt_fairness_active,
            'site_dice_risks': probe_losses.detach().cpu().tolist(),
            'weighted_mean_risk': float(mean_risk.detach().cpu()),
            'risk_gap': point_gap,
            'risk_gap_target': self.qv2_opt_ea_target,
            'weakest_site': weakest,
            'qv2_controller_variance': float(variance_penalty.detach().cpu()),
            'smooth_worst_risk': float(smooth_worst.detach().cpu()),
            'one_sided_coefficients': fairness_gradient.cpu().tolist(),
            'audit_scope': 'client_training_batches_no_test_feedback',
        })
        return penalty.detach(), fairness_gradient

    @staticmethod
    def _dot(left, right):
        return sum(
            float((a * b).sum().detach().cpu())
            for a, b in zip(left, right)
            if a is not None and b is not None
        )

    @staticmethod
    def _scale(values, factor):
        return tuple(
            None if value is None else factor * value for value in values
        )

    @staticmethod
    def _add(left, right, right_factor=1.0):
        return tuple(
            None if a is None and b is None else (
                (a if a is not None else 0.0)
                + right_factor * (b if b is not None else 0.0)
            )
            for a, b in zip(left, right)
        )

    def _fairness_optimizer_step(
            self, site_index, task_loss, fairness_loss, epoch,
            safety_loss=None):
        model = self.sub_model_list[site_index]
        optimizer = self.optimizer_list[site_index]
        parameters = [
            parameter for parameter in model.parameters()
            if parameter.requires_grad
        ]
        optimizer.zero_grad()
        task_grads = torch.autograd.grad(
            task_loss, parameters, retain_graph=True, allow_unused=True
        )
        fair_grads = torch.autograd.grad(
            fairness_loss, parameters, allow_unused=True
        )
        task_norm = self._dot(task_grads, task_grads)
        fair_norm = self._dot(fair_grads, fair_grads)
        projected = False

        if (
                not self._qv2_opt_fairness_active
                or fair_norm <= self.qv2_opt_eps):
            combined = task_grads
            fairness_ratio = 0.0
        elif task_norm <= self.qv2_opt_eps:
            combined = fair_grads
            fairness_ratio = 1.0
        else:
            primary = self._scale(
                fair_grads, math.sqrt(task_norm / fair_norm)
            )
            primary_norm = self._dot(primary, primary)
            inner = self._dot(task_grads, primary)
            secondary = task_grads
            if inner < 0.0 and primary_norm > self.qv2_opt_eps:
                secondary = self._add(
                    task_grads, primary, -inner / primary_norm
                )
                projected = True
            combined = self._add(
                primary, secondary, self.qv2_opt_secondary_task_ratio
            )
            fairness_ratio = 1.0

        for parameter, gradient in zip(parameters, combined):
            parameter.grad = (
                None if gradient is None else gradient.detach().clone()
            )
        torch.nn.utils.clip_grad_norm_(parameters, self.qv2_opt_grad_clip)
        finite = all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in parameters
        )
        if finite:
            optimizer.step()
        else:
            optimizer.zero_grad()
        self.last_qv2_opt_stats.setdefault(
            'task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_qv2_opt_stats.setdefault(
            'fairness_primary_ratio', [0.0] * len(self.sub_model_list)
        )[site_index] = fairness_ratio

    @staticmethod
    def _normalize_capped(raw, cap, eps):
        weights = [value / max(sum(raw), eps) for value in raw]
        capped = [False] * len(weights)
        for _ in weights:
            changed = False
            for index, weight in enumerate(weights):
                if not capped[index] and weight > cap:
                    weights[index] = cap
                    capped[index] = True
                    changed = True
            if not changed:
                break
            remaining = 1.0 - sum(
                value for value, fixed in zip(weights, capped) if fixed
            )
            free_total = sum(
                value for value, fixed in zip(raw, capped) if not fixed
            )
            for index, fixed in enumerate(capped):
                if not fixed:
                    weights[index] = (
                        remaining * raw[index] / max(free_total, eps)
                    )
        total = max(sum(weights), eps)
        return [weight / total for weight in weights]

    def _aggregation_weights(self, dataset_size):
        base_weights = [size / sum(dataset_size) for size in dataset_size]
        if any(value is None for value in self._qv2_opt_risk_ema):
            return base_weights
        center = sum(
            weight * risk for weight, risk in zip(
                base_weights, self._qv2_opt_risk_ema
            )
        )
        temperature = max(
            self.qv2_opt_aggregation_temperature, self.qv2_opt_eps
        )
        scores = [
            min(2.0, max(0.0, (risk - center) / temperature))
            for risk in self._qv2_opt_risk_ema
        ]
        raw = [
            weight * math.exp(self.qv2_opt_aggregation_beta * score)
            for weight, score in zip(base_weights, scores)
        ]
        return self._normalize_capped(
            raw, self.qv2_opt_max_client_weight, self.qv2_opt_eps
        )

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        self._qv2_opt_aggregation_round += 1
        if self._qv2_opt_aggregation_round <= self.qv2_opt_aggregation_warmup:
            weights = [size / dataset_total_size for size in dataset_size]
        else:
            weights = self._aggregation_weights(dataset_size)
        dominant = max(range(len(weights)), key=weights.__getitem__)
        aggregated = {}
        for key, global_value in global_para.items():
            if not torch.is_floating_point(global_value):
                aggregated[key] = (
                    self.sub_model_list[dominant].state_dict()[key]
                    .detach().clone()
                )
            else:
                aggregated[key] = sum(
                    weight * model.state_dict()[key]
                    for weight, model in zip(weights, self.sub_model_list)
                )
        self.last_qv2_opt_stats.update({
            'aggregation_round': self._qv2_opt_aggregation_round,
            'aggregation_weights': weights,
        })
        print('[QV2Optimization] ' + str(self.last_qv2_opt_stats))
        return aggregated

