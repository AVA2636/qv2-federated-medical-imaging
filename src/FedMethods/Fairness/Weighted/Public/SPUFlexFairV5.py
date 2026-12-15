"""SPU-FlexFair v5 with direct EA and audited performance constraints."""

import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)


class SPUFlexFairV5TrainPublic(SPUFlexFairV2TrainPublic):
    """Optimize audited EA subject to overall and worst-site Dice floors."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv5_ea_target = float(args.spuv5_ea_target)
        self.spuv5_ea_hysteresis = float(args.spuv5_ea_hysteresis)
        self.spuv5_ea_warmup = int(args.spuv5_ea_warmup)
        self.spuv5_ea_weight = float(args.penalty_weight)
        self.spuv5_overall_fixed_floor = float(
            args.spuv5_overall_fixed_floor
        )
        self.spuv5_worst_fixed_floor = float(args.spuv5_worst_fixed_floor)
        self.spuv5_floor_tolerance = float(args.spuv5_floor_tolerance)
        self.spuv5_floor_warmup = int(args.spuv5_floor_warmup)
        self.spuv5_floor_window = int(args.spuv5_floor_window)
        self.spuv5_ea_dual_lr = float(args.spuv5_ea_dual_lr)
        self.spuv5_overall_dual_lr = float(args.spuv5_overall_dual_lr)
        self.spuv5_worst_dual_lr = float(args.spuv5_worst_dual_lr)
        self.spuv5_dual_max = float(args.spuv5_dual_max)
        self.spuv5_ea_rho = float(args.spuv5_ea_rho)
        self.spuv5_overall_rho = float(args.spuv5_overall_rho)
        self.spuv5_worst_rho = float(args.spuv5_worst_rho)
        self.spuv5_temperature = float(args.spuv5_temperature)
        self.spuv5_audit_ema_decay = float(args.spuv5_audit_ema_decay)
        self.spuv5_safety_max_ratio = float(args.spuv5_safety_max_ratio)
        self.spuv5_enable_rollback = bool(args.spuv5_enable_rollback)
        self.spuv5_rollback_steps = int(args.spuv5_rollback_steps)

        self._spuv5_ea_dual = 0.0
        self._spuv5_overall_dual = 0.0
        self._spuv5_worst_dual = 0.0
        self._spuv5_ea_ema = None
        self._spuv5_ea_lower_ema = None
        self._spuv5_ea_upper_ema = None
        self._spuv5_overall_lcb_ema = None
        self._spuv5_worst_lcb_ema = None
        self._spuv5_overall_history = []
        self._spuv5_worst_history = []
        self._spuv5_overall_floor = (
            self.spuv5_overall_fixed_floor
            if self.spuv5_overall_fixed_floor >= 0.0 else None
        )
        self._spuv5_worst_floor = (
            self.spuv5_worst_fixed_floor
            if self.spuv5_worst_fixed_floor >= 0.0 else None
        )
        self._spuv5_safety_gradient = None
        self._spuv5_ea_effective_weight = 0.0
        super().__init__(DataList, FedAvgModel, args)
        self.args.spuv5_variant = 'manual_ea_weight_performance_floors'
        self._spuv5_controller_path = (
            Path(self.args.savepath) / self.local_time / 'v5_controller.csv'
        )

    @staticmethod
    def _ema(previous, value, decay):
        return value if previous is None else (
            decay * previous + (1.0 - decay) * value
        )

    def _smooth_extreme(self, values, largest=True):
        if largest:
            # Match the exact audited EA and share gradients across tied maxima.
            return torch.amax(values, dim=0)
        # Match the exact audited worst site and share tied-minimum gradients.
        return torch.amin(values, dim=0)

    def _soft_ea_metrics(self, probe_losses):
        site_dice = 1.0 - probe_losses
        counts = site_dice.new_tensor(self._dataset_sizes())
        overall = (site_dice * counts).sum() / counts.sum().clamp_min(
            self.spu_eps
        )
        deviations = torch.sqrt(
            (site_dice - overall).pow(2) + self.spu_eps ** 2
        )
        ea = self._smooth_extreme(deviations, largest=True)
        worst = self._smooth_extreme(site_dice, largest=False)
        return site_dice, overall, ea, worst

    @staticmethod
    def _augmented_hinge(value, dual, rho):
        violation = torch.relu(value)
        penalty = dual * violation + 0.5 * rho * violation.pow(2)
        return penalty, violation

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        self._spuv5_safety_gradient = torch.zeros_like(probe_losses)
        self._spuv5_ea_effective_weight = 0.0
        if not full_batch:
            return probe_losses.new_zeros(()), torch.zeros_like(probe_losses)

        self._update_loss_statistics(probe_losses.detach().cpu().tolist())
        site_dice, overall, ea, worst = self._soft_ea_metrics(probe_losses)
        # With self-calibrated floors, task-only warm-up must finish before EA
        # can change the baseline that those floors are meant to preserve.
        ea_active = (
            self._floors_active()
            and self._spuv2_audit_count >= max(1, self.spuv5_ea_warmup)
        )
        if ea_active:
            ea_constraint_limit = (
                self.spuv5_ea_target + self.spuv5_ea_hysteresis
            )
            ea_penalty, ea_violation = self._augmented_hinge(
                ea - ea_constraint_limit,
                0.0,
                self.spuv5_ea_rho,
            )
            ea_gradient = torch.autograd.grad(
                ea_penalty, probe_losses, retain_graph=True
            )[0].detach()
            violation_value = float(ea_violation.detach().cpu())
            if violation_value > 0.0:
                self._spuv5_ea_effective_weight = self.spuv5_ea_weight
        else:
            ea_constraint_limit = (
                self.spuv5_ea_target + self.spuv5_ea_hysteresis
            )
            ea_penalty = probe_losses.new_zeros(())
            ea_violation = probe_losses.new_zeros(())
            ea_gradient = torch.zeros_like(probe_losses)

        overall_active = self._spuv5_overall_floor is not None
        worst_active = self._spuv5_worst_floor is not None
        safety_penalty = probe_losses.new_zeros(())
        overall_violation = probe_losses.new_zeros(())
        worst_violation = probe_losses.new_zeros(())
        if overall_active:
            term, overall_violation = self._augmented_hinge(
                overall.new_tensor(
                    self._spuv5_overall_floor - self.spuv5_floor_tolerance
                ) - overall,
                self._spuv5_overall_dual,
                self.spuv5_overall_rho,
            )
            safety_penalty = safety_penalty + term
        if worst_active:
            term, worst_violation = self._augmented_hinge(
                worst.new_tensor(
                    self._spuv5_worst_floor - self.spuv5_floor_tolerance
                ) - worst,
                self._spuv5_worst_dual,
                self.spuv5_worst_rho,
            )
            safety_penalty = safety_penalty + term
        if overall_active or worst_active:
            self._spuv5_safety_gradient = torch.autograd.grad(
                safety_penalty, probe_losses
            )[0].detach()

        self.last_spu_stats.update({
            'v5_site_soft_dice': site_dice.detach().cpu().tolist(),
            'v5_overall_soft_dice': float(overall.detach().cpu()),
            'v5_soft_ea': float(ea.detach().cpu()),
            'v5_soft_worst_dice': float(worst.detach().cpu()),
            'v5_ea_violation': float(ea_violation.detach().cpu()),
            'v5_ea_constraint_limit': ea_constraint_limit,
            'v5_overall_violation': float(
                overall_violation.detach().cpu()
            ),
            'v5_worst_violation': float(worst_violation.detach().cpu()),
            'v5_ea_dual': self._spuv5_ea_dual,
            'v5_ea_weight': self.spuv5_ea_weight,
            'v5_ea_effective_weight': self._spuv5_ea_effective_weight,
            'v5_overall_dual': self._spuv5_overall_dual,
            'v5_worst_dual': self._spuv5_worst_dual,
        })
        return (ea_penalty + safety_penalty).detach(), ea_gradient

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        # The v5 dual controller already determines the EA gradient strength.
        return total_gradient

    def _safety_gradient_coefficient(self, site_index):
        if self._spuv5_safety_gradient is None:
            return 0.0
        return self._spuv5_safety_gradient[site_index]

    @staticmethod
    def _tuple_scale(values, scale):
        return tuple(None if value is None else value * scale for value in values)

    @staticmethod
    def _tuple_add(left, right):
        return tuple(
            None if a is None and b is None else (
                (a if a is not None else 0.0)
                + (b if b is not None else 0.0)
            )
            for a, b in zip(left, right)
        )

    def _project_nonconflicting(self, direction, references):
        projected = direction
        for reference in references:
            norm = self._dot(reference, reference)
            inner = self._dot(projected, reference)
            if norm > self.spu_eps and inner < 0.0:
                projected = self._tuple_add(
                    projected,
                    self._tuple_scale(reference, -inner / norm),
                )
        return projected

    def _ea_mgda_task_weight(self, coefficient, lower):
        effective_weight = max(0.0, self._spuv5_ea_effective_weight)
        activation = effective_weight / (1.0 + effective_weight)
        adjusted = 1.0 - activation * (1.0 - coefficient)
        return min(1.0, max(lower, adjusted)), activation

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
            fairness_loss, parameters, retain_graph=safety_loss is not None,
            allow_unused=True
        )
        task_norm = self._dot(task_grads, task_grads)
        fair_norm = self._dot(fair_grads, fair_grads)
        protected = task_grads
        safety_applied = False
        safety_active = False
        safety_grads = tuple(None for _ in parameters)
        if safety_loss is not None:
            safety_grads = torch.autograd.grad(
                safety_loss, parameters, allow_unused=True
            )
            safety_norm = self._dot(safety_grads, safety_grads)
            safety_active = safety_norm > self.spu_eps
            if safety_active and task_norm <= self.spu_eps:
                protected = safety_grads
                safety_applied = True
            elif safety_active:
                max_norm = self.spuv5_safety_max_ratio * math.sqrt(
                    task_norm
                )
                safety_scale = min(
                    1.0, max_norm / math.sqrt(safety_norm)
                )
                scaled_safety = self._tuple_scale(
                    safety_grads, safety_scale
                )
                projected_safety = self._project_nonconflicting(
                    scaled_safety, [task_grads]
                )
                candidate = self._tuple_add(task_grads, projected_safety)
                if (
                    self._dot(candidate, task_grads) > 0.0
                    and self._dot(candidate, safety_grads) > 0.0
                ):
                    protected = candidate
                    safety_applied = True

        # EA is subordinate to both task performance and Dice safety. It is
        # accepted only when the final direction preserves both constraints.
        coefficient = 1.0
        ea_activation = 0.0
        protected_norm = self._dot(protected, protected)
        if protected_norm <= self.spu_eps or fair_norm <= self.spu_eps:
            combined = protected
        else:
            fair_scale = math.sqrt(protected_norm / fair_norm)
            scaled_fair = self._tuple_scale(fair_grads, fair_scale)
            difference = self._tuple_add(
                protected, self._tuple_scale(scaled_fair, -1.0)
            )
            denominator = self._dot(difference, difference)
            numerator = self._dot(scaled_fair, scaled_fair) - self._dot(
                protected, scaled_fair
            )
            lower = min(max(self._mgda_task_floor(), 0.0), 1.0)
            coefficient = (
                1.0 if denominator <= self.spu_eps
                else min(1.0, max(lower, numerator / denominator))
            )
            coefficient, ea_activation = self._ea_mgda_task_weight(
                coefficient, lower
            )
            candidate = self._tuple_add(
                self._tuple_scale(protected, coefficient),
                self._tuple_scale(scaled_fair, 1.0 - coefficient),
            )
            safety_ok = (
                not safety_active
                or self._dot(candidate, safety_grads) >= -self.spu_eps
            )
            if (
                self._dot(candidate, task_grads) > 0.0
                and safety_ok
                and self._dot(candidate, scaled_fair) > 0.0
            ):
                combined = candidate
            else:
                combined = protected
                coefficient = 1.0
                ea_activation = 0.0

        for parameter, gradient in zip(parameters, combined):
            parameter.grad = (
                None if gradient is None else gradient.detach().clone()
            )
        torch.nn.utils.clip_grad_norm_(parameters, self.spu_grad_clip)
        finite = all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in parameters
        )
        if finite:
            optimizer.step()
        else:
            optimizer.zero_grad()
        self._record_mgda_task_weight(site_index, coefficient, epoch)
        self.last_spu_stats.setdefault(
            'v5_safety_projection_applied',
            [False] * len(self.sub_model_list),
        )[site_index] = safety_applied
        self.last_spu_stats.setdefault(
            'v5_ea_mgda_activation',
            [0.0] * len(self.sub_model_list),
        )[site_index] = ea_activation

    @staticmethod
    def _audited_ea(site_means, site_counts):
        counts = np.asarray(site_counts, dtype=np.float64)
        means = np.asarray(site_means, dtype=np.float64)
        if means.size < 2 or means.size != counts.size:
            raise ValueError('v5 EA audit requires aligned site values')
        if not np.isfinite(means).all() or np.any(counts <= 0):
            raise ValueError('v5 EA audit received invalid values')
        overall = float(np.dot(means, counts) / counts.sum())
        return overall, float(np.max(np.abs(means - overall)))

    def _bootstrap_audit_intervals(self, site_scores):
        arrays = [np.asarray(values, dtype=np.float64) for values in site_scores]
        if any(values.size == 0 for values in arrays):
            raise ValueError('v5 bootstrap received an empty site')
        counts = np.asarray([values.size for values in arrays], dtype=np.float64)
        generator = np.random.default_rng(self.spuv2_audit_seed + 5000011)
        bootstrap_means = []
        for values in arrays:
            indices = generator.integers(
                0, values.size,
                size=(self.spuv2_audit_bootstrap_samples, values.size),
            )
            bootstrap_means.append(values[indices].mean(axis=1))
        stacked = np.stack(bootstrap_means, axis=1)
        pooled = (stacked * counts).sum(axis=1) / counts.sum()
        bootstrap_worst = np.min(stacked, axis=1)
        # EA is a maximum statistic. The active site can change between
        # bootstrap samples, so recompute the maximum for every replicate.
        bootstrap_ea = np.max(
            np.abs(stacked - pooled[:, np.newaxis]), axis=1
        )
        alpha = 1.0 - self.spuv2_audit_confidence
        lower_quantile = lambda values: max(
            0.0, float(np.quantile(values, alpha))
        )
        upper_quantile = lambda values: min(
            1.0, float(np.quantile(values, 1.0 - alpha))
        )
        return {
            'overall_lcb': lower_quantile(pooled),
            'overall_ucb': upper_quantile(pooled),
            'worst_lcb': lower_quantile(bootstrap_worst),
            'worst_ucb': upper_quantile(bootstrap_worst),
            'ea_lower': lower_quantile(bootstrap_ea),
            'ea_upper': upper_quantile(bootstrap_ea),
        }

    def _bootstrap_ea_interval(self, site_scores):
        intervals = self._bootstrap_audit_intervals(site_scores)
        return intervals['ea_lower'], intervals['ea_upper']

    def _audit_summary(self, site_stats):
        means = [item['mean'] for item in site_stats]
        counts = [item['count'] for item in site_stats]
        overall, ea = self._audited_ea(means, counts)
        intervals = self._bootstrap_audit_intervals([
            item['scores'] for item in site_stats
        ])
        return {
            'site_dice': means,
            'site_lcb': [item['lcb'] for item in site_stats],
            'site_ucb': [item['ucb'] for item in site_stats],
            'site_counts': counts,
            'overall_dice': overall,
            'overall_lcb': intervals['overall_lcb'],
            'overall_ucb': intervals['overall_ucb'],
            'worst_dice': min(means),
            'worst_lcb': intervals['worst_lcb'],
            'worst_ucb': intervals['worst_ucb'],
            'ea': ea,
            'ea_lower': intervals['ea_lower'],
            'ea_upper': intervals['ea_upper'],
        }

    def _floors_active(self):
        return (
            self._spuv5_overall_floor is not None
            and self._spuv5_worst_floor is not None
        )

    def _audit_is_safe(self, summary):
        if not self._floors_active():
            return True
        return (
            summary['overall_lcb']
            >= self._spuv5_overall_floor - self.spuv5_floor_tolerance
            and summary['worst_lcb']
            >= self._spuv5_worst_floor - self.spuv5_floor_tolerance
        )

    def _safety_gaps(self, summary):
        if not self._floors_active():
            return 0.0, 0.0
        overall_gap = max(
            0.0,
            self._spuv5_overall_floor - self.spuv5_floor_tolerance
            - summary['overall_lcb'],
        )
        worst_gap = max(
            0.0,
            self._spuv5_worst_floor - self.spuv5_floor_tolerance
            - summary['worst_lcb'],
        )
        return overall_gap, worst_gap

    def _recovery_dominates(self, candidate, reference):
        candidate_gaps = self._safety_gaps(candidate)
        reference_gaps = self._safety_gaps(reference)
        tolerance = max(self.spu_eps, 1e-12)
        no_constraint_worsens = all(
            new <= old + tolerance
            for new, old in zip(candidate_gaps, reference_gaps)
        )
        one_constraint_improves = any(
            new < old - tolerance
            for new, old in zip(candidate_gaps, reference_gaps)
        )
        return no_constraint_worsens and one_constraint_improves

    @staticmethod
    def _clone_state(state):
        return {key: value.detach().clone() for key, value in state.items()}

    @staticmethod
    def _interpolate_state(old_state, new_state, alpha):
        interpolated = {}
        for key, old_value in old_state.items():
            new_value = new_state[key]
            if torch.is_floating_point(old_value):
                interpolated[key] = old_value + alpha * (
                    new_value - old_value
                )
            else:
                interpolated[key] = (
                    new_value.detach().clone() if alpha >= 1.0
                    else old_value.detach().clone()
                )
        return interpolated

    def _update_dual(self, previous, residual, learning_rate):
        return min(
            self.spuv5_dual_max,
            max(0.0, previous + learning_rate * residual),
        )

    def _update_v5_controller(
            self, audit_round, site_stats, rollback_alpha,
            safety_site_stats=None):
        self._spuv2_last_audit_site_stats = site_stats
        self._spuv2_audit_count += 1
        floors_were_active = self._floors_active()
        summary = self._audit_summary(site_stats)
        safety_summary = (
            summary if safety_site_stats is None
            else self._audit_summary(safety_site_stats)
        )
        decay = self.spuv5_audit_ema_decay
        self._spuv5_ea_ema = self._ema(
            self._spuv5_ea_ema, summary['ea'], decay
        )
        self._spuv5_ea_lower_ema = self._ema(
            self._spuv5_ea_lower_ema, summary['ea_lower'], decay
        )
        self._spuv5_ea_upper_ema = self._ema(
            self._spuv5_ea_upper_ema, summary['ea_upper'], decay
        )
        self._spuv5_overall_lcb_ema = self._ema(
            self._spuv5_overall_lcb_ema,
            safety_summary['overall_lcb'], decay,
        )
        self._spuv5_worst_lcb_ema = self._ema(
            self._spuv5_worst_lcb_ema,
            safety_summary['worst_lcb'], decay,
        )

        self._spuv5_overall_history.append(summary['overall_lcb'])
        self._spuv5_worst_history.append(summary['worst_lcb'])
        if self._spuv2_audit_count >= max(1, self.spuv5_floor_warmup):
            window = max(1, self.spuv5_floor_window)
            if self._spuv5_overall_floor is None:
                self._spuv5_overall_floor = float(statistics.median(
                    self._spuv5_overall_history[-window:]
                ))
            if self._spuv5_worst_floor is None:
                self._spuv5_worst_floor = float(statistics.median(
                    self._spuv5_worst_history[-window:]
                ))
        floors_just_activated = (
            not floors_were_active and self._floors_active()
        )
        if floors_just_activated:
            # Start control from the model that froze the self-baseline rather
            # than from stale, lower-performing warm-up audits.
            self._spuv5_ea_ema = summary['ea']
            self._spuv5_ea_lower_ema = summary['ea_lower']
            self._spuv5_ea_upper_ema = summary['ea_upper']
            self._spuv5_overall_lcb_ema = safety_summary['overall_lcb']
            self._spuv5_worst_lcb_ema = safety_summary['worst_lcb']

        lower_target = max(
            0.0, self.spuv5_ea_target - self.spuv5_ea_hysteresis
        )
        upper_target = self.spuv5_ea_target + self.spuv5_ea_hysteresis
        if (
            not self._floors_active()
            or floors_just_activated
            or self._spuv2_audit_count < max(1, self.spuv5_ea_warmup)
        ):
            ea_residual = 0.0
            ea_signal = (
                'floor_calibration' if floors_just_activated else 'warmup'
            )
        elif self._spuv5_ea_lower_ema > upper_target:
            ea_residual = self._spuv5_ea_lower_ema - upper_target
            ea_signal = 'confidence_violation'
        elif self._spuv5_ea_upper_ema < lower_target:
            ea_residual = self._spuv5_ea_upper_ema - lower_target
            ea_signal = 'confidence_satisfied'
        elif self._spuv5_ea_ema > upper_target:
            ea_residual = self._spuv5_ea_ema - upper_target
            ea_signal = 'point_violation'
        else:
            ea_residual = 0.0
            ea_signal = 'inside_band'
        # EA strength is manually selected through --penalty_weight. The
        # audited residual remains diagnostic and never changes that weight.
        self._spuv5_ea_dual = 0.0

        if self._floors_active() and not floors_just_activated:
            overall_control_lcb = min(
                self._spuv5_overall_lcb_ema,
                safety_summary['overall_lcb'],
            )
            worst_control_lcb = min(
                self._spuv5_worst_lcb_ema,
                safety_summary['worst_lcb'],
            )
            overall_residual = (
                self._spuv5_overall_floor - self.spuv5_floor_tolerance
                - overall_control_lcb
            )
            worst_residual = (
                self._spuv5_worst_floor - self.spuv5_floor_tolerance
                - worst_control_lcb
            )
        else:
            overall_control_lcb = self._spuv5_overall_lcb_ema
            worst_control_lcb = self._spuv5_worst_lcb_ema
            overall_residual = 0.0
            worst_residual = 0.0
        self._spuv5_overall_dual = self._update_dual(
            self._spuv5_overall_dual, overall_residual,
            self.spuv5_overall_dual_lr,
        )
        self._spuv5_worst_dual = self._update_dual(
            self._spuv5_worst_dual, worst_residual,
            self.spuv5_worst_dual_lr,
        )

        record = {
            'audit_round': audit_round,
            'site_soft_dice': json.dumps(summary['site_dice']),
            'site_dice_lcb': json.dumps(summary['site_lcb']),
            'site_counts': json.dumps(summary['site_counts']),
            'overall_dice': summary['overall_dice'],
            'overall_lcb': summary['overall_lcb'],
            'worst_dice': summary['worst_dice'],
            'worst_lcb': summary['worst_lcb'],
            'ea': summary['ea'],
            'ea_lower': summary['ea_lower'],
            'ea_upper': summary['ea_upper'],
            'ea_ema': self._spuv5_ea_ema,
            'ea_signal': ea_signal,
            'ea_residual': ea_residual,
            'overall_floor': self._spuv5_overall_floor,
            'overall_residual': overall_residual,
            'worst_floor': self._spuv5_worst_floor,
            'worst_residual': worst_residual,
            'ea_dual': self._spuv5_ea_dual,
            'ea_weight': self.spuv5_ea_weight,
            'overall_dual': self._spuv5_overall_dual,
            'worst_dual': self._spuv5_worst_dual,
            'rollback_alpha': rollback_alpha,
            'candidate_site_dice': json.dumps(safety_summary['site_dice']),
            'candidate_overall_dice': safety_summary['overall_dice'],
            'candidate_overall_lcb': safety_summary['overall_lcb'],
            'candidate_worst_dice': safety_summary['worst_dice'],
            'candidate_worst_lcb': safety_summary['worst_lcb'],
            'candidate_ea': safety_summary['ea'],
            'overall_control_lcb': overall_control_lcb,
            'worst_control_lcb': worst_control_lcb,
            'floors_just_activated': floors_just_activated,
        }
        self.last_spu_stats.update({
            'v5_audit_round': audit_round,
            'v5_global_site_dice': summary['site_dice'],
            'v5_global_overall_dice': summary['overall_dice'],
            'v5_global_worst_dice': summary['worst_dice'],
            'v5_global_ea': summary['ea'],
            'v5_ea_dual': self._spuv5_ea_dual,
            'v5_ea_weight': self.spuv5_ea_weight,
            'v5_overall_dual': self._spuv5_overall_dual,
            'v5_worst_dual': self._spuv5_worst_dual,
            'v5_overall_floor': self._spuv5_overall_floor,
            'v5_worst_floor': self._spuv5_worst_floor,
            'v5_rollback_alpha': rollback_alpha,
            'v5_candidate_overall_dice': safety_summary['overall_dice'],
            'v5_candidate_worst_dice': safety_summary['worst_dice'],
            'v5_candidate_ea': safety_summary['ea'],
        })
        self._write_v5_record(record)
        print('[SPU-FlexFair-v5] ' + str(record))
        return summary

    def _write_v5_record(self, record):
        path = self._spuv5_controller_path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.is_file()
        with path.open('a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _after_global_sync(self, audit_round):
        site_stats = self._audit_global_soft_dice()
        return self._update_v5_controller(
            audit_round, site_stats, rollback_alpha=1.0
        )

    def _scale_optimizer_momentum(self, alpha):
        for optimizer in self.optimizer_list:
            for state in optimizer.state.values():
                momentum = state.get('momentum_buffer')
                if momentum is not None:
                    momentum.mul_(alpha)

    def _rollback_alphas(self):
        return [
            1.0 - step / self.spuv5_rollback_steps
            for step in range(1, self.spuv5_rollback_steps)
        ]

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        old_state = self._clone_state(self.global_model.state_dict())
        candidate = self._clone_state(self._aggregate_global(
            self.global_model.state_dict(), dataset_size, dataset_total_size
        ))
        accepted = candidate
        rollback_alpha = 1.0
        self.global_model.load_state_dict(candidate)
        site_stats = self._audit_global_soft_dice()
        candidate_site_stats = site_stats
        summary = self._audit_summary(site_stats)

        if (
            self.spuv5_enable_rollback
            and self._floors_active()
            and not self._audit_is_safe(summary)
        ):
            self.global_model.load_state_dict(old_state)
            old_stats = self._audit_global_soft_dice()
            old_summary = self._audit_summary(old_stats)
            old_is_safe = self._audit_is_safe(old_summary)
            accepted = old_state
            rollback_alpha = 0.0
            site_stats = old_stats

            if old_is_safe:
                # Neural-network metrics need not be monotonic along a
                # parameter interpolation, so audit a descending finite grid.
                for alpha in self._rollback_alphas():
                    trial = self._interpolate_state(old_state, candidate, alpha)
                    self.global_model.load_state_dict(trial)
                    trial_stats = self._audit_global_soft_dice()
                    trial_summary = self._audit_summary(trial_stats)
                    if self._audit_is_safe(trial_summary):
                        accepted = trial
                        rollback_alpha = alpha
                        site_stats = trial_stats
                        break
            else:
                recovery_candidates = [(1.0, candidate, site_stats, summary)]
                for alpha in self._rollback_alphas():
                    trial = self._interpolate_state(old_state, candidate, alpha)
                    self.global_model.load_state_dict(trial)
                    trial_stats = self._audit_global_soft_dice()
                    recovery_candidates.append((
                        alpha, trial, trial_stats,
                        self._audit_summary(trial_stats),
                    ))
                for alpha, trial, trial_stats, trial_summary in recovery_candidates:
                    if self._audit_is_safe(trial_summary) or (
                        self._recovery_dominates(trial_summary, old_summary)
                    ):
                        accepted = trial
                        rollback_alpha = alpha
                        site_stats = trial_stats
                        break

        self.global_model.load_state_dict(accepted)
        for model in self.sub_model_list:
            model.load_state_dict(accepted)
        if rollback_alpha < 1.0:
            self._scale_optimizer_momentum(rollback_alpha)
        self._update_v5_controller(
            audit_round, site_stats, rollback_alpha,
            safety_site_stats=candidate_site_stats,
        )
        return accepted
