"""SPU-FlexFair v6 with fairness-first, ratio-agnostic optimization."""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV5 import (
    SPUFlexFairV5TrainPublic,
)


class SPUFlexFairV6TrainPublic(SPUFlexFairV5TrainPublic):
    """Prioritize client Dice parity, then improve worst and overall Dice."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv6_ea_target = float(args.spuv6_ea_target)
        self.spuv6_weight_mode = str(args.spuv6_weight_mode)
        self.spuv6_ea_tolerance = float(args.spuv6_ea_tolerance)
        self.spuv6_warmup = int(args.spuv6_warmup)
        self.spuv6_initial_weight = float(args.spuv6_initial_weight)
        self.spuv6_dual_lr = float(args.spuv6_dual_lr)
        self.spuv6_min_weight = float(args.spuv6_min_weight)
        self.spuv6_max_weight = float(args.spuv6_max_weight)
        self.spuv6_rho = float(args.spuv6_rho)
        self.spuv6_task_ratio = float(args.spuv6_task_ratio)
        self.spuv6_aggregation_beta = float(args.spuv6_aggregation_beta)
        self.spuv6_max_client_weight = float(args.spuv6_max_client_weight)
        self.spuv6_rollback_steps = int(args.spuv6_rollback_steps)

        self._spuv6_fairness_weight = (
            float(args.penalty_weight)
            if self.spuv6_weight_mode == 'manual'
            else self.spuv6_initial_weight
        )
        self._spuv6_ea_upper_ema = None
        self._spuv6_fairness_gradient = None
        self._spuv6_site_dice_ema = [None] * int(args.site_num)
        self._spuv6_round_fairness_active = False
        self._spuv6_active_clients = [False] * int(args.site_num)
        super().__init__(DataList, FedAvgModel, args)
        self.args.spuv6_variant = 'fairness_first_ratio_agnostic'
        self._spuv6_controller_path = (
            Path(self.args.savepath) / self.local_time / 'v6_controller.csv'
        )

    def _soft_ea_metrics(self, probe_losses):
        site_dice = 1.0 - probe_losses
        overall = site_dice.mean()
        deviations = torch.sqrt(
            (site_dice - overall).pow(2) + self.spu_eps ** 2
        )
        ea = torch.amax(deviations, dim=0)
        worst = torch.amin(site_dice, dim=0)
        return site_dice, overall, ea, worst

    @staticmethod
    def _audited_ea(site_means, site_counts):
        means = np.asarray(site_means, dtype=np.float64)
        counts = np.asarray(site_counts, dtype=np.float64)
        if means.size < 2 or means.size != counts.size:
            raise ValueError('v6 EA audit requires aligned site values')
        if not np.isfinite(means).all() or np.any(counts <= 0):
            raise ValueError('v6 EA audit received invalid values')
        overall = float(means.mean())
        return overall, float(np.max(np.abs(means - overall)))

    def _bootstrap_audit_intervals(self, site_scores):
        arrays = [np.asarray(values, dtype=np.float64) for values in site_scores]
        if any(values.size == 0 for values in arrays):
            raise ValueError('v6 bootstrap received an empty site')
        generator = np.random.default_rng(self.spuv2_audit_seed + 6000011)
        bootstrap_means = []
        for values in arrays:
            indices = generator.integers(
                0, values.size,
                size=(self.spuv2_audit_bootstrap_samples, values.size),
            )
            bootstrap_means.append(values[indices].mean(axis=1))
        stacked = np.stack(bootstrap_means, axis=1)
        # Clients have equal standing. Their sample counts affect uncertainty
        # through bootstrap width, but never their fairness importance.
        pooled = stacked.mean(axis=1)
        bootstrap_worst = np.min(stacked, axis=1)
        bootstrap_ea = np.max(
            np.abs(stacked - pooled[:, np.newaxis]), axis=1
        )
        alpha = 1.0 - self.spuv2_audit_confidence

        def lower(values):
            return max(0.0, float(np.quantile(values, alpha)))

        def upper(values):
            return min(1.0, float(np.quantile(values, 1.0 - alpha)))

        return {
            'overall_lcb': lower(pooled),
            'overall_ucb': upper(pooled),
            'worst_lcb': lower(bootstrap_worst),
            'worst_ucb': upper(bootstrap_worst),
            'ea_lower': lower(bootstrap_ea),
            'ea_upper': upper(bootstrap_ea),
        }

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        self._spuv5_safety_gradient = torch.zeros_like(probe_losses)
        self._spuv6_fairness_gradient = torch.zeros_like(probe_losses)
        self._spuv6_round_fairness_active = False
        self._spuv6_active_clients = [False] * len(probe_losses)

        self._update_loss_statistics(probe_losses.detach().cpu().tolist())
        site_dice, overall, ea, worst = self._soft_ea_metrics(probe_losses)
        active = (
            self._spuv2_audit_count >= self.spuv6_warmup
            and self._spuv6_fairness_weight > 0.0
            and self._spuv6_ea_upper_ema is not None
            and self._spuv6_ea_upper_ema
            > self.spuv6_ea_target + self.spuv6_ea_tolerance
            and all(value is not None for value in self._spuv6_site_dice_ema)
        )
        violation = torch.relu(ea - self.spuv6_ea_target)
        if active:
            audited_dice = probe_losses.new_tensor(
                self._spuv6_site_dice_ema
            )
            audited_deficits = torch.relu(
                audited_dice.mean() - audited_dice
            )
            gradient = audited_deficits.detach()
            maximum = gradient.max()
            if float(maximum.detach().cpu()) > self.spu_eps:
                gradient = gradient / maximum
                self._spuv6_round_fairness_active = True
                self._spuv6_active_clients = [
                    bool(value) for value in (gradient > 0).cpu().tolist()
                ]
            penalty = (
                gradient * probe_losses
            ).sum() * self._spuv6_fairness_weight
        else:
            penalty = probe_losses.new_zeros(())
            gradient = torch.zeros_like(probe_losses)

        self._spuv6_fairness_gradient = gradient
        self.last_spu_stats.update({
            'v6_site_soft_dice': site_dice.detach().cpu().tolist(),
            'v6_overall_soft_dice': float(overall.detach().cpu()),
            'v6_soft_ea': float(ea.detach().cpu()),
            'v6_soft_worst_dice': float(worst.detach().cpu()),
            'v6_ea_violation': float(violation.detach().cpu()),
            'v6_fairness_weight': self._spuv6_fairness_weight,
            'v6_fairness_active': bool(torch.any(gradient > 0).item()),
            'v6_full_batch': bool(full_batch),
            'v6_one_sided_coefficients': gradient.detach().cpu().tolist(),
            'v6_audited_site_dice_ema': self._spuv6_site_dice_ema,
        })
        return penalty.detach(), gradient

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        return total_gradient

    def _safety_gradient_coefficient(self, site_index):
        return 0.0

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
        client_is_weak = (
            site_index < len(self._spuv6_active_clients)
            and self._spuv6_active_clients[site_index]
        )

        if fair_norm <= self.spu_eps:
            if self._spuv6_round_fairness_active and not client_is_weak:
                # A strong client improving alone can increase EA. Hold it
                # until the audited gap is inside the fairness target.
                combined = tuple(None for _ in parameters)
                task_share = 0.0
                held = True
            else:
                combined = task_grads
                task_share = 1.0
                held = False
            projected = False
        else:
            fair_scale = math.sqrt(fair_norm)
            effective_task_ratio = min(
                1.0,
                self.spuv6_task_ratio / max(
                    self._spuv6_fairness_weight, self.spu_eps
                ),
            )
            if task_norm <= self.spu_eps:
                secondary = tuple(None for _ in parameters)
                projected = False
            else:
                secondary = self._tuple_scale(
                    task_grads, fair_scale / math.sqrt(task_norm)
                )
                inner = self._dot(secondary, fair_grads)
                projected = inner < 0.0
                if projected:
                    secondary = self._tuple_add(
                        secondary,
                        self._tuple_scale(fair_grads, -inner / fair_norm),
                    )
            combined = self._tuple_add(
                fair_grads,
                self._tuple_scale(secondary, effective_task_ratio),
            )
            task_share = effective_task_ratio
            held = False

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
        self._record_mgda_task_weight(site_index, task_share, epoch)
        self.last_spu_stats.setdefault(
            'v6_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_spu_stats.setdefault(
            'v6_strong_client_held', [False] * len(self.sub_model_list)
        )[site_index] = held

    def _aggregation_weights(self, dataset_size):
        client_count = len(dataset_size)
        equal = [1.0 / client_count] * client_count
        if any(value is None for value in self._spu_loss_ema):
            return equal

        upper_risks = [
            loss + self.spu_ucb_z * math.sqrt(
                max(variance, 0.0) / max(size, 1) + self.spu_eps
            )
            for loss, variance, size in zip(
                self._spu_loss_ema, self._spu_loss_variance, dataset_size
            )
        ]
        center = sum(upper_risks) / client_count
        raw = [
            math.exp(self.spuv6_aggregation_beta * (risk - center))
            for risk in upper_risks
        ]
        caps = [self.spuv6_max_client_weight] * client_count
        return self._normalize_with_caps(raw, caps, self.spu_eps)

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        self._spu_aggregation_round += 1
        weights = self._aggregation_weights(dataset_size)
        aggregated = {}
        dominant = max(range(len(weights)), key=weights.__getitem__)
        for key, global_value in global_para.items():
            if not torch.is_floating_point(global_value):
                aggregated[key] = (
                    self.sub_model_list[dominant].state_dict()[key]
                    .detach().clone()
                )
                continue
            aggregated[key] = sum(
                weight * model.state_dict()[key]
                for weight, model in zip(weights, self.sub_model_list)
            )
        self.last_spu_stats.update({
            'aggregation_round': self._spu_aggregation_round,
            'aggregation_weights': weights,
            'v6_equal_client_prior': True,
        })
        print('[SPU-FlexFair-v6] ' + str(self.last_spu_stats))
        return aggregated

    def _update_fairness_weight(self, ea_upper):
        if ea_upper > self.spuv6_ea_target + self.spuv6_ea_tolerance:
            residual = ea_upper - (
                self.spuv6_ea_target + self.spuv6_ea_tolerance
            )
        elif ea_upper < self.spuv6_ea_target - self.spuv6_ea_tolerance:
            residual = ea_upper - (
                self.spuv6_ea_target - self.spuv6_ea_tolerance
            )
        else:
            residual = 0.0
        if self.spuv6_weight_mode == 'adaptive':
            self._spuv6_fairness_weight = min(
                self.spuv6_max_weight,
                max(
                    self.spuv6_min_weight,
                    self._spuv6_fairness_weight
                    + self.spuv6_dual_lr * residual,
                ),
            )
        return residual

    def _write_v6_record(self, record):
        path = self._spuv6_controller_path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.is_file()
        with path.open('a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)

    def _update_v6_controller(
            self, audit_round, site_stats, rollback_alpha,
            candidate_site_stats=None):
        self._spuv2_last_audit_site_stats = site_stats
        self._spuv2_audit_count += 1
        summary = self._audit_summary(site_stats)
        candidate = (
            summary if candidate_site_stats is None
            else self._audit_summary(candidate_site_stats)
        )
        self._spuv6_ea_upper_ema = self._ema(
            self._spuv6_ea_upper_ema,
            summary['ea_upper'],
            self.spuv5_audit_ema_decay,
        )
        for index, site_dice in enumerate(summary['site_dice']):
            self._spuv6_site_dice_ema[index] = self._ema(
                self._spuv6_site_dice_ema[index],
                site_dice,
                self.spuv5_audit_ema_decay,
            )
        if self._spuv2_audit_count >= self.spuv6_warmup:
            residual = self._update_fairness_weight(
                self._spuv6_ea_upper_ema
            )
            signal = 'active'
        else:
            residual = 0.0
            signal = 'warmup'

        record = {
            'audit_round': audit_round,
            'site_soft_dice': json.dumps(summary['site_dice']),
            'site_counts': json.dumps(summary['site_counts']),
            'overall_dice': summary['overall_dice'],
            'overall_definition': 'equal_client_mean',
            'overall_lcb': summary['overall_lcb'],
            'worst_dice': summary['worst_dice'],
            'worst_lcb': summary['worst_lcb'],
            'ea': summary['ea'],
            'ea_lower': summary['ea_lower'],
            'ea_upper': summary['ea_upper'],
            'ea_upper_ema': self._spuv6_ea_upper_ema,
            'ea_target': self.spuv6_ea_target,
            'ea_definition': 'max_deviation_from_equal_client_mean',
            'ea_residual': residual,
            'fairness_weight': self._spuv6_fairness_weight,
            'fairness_weight_mode': self.spuv6_weight_mode,
            'fairness_signal': signal,
            'site_dice_ema': json.dumps(self._spuv6_site_dice_ema),
            'rollback_alpha': rollback_alpha,
            'candidate_ea': candidate['ea'],
            'candidate_ea_upper': candidate['ea_upper'],
            'candidate_worst_lcb': candidate['worst_lcb'],
            'candidate_overall_lcb': candidate['overall_lcb'],
        }
        self.last_spu_stats.update({
            'v6_audit_round': audit_round,
            'v6_global_site_dice': summary['site_dice'],
            'v6_global_overall_dice': summary['overall_dice'],
            'v6_global_worst_dice': summary['worst_dice'],
            'v6_global_ea': summary['ea'],
            'v6_global_ea_upper': summary['ea_upper'],
            'v6_fairness_weight': self._spuv6_fairness_weight,
            'v6_rollback_alpha': rollback_alpha,
        })
        self._write_v6_record(record)
        print('[SPU-FlexFair-v6 audit] ' + str(record))
        return summary

    def _after_global_sync(self, audit_round):
        site_stats = self._audit_global_soft_dice()
        return self._update_v6_controller(
            audit_round, site_stats, rollback_alpha=1.0
        )

    def _rollback_alphas_v6(self):
        return [
            1.0 - step / self.spuv6_rollback_steps
            for step in range(1, self.spuv6_rollback_steps)
        ]

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        old_state = self._clone_state(self.global_model.state_dict())
        candidate_state = self._clone_state(self._aggregate_global(
            self.global_model.state_dict(), dataset_size, dataset_total_size
        ))
        self.global_model.load_state_dict(candidate_state)
        candidate_stats = self._audit_global_soft_dice()

        if self._spuv2_audit_count < self.spuv6_warmup:
            accepted_state = candidate_state
            accepted_stats = candidate_stats
            accepted_alpha = 1.0
        else:
            candidates = [(1.0, candidate_state, candidate_stats)]
            for alpha in self._rollback_alphas_v6():
                state = self._interpolate_state(
                    old_state, candidate_state, alpha
                )
                self.global_model.load_state_dict(state)
                candidates.append((
                    alpha, state, self._audit_global_soft_dice()
                ))
            self.global_model.load_state_dict(old_state)
            candidates.append((
                0.0, old_state, self._audit_global_soft_dice()
            ))
            evaluated = [
                (alpha, state, stats, self._audit_summary(stats))
                for alpha, state, stats in candidates
            ]
            best_ea_upper = min(
                summary['ea_upper'] for _, _, _, summary in evaluated
            )
            fairness_band = [
                item for item in evaluated
                if item[3]['ea_upper']
                <= best_ea_upper + self.spuv6_ea_tolerance
            ]
            accepted_alpha, accepted_state, accepted_stats, _ = max(
                fairness_band,
                key=lambda item: (
                    item[3]['worst_lcb'],
                    item[3]['overall_lcb'],
                    item[0],
                ),
            )

        self.global_model.load_state_dict(accepted_state)
        for model in self.sub_model_list:
            model.load_state_dict(accepted_state)
        if accepted_alpha < 1.0:
            self._scale_optimizer_momentum(accepted_alpha)
        self._update_v6_controller(
            audit_round,
            accepted_stats,
            accepted_alpha,
            candidate_site_stats=candidate_stats,
        )
        return accepted_state
