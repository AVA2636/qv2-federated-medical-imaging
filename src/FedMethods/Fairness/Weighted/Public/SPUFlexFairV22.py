"""SPU-FlexFair v2-2 with reliable audits and trust-region control."""

import math

import numpy as np
import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV21 import (
    SPUFlexFairV21TrainPublic,
)


class SPUFlexFairV22TrainPublic(SPUFlexFairV21TrainPublic):
    """Enforce reliable fairness constraints before optimizing performance."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv22_confirm_rounds = int(args.spuv22_confirm_rounds)
        self.spuv22_release_rounds = int(args.spuv22_release_rounds)
        self.spuv22_weak_probability = float(args.spuv22_weak_probability)
        self.spuv22_trust_min = float(args.spuv22_trust_min)
        self.spuv22_trust_max = float(args.spuv22_trust_max)
        self.spuv22_trust_grow = float(args.spuv22_trust_grow)
        self.spuv22_trust_shrink = float(args.spuv22_trust_shrink)
        self.spuv22_decline_rounds = int(args.spuv22_decline_rounds)
        self.spuv22_decline_tolerance = float(
            args.spuv22_decline_tolerance
        )
        super().__init__(DataList, FedAvgModel, args)
        self._spuv22_fairness_active = False
        self._spuv22_weak_clients = [False] * int(args.site_num)
        self._spuv22_weakness = [0.0] * int(args.site_num)
        self._spuv22_weak_probabilities = [0.0] * int(args.site_num)
        self._spuv22_pending_weak = None
        self._spuv22_current_weak = None
        self._spuv22_confirm_count = 0
        self._spuv22_release_count = 0
        self._spuv22_decline_count = 0
        self._spuv22_trust_radius = self.spuv22_trust_min
        self._spuv22_reliability = 0.0
        self._spuv22_prev_overall = None
        self._spuv22_prev_weak_dice = None
        self.args.spuv22_variant = (
            'reliable_audit_projection_trust_region'
        )

    def _bootstrap_weak_probabilities(self, site_stats):
        sample_lists = [stats.get('scores') for stats in site_stats]
        if (
                self.spuv2_audit_bootstrap_samples <= 0
                or any(not values for values in sample_lists)):
            means = [float(stats['mean']) for stats in site_stats]
            weakest = min(range(len(means)), key=means.__getitem__)
            widths = [
                max(0.0, float(stats['ucb']) - float(stats['lcb']))
                for stats in site_stats
            ]
            ordered = sorted(means)
            margin = ordered[1] - ordered[0] if len(ordered) > 1 else 0.0
            reliability = margin / max(
                margin + max(widths, default=0.0), self.spu_eps
            )
            probabilities = [0.0] * len(means)
            probabilities[weakest] = reliability
            return probabilities

        arrays = [
            np.asarray(values, dtype=np.float64) for values in sample_lists
        ]
        if any(not np.isfinite(values).all() for values in arrays):
            raise ValueError('v2-2 weak-site audit contains a non-finite score')
        generator = np.random.default_rng(
            self.spuv2_audit_seed + 3000017 + self._spuv2_audit_count
        )
        bootstrap_means = []
        for values in arrays:
            indices = generator.integers(
                0, values.size,
                size=(self.spuv2_audit_bootstrap_samples, values.size),
            )
            bootstrap_means.append(values[indices].mean(axis=1))
        weakest = np.argmin(np.stack(bootstrap_means, axis=1), axis=1)
        counts = np.bincount(weakest, minlength=len(arrays))
        return (counts / max(len(weakest), 1)).astype(float).tolist()

    def _set_pending_weak(self, candidate):
        if candidate == self._spuv22_pending_weak:
            self._spuv22_confirm_count += 1
        else:
            self._spuv22_pending_weak = candidate
            self._spuv22_confirm_count = 1

    def _deactivate_fairness(self):
        self._spuv22_fairness_active = False
        self._spuv22_current_weak = None
        self._spuv22_weak_clients = [
            False for _ in self._spuv22_weak_clients
        ]
        self._spuv22_weakness = [0.0 for _ in self._spuv22_weakness]
        self._spuv22_pending_weak = None
        self._spuv22_confirm_count = 0
        self._spuv22_release_count = 0
        self._spuv22_decline_count = 0
        # Decline evidence is meaningful only for the weak site that
        # generated it. Never carry it across a release or identity switch.
        self._spuv22_prev_overall = None
        self._spuv22_prev_weak_dice = None

    def _update_trust_region(self, overall, means, reliable_violation):
        weak_index = self._spuv22_current_weak
        weak_dice = (
            means[weak_index] if weak_index is not None else min(means)
        )
        joint_decline = (
            self._spuv22_fairness_active
            and self._spuv22_prev_overall is not None
            and self._spuv22_prev_weak_dice is not None
            and overall
            < self._spuv22_prev_overall - self.spuv22_decline_tolerance
            and weak_dice
            < self._spuv22_prev_weak_dice - self.spuv22_decline_tolerance
        )
        if joint_decline:
            self._spuv22_decline_count += 1
        else:
            self._spuv22_decline_count = 0

        shrunk = False
        if self._spuv22_decline_count >= self.spuv22_decline_rounds:
            self._spuv22_trust_radius = max(
                self.spuv22_trust_min,
                self._spuv22_trust_radius * self.spuv22_trust_shrink,
            )
            self._spuv22_decline_count = 0
            shrunk = True
        elif joint_decline:
            pass
        elif self._spuv22_fairness_active and reliable_violation:
            self._spuv22_trust_radius = min(
                self.spuv22_trust_max,
                self._spuv22_trust_radius * self.spuv22_trust_grow,
            )
        elif not self._spuv22_fairness_active:
            self._spuv22_trust_radius = max(
                self.spuv22_trust_min,
                self._spuv22_trust_radius * self.spuv22_trust_shrink,
            )

        self._spuv22_prev_overall = overall
        self._spuv22_prev_weak_dice = weak_dice
        return joint_decline, shrunk

    def _update_reliable_fairness_gate(self, site_stats):
        if len(site_stats) != len(self._spuv22_weak_clients):
            raise ValueError('v2-2 audit site count does not match site_num')
        means = [float(stats['mean']) for stats in site_stats]
        if not all(math.isfinite(value) for value in means):
            raise ValueError('v2-2 audit contains a non-finite site Dice')
        counts = [
            int(stats.get('count', len(loader.dataset)))
            for stats, loader in zip(site_stats, self.loader_list)
        ]
        point_ea, overall = self._audited_ea(means, counts)
        ea_lower, ea_upper = self._bootstrap_ea_interval(
            site_stats, point_ea
        )
        decay = self.spuv21_audit_ema_decay
        for index, value in enumerate(means):
            self._spuv21_site_dice_ema[index] = self._ema(
                self._spuv21_site_dice_ema[index], value, decay
            )
        self._spuv21_ea_ema = self._ema(
            self._spuv21_ea_ema, point_ea, decay
        )
        self._spuv21_ea_lower_ema = self._ema(
            self._spuv21_ea_lower_ema, ea_lower, decay
        )
        self._spuv21_ea_upper_ema = self._ema(
            self._spuv21_ea_upper_ema, ea_upper, decay
        )
        interval_width = max(
            0.0,
            self._spuv21_ea_upper_ema - self._spuv21_ea_lower_ema,
        )
        self._spuv21_evidence = min(1.0, max(
            0.0,
            self._spuv21_ea_ema
            / max(self._spuv21_ea_ema + interval_width, self.spu_eps),
        ))

        probabilities = self._bootstrap_weak_probabilities(site_stats)
        self._spuv22_weak_probabilities = probabilities
        candidate = int(np.argmax(probabilities))
        candidate_probability = probabilities[candidate]
        candidate = (
            candidate
            if candidate_probability >= self.spuv22_weak_probability
            else None
        )
        self._spuv22_reliability = (
            0.0 if candidate is None else candidate_probability
        )
        upper = self.spuv21_gap_target + self.spuv21_gap_hysteresis
        lower = max(
            0.0, self.spuv21_gap_target - self.spuv21_gap_hysteresis
        )
        reliable_violation = (
            candidate is not None
            and self._spuv21_ea_ema > upper
            and self._spuv21_evidence >= self.spuv21_min_evidence
        )

        if self._spuv22_fairness_active:
            if candidate != self._spuv22_current_weak:
                self._deactivate_fairness()
                if reliable_violation:
                    self._set_pending_weak(candidate)
            elif (
                    self._spuv21_ea_ema <= lower
                    or self._spuv21_evidence < self.spuv21_min_evidence):
                self._spuv22_release_count += 1
                if self._spuv22_release_count >= self.spuv22_release_rounds:
                    self._deactivate_fairness()
            else:
                self._spuv22_release_count = 0
        elif reliable_violation:
            self._set_pending_weak(candidate)
            if self._spuv22_confirm_count >= self.spuv22_confirm_rounds:
                self._spuv22_fairness_active = True
                self._spuv22_current_weak = candidate
                self._spuv22_release_count = 0
        else:
            self._spuv22_pending_weak = None
            self._spuv22_confirm_count = 0

        self._spuv22_weak_clients = [
            self._spuv22_fairness_active and index == self._spuv22_current_weak
            for index in range(len(means))
        ]
        ema_values = self._spuv21_site_dice_ema
        _, ema_overall = self._audited_ea(ema_values, counts)
        deficits = [max(0.0, ema_overall - value) for value in ema_values]
        max_deficit = max(deficits)
        self._spuv22_weakness = [
            deficit / max(max_deficit, self.spu_eps)
            if is_weak else 0.0
            for deficit, is_weak in zip(
                deficits, self._spuv22_weak_clients
            )
        ]
        joint_decline, trust_shrunk = self._update_trust_region(
            overall, means, reliable_violation
        )
        self.last_spu_stats.update({
            'v22_fairness_active': self._spuv22_fairness_active,
            'v22_site_dice_ema': list(ema_values),
            'v22_ea': point_ea,
            'v22_ea_ema': self._spuv21_ea_ema,
            'v22_ea_lower_ema': self._spuv21_ea_lower_ema,
            'v22_ea_upper_ema': self._spuv21_ea_upper_ema,
            'v22_evidence': self._spuv21_evidence,
            'v22_weak_probabilities': list(probabilities),
            'v22_candidate_weak': candidate,
            'v22_current_weak': self._spuv22_current_weak,
            'v22_confirm_count': self._spuv22_confirm_count,
            'v22_release_count': self._spuv22_release_count,
            'v22_reliability': self._spuv22_reliability,
            'v22_trust_radius': self._spuv22_trust_radius,
            'v22_joint_decline': joint_decline,
            'v22_trust_shrunk': trust_shrunk,
            'v22_overall_dice': overall,
        })

    def _after_global_sync(self, audit_round):
        SPUFlexFairV2TrainPublic._after_global_sync(self, audit_round)
        self._update_reliable_fairness_gate(
            self._spuv2_last_audit_site_stats
        )
        print('[SPU-FlexFair-v2-2 audit] ' + str({
            key: self.last_spu_stats[key]
            for key in (
                'v22_fairness_active', 'v22_ea_ema', 'v22_evidence',
                'v22_weak_probabilities', 'v22_current_weak',
                'v22_confirm_count', 'v22_release_count',
                'v22_trust_radius', 'v22_joint_decline',
                'v22_overall_dice',
            )
        }))

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        if not self._spuv22_fairness_active:
            return SPUFlexFairV2TrainPublic._weighted_fairness_gradient(
                self, total_gradient, epoch
            )
        weakness = total_gradient.new_tensor(self._spuv22_weakness)
        return (
            self._fairness_weight(epoch)
            * self._spuv22_reliability
            * weakness
        )

    def _fairness_optimizer_step(
            self, site_index, task_loss, fairness_loss, epoch,
            safety_loss=None):
        if not self._spuv22_fairness_active:
            return SPUFlexFairV2TrainPublic._fairness_optimizer_step(
                self, site_index, task_loss, fairness_loss, epoch,
                safety_loss=safety_loss,
            )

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
            fairness_loss, parameters,
            retain_graph=safety_loss is not None,
            allow_unused=True,
        )
        if safety_loss is None:
            safety_grads = tuple(None for _ in parameters)
        else:
            safety_grads = torch.autograd.grad(
                safety_loss, parameters, allow_unused=True
            )
        primary = self._tuple_add(fair_grads, safety_grads)
        task_norm = self._dot(task_grads, task_grads)
        primary_norm = self._dot(primary, primary)
        is_weak = self._spuv22_weak_clients[site_index]

        if is_weak and primary_norm > self.spu_eps:
            if task_norm > self.spu_eps:
                scaled_primary = self._tuple_scale(
                    primary, math.sqrt(task_norm / primary_norm)
                )
                projected_task = self._project_nonconflicting(
                    task_grads, scaled_primary
                )
                combined = self._tuple_add(
                    projected_task,
                    self._tuple_scale(
                        scaled_primary, self._spuv22_trust_radius
                    ),
                )
                projected = self._dot(task_grads, scaled_primary) < 0.0
            else:
                # With no usable task direction, take only a radius-limited
                # fairness step instead of silently disabling the constraint.
                combined = self._tuple_scale(
                    primary, self._spuv22_trust_radius
                )
                projected = False
            task_ratio = 1.0
            fairness_ratio = self._spuv22_trust_radius
        elif is_weak:
            # No fairness direction means every task direction is feasible.
            combined = task_grads
            projected = False
            task_ratio = 1.0
            fairness_ratio = 0.0
        else:
            projected = False
            fairness_ratio = 0.0
            task_ratio = max(
                self.spuv21_strong_task_ratio,
                1.0
                - self._spuv22_trust_radius * self._spuv22_reliability,
            )
            combined = self._tuple_scale(task_grads, task_ratio)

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
        self._record_mgda_task_weight(site_index, task_ratio, epoch)
        self.last_spu_stats.setdefault(
            'v22_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_spu_stats.setdefault(
            'v22_fairness_ratio', [0.0] * len(self.sub_model_list)
        )[site_index] = fairness_ratio
