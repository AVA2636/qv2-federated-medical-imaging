"""SPU-FlexFair v2-3 with conservative evidence and accepted trust steps."""

import math

import numpy as np
import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV22 import (
    SPUFlexFairV22TrainPublic,
)


class SPUFlexFairV23TrainPublic(SPUFlexFairV22TrainPublic):
    """Use conservative fairness evidence before spending update budget."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv23_confirm_rounds = int(args.spuv23_confirm_rounds)
        self.spuv23_release_rounds = int(args.spuv23_release_rounds)
        self.spuv23_weak_probability = float(args.spuv23_weak_probability)
        self.spuv23_audit_folds = int(args.spuv23_audit_folds)
        self.spuv23_fold_agreement = float(args.spuv23_fold_agreement)
        self.spuv23_trust_min = float(args.spuv23_trust_min)
        self.spuv23_trust_max = float(args.spuv23_trust_max)
        self.spuv23_trust_grow = float(args.spuv23_trust_grow)
        self.spuv23_trust_shrink = float(args.spuv23_trust_shrink)
        self.spuv23_accept_ratio = float(args.spuv23_accept_ratio)
        self.spuv23_grow_ratio = float(args.spuv23_grow_ratio)
        self.spuv23_performance_tolerance = float(
            args.spuv23_performance_tolerance
        )
        self.spuv23_budget_low = float(args.spuv23_budget_low)
        self.spuv23_budget_mid = float(args.spuv23_budget_mid)
        self.spuv23_budget_high = float(args.spuv23_budget_high)
        super().__init__(DataList, FedAvgModel, args)
        site_num = int(args.site_num)
        self._spuv23_fairness_active = False
        self._spuv23_weak_clients = [False] * site_num
        self._spuv23_weakness = [0.0] * site_num
        self._spuv23_weak_probabilities = [0.0] * site_num
        self._spuv23_pending_weak = None
        self._spuv23_current_weak = None
        self._spuv23_confirm_count = 0
        self._spuv23_release_count = 0
        self._spuv23_reliability = 0.0
        self._spuv23_fold_agreement_value = 0.0
        self._spuv23_dispersion_stability = 0.0
        self._spuv23_trust_radius = self.spuv23_trust_min
        self._spuv23_budget = 0.0
        self._spuv23_pending_prediction = None
        self._spuv23_acceptance_ratio = None
        self._spuv23_trust_action = 'hold'
        self.args.spuv23_variant = (
            'strict_lcb_fold_stability_projection_accepted_trust'
        )

    def _fixed_fold_agreement(self, site_stats, candidate):
        """Check whether the same weak site persists across fixed score folds.

        This is a stability audit of the observed training images, not an
        out-of-fold generalization estimate. It adds no test-set information.
        """
        arrays = [
            np.asarray(stats.get('scores', ()), dtype=np.float64)
            for stats in site_stats
        ]
        if any(values.size == 0 for values in arrays):
            return 0.0
        folds = min(self.spuv23_audit_folds, min(values.size for values in arrays))
        if folds < 2:
            return 0.0
        fold_winners = []
        for fold in range(folds):
            fold_means = []
            for site_index, values in enumerate(arrays):
                generator = np.random.default_rng(
                    self.spuv2_audit_seed + 4000037 + site_index
                )
                order = generator.permutation(values.size)
                subset = values[order[fold::folds]]
                fold_means.append(float(subset.mean()))
            fold_winners.append(min(
                range(len(fold_means)), key=fold_means.__getitem__
            ))
        return sum(index == candidate for index in fold_winners) / len(fold_winners)

    def _dispersion_stability(self, site_stats, candidate):
        means = sorted(float(stats['mean']) for stats in site_stats)
        margin = means[1] - means[0] if len(means) > 1 else 0.0
        width = max(
            0.0,
            float(site_stats[candidate]['ucb'])
            - float(site_stats[candidate]['lcb']),
        )
        return margin / max(margin + width, self.spu_eps)

    def _set_pending_weak_v23(self, candidate):
        if candidate == self._spuv23_pending_weak:
            self._spuv23_confirm_count += 1
        else:
            self._spuv23_pending_weak = candidate
            self._spuv23_confirm_count = 1

    def _deactivate_fairness_v23(self):
        self._spuv23_fairness_active = False
        self._spuv23_current_weak = None
        self._spuv23_weak_clients = [False] * len(self._spuv23_weak_clients)
        self._spuv23_weakness = [0.0] * len(self._spuv23_weakness)
        self._spuv23_pending_weak = None
        self._spuv23_confirm_count = 0
        self._spuv23_release_count = 0
        self._spuv23_budget = 0.0
        self._spuv23_pending_prediction = None
        self._spuv23_trust_radius = self.spuv23_trust_min

    def _budget_for_violation(self, ea_lower):
        target = self.spuv21_gap_target
        violation = max(0.0, ea_lower - target)
        band = max(self.spuv21_gap_hysteresis, self.spu_eps)
        if violation >= 2.0 * band:
            return self.spuv23_budget_high
        if violation >= band:
            return self.spuv23_budget_mid
        if violation > 0.0:
            return self.spuv23_budget_low
        return 0.0

    def _evaluate_previous_trust_step(
            self, ea_lower, overall, means, candidate=None):
        prediction = self._spuv23_pending_prediction
        self._spuv23_acceptance_ratio = None
        self._spuv23_trust_action = 'hold'
        if prediction is None:
            return
        same_weak = (
            self._spuv23_current_weak == prediction['weak_index']
            and candidate == prediction['weak_index']
        )
        weak_dice = means[prediction['weak_index']] if same_weak else None
        safe = (
            same_weak
            and overall >= (
                prediction['overall'] - self.spuv23_performance_tolerance
            )
            and weak_dice >= (
                prediction['weak_dice'] - self.spuv23_performance_tolerance
            )
        )
        actual = prediction['ea_lower'] - ea_lower if same_weak else 0.0
        expected = max(prediction['expected_improvement'], self.spu_eps)
        ratio = actual / expected
        self._spuv23_acceptance_ratio = ratio
        if not safe or ratio < self.spuv23_accept_ratio:
            self._spuv23_trust_radius = max(
                self.spuv23_trust_min,
                self._spuv23_trust_radius * self.spuv23_trust_shrink,
            )
            self._spuv23_trust_action = 'shrink'
        elif ratio >= self.spuv23_grow_ratio:
            self._spuv23_trust_radius = min(
                self.spuv23_trust_max,
                self._spuv23_trust_radius * self.spuv23_trust_grow,
            )
            self._spuv23_trust_action = 'grow'
        else:
            self._spuv23_trust_action = 'accept'
        self._spuv23_pending_prediction = None

    def _update_v23_fairness_gate(self, site_stats):
        if len(site_stats) != len(self._spuv23_weak_clients):
            raise ValueError('v2-3 audit site count does not match site_num')
        means = [float(stats['mean']) for stats in site_stats]
        if not all(math.isfinite(value) for value in means):
            raise ValueError('v2-3 audit contains a non-finite site Dice')
        counts = [
            int(stats.get('count', len(loader.dataset)))
            for stats, loader in zip(site_stats, self.loader_list)
        ]
        point_ea, overall = self._audited_ea(means, counts)
        ea_lower, ea_upper = self._bootstrap_ea_interval(site_stats, point_ea)
        decay = self.spuv21_audit_ema_decay
        for index, value in enumerate(means):
            self._spuv21_site_dice_ema[index] = self._ema(
                self._spuv21_site_dice_ema[index], value, decay
            )
        self._spuv21_ea_ema = self._ema(self._spuv21_ea_ema, point_ea, decay)
        self._spuv21_ea_lower_ema = self._ema(
            self._spuv21_ea_lower_ema, ea_lower, decay
        )
        self._spuv21_ea_upper_ema = self._ema(
            self._spuv21_ea_upper_ema, ea_upper, decay
        )

        probabilities = self._bootstrap_weak_probabilities(site_stats)
        self._spuv23_weak_probabilities = probabilities
        raw_candidate = int(np.argmax(probabilities))
        probability = probabilities[raw_candidate]
        fold_agreement = self._fixed_fold_agreement(site_stats, raw_candidate)
        dispersion = self._dispersion_stability(site_stats, raw_candidate)
        self._spuv23_fold_agreement_value = fold_agreement
        self._spuv23_dispersion_stability = dispersion
        candidate = raw_candidate if (
            probability >= self.spuv23_weak_probability
            and fold_agreement + self.spu_eps >= self.spuv23_fold_agreement
        ) else None
        self._evaluate_previous_trust_step(
            self._spuv21_ea_lower_ema, overall, means, candidate
        )
        self._spuv23_reliability = (
            0.0 if candidate is None
            else probability * fold_agreement * dispersion
        )
        activation_target = (
            self.spuv21_gap_target + self.spuv21_gap_hysteresis
        )
        release_target = max(
            0.0, self.spuv21_gap_target - self.spuv21_gap_hysteresis
        )
        reliable_violation = (
            candidate is not None
            and self._spuv21_ea_lower_ema > activation_target
        )

        if self._spuv23_fairness_active:
            if candidate != self._spuv23_current_weak:
                self._deactivate_fairness_v23()
                if reliable_violation:
                    self._set_pending_weak_v23(candidate)
            elif self._spuv21_ea_upper_ema <= release_target:
                self._spuv23_release_count += 1
                if self._spuv23_release_count >= self.spuv23_release_rounds:
                    self._deactivate_fairness_v23()
            else:
                self._spuv23_release_count = 0
        elif reliable_violation:
            self._set_pending_weak_v23(candidate)
            if self._spuv23_confirm_count >= self.spuv23_confirm_rounds:
                self._spuv23_fairness_active = True
                self._spuv23_current_weak = candidate
                self._spuv23_release_count = 0
        else:
            self._spuv23_pending_weak = None
            self._spuv23_confirm_count = 0

        self._spuv23_weak_clients = [
            self._spuv23_fairness_active and index == self._spuv23_current_weak
            for index in range(len(means))
        ]
        ema_values = self._spuv21_site_dice_ema
        _, ema_overall = self._audited_ea(ema_values, counts)
        deficits = [max(0.0, ema_overall - value) for value in ema_values]
        max_deficit = max(deficits)
        self._spuv23_weakness = [
            deficit / max(max_deficit, self.spu_eps) if is_weak else 0.0
            for deficit, is_weak in zip(deficits, self._spuv23_weak_clients)
        ]
        base_budget = min(
            self._spuv23_trust_radius,
            self._budget_for_violation(self._spuv21_ea_lower_ema),
        )
        self._spuv23_budget = (
            base_budget * self._spuv23_reliability
            if self._spuv23_fairness_active else 0.0
        )
        if self._spuv23_fairness_active and self._spuv23_budget > 0.0:
            weak_index = self._spuv23_current_weak
            violation = max(
                0.0, self._spuv21_ea_lower_ema - self.spuv21_gap_target
            )
            self._spuv23_pending_prediction = {
                'weak_index': weak_index,
                'weak_dice': means[weak_index],
                'overall': overall,
                'ea_lower': self._spuv21_ea_lower_ema,
                'expected_improvement': max(
                    self.spu_eps,
                    self._spuv23_budget
                    * violation,
                ),
            }

        self.last_spu_stats.update({
            'v23_fairness_active': self._spuv23_fairness_active,
            'v23_ea': point_ea,
            'v23_ea_lower_ema': self._spuv21_ea_lower_ema,
            'v23_ea_upper_ema': self._spuv21_ea_upper_ema,
            'v23_weak_probabilities': list(probabilities),
            'v23_candidate_weak': candidate,
            'v23_current_weak': self._spuv23_current_weak,
            'v23_confirm_count': self._spuv23_confirm_count,
            'v23_release_count': self._spuv23_release_count,
            'v23_fold_agreement': fold_agreement,
            'v23_dispersion_stability': dispersion,
            'v23_reliability': self._spuv23_reliability,
            'v23_trust_radius': self._spuv23_trust_radius,
            'v23_budget': self._spuv23_budget,
            'v23_acceptance_ratio': self._spuv23_acceptance_ratio,
            'v23_trust_action': self._spuv23_trust_action,
            'v23_overall_dice': overall,
            'v23_audit_scope': 'fixed_fold_training_stability_not_oof',
        })

    def _after_global_sync(self, audit_round):
        SPUFlexFairV2TrainPublic._after_global_sync(self, audit_round)
        self._update_v23_fairness_gate(self._spuv2_last_audit_site_stats)
        print('[SPU-FlexFair-v2-3 audit] ' + str({
            key: self.last_spu_stats[key]
            for key in (
                'v23_fairness_active', 'v23_ea_lower_ema',
                'v23_weak_probabilities', 'v23_fold_agreement',
                'v23_current_weak', 'v23_confirm_count',
                'v23_trust_radius', 'v23_budget',
                'v23_acceptance_ratio', 'v23_trust_action',
                'v23_overall_dice', 'v23_audit_scope',
            )
        }))

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        if not self._spuv23_fairness_active:
            return SPUFlexFairV2TrainPublic._weighted_fairness_gradient(
                self, total_gradient, epoch
            )
        weakness = total_gradient.new_tensor(self._spuv23_weakness)
        return self._fairness_weight(epoch) * self._spuv23_reliability * weakness

    def _fairness_optimizer_step(
            self, site_index, task_loss, fairness_loss, epoch,
            safety_loss=None):
        if not self._spuv23_fairness_active:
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
        safety_grads = (
            tuple(None for _ in parameters)
            if safety_loss is None else torch.autograd.grad(
                safety_loss, parameters, allow_unused=True
            )
        )
        primary = self._tuple_add(fair_grads, safety_grads)
        task_norm = self._dot(task_grads, task_grads)
        primary_norm = self._dot(primary, primary)
        is_weak = self._spuv23_weak_clients[site_index]
        projected = False
        fairness_ratio = 0.0
        task_ratio = 1.0
        if is_weak and primary_norm > self.spu_eps:
            if task_norm > self.spu_eps:
                scaled_primary = self._tuple_scale(
                    primary, math.sqrt(task_norm / primary_norm)
                )
                feasible_task = self._project_nonconflicting(
                    task_grads, scaled_primary
                )
                combined = self._tuple_add(
                    feasible_task,
                    self._tuple_scale(scaled_primary, self._spuv23_budget),
                )
                projected = self._dot(task_grads, scaled_primary) < 0.0
            else:
                combined = self._tuple_scale(primary, self._spuv23_budget)
            fairness_ratio = self._spuv23_budget
        elif is_weak:
            combined = task_grads
        else:
            task_ratio = max(
                self.spuv21_strong_task_ratio,
                1.0 - self._spuv23_budget,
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
            'v23_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_spu_stats.setdefault(
            'v23_fairness_ratio', [0.0] * len(self.sub_model_list)
        )[site_index] = fairness_ratio
