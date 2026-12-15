"""SPU-FlexFair v2-4 with credible two-sided EA control."""

import copy
import math

import numpy as np
import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)
from FedMethods.Fairness.Weighted.Public.SPUFlexFairV23 import (
    SPUFlexFairV23TrainPublic,
)


class SPUFlexFairV24TrainPublic(SPUFlexFairV23TrainPublic):
    """Prioritize weak sites and restrain only credible EA-expanding updates."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv24_weak_probability = float(args.spuv24_weak_probability)
        self.spuv24_weak_confirm_rounds = int(
            args.spuv24_weak_confirm_rounds
        )
        self.spuv24_min_gap = float(args.spuv24_min_gap)
        self.spuv24_gap_scale = float(args.spuv24_gap_scale)
        self.spuv24_high_probability = float(args.spuv24_high_probability)
        self.spuv24_high_confirm_rounds = int(
            args.spuv24_high_confirm_rounds
        )
        self.spuv24_high_restraint_ratio = float(
            args.spuv24_high_restraint_ratio
        )
        self.spuv24_overall_tolerance = float(
            args.spuv24_overall_tolerance
        )
        self.spuv24_worst_tolerance = float(args.spuv24_worst_tolerance)
        self.spuv24_rollback_on_violation = bool(
            args.spuv24_rollback_on_violation
        )
        super().__init__(DataList, FedAvgModel, args)
        site_num = int(args.site_num)
        self._spuv24_weak_active = False
        self._spuv24_pending_weak = None
        self._spuv24_current_weak = None
        self._spuv24_weak_confirm_count = 0
        self._spuv24_weak_release_count = 0
        self._spuv24_weak_reliability = 0.0
        self._spuv24_point_ea = 0.0
        self._spuv24_high_probabilities = [0.0] * site_num
        self._spuv24_high_clients = [False] * site_num
        self._spuv24_highness = [0.0] * site_num
        self._spuv24_pending_high = None
        self._spuv24_current_high = ()
        self._spuv24_high_confirm_count = 0
        self._spuv24_high_reliability = 0.0
        self._spuv24_high_budget = 0.0
        self._spuv24_reference = None
        self._spuv24_pre_sync_state = None
        self._spuv24_pre_sync_controller = None
        self._spuv24_rolled_back = False
        self._spuv24_constraint_action = 'initialize'
        self.args.spuv24_variant = (
            'credible_relative_gap_two_sided_weak_first_nondegradation'
        )

    def _bootstrap_high_probabilities(self, site_stats, counts):
        sample_lists = [stats.get('scores') for stats in site_stats]
        if (
                self.spuv2_audit_bootstrap_samples <= 0
                or any(not values for values in sample_lists)):
            means = np.asarray(
                [float(stats['mean']) for stats in site_stats],
                dtype=np.float64,
            )
            weights = np.asarray(counts, dtype=np.float64)
            overall = float(np.dot(means, weights) / weights.sum())
            deviations = means - overall
            probabilities = [0.0] * len(means)
            candidate = int(np.argmax(deviations))
            if deviations[candidate] > self.spuv24_min_gap:
                probabilities[candidate] = 1.0
            return probabilities

        arrays = [np.asarray(values, dtype=np.float64) for values in sample_lists]
        if any(not np.isfinite(values).all() for values in arrays):
            raise ValueError('v2-4 high-site audit contains a non-finite score')
        generator = np.random.default_rng(
            self.spuv2_audit_seed + 5000011 + self._spuv2_audit_count
        )
        bootstrap_means = []
        for values in arrays:
            indices = generator.integers(
                0, values.size,
                size=(self.spuv2_audit_bootstrap_samples, values.size),
            )
            bootstrap_means.append(values[indices].mean(axis=1))
        stacked = np.stack(bootstrap_means, axis=1)
        weights = np.asarray(counts, dtype=np.float64)
        bootstrap_overall = (stacked * weights).sum(axis=1) / weights.sum()
        deviations = stacked - bootstrap_overall[:, None]
        winners = np.argmax(deviations, axis=1)
        valid = np.max(deviations, axis=1) > self.spuv24_min_gap
        probabilities = []
        for site_index in range(len(arrays)):
            probabilities.append(float(np.mean(
                valid & (winners == site_index)
            )))
        return probabilities

    def _reset_high_gate(self):
        self._spuv24_high_clients = [False] * len(
            self._spuv24_high_clients
        )
        self._spuv24_highness = [0.0] * len(self._spuv24_highness)
        self._spuv24_pending_high = None
        self._spuv24_current_high = ()
        self._spuv24_high_confirm_count = 0
        self._spuv24_high_reliability = 0.0
        self._spuv24_high_budget = 0.0

    def _reset_weak_gate(self):
        self._spuv24_weak_active = False
        self._spuv24_pending_weak = None
        self._spuv24_current_weak = None
        self._spuv24_weak_confirm_count = 0
        self._spuv24_weak_release_count = 0
        self._spuv24_weak_reliability = 0.0

    def _update_weak_gate(self, site_stats):
        """Activate from stable site identity, not an absolute test-scale EA."""
        means = [float(stats['mean']) for stats in site_stats]
        counts = [
            int(stats.get('count', len(loader.dataset)))
            for stats, loader in zip(site_stats, self.loader_list)
        ]
        point_ea, _ = self._audited_ea(means, counts)
        self._spuv24_point_ea = point_ea
        probabilities = self._spuv23_weak_probabilities
        raw_candidate = int(np.argmax(probabilities))
        probability = probabilities[raw_candidate]
        stable_identity = (
            probability >= self.spuv24_weak_probability
            and self._spuv23_fold_agreement_value + self.spu_eps
            >= self.spuv23_fold_agreement
        )
        candidate = raw_candidate if (
            stable_identity and point_ea > self.spuv24_min_gap
        ) else None

        if self._spuv24_weak_active:
            if candidate != self._spuv24_current_weak:
                self._reset_weak_gate()
                if candidate is not None:
                    self._spuv24_pending_weak = candidate
                    self._spuv24_weak_confirm_count = 1
            elif point_ea <= self.spuv24_min_gap:
                self._spuv24_weak_release_count += 1
                if self._spuv24_weak_release_count >= self.spuv23_release_rounds:
                    self._reset_weak_gate()
            else:
                self._spuv24_weak_release_count = 0
        elif candidate is not None:
            if candidate == self._spuv24_pending_weak:
                self._spuv24_weak_confirm_count += 1
            else:
                self._spuv24_pending_weak = candidate
                self._spuv24_weak_confirm_count = 1
            if (
                    self._spuv24_weak_confirm_count
                    >= self.spuv24_weak_confirm_rounds):
                self._spuv24_weak_active = True
                self._spuv24_current_weak = candidate
                self._spuv24_weak_release_count = 0
        else:
            self._spuv24_pending_weak = None
            self._spuv24_weak_confirm_count = 0

        self._spuv23_fairness_active = self._spuv24_weak_active
        self._spuv23_current_weak = self._spuv24_current_weak
        self._spuv23_weak_clients = [
            self._spuv24_weak_active
            and index == self._spuv24_current_weak
            for index in range(len(means))
        ]
        ema_values = self._spuv21_site_dice_ema
        _, ema_overall = self._audited_ea(ema_values, counts)
        deficits = [max(0.0, ema_overall - value) for value in ema_values]
        max_deficit = max(deficits, default=0.0)
        self._spuv23_weakness = [
            deficit / max(max_deficit, self.spu_eps) if is_weak else 0.0
            for deficit, is_weak in zip(
                deficits, self._spuv23_weak_clients
            )
        ]
        gap_confidence = min(1.0, max(
            0.0,
            (point_ea - self.spuv24_min_gap)
            / max(self.spuv24_gap_scale, self.spu_eps),
        ))
        self._spuv24_weak_reliability = (
            probability
            * self._spuv23_fold_agreement_value
            * self._spuv23_dispersion_stability
            * gap_confidence
            if self._spuv24_weak_active else 0.0
        )
        self._spuv23_reliability = self._spuv24_weak_reliability
        severity_budget = self.spuv23_budget_high * gap_confidence
        self._spuv23_budget = (
            min(self._spuv23_trust_radius, severity_budget)
            * self._spuv24_weak_reliability
            if self._spuv24_weak_active else 0.0
        )
        # v2-3's prediction compares an absolute EA lower bound. v2-4 uses
        # non-degradation constraints for acceptance instead.
        self._spuv23_pending_prediction = None
        self.last_spu_stats.update({
            'v24_weak_active': self._spuv24_weak_active,
            'v24_candidate_weak': candidate,
            'v24_current_weak': self._spuv24_current_weak,
            'v24_weak_confirm_count': self._spuv24_weak_confirm_count,
            'v24_weak_probability': probability,
            'v24_weak_reliability': self._spuv24_weak_reliability,
            'v24_point_ea': point_ea,
            'v24_min_gap': self.spuv24_min_gap,
        })

    def _update_high_gate(self, site_stats):
        counts = [
            int(stats.get('count', len(loader.dataset)))
            for stats, loader in zip(site_stats, self.loader_list)
        ]
        probabilities = self._bootstrap_high_probabilities(site_stats, counts)
        self._spuv24_high_probabilities = probabilities
        candidate = tuple(
            index for index, probability in enumerate(probabilities)
            if probability >= self.spuv24_high_probability
        )
        if not self._spuv24_weak_active:
            self._reset_high_gate()
            return
        if candidate and candidate == self._spuv24_pending_high:
            self._spuv24_high_confirm_count += 1
        elif candidate:
            self._spuv24_pending_high = candidate
            self._spuv24_high_confirm_count = 1
        else:
            self._reset_high_gate()
            return
        if self._spuv24_high_confirm_count >= self.spuv24_high_confirm_rounds:
            self._spuv24_current_high = candidate

        means = [float(stats['mean']) for stats in site_stats]
        _, overall = self._audited_ea(means, counts)
        excesses = [max(0.0, value - overall) for value in means]
        max_excess = max(excesses, default=0.0)
        self._spuv24_high_clients = [
            index in self._spuv24_current_high
            for index in range(len(means))
        ]
        self._spuv24_highness = [
            excess / max(max_excess, self.spu_eps) if is_high else 0.0
            for excess, is_high in zip(
                excesses, self._spuv24_high_clients
            )
        ]
        self._spuv24_high_reliability = max(
            (probabilities[index] for index in self._spuv24_current_high),
            default=0.0,
        )
        proposed_budget = min(
            self._spuv23_trust_radius,
            self._budget_for_violation(self._spuv21_ea_lower_ema),
        ) * self._spuv24_high_reliability * self.spuv24_high_restraint_ratio
        # Weak-site improvement is lexicographically prior to high-site
        # restraint. The latter may never consume a larger update budget.
        self._spuv24_high_budget = min(
            self._spuv23_budget, proposed_budget
        )

    @staticmethod
    def _audit_constraint_values(site_stats, counts):
        means = np.asarray(
            [float(stats['mean']) for stats in site_stats], dtype=np.float64
        )
        lcbs = np.asarray(
            [float(stats['lcb']) for stats in site_stats], dtype=np.float64
        )
        ucbs = np.asarray(
            [float(stats['ucb']) for stats in site_stats], dtype=np.float64
        )
        weights = np.asarray(counts, dtype=np.float64)
        weights /= weights.sum()
        return {
            'overall': float(np.dot(means, weights)),
            'overall_lcb': float(np.dot(lcbs, weights)),
            'overall_ucb': float(np.dot(ucbs, weights)),
            'worst': float(np.min(means)),
            'worst_lcb': float(np.min(lcbs)),
            'worst_ucb': float(np.min(ucbs)),
        }

    def _apply_nondegradation_constraints(self, site_stats):
        counts = [
            int(stats.get('count', len(loader.dataset)))
            for stats, loader in zip(site_stats, self.loader_list)
        ]
        current = self._audit_constraint_values(site_stats, counts)
        self._spuv24_rolled_back = False
        if self._spuv24_reference is None:
            self._spuv24_reference = current
            self._spuv24_constraint_action = 'initialize'
            return current

        reference = self._spuv24_reference
        overall_decline = (
            current['overall']
            < reference['overall'] - self.spuv24_overall_tolerance
        )
        worst_decline = (
            current['worst']
            < reference['worst'] - self.spuv24_worst_tolerance
        )
        credible_overall_decline = (
            current['overall_ucb']
            < reference['overall_lcb'] - self.spuv24_overall_tolerance
        )
        credible_worst_decline = (
            current['worst_ucb']
            < reference['worst_lcb'] - self.spuv24_worst_tolerance
        )
        credible_violation = (
            credible_overall_decline or credible_worst_decline
        )
        if overall_decline or worst_decline:
            self._spuv23_trust_radius = max(
                self.spuv23_trust_min,
                self._spuv23_trust_radius * self.spuv23_trust_shrink,
            )
            self._spuv23_budget = 0.0
            self._spuv24_high_budget = 0.0
            self._spuv24_constraint_action = 'shrink'

        if (
                credible_violation
                and self.spuv24_rollback_on_violation
                and self._spuv24_pre_sync_state is not None):
            self.global_model.load_state_dict(self._spuv24_pre_sync_state)
            for model in self.sub_model_list:
                model.load_state_dict(self._spuv24_pre_sync_state)
            audit_count = self._spuv2_audit_count
            self._restore_pre_sync_controller()
            # The rejected candidate must not update EMA/dual/gate state. Keep
            # the audit counter monotonic, but force a task-only recovery step.
            self._spuv2_audit_count = audit_count
            self._spuv23_trust_radius = max(
                self.spuv23_trust_min,
                self._spuv23_trust_radius * self.spuv23_trust_shrink,
            )
            self._spuv23_budget = 0.0
            self._spuv23_pending_prediction = None
            self._spuv24_high_budget = 0.0
            self._spuv24_rolled_back = True
            self._spuv24_constraint_action = 'rollback'
            return current

        if not (overall_decline or worst_decline):
            self._spuv24_constraint_action = 'accept'
            if self._spuv24_weak_active:
                self._spuv23_trust_radius = min(
                    self.spuv23_trust_max,
                    self._spuv23_trust_radius * self.spuv23_trust_grow,
                )
        # Every non-credible candidate is accepted. Referencing the latest
        # accepted model avoids an ever-increasing historical-best ratchet.
        self._spuv24_reference = current
        return current

    def _capture_pre_sync_controller(self):
        excluded = {
            '_spuv24_pre_sync_state',
            '_spuv24_pre_sync_controller',
            '_spuv24_reference',
            '_spuv24_constraint_action',
            '_spuv24_rolled_back',
        }
        self._spuv24_pre_sync_controller = {
            key: copy.deepcopy(value)
            for key, value in self.__dict__.items()
            if key.startswith(('_spuv2_', '_spuv21_', '_spuv22_',
                               '_spuv23_', '_spuv24_'))
            and key not in excluded
        }

    def _restore_pre_sync_controller(self):
        if self._spuv24_pre_sync_controller is None:
            return
        for key, value in self._spuv24_pre_sync_controller.items():
            setattr(self, key, copy.deepcopy(value))

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        self._capture_pre_sync_controller()
        self._spuv24_pre_sync_state = {
            key: value.detach().cpu().clone()
            for key, value in self.global_model.state_dict().items()
        }
        super()._sync_global_models(
            dataset_size, dataset_total_size, audit_round
        )
        return self.global_model.state_dict()

    def _after_global_sync(self, audit_round):
        SPUFlexFairV23TrainPublic._after_global_sync(self, audit_round)
        site_stats = self._spuv2_last_audit_site_stats
        self._update_weak_gate(site_stats)
        self._update_high_gate(site_stats)
        constraint_values = self._apply_nondegradation_constraints(site_stats)
        self.last_spu_stats.update({
            'v24_high_probabilities': list(
                self._spuv24_high_probabilities
            ),
            'v24_weak_active': self._spuv24_weak_active,
            'v24_current_weak': self._spuv24_current_weak,
            'v24_weak_confirm_count': self._spuv24_weak_confirm_count,
            'v24_point_ea': self._spuv24_point_ea,
            'v24_high_clients': list(self._spuv24_high_clients),
            'v24_high_confirm_count': self._spuv24_high_confirm_count,
            'v24_high_reliability': self._spuv24_high_reliability,
            'v24_weak_budget': self._spuv23_budget,
            'v24_high_budget': self._spuv24_high_budget,
            'v24_constraint_action': self._spuv24_constraint_action,
            'v24_rolled_back': self._spuv24_rolled_back,
            **{f'v24_{key}': value
               for key, value in constraint_values.items()},
        })
        print('[SPU-FlexFair-v2-4 audit] ' + str({
            key: self.last_spu_stats[key]
            for key in (
                'v24_weak_active', 'v24_current_weak',
                'v24_weak_confirm_count', 'v24_point_ea',
                'v24_high_clients', 'v24_high_probabilities',
                'v24_weak_budget', 'v24_high_budget',
                'v24_overall', 'v24_worst',
                'v24_constraint_action', 'v24_rolled_back',
            )
        }))

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        if not self._spuv23_fairness_active:
            return SPUFlexFairV2TrainPublic._weighted_fairness_gradient(
                self, total_gradient, epoch
            )
        weakness = total_gradient.new_tensor(self._spuv23_weakness)
        highness = total_gradient.new_tensor(self._spuv24_highness)
        coefficients = (
            self._spuv23_reliability * weakness
            + self._spuv24_high_reliability * highness
        )
        return self._fairness_weight(epoch) * coefficients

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
        is_weak = self._spuv23_weak_clients[site_index]
        is_high = self._spuv24_high_clients[site_index]
        projected = False
        task_ratio = 1.0
        fairness_ratio = 0.0
        restraint_ratio = 0.0

        task_norm = self._dot(task_grads, task_grads)
        if is_weak:
            primary = self._tuple_add(fair_grads, safety_grads)
            primary_norm = self._dot(primary, primary)
            if primary_norm > self.spu_eps and task_norm > self.spu_eps:
                primary = self._tuple_scale(
                    primary, math.sqrt(task_norm / primary_norm)
                )
                feasible_task = self._project_nonconflicting(
                    task_grads, primary
                )
                combined = self._tuple_add(
                    feasible_task,
                    self._tuple_scale(primary, self._spuv23_budget),
                )
                projected = self._dot(task_grads, primary) < 0.0
            elif primary_norm > self.spu_eps:
                combined = self._tuple_scale(primary, self._spuv23_budget)
            else:
                combined = task_grads
            fairness_ratio = self._spuv23_budget
        elif is_high:
            fair_norm = self._dot(fair_grads, fair_grads)
            inner = self._dot(task_grads, fair_grads)
            combined = task_grads
            if fair_norm > self.spu_eps and inner > 0.0:
                expanding = self._tuple_scale(
                    fair_grads, inner / fair_norm
                )
                combined = self._tuple_add(
                    task_grads,
                    self._tuple_scale(
                        expanding, -self._spuv24_high_budget
                    ),
                )
                projected = True
                restraint_ratio = self._spuv24_high_budget
            # A worst-site safety direction remains a hard priority even when
            # this site is currently above the weighted mean.
            combined = self._tuple_add(combined, safety_grads)
        else:
            combined = self._tuple_add(task_grads, safety_grads)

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
            'v24_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_spu_stats.setdefault(
            'v24_fairness_ratio', [0.0] * len(self.sub_model_list)
        )[site_index] = fairness_ratio
        self.last_spu_stats.setdefault(
            'v24_high_restraint_ratio', [0.0] * len(self.sub_model_list)
        )[site_index] = restraint_ratio
