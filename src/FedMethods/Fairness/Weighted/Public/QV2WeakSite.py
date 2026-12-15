"""qV2 progress-aware weak-site controller."""

import copy
import math

import torch

from FedMethods.Fairness.Weighted.Public.QV2Audit import QV2Audit


class QV2WeakSite(QV2Audit):
    """Minimize EA within paired Overall/Worst-site Dice constraints."""

    def __init__(self, DataList, SegmentationModel, args):
        self.qv2_weak_q = float(args.qv2_weak_q)
        self.qv2_weak_warmup_rounds = int(args.qv2_weak_warmup_rounds)
        self.qv2_weak_improvement_target = float(args.qv2_weak_improvement_target)
        self.qv2_weak_progress_window = int(args.qv2_weak_progress_window)
        self.qv2_weak_success_rounds = int(args.qv2_weak_success_rounds)
        self.qv2_weak_min_weak_control = float(args.qv2_weak_min_weak_control)
        self.qv2_weak_max_risk_gain = float(args.qv2_weak_max_risk_gain)
        self.qv2_weak_min_active_strength = float(args.qv2_weak_min_active_strength)
        self.qv2_weak_overall_weight = float(args.qv2_weak_overall_weight)
        self.qv2_weak_worst_weight = float(args.qv2_weak_worst_weight)
        self.qv2_weak_ea_weight = float(args.qv2_weak_ea_weight)
        self.qv2_weak_ea_tolerance = float(args.qv2_weak_ea_tolerance)
        self.qv2_weak_score_threshold = float(args.qv2_weak_score_threshold)
        self.qv2_weak_score_patience = int(args.qv2_weak_score_patience)
        self.qv2_weak_rollback_streak_limit = int(
            args.qv2_weak_rollback_streak_limit
        )
        self.qv2_weak_recovery_rounds = int(args.qv2_weak_recovery_rounds)
        super().__init__(DataList, SegmentationModel, args)
        site_count = int(args.site_num)
        self._qv2_weak_previous_site_means = None
        self._qv2_weak_progress_history = [[] for _ in range(site_count)]
        self._qv2_weak_improvement_rate = [None] * site_count
        self._qv2_weak_success_streak = [0] * site_count
        self._qv2_weak_coefficients = [0.0] * site_count
        self._qv2_weak_reference = None
        self._qv2_weak_reference_state = None
        self._qv2_weak_score_streak = 0
        self._qv2_weak_rollback_streak = 0
        self._qv2_weak_recovery_remaining = 0
        self._qv2_weak_max_rollback_streak = 0
        self.args.qv2_weak_variant = (
            'qv2_opt_weak_only_qrisk_windowed_progress_paired_utility_guard_v2'
        )
        self.args.qv2_weak_objective = (
            'minimize_ea_subject_to_overall_and_worst_site_dice'
        )

    @staticmethod
    def _state_copy(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    def _restore_reference(self):
        if self._qv2_weak_reference_state is None:
            return
        self.global_model.load_state_dict(self._qv2_weak_reference_state)
        for model in self.sub_model_list:
            model.load_state_dict(self._qv2_weak_reference_state)

    def _utility_violations(self, current, reference):
        z = self.qv2_audit_confidence_z
        overall = (
            current['overall'] + z * current['overall_se']
            < reference['overall'] - z * reference['overall_se']
            - self.qv2_audit_overall_tolerance
        )
        worst = (
            current['worst'] + z * current['worst_se']
            < reference['worst'] - z * reference['worst_se']
            - self.qv2_audit_worst_tolerance
        )
        return overall, worst

    def _weighted_rollback_score(self, current, reference):
        overall_delta = (
            current['overall'] - reference['overall']
        ) / max(self.qv2_audit_overall_tolerance, self.qv2_opt_eps)
        worst_delta = (
            current['worst'] - reference['worst']
        ) / max(self.qv2_audit_worst_tolerance, self.qv2_opt_eps)
        ea_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv2_weak_ea_tolerance, self.qv2_opt_eps)
        total = max(
            self.qv2_weak_overall_weight
            + self.qv2_weak_worst_weight
            + self.qv2_weak_ea_weight,
            self.qv2_opt_eps,
        )
        score = (
            self.qv2_weak_overall_weight * overall_delta
            + self.qv2_weak_worst_weight * worst_delta
            - self.qv2_weak_ea_weight * ea_delta
        ) / total
        return score

    def _record_progress(self, site_means, accepted):
        if self._qv2_weak_previous_site_means is None:
            self._qv2_weak_previous_site_means = list(site_means)
            return
        for index, (current, previous) in enumerate(zip(
                site_means, self._qv2_weak_previous_site_means)):
            improvement = current - previous
            if not accepted:
                # A rejected update is evidence that recent progress failed.
                improvement = min(0.0, improvement)
            history = self._qv2_weak_progress_history[index]
            history.append(improvement)
            del history[:-self.qv2_weak_progress_window]
            self._qv2_weak_improvement_rate[index] = sum(history) / len(history)
            if accepted and improvement >= self.qv2_weak_improvement_target:
                self._qv2_weak_success_streak[index] += 1
            else:
                self._qv2_weak_success_streak[index] = 0
        if accepted:
            self._qv2_weak_previous_site_means = list(site_means)

    def _update_weak_coefficients(self, current):
        means = current['site_means']
        overall = sum(means) / max(len(means), 1)
        risks = [max(self.qv2_opt_eps, 1.0 - value) for value in means]
        max_risk = max(risks, default=self.qv2_opt_eps)
        deficits = [max(0.0, overall - value) for value in means]
        max_deficit = max(deficits, default=0.0)
        coefficients = []
        stagnation = []
        for index, (risk, deficit) in enumerate(zip(risks, deficits)):
            improvement = self._qv2_weak_improvement_rate[index]
            confirmed = (
                self._qv2_weak_success_streak[index] >= self.qv2_weak_success_rounds
            )
            if improvement is None or not confirmed:
                stalled = 1.0
            else:
                stalled = 1.0 - max(0.0, improvement) / max(
                    self.qv2_weak_improvement_target, self.qv2_opt_eps
                )
                stalled = min(1.0, max(
                    self.qv2_weak_min_weak_control, stalled
                ))
            stagnation.append(stalled)
            weak_deficit = (
                deficit / max(max_deficit, self.qv2_opt_eps)
                if deficit > 0.0 else 0.0
            )
            q_risk = (risk / max(max_risk, self.qv2_opt_eps)) ** self.qv2_weak_q
            coefficients.append(weak_deficit * q_risk * stalled)
        # Keep the absolute progress signal. Renormalizing by the maximum
        # would turn the only weak client back into coefficient 1 every round.
        self._qv2_weak_coefficients = coefficients
        self._qv2_audit_coefficients = list(self._qv2_weak_coefficients)
        self.last_qv2_opt_stats.update({
            'qv2_weak_site_improvement_rate': list(self._qv2_weak_improvement_rate),
            'qv2_weak_success_streak': list(self._qv2_weak_success_streak),
            'qv2_weak_stagnation': stagnation,
            'qv2_weak_coefficients': list(self._qv2_weak_coefficients),
            'qv2_weak_q_risks': [
                (risk / max(max_risk, self.qv2_opt_eps)) ** self.qv2_weak_q
                for risk in risks
            ],
        })

    def _accept_audit(self, current, audit_round):
        self._record_progress(current['site_means'], accepted=True)
        decay = self.qv2_audit_ema_decay
        for index, mean in enumerate(current['site_means']):
            risk = 1.0 - mean
            previous = self._qv2_audit_risk_ema[index]
            self._qv2_audit_risk_ema[index] = (
                risk if previous is None
                else decay * previous + (1.0 - decay) * risk
            )
        self._update_weak_coefficients(current)
        self._qv2_audit_reliability = current['reliability']
        upper = self.qv2_opt_ea_target + self.qv2_opt_ea_hysteresis
        lower = max(0.0, self.qv2_opt_ea_target - self.qv2_opt_ea_hysteresis)
        has_stalled_weak_site = any(
            value > self.qv2_opt_eps for value in self._qv2_weak_coefficients
        )
        if audit_round < self.qv2_weak_warmup_rounds or not has_stalled_weak_site:
            self._qv2_audit_active = False
        elif self._qv2_audit_active:
            self._qv2_audit_active = current['credible_ea'] > lower
        else:
            self._qv2_audit_active = current['credible_ea'] > upper

    def _aggregation_weights(self, dataset_size):
        total = max(sum(dataset_size), self.qv2_opt_eps)
        base_weights = [size / total for size in dataset_size]
        if not self._qv2_audit_active:
            return base_weights
        raw = [
            base * (1.0 + self.qv2_weak_max_risk_gain * weak)
            for base, weak in zip(base_weights, self._qv2_weak_coefficients)
        ]
        candidate = self._normalize_capped(
            raw, self.qv2_opt_max_client_weight, self.qv2_opt_eps
        )
        strength = self._qv2_weak_control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(base_weights, candidate)
        ]
        self.last_qv2_opt_stats.update({
            'qv2_weak_base_weights_weights': base_weights,
            'qv2_weak_qrisk_weights': candidate,
            'qv2_weak_aggregation_strength': strength,
        })
        return weights

    def _qv2_weak_control_strength(self):
        base = self._control_strength()
        if not self._qv2_audit_active or not any(
                value > self.qv2_opt_eps
                for value in self._qv2_weak_coefficients):
            return base
        reliable_floor = (
            self.qv2_weak_min_active_strength * self._qv2_audit_reliability
        )
        return min(1.0, max(base, reliable_floor))

    def _fairness_optimizer_step(
            self, site_index, task_loss, fairness_loss, epoch,
            safety_loss=None):
        model = self.sub_model_list[site_index]
        optimizer = self.optimizer_list[site_index]
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer.zero_grad()
        task_grads = torch.autograd.grad(
            task_loss, parameters, retain_graph=True, allow_unused=True
        )
        fair_grads = torch.autograd.grad(
            fairness_loss, parameters, allow_unused=True
        )
        task_norm = self._dot(task_grads, task_grads)
        fair_norm = self._dot(fair_grads, fair_grads)
        weak_control = self._qv2_weak_coefficients[site_index]
        rho = (
            self._qv2_weak_control_strength() * weak_control
            if fair_norm > self.qv2_opt_eps else 0.0
        )
        projected = False

        if not self._qv2_opt_fairness_active or rho <= self.qv2_opt_eps:
            combined = task_grads
            rho = 0.0
        elif task_norm <= self.qv2_opt_eps:
            combined = fair_grads
            rho = 1.0
        else:
            unit_task = self._scale(task_grads, 1.0 / math.sqrt(task_norm))
            unit_fair = self._scale(fair_grads, 1.0 / math.sqrt(fair_norm))
            inner = self._dot(unit_task, unit_fair)
            feasible_fair = unit_fair
            if inner < 0.0:
                feasible_fair = self._add(unit_fair, unit_task, -inner)
                projected = True
            direction = self._add(
                self._scale(unit_task, 1.0 - rho), feasible_fair, rho
            )
            direction_norm = self._dot(direction, direction)
            combined = (
                task_grads if direction_norm <= self.qv2_opt_eps else
                self._scale(direction, math.sqrt(task_norm / direction_norm))
            )

        for parameter, gradient in zip(parameters, combined):
            parameter.grad = None if gradient is None else gradient.detach().clone()
        torch.nn.utils.clip_grad_norm_(parameters, self.qv2_opt_grad_clip)
        finite = all(
            p.grad is None or torch.isfinite(p.grad).all() for p in parameters
        )
        if finite:
            optimizer.step()
        else:
            optimizer.zero_grad()
        self.last_qv2_opt_stats.setdefault(
            'qv2_weak_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_qv2_opt_stats.setdefault(
            'qv2_weak_effective_fairness_share', [0.0] * len(self.sub_model_list)
        )[site_index] = rho

    def _update_audit_controller(self, site_stats, audit_round):
        current = self._audit_values(site_stats)
        rolled_back = False
        action = 'warmup'
        ea_improved = False
        score = None

        if audit_round < self.qv2_weak_warmup_rounds:
            self._qv2_weak_reference = copy.deepcopy(current)
            self._qv2_weak_reference_state = self._state_copy(self.global_model)
            self._accept_audit(current, audit_round)
        elif self._qv2_weak_reference is None:
            action = 'initialize'
            self._qv2_weak_reference = copy.deepcopy(current)
            self._qv2_weak_reference_state = self._state_copy(self.global_model)
            self._accept_audit(current, audit_round)
        else:
            reference = self._qv2_weak_reference
            overall_violation, worst_violation = self._utility_violations(
                current, reference
            )
            ea_improved = current['credible_ea'] < reference['credible_ea']
            score = self._weighted_rollback_score(current, reference)
            if self._qv2_weak_recovery_remaining > 0:
                self._qv2_weak_score_streak = 0
            elif score < self.qv2_weak_score_threshold:
                self._qv2_weak_score_streak += 1
            else:
                self._qv2_weak_score_streak = 0
            weighted_violation = (
                self._qv2_weak_recovery_remaining == 0
                and
                self._qv2_weak_score_streak >= self.qv2_weak_score_patience
            )
            if overall_violation or worst_violation or weighted_violation:
                rolled_back = True
                action = (
                    'rollback_utility' if overall_violation or worst_violation
                    else 'rollback_weighted_score'
                )
                control_was_active = self._qv2_audit_active
                if control_was_active:
                    self._qv2_audit_trust = max(
                        self.qv2_audit_trust_min,
                        self._qv2_audit_trust * self.qv2_audit_trust_shrink,
                    )
                self._restore_reference()
                self._qv2_weak_score_streak = 0
                self._qv2_weak_rollback_streak += 1
                self._qv2_weak_max_rollback_streak = max(
                    self._qv2_weak_max_rollback_streak,
                    self._qv2_weak_rollback_streak,
                )
                if (
                        self._qv2_weak_rollback_streak
                        >= self.qv2_weak_rollback_streak_limit):
                    self._qv2_weak_recovery_remaining = self.qv2_weak_recovery_rounds
                    self._qv2_weak_rollback_streak = 0
                self._record_progress(current['site_means'], accepted=False)
                self._update_weak_coefficients(reference)
                # The rejected candidate is not a new priority reference, but
                # its credible gap is valid evidence that intervention should
                # resume on the restored model.
                self._qv2_audit_reliability = current['reliability']
                upper = self.qv2_opt_ea_target + self.qv2_opt_ea_hysteresis
                lower = max(
                    0.0, self.qv2_opt_ea_target - self.qv2_opt_ea_hysteresis
                )
                threshold = lower if control_was_active else upper
                self._qv2_audit_active = (
                    audit_round >= self.qv2_weak_warmup_rounds
                    and current['credible_ea'] > threshold
                )
            else:
                action = 'accept_ea_improved' if ea_improved else 'accept'
                self._qv2_weak_rollback_streak = 0
                if self._qv2_weak_recovery_remaining > 0:
                    self._qv2_weak_recovery_remaining -= 1
                self._qv2_audit_trust = min(
                    self.qv2_audit_trust_max,
                    self._qv2_audit_trust * self.qv2_audit_trust_grow,
                )
                self._qv2_weak_reference = copy.deepcopy(current)
                self._qv2_weak_reference_state = self._state_copy(self.global_model)
                self._accept_audit(current, audit_round)

        self._qv2_opt_fairness_active = self._qv2_audit_active
        current.update({
            'action': action,
            'rolled_back': rolled_back,
            'ea_improved': ea_improved,
            'audit_round': audit_round,
        })
        self._qv2_audit_last_audit = current
        self.last_qv2_opt_stats.update({
            'qv2_weak_audit': dict(current),
            'qv2_weak_weighted_score': score,
            'qv2_weak_score_streak': self._qv2_weak_score_streak,
            'qv2_weak_rollback_streak': self._qv2_weak_rollback_streak,
            'qv2_weak_max_rollback_streak': self._qv2_weak_max_rollback_streak,
            'qv2_weak_recovery_remaining': self._qv2_weak_recovery_remaining,
            'qv2_weak_weighted_rollback_enabled': (
                self._qv2_weak_recovery_remaining == 0
            ),
            'qv2_weak_reference': copy.deepcopy(self._qv2_weak_reference),
            'qv2_weak_coefficients': list(self._qv2_weak_coefficients),
            'qv2_weak_site_improvement_rate': list(self._qv2_weak_improvement_rate),
            'qv2_weak_success_streak': list(self._qv2_weak_success_streak),
            'qv2_audit_active': self._qv2_audit_active,
            'qv2_audit_reliability': self._qv2_audit_reliability,
            'qv2_audit_trust': self._qv2_audit_trust,
            'qv2_audit_control_strength': self._control_strength(),
            'qv2_weak_effective_control_strength': self._qv2_weak_control_strength(),
            'audit_scope': self.args.qv2_audit_scope,
        })

    def _after_global_sync(self, audit_round):
        self._update_audit_controller(
            self._audit_global_train_model(), audit_round
        )
        print('[qV2 audit] ' + str(self.last_qv2_opt_stats['qv2_weak_audit']))


