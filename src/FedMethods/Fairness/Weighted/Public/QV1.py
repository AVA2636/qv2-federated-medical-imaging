"""qV1: EV1 with weak-only q-risk and progress-aware control."""

import copy
import math

import torch

from FedMethods.Fairness.Weighted.Public.EV11 import EV11TrainPublic


class QV1TrainPublic(EV11TrainPublic):
    """Minimize EA within paired Overall/Worst-site Dice constraints."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv1_q = float(args.qv1_q)
        self.qv1_warmup_rounds = int(args.qv1_warmup_rounds)
        self.qv1_improvement_target = float(args.qv1_improvement_target)
        self.qv1_progress_window = int(args.qv1_progress_window)
        self.qv1_success_rounds = int(args.qv1_success_rounds)
        self.qv1_min_weak_control = float(args.qv1_min_weak_control)
        self.qv1_max_risk_gain = float(args.qv1_max_risk_gain)
        self.qv1_min_active_strength = float(args.qv1_min_active_strength)
        self.qv1_overall_weight = float(args.qv1_overall_weight)
        self.qv1_worst_weight = float(args.qv1_worst_weight)
        self.qv1_ea_weight = float(args.qv1_ea_weight)
        self.qv1_ea_tolerance = float(args.qv1_ea_tolerance)
        self.qv1_score_threshold = float(args.qv1_score_threshold)
        self.qv1_score_patience = int(args.qv1_score_patience)
        self.qv1_rollback_streak_limit = int(
            args.qv1_rollback_streak_limit
        )
        self.qv1_recovery_rounds = int(args.qv1_recovery_rounds)
        super().__init__(DataList, FedAvgModel, args)
        site_count = int(args.site_num)
        self._qv1_previous_site_means = None
        self._qv1_progress_history = [[] for _ in range(site_count)]
        self._qv1_improvement_rate = [None] * site_count
        self._qv1_success_streak = [0] * site_count
        self._qv1_weak_coefficients = [0.0] * site_count
        self._qv1_reference = None
        self._qv1_reference_state = None
        self._qv1_score_streak = 0
        self._qv1_rollback_streak = 0
        self._qv1_recovery_remaining = 0
        self._qv1_max_rollback_streak = 0
        self.args.qv1_variant = (
            'ev1_weak_only_qrisk_windowed_progress_paired_utility_guard_v2'
        )
        self.args.qv1_objective = (
            'minimize_ea_subject_to_overall_and_worst_site_dice'
        )

    @staticmethod
    def _state_copy(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    def _restore_reference(self):
        if self._qv1_reference_state is None:
            return
        self.global_model.load_state_dict(self._qv1_reference_state)
        for model in self.sub_model_list:
            model.load_state_dict(self._qv1_reference_state)

    def _utility_violations(self, current, reference):
        z = self.ev11_confidence_z
        overall = (
            current['overall'] + z * current['overall_se']
            < reference['overall'] - z * reference['overall_se']
            - self.ev11_overall_tolerance
        )
        worst = (
            current['worst'] + z * current['worst_se']
            < reference['worst'] - z * reference['worst_se']
            - self.ev11_worst_tolerance
        )
        return overall, worst

    def _weighted_rollback_score(self, current, reference):
        overall_delta = (
            current['overall'] - reference['overall']
        ) / max(self.ev11_overall_tolerance, self.ev1_eps)
        worst_delta = (
            current['worst'] - reference['worst']
        ) / max(self.ev11_worst_tolerance, self.ev1_eps)
        ea_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        total = max(
            self.qv1_overall_weight
            + self.qv1_worst_weight
            + self.qv1_ea_weight,
            self.ev1_eps,
        )
        score = (
            self.qv1_overall_weight * overall_delta
            + self.qv1_worst_weight * worst_delta
            - self.qv1_ea_weight * ea_delta
        ) / total
        return score

    def _record_progress(self, site_means, accepted):
        if self._qv1_previous_site_means is None:
            self._qv1_previous_site_means = list(site_means)
            return
        for index, (current, previous) in enumerate(zip(
                site_means, self._qv1_previous_site_means)):
            improvement = current - previous
            if not accepted:
                # A rejected update is evidence that recent progress failed.
                improvement = min(0.0, improvement)
            history = self._qv1_progress_history[index]
            history.append(improvement)
            del history[:-self.qv1_progress_window]
            self._qv1_improvement_rate[index] = sum(history) / len(history)
            if accepted and improvement >= self.qv1_improvement_target:
                self._qv1_success_streak[index] += 1
            else:
                self._qv1_success_streak[index] = 0
        if accepted:
            self._qv1_previous_site_means = list(site_means)

    def _update_weak_coefficients(self, current):
        means = current['site_means']
        overall = sum(means) / max(len(means), 1)
        risks = [max(self.ev1_eps, 1.0 - value) for value in means]
        max_risk = max(risks, default=self.ev1_eps)
        deficits = [max(0.0, overall - value) for value in means]
        max_deficit = max(deficits, default=0.0)
        coefficients = []
        stagnation = []
        for index, (risk, deficit) in enumerate(zip(risks, deficits)):
            improvement = self._qv1_improvement_rate[index]
            confirmed = (
                self._qv1_success_streak[index] >= self.qv1_success_rounds
            )
            if improvement is None or not confirmed:
                stalled = 1.0
            else:
                stalled = 1.0 - max(0.0, improvement) / max(
                    self.qv1_improvement_target, self.ev1_eps
                )
                stalled = min(1.0, max(
                    self.qv1_min_weak_control, stalled
                ))
            stagnation.append(stalled)
            weak_deficit = (
                deficit / max(max_deficit, self.ev1_eps)
                if deficit > 0.0 else 0.0
            )
            q_risk = (risk / max(max_risk, self.ev1_eps)) ** self.qv1_q
            coefficients.append(weak_deficit * q_risk * stalled)
        # Keep the absolute progress signal. Renormalizing by the maximum
        # would turn the only weak client back into coefficient 1 every round.
        self._qv1_weak_coefficients = coefficients
        self._ev11_audit_coefficients = list(self._qv1_weak_coefficients)
        self.last_ev1_stats.update({
            'qv1_site_improvement_rate': list(self._qv1_improvement_rate),
            'qv1_success_streak': list(self._qv1_success_streak),
            'qv1_stagnation': stagnation,
            'qv1_weak_coefficients': list(self._qv1_weak_coefficients),
            'qv1_q_risks': [
                (risk / max(max_risk, self.ev1_eps)) ** self.qv1_q
                for risk in risks
            ],
        })

    def _accept_audit(self, current, audit_round):
        self._record_progress(current['site_means'], accepted=True)
        decay = self.ev11_audit_ema_decay
        for index, mean in enumerate(current['site_means']):
            risk = 1.0 - mean
            previous = self._ev11_audit_risk_ema[index]
            self._ev11_audit_risk_ema[index] = (
                risk if previous is None
                else decay * previous + (1.0 - decay) * risk
            )
        self._update_weak_coefficients(current)
        self._ev11_reliability = current['reliability']
        upper = self.ev1_ea_target + self.ev1_ea_hysteresis
        lower = max(0.0, self.ev1_ea_target - self.ev1_ea_hysteresis)
        has_stalled_weak_site = any(
            value > self.ev1_eps for value in self._qv1_weak_coefficients
        )
        if audit_round < self.qv1_warmup_rounds or not has_stalled_weak_site:
            self._ev11_audit_active = False
        elif self._ev11_audit_active:
            self._ev11_audit_active = current['credible_ea'] > lower
        else:
            self._ev11_audit_active = current['credible_ea'] > upper

    def _aggregation_weights(self, dataset_size):
        total = max(sum(dataset_size), self.ev1_eps)
        fedavg = [size / total for size in dataset_size]
        if not self._ev11_audit_active:
            return fedavg
        raw = [
            base * (1.0 + self.qv1_max_risk_gain * weak)
            for base, weak in zip(fedavg, self._qv1_weak_coefficients)
        ]
        candidate = self._normalize_capped(
            raw, self.ev1_max_client_weight, self.ev1_eps
        )
        strength = self._qv1_control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(fedavg, candidate)
        ]
        self.last_ev1_stats.update({
            'qv1_fedavg_weights': fedavg,
            'qv1_weak_qrisk_weights': candidate,
            'qv1_aggregation_strength': strength,
        })
        return weights

    def _qv1_control_strength(self):
        base = self._control_strength()
        if not self._ev11_audit_active or not any(
                value > self.ev1_eps
                for value in self._qv1_weak_coefficients):
            return base
        reliable_floor = (
            self.qv1_min_active_strength * self._ev11_reliability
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
        weak_control = self._qv1_weak_coefficients[site_index]
        rho = (
            self._qv1_control_strength() * weak_control
            if fair_norm > self.ev1_eps else 0.0
        )
        projected = False

        if not self._ev1_fairness_active or rho <= self.ev1_eps:
            combined = task_grads
            rho = 0.0
        elif task_norm <= self.ev1_eps:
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
                task_grads if direction_norm <= self.ev1_eps else
                self._scale(direction, math.sqrt(task_norm / direction_norm))
            )

        for parameter, gradient in zip(parameters, combined):
            parameter.grad = None if gradient is None else gradient.detach().clone()
        torch.nn.utils.clip_grad_norm_(parameters, self.ev1_grad_clip)
        finite = all(
            p.grad is None or torch.isfinite(p.grad).all() for p in parameters
        )
        if finite:
            optimizer.step()
        else:
            optimizer.zero_grad()
        self.last_ev1_stats.setdefault(
            'qv1_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_ev1_stats.setdefault(
            'qv1_effective_fairness_share', [0.0] * len(self.sub_model_list)
        )[site_index] = rho

    def _update_audit_controller(self, site_stats, audit_round):
        current = self._audit_values(site_stats)
        rolled_back = False
        action = 'warmup'
        ea_improved = False
        score = None

        if audit_round < self.qv1_warmup_rounds:
            self._qv1_reference = copy.deepcopy(current)
            self._qv1_reference_state = self._state_copy(self.global_model)
            self._accept_audit(current, audit_round)
        elif self._qv1_reference is None:
            action = 'initialize'
            self._qv1_reference = copy.deepcopy(current)
            self._qv1_reference_state = self._state_copy(self.global_model)
            self._accept_audit(current, audit_round)
        else:
            reference = self._qv1_reference
            overall_violation, worst_violation = self._utility_violations(
                current, reference
            )
            ea_improved = current['credible_ea'] < reference['credible_ea']
            score = self._weighted_rollback_score(current, reference)
            if self._qv1_recovery_remaining > 0:
                self._qv1_score_streak = 0
            elif score < self.qv1_score_threshold:
                self._qv1_score_streak += 1
            else:
                self._qv1_score_streak = 0
            weighted_violation = (
                self._qv1_recovery_remaining == 0
                and
                self._qv1_score_streak >= self.qv1_score_patience
            )
            if overall_violation or worst_violation or weighted_violation:
                rolled_back = True
                action = (
                    'rollback_utility' if overall_violation or worst_violation
                    else 'rollback_weighted_score'
                )
                control_was_active = self._ev11_audit_active
                if control_was_active:
                    self._ev11_trust = max(
                        self.ev11_trust_min,
                        self._ev11_trust * self.ev11_trust_shrink,
                    )
                self._restore_reference()
                self._qv1_score_streak = 0
                self._qv1_rollback_streak += 1
                self._qv1_max_rollback_streak = max(
                    self._qv1_max_rollback_streak,
                    self._qv1_rollback_streak,
                )
                if (
                        self._qv1_rollback_streak
                        >= self.qv1_rollback_streak_limit):
                    self._qv1_recovery_remaining = self.qv1_recovery_rounds
                    self._qv1_rollback_streak = 0
                self._record_progress(current['site_means'], accepted=False)
                self._update_weak_coefficients(reference)
                # The rejected candidate is not a new priority reference, but
                # its credible gap is valid evidence that intervention should
                # resume on the restored model.
                self._ev11_reliability = current['reliability']
                upper = self.ev1_ea_target + self.ev1_ea_hysteresis
                lower = max(
                    0.0, self.ev1_ea_target - self.ev1_ea_hysteresis
                )
                threshold = lower if control_was_active else upper
                self._ev11_audit_active = (
                    audit_round >= self.qv1_warmup_rounds
                    and current['credible_ea'] > threshold
                )
            else:
                action = 'accept_ea_improved' if ea_improved else 'accept'
                self._qv1_rollback_streak = 0
                if self._qv1_recovery_remaining > 0:
                    self._qv1_recovery_remaining -= 1
                self._ev11_trust = min(
                    self.ev11_trust_max,
                    self._ev11_trust * self.ev11_trust_grow,
                )
                self._qv1_reference = copy.deepcopy(current)
                self._qv1_reference_state = self._state_copy(self.global_model)
                self._accept_audit(current, audit_round)

        self._ev1_fairness_active = self._ev11_audit_active
        current.update({
            'action': action,
            'rolled_back': rolled_back,
            'ea_improved': ea_improved,
            'audit_round': audit_round,
        })
        self._ev11_last_audit = current
        self.last_ev1_stats.update({
            'qv1_audit': dict(current),
            'qv1_weighted_score': score,
            'qv1_score_streak': self._qv1_score_streak,
            'qv1_rollback_streak': self._qv1_rollback_streak,
            'qv1_max_rollback_streak': self._qv1_max_rollback_streak,
            'qv1_recovery_remaining': self._qv1_recovery_remaining,
            'qv1_weighted_rollback_enabled': (
                self._qv1_recovery_remaining == 0
            ),
            'qv1_reference': copy.deepcopy(self._qv1_reference),
            'qv1_weak_coefficients': list(self._qv1_weak_coefficients),
            'qv1_site_improvement_rate': list(self._qv1_improvement_rate),
            'qv1_success_streak': list(self._qv1_success_streak),
            'ev11_audit_active': self._ev11_audit_active,
            'ev11_reliability': self._ev11_reliability,
            'ev11_trust': self._ev11_trust,
            'ev11_control_strength': self._control_strength(),
            'qv1_effective_control_strength': self._qv1_control_strength(),
            'audit_scope': self.args.ev11_audit_scope,
        })

    def _after_global_sync(self, audit_round):
        self._update_audit_controller(
            self._audit_global_train_model(), audit_round
        )
        print('[qV1 audit] ' + str(self.last_ev1_stats['qv1_audit']))
