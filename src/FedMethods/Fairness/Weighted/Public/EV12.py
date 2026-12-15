"""EV1-2: weak-client-priority EV1 with asymmetric improvement rates."""

import copy
import math

import torch

from FedMethods.Fairness.Weighted.Public.EV11 import EV11TrainPublic


class EV12TrainPublic(EV11TrainPublic):
    """Improve weak clients strongly while only slowing gap-expanding clients."""

    def __init__(self, DataList, FedAvgModel, args):
        self.ev12_weak_power = float(args.ev12_weak_power)
        self.ev12_max_strong_restraint = float(
            args.ev12_max_strong_restraint
        )
        self.ev12_ea_scale = float(args.ev12_ea_scale)
        self.ev12_ea_acceptance_slack = float(
            args.ev12_ea_acceptance_slack
        )
        self.ev12_warmup_rounds = int(args.ev12_warmup_rounds)
        super().__init__(DataList, FedAvgModel, args)
        self._ev12_weakness = [0.0] * int(args.site_num)
        self._ev12_highness = [0.0] * int(args.site_num)
        self._ev12_reference = None
        self._ev12_reference_state = None
        self.args.ev12_variant = (
            'weak_client_priority_utility_only_rollback_v2'
        )

    def _ea_pressure(self, credible_ea=None):
        if credible_ea is None:
            credible_ea = (
                0.0 if self._ev12_reference is None
                else self._ev12_reference.get('credible_ea', 0.0)
            )
        excess = max(0.0, credible_ea - self.ev1_ea_target)
        return min(1.0, excess / max(self.ev12_ea_scale, self.ev1_eps))

    def _site_restraint(self, site_index):
        if not self._ev11_audit_active:
            return 0.0
        return min(1.0, max(
            0.0,
            self.ev12_max_strong_restraint
            * self._ea_pressure()
            * self._ev11_reliability
            * self._ev11_trust
            * self._ev12_highness[site_index],
        ))

    def _aggregation_weights(self, dataset_size):
        total = max(sum(dataset_size), self.ev1_eps)
        fedavg = [size / total for size in dataset_size]
        if (any(value is None for value in self._ev11_audit_risk_ema)
                or not self._ev11_audit_active):
            return fedavg
        pressure = self._ea_pressure()
        raw = [
            base * math.exp(
                self.ev1_aggregation_beta * pressure * weakness
            )
            for base, weakness in zip(fedavg, self._ev12_weakness)
        ]
        candidate = self._normalize_capped(
            raw, self.ev1_max_client_weight, self.ev1_eps
        )
        strength = self._control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(fedavg, candidate)
        ]
        self.last_ev1_stats.update({
            'ev12_fedavg_weights': fedavg,
            'ev12_weak_candidate_weights': candidate,
            'ev12_aggregation_strength': strength,
            'ev12_aggregation_pressure': pressure,
        })
        return weights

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
        rho = self._control_strength() if fair_norm > self.ev1_eps else 0.0
        restraint = self._site_restraint(site_index)
        projected = False

        if not self._ev1_fairness_active:
            combined = task_grads
            rho = 0.0
            restraint = 0.0
        elif fair_norm <= self.ev1_eps or rho <= self.ev1_eps:
            # Strong clients keep learning, but more slowly when their task
            # update would otherwise keep widening the audited site gap.
            combined = self._scale(task_grads, 1.0 - restraint)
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
            task_share = (1.0 - rho) * (1.0 - restraint)
            direction = self._add(
                self._scale(unit_task, task_share), feasible_fair, rho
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
            'ev12_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_ev1_stats.setdefault(
            'ev12_effective_fairness_share', [0.0] * len(self.sub_model_list)
        )[site_index] = rho
        self.last_ev1_stats.setdefault(
            'ev12_strong_restraint', [0.0] * len(self.sub_model_list)
        )[site_index] = restraint

    @staticmethod
    def _state_copy(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    def _restore_reference(self):
        if self._ev12_reference_state is None:
            return
        self.global_model.load_state_dict(self._ev12_reference_state)
        for model in self.sub_model_list:
            model.load_state_dict(self._ev12_reference_state)

    def _set_site_priorities(self, current):
        means = current['site_means']
        best = max(means)
        worst = min(means)
        gap = max(best - worst, self.ev1_eps)
        weakness = [max(0.0, (best - value) / gap) for value in means]
        highness = [max(0.0, (value - worst) / gap) for value in means]
        powered = [value ** self.ev12_weak_power for value in weakness]
        maximum = max(powered, default=0.0)
        self._ev12_weakness = [
            value / max(maximum, self.ev1_eps) for value in powered
        ]
        self._ev12_highness = highness
        self._ev11_audit_coefficients = list(self._ev12_weakness)

    def _update_risk_state(self, current):
        decay = self.ev11_audit_ema_decay
        for index, mean in enumerate(current['site_means']):
            risk = 1.0 - mean
            previous = self._ev11_audit_risk_ema[index]
            self._ev11_audit_risk_ema[index] = (
                risk if previous is None
                else decay * previous + (1.0 - decay) * risk
            )
        self._set_site_priorities(current)
        self._ev11_reliability = current['reliability']

    def _update_gate(self, current, audit_round):
        upper = self.ev1_ea_target + self.ev1_ea_hysteresis
        lower = max(0.0, self.ev1_ea_target - self.ev1_ea_hysteresis)
        if audit_round < self.ev1_warmup:
            self._ev11_audit_active = False
        elif self._ev11_audit_active:
            self._ev11_audit_active = current['credible_ea'] > lower
        else:
            self._ev11_audit_active = current['credible_ea'] > upper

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

    def _update_audit_controller(self, site_stats, audit_round):
        current = self._audit_values(site_stats)
        rolled_back = False
        action = 'warmup'
        ea_improved = False

        # Low EA before convergence only means that every client is bad.
        if audit_round < self.ev12_warmup_rounds:
            self._ev12_reference = copy.deepcopy(current)
            self._ev12_reference_state = self._state_copy(self.global_model)
            self._update_risk_state(current)
            self._ev11_audit_active = False
        elif self._ev12_reference is None:
            action = 'initialize'
            self._ev12_reference = copy.deepcopy(current)
            self._ev12_reference_state = self._state_copy(self.global_model)
            self._update_risk_state(current)
            self._update_gate(current, audit_round)
        else:
            reference = self._ev12_reference
            overall_violation, worst_violation = self._utility_violations(
                current, reference
            )
            ea_improved = (
                current['credible_ea']
                < reference['credible_ea'] - self.ev12_ea_acceptance_slack
            )
            if overall_violation or worst_violation:
                rolled_back = True
                action = 'rollback_utility'
                self._ev11_trust = max(
                    self.ev11_trust_min,
                    self._ev11_trust * self.ev11_trust_shrink,
                )
                self._restore_reference()
            else:
                action = 'accept_improved' if ea_improved else 'accept_progress'
                if ea_improved:
                    self._ev11_trust = min(
                        self.ev11_trust_max,
                        self._ev11_trust * self.ev11_trust_grow,
                    )
                self._ev12_reference = copy.deepcopy(current)
                self._ev12_reference_state = self._state_copy(self.global_model)
                self._update_risk_state(current)
                self._update_gate(current, audit_round)

        self._ev1_fairness_active = self._ev11_audit_active
        current.update({
            'action': action,
            'rolled_back': rolled_back,
            'ea_improved': ea_improved,
            'audit_round': audit_round,
        })
        self._ev11_last_audit = current
        self.last_ev1_stats.update({
            'ev12_audit': dict(current),
            'ev12_reference': copy.deepcopy(self._ev12_reference),
            'ev12_weakness': list(self._ev12_weakness),
            'ev12_highness': list(self._ev12_highness),
            'ev12_ea_pressure': self._ea_pressure(current['credible_ea']),
            'ev11_audit_active': self._ev11_audit_active,
            'ev11_audit_risk_ema': list(self._ev11_audit_risk_ema),
            'ev11_audit_coefficients': list(self._ev12_weakness),
            'ev11_reliability': self._ev11_reliability,
            'ev11_trust': self._ev11_trust,
            'ev11_control_strength': self._control_strength(),
            'audit_scope': self.args.ev11_audit_scope,
        })

    def _after_global_sync(self, audit_round):
        self._update_audit_controller(
            self._audit_global_train_model(), audit_round
        )
        print('[EV1-2 audit] ' + str(self.last_ev1_stats['ev12_audit']))
