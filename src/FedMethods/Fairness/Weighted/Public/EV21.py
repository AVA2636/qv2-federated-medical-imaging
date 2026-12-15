"""EV2-1: audited fairness-first EV2 with persistent weak-site control."""

import math

import torch
import torch.nn.functional as F

from FedMethods.Fairness.Weighted.Public.EV2 import EV2TrainPublic
from FedMethods.FedRequirements import bce_dice


class EV21TrainPublic(EV2TrainPublic):
    """Use one global-model audit to control local fairness and aggregation."""

    def __init__(self, DataList, FedAvgModel, args):
        self.ev21_fairness_ratio = float(args.ev21_fairness_ratio)
        self.ev21_audit_ema_decay = float(args.ev21_audit_ema_decay)
        self.ev21_mixture_decay = float(args.ev21_mixture_decay)
        self.ev21_confidence_z = float(args.ev21_confidence_z)
        self.ev21_trust_initial = float(args.ev21_trust_initial)
        self.ev21_trust_min = float(args.ev21_trust_min)
        self.ev21_trust_max = float(args.ev21_trust_max)
        self.ev21_trust_grow = float(args.ev21_trust_grow)
        self.ev21_trust_shrink = float(args.ev21_trust_shrink)
        self.ev21_overall_tolerance = float(args.ev21_overall_tolerance)
        self.ev21_worst_tolerance = float(args.ev21_worst_tolerance)
        super().__init__(DataList, FedAvgModel, args)
        self._ev21_audit_risk_ema = [None] * int(args.site_num)
        self._ev21_audit_active = None
        self._ev21_audit_coefficients = None
        self._ev21_reliability = 0.0
        self._ev21_trust = self.ev21_trust_initial
        self._ev21_reference = None
        self._ev21_pre_sync_state = None
        self._ev21_last_audit = None
        self.args.ev21_variant = (
            'global_audit_aligned_gradient_signed_server_trust_v2'
        )
        self.args.ev21_audit_scope = (
            'same_global_model_on_client_training_data_no_test_feedback'
        )

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        if not full_batch:
            return probe_losses.new_zeros(()), torch.zeros_like(probe_losses)
        weights = sample_counts / sample_counts.sum().clamp_min(self.ev1_eps)
        mean_risk = (weights * probe_losses).sum()
        deviations = probe_losses - mean_risk
        variance_penalty = deviations.pow(2).sum()
        temperature = max(self.ev1_temperature, self.ev1_eps)
        smooth_worst = temperature * torch.logsumexp(
            deviations / temperature, dim=0
        )
        penalty = variance_penalty + self.ev1_worst_weight * smooth_worst
        raw_gradient = torch.autograd.grad(penalty, probe_losses)[0].detach()
        gradient = raw_gradient.clamp_min(0.0)

        point_gap = float(deviations.detach().abs().max().cpu())
        if self._ev21_audit_active is None:
            upper = self.ev1_ea_target + self.ev1_ea_hysteresis
            lower = max(0.0, self.ev1_ea_target - self.ev1_ea_hysteresis)
            if epoch < self.ev1_warmup:
                self._ev1_fairness_active = False
            elif self._ev1_fairness_active:
                self._ev1_fairness_active = point_gap > lower
            else:
                self._ev1_fairness_active = point_gap > upper
        else:
            self._ev1_fairness_active = self._ev21_audit_active
            if self._ev21_audit_coefficients is not None:
                gradient = probe_losses.new_tensor(
                    self._ev21_audit_coefficients
                )
        if not self._ev1_fairness_active:
            gradient = torch.zeros_like(gradient)

        self._update_risk_ema(probe_losses.detach().cpu().tolist())
        self.last_ev1_stats.update({
            'fairness_active': self._ev1_fairness_active,
            'site_dice_risks': probe_losses.detach().cpu().tolist(),
            'weighted_mean_risk': float(mean_risk.detach().cpu()),
            'risk_gap': point_gap,
            'risk_gap_target': self.ev1_ea_target,
            'weakest_site': int(torch.argmax(probe_losses.detach()).cpu()),
            'flexfair_variance': float(variance_penalty.detach().cpu()),
            'smooth_worst_risk': float(smooth_worst.detach().cpu()),
            'one_sided_coefficients': gradient.cpu().tolist(),
            'gate_source': (
                'global_train_audit' if self._ev21_audit_active is not None
                else 'local_probe_warmup'
            ),
        })
        return penalty.detach(), gradient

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
        rho = 0.0
        projected = False
        if (not self._ev1_fairness_active or fair_norm <= self.ev1_eps):
            combined = task_grads
        elif task_norm <= self.ev1_eps:
            combined = fair_grads
            rho = 1.0
        else:
            unit_task = self._scale(task_grads, 1.0 / math.sqrt(task_norm))
            unit_fair = self._scale(fair_grads, 1.0 / math.sqrt(fair_norm))
            if self._dot(unit_task, unit_fair) < 0.0:
                unit_task = self._add(
                    unit_task, unit_fair,
                    -self._dot(unit_task, unit_fair),
                )
                projected = True
            rho = (
                self.ev21_fairness_ratio
                * self._ev21_reliability
                * self._ev21_trust
            )
            direction = self._add(
                self._scale(unit_task, 1.0 - rho), unit_fair, rho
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
            'ev21_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_ev1_stats.setdefault(
            'ev21_fairness_ratio', [0.0] * len(self.sub_model_list)
        )[site_index] = rho

    def _risk_source(self):
        if not any(value is None for value in self._ev21_audit_risk_ema):
            return list(self._ev21_audit_risk_ema), 'global_train_audit'
        return list(self._ev1_risk_ema), 'local_probe_fallback'

    def _update_afl_mixture(self, fedavg):
        risks, source = self._risk_source()
        weakest = max(range(len(risks)), key=risks.__getitem__)
        changed = (
            self._ev2_weakest_site is not None
            and weakest != self._ev2_weakest_site
        )
        if self._ev2_afl_mixture is None:
            self._ev2_afl_mixture = list(fedavg)
        else:
            decay = self.ev21_mixture_decay
            self._ev2_afl_mixture = [
                (1.0 - decay) * current + decay * base
                for current, base in zip(self._ev2_afl_mixture, fedavg)
            ]
        maximum = max(risks)
        raw = [
            weight * math.exp(
                self.ev2_afl_eta * self._ev21_reliability * (risk - maximum)
            )
            for weight, risk in zip(self._ev2_afl_mixture, risks)
        ]
        self._ev2_afl_mixture = self._normalize_capped(
            raw, self.ev1_max_client_weight, self.ev1_eps
        )
        self._ev2_weakest_site = weakest
        self.last_ev1_stats['ev21_risk_source'] = source
        return changed

    def _aggregation_weights(self, dataset_size):
        fedavg = self._normalize(dataset_size, self.ev1_eps)
        risks, source = self._risk_source()
        ready = not any(value is None for value in risks)
        if not ready:
            return fedavg
        center = sum(
            weight * risk for weight, risk in zip(fedavg, risks)
        )
        temperature = max(
            self.ev1_aggregation_temperature, self.ev1_eps
        )
        # Signed scores raise weak-site influence and restrain strong-site
        # dominance without making a strong client optimize a worse loss.
        scores = [
            min(2.0, max(-2.0, (risk - center) / temperature))
            for risk in risks
        ]
        ev1_weights = self._normalize_capped([
            weight * math.exp(self.ev1_aggregation_beta * score)
            for weight, score in zip(fedavg, scores)
        ], self.ev1_max_client_weight, self.ev1_eps)
        self._update_afl_mixture(fedavg)
        blend = self.ev2_afl_blend * self._ev21_reliability * self._ev21_trust
        candidate = [
            (1.0 - blend) * ev1 + blend * afl
            for ev1, afl in zip(ev1_weights, self._ev2_afl_mixture)
        ]
        weights = self._guard_downweighting(candidate, fedavg)
        self.last_ev1_stats.update({
            'ev21_risk_source': source,
            'ev21_afl_mixture': list(self._ev2_afl_mixture),
            'ev21_aggregation_weights': list(weights),
            'ev21_effective_afl_blend': blend,
            'ev21_reliability': self._ev21_reliability,
            'ev21_trust': self._ev21_trust,
        })
        return weights

    @staticmethod
    def _score_stats(scores):
        values = torch.tensor(scores, dtype=torch.float64)
        count = int(values.numel())
        mean = float(values.mean()) if count else 0.0
        variance = float(values.var(unbiased=True)) if count > 1 else 0.0
        se = math.sqrt(max(variance, 0.0) / max(count, 1))
        return {'mean': mean, 'se': se, 'count': count}

    def _audit_global_train_model(self):
        was_training = self.global_model.training
        self.global_model.eval()
        site_stats = []
        with torch.no_grad():
            for loader in self.loader_list:
                scores = []
                audit_loader = torch.utils.data.DataLoader(
                    loader.dataset,
                    batch_size=loader.batch_size,
                    shuffle=False,
                    num_workers=self.args.num_workers,
                    pin_memory=True,
                )
                for images, masks in audit_loader:
                    images = images.cuda().float()
                    masks = masks.cuda().float()
                    predictions = self.global_model(images)
                    predictions = F.interpolate(
                        predictions, size=masks.shape[1:], mode='bilinear',
                        align_corners=True,
                    )[:, 0, :, :]
                    for prediction, mask in zip(predictions, masks):
                        _, dice_loss = bce_dice(
                            prediction.unsqueeze(0), mask.unsqueeze(0)
                        )
                        scores.append(1.0 - float(dice_loss.detach().cpu()))
                site_stats.append(self._score_stats(scores))
        self.global_model.train(was_training)
        return site_stats

    def _audit_values(self, site_stats):
        counts = [stats['count'] for stats in site_stats]
        total = max(sum(counts), 1)
        weights = [count / total for count in counts]
        means = [stats['mean'] for stats in site_stats]
        overall = sum(w * value for w, value in zip(weights, means))
        overall_se = math.sqrt(sum(
            (weight * stats['se']) ** 2
            for weight, stats in zip(weights, site_stats)
        ))
        worst_index = min(range(len(means)), key=means.__getitem__)
        ea = max(abs(value - overall) for value in means)
        uncertainty = self.ev21_confidence_z * (
            site_stats[worst_index]['se'] + overall_se
        )
        reliability = ea / max(ea + uncertainty, self.ev1_eps)
        return {
            'overall': overall,
            'overall_se': overall_se,
            'worst': means[worst_index],
            'worst_se': site_stats[worst_index]['se'],
            'worst_site': worst_index,
            'ea': ea,
            'reliability': min(1.0, max(0.0, reliability)),
        }

    def _update_audit_controller(self, site_stats):
        current = self._audit_values(site_stats)
        action = 'initialize'
        rolled_back = False
        if self._ev21_reference is not None:
            reference = self._ev21_reference
            z = self.ev21_confidence_z
            overall_violation = (
                current['overall'] + z * current['overall_se']
                < reference['overall'] - z * reference['overall_se']
                - self.ev21_overall_tolerance
            )
            worst_violation = (
                current['worst'] + z * current['worst_se']
                < reference['worst'] - z * reference['worst_se']
                - self.ev21_worst_tolerance
            )
            if overall_violation or worst_violation:
                self._ev21_trust = max(
                    self.ev21_trust_min,
                    self._ev21_trust * self.ev21_trust_shrink,
                )
                action = 'rollback'
                rolled_back = True
                if self._ev21_pre_sync_state is not None:
                    self.global_model.load_state_dict(self._ev21_pre_sync_state)
                    for model in self.sub_model_list:
                        model.load_state_dict(self._ev21_pre_sync_state)
            else:
                self._ev21_trust = min(
                    self.ev21_trust_max,
                    self._ev21_trust * self.ev21_trust_grow,
                )
                self._ev21_reference = current
                action = 'accept'
        else:
            self._ev21_reference = current
        if not rolled_back:
            decay = self.ev21_audit_ema_decay
            for index, stats in enumerate(site_stats):
                risk = 1.0 - stats['mean']
                previous = self._ev21_audit_risk_ema[index]
                self._ev21_audit_risk_ema[index] = (
                    risk if previous is None
                    else decay * previous + (1.0 - decay) * risk
                )
            self._ev21_reliability = current['reliability']
            counts = [stats['count'] for stats in site_stats]
            total = max(sum(counts), 1)
            weights = [count / total for count in counts]
            risk_center = sum(
                weight * risk for weight, risk in zip(
                    weights, self._ev21_audit_risk_ema
                )
            )
            deficits = [
                max(0.0, risk - risk_center)
                for risk in self._ev21_audit_risk_ema
            ]
            maximum = max(deficits, default=0.0)
            self._ev21_audit_coefficients = [
                value / max(maximum, self.ev1_eps)
                for value in deficits
            ]
            credible_gap = current['ea'] * current['reliability']
            upper = self.ev1_ea_target + self.ev1_ea_hysteresis
            lower = max(0.0, self.ev1_ea_target - self.ev1_ea_hysteresis)
            if self._ev21_audit_active:
                self._ev21_audit_active = credible_gap > lower
            else:
                self._ev21_audit_active = credible_gap > upper
            current['credible_ea'] = credible_gap
        current.update({'action': action, 'rolled_back': rolled_back})
        self._ev21_last_audit = current
        self.last_ev1_stats.update({
            'ev21_audit': dict(current),
            'ev21_audit_active': self._ev21_audit_active,
            'ev21_audit_risk_ema': list(self._ev21_audit_risk_ema),
            'ev21_audit_coefficients': (
                None if self._ev21_audit_coefficients is None
                else list(self._ev21_audit_coefficients)
            ),
            'ev21_trust': self._ev21_trust,
            'audit_scope': self.args.ev21_audit_scope,
        })

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        self._ev21_pre_sync_state = {
            key: value.detach().cpu().clone()
            for key, value in self.global_model.state_dict().items()
        }
        return super()._sync_global_models(
            dataset_size, dataset_total_size, audit_round
        )

    def _after_global_sync(self, audit_round):
        site_stats = self._audit_global_train_model()
        self._update_audit_controller(site_stats)
        print('[EV2-1 audit] ' + str(self.last_ev1_stats['ev21_audit']))
