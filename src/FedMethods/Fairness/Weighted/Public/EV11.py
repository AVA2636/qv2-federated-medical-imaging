"""EV1-1: confidence-audited, constraint-first EV1."""

import copy
import math

import albumentations as A
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2

from FedMethods.Fairness.Weighted.Public.EV1 import EV1TrainPublic
from FedMethods.FedRequirements import bce_dice


class EV11TrainPublic(EV1TrainPublic):
    """Prioritize credible site disparity under utility safety constraints."""

    def __init__(self, DataList, FedAvgModel, args):
        self.ev11_audit_ema_decay = float(args.ev11_audit_ema_decay)
        self.ev11_confidence_z = float(args.ev11_confidence_z)
        self.ev11_trust_initial = float(args.ev11_trust_initial)
        self.ev11_trust_min = float(args.ev11_trust_min)
        self.ev11_trust_max = float(args.ev11_trust_max)
        self.ev11_trust_grow = float(args.ev11_trust_grow)
        self.ev11_trust_shrink = float(args.ev11_trust_shrink)
        self.ev11_overall_tolerance = float(args.ev11_overall_tolerance)
        self.ev11_worst_tolerance = float(args.ev11_worst_tolerance)
        super().__init__(DataList, FedAvgModel, args)
        self._ev11_audit_risk_ema = [None] * int(args.site_num)
        self._ev11_audit_coefficients = None
        self._ev11_audit_active = False
        self._ev11_reliability = 0.0
        self._ev11_trust = self.ev11_trust_initial
        self._ev11_safety_floor = None
        self._ev11_pre_sync_state = None
        self._ev11_last_audit = None
        self.args.ev11_variant = (
            'credible_true_ea_constraint_utility_guarded_ev1'
        )
        self.args.ev11_audit_scope = (
            'same_global_model_on_client_training_data_no_test_feedback'
        )

    def _control_strength(self):
        weight = max(0.0, float(self.args.penalty_weight))
        priority = weight / (1.0 + weight)
        return min(
            1.0,
            max(0.0, priority * self._ev11_reliability * self._ev11_trust),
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

        gradient = torch.zeros_like(probe_losses)
        if self._ev11_audit_active and self._ev11_audit_coefficients is not None:
            gradient = probe_losses.new_tensor(self._ev11_audit_coefficients)

        self._update_risk_ema(probe_losses.detach().cpu().tolist())
        point_ea = float(
            (probe_losses.detach().max() - probe_losses.detach().min()).cpu()
        )
        self._ev1_fairness_active = self._ev11_audit_active
        self.last_ev1_stats.update({
            'fairness_active': self._ev1_fairness_active,
            'site_dice_risks': probe_losses.detach().cpu().tolist(),
            'weighted_mean_risk': float(mean_risk.detach().cpu()),
            'risk_gap': point_ea,
            'risk_gap_definition': 'max_risk_minus_min_risk',
            'risk_gap_target': self.ev1_ea_target,
            'weakest_site': int(torch.argmax(probe_losses.detach()).cpu()),
            'flexfair_variance': float(variance_penalty.detach().cpu()),
            'smooth_worst_risk': float(smooth_worst.detach().cpu()),
            'one_sided_coefficients': gradient.cpu().tolist(),
            'gate_source': 'credible_global_train_audit',
        })
        return penalty.detach(), gradient

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        # Directional strength is applied after gradient normalization.
        return total_gradient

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
                # Project fairness into the task non-degradation half-space.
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
            'ev11_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_ev1_stats.setdefault(
            'ev11_effective_fairness_share', [0.0] * len(self.sub_model_list)
        )[site_index] = rho

    def _aggregation_weights(self, dataset_size):
        total = max(sum(dataset_size), self.ev1_eps)
        fedavg = [size / total for size in dataset_size]
        if any(value is None for value in self._ev11_audit_risk_ema):
            return fedavg
        risks = self._ev11_audit_risk_ema
        center = sum(weight * risk for weight, risk in zip(fedavg, risks))
        temperature = max(self.ev1_aggregation_temperature, self.ev1_eps)
        scores = [
            min(2.0, max(0.0, (risk - center) / temperature))
            for risk in risks
        ]
        candidate = self._normalize_capped([
            weight * math.exp(self.ev1_aggregation_beta * score)
            for weight, score in zip(fedavg, scores)
        ], self.ev1_max_client_weight, self.ev1_eps)
        strength = self._control_strength() if self._ev11_audit_active else 0.0
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(fedavg, candidate)
        ]
        self.last_ev1_stats.update({
            'ev11_fedavg_weights': fedavg,
            'ev11_fair_candidate_weights': candidate,
            'ev11_aggregation_strength': strength,
        })
        return weights

    @staticmethod
    def _score_stats(scores):
        values = torch.tensor(scores, dtype=torch.float64)
        count = int(values.numel())
        mean = float(values.mean()) if count else 0.0
        variance = float(values.var(unbiased=True)) if count > 1 else 0.0
        return {
            'mean': mean,
            'se': math.sqrt(max(variance, 0.0) / max(count, 1)),
            'count': count,
        }

    def _audit_global_train_model(self):
        was_training = self.global_model.training
        self.global_model.eval()
        site_stats = []
        with torch.no_grad():
            for loader in self.loader_list:
                scores = []
                audit_dataset = copy.deepcopy(loader.dataset)
                # Keep the audit comparable across rounds: training uses its
                # normal augmentation, while the audit sees the raw fixed view.
                audit_dataset.transform = A.Compose([
                    A.Normalize(),
                    A.Resize(352, 352),
                    ToTensorV2(),
                ])
                audit_dataset.audit_mode = True
                audit_loader = torch.utils.data.DataLoader(
                    audit_dataset,
                    batch_size=loader.batch_size,
                    shuffle=False,
                    num_workers=0,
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
        means = [stats['mean'] for stats in site_stats]
        site_count = max(len(site_stats), 1)
        overall = sum(means) / site_count
        overall_se = math.sqrt(sum(
            stats['se'] ** 2 for stats in site_stats
        )) / site_count
        best_site = max(range(len(means)), key=means.__getitem__)
        worst_site = min(range(len(means)), key=means.__getitem__)
        point_ea = means[best_site] - means[worst_site]
        gap_se = math.sqrt(
            site_stats[best_site]['se'] ** 2
            + site_stats[worst_site]['se'] ** 2
        )
        credible_ea = max(0.0, point_ea - self.ev11_confidence_z * gap_se)
        reliability = credible_ea / max(point_ea, self.ev1_eps)
        return {
            'site_means': means,
            'overall': overall,
            'overall_se': overall_se,
            'worst': means[worst_site],
            'worst_se': site_stats[worst_site]['se'],
            'best_site': best_site,
            'worst_site': worst_site,
            'ea': point_ea,
            'ea_se': gap_se,
            'credible_ea': credible_ea,
            'reliability': min(1.0, max(0.0, reliability)),
        }

    def _update_audit_controller(self, site_stats, audit_round):
        current = self._audit_values(site_stats)
        z = self.ev11_confidence_z
        rolled_back = False
        action = 'initialize'
        if self._ev11_safety_floor is None:
            self._ev11_safety_floor = {
                'best_overall': current['overall'],
                'best_overall_se': current['overall_se'],
                'best_worst': current['worst'],
                'best_worst_se': current['worst_se'],
            }
        else:
            floor = self._ev11_safety_floor
            overall_violation = (
                current['overall'] + z * current['overall_se']
                < floor['best_overall'] - z * floor['best_overall_se']
                - self.ev11_overall_tolerance
            )
            worst_violation = (
                current['worst'] + z * current['worst_se']
                < floor['best_worst'] - z * floor['best_worst_se']
                - self.ev11_worst_tolerance
            )
            if overall_violation or worst_violation:
                rolled_back = True
                action = 'rollback'
                self._ev11_trust = max(
                    self.ev11_trust_min,
                    self._ev11_trust * self.ev11_trust_shrink,
                )
                if self._ev11_pre_sync_state is not None:
                    self.global_model.load_state_dict(self._ev11_pre_sync_state)
                    for model in self.sub_model_list:
                        model.load_state_dict(self._ev11_pre_sync_state)
            else:
                action = 'accept'
                self._ev11_trust = min(
                    self.ev11_trust_max,
                    self._ev11_trust * self.ev11_trust_grow,
                )
                if current['overall'] > floor['best_overall']:
                    floor['best_overall'] = current['overall']
                    floor['best_overall_se'] = current['overall_se']
                if current['worst'] > floor['best_worst']:
                    floor['best_worst'] = current['worst']
                    floor['best_worst_se'] = current['worst_se']

        if not rolled_back:
            decay = self.ev11_audit_ema_decay
            for index, mean in enumerate(current['site_means']):
                risk = 1.0 - mean
                previous = self._ev11_audit_risk_ema[index]
                self._ev11_audit_risk_ema[index] = (
                    risk if previous is None
                    else decay * previous + (1.0 - decay) * risk
                )
            minimum = min(self._ev11_audit_risk_ema)
            deficits = [
                max(0.0, risk - minimum)
                for risk in self._ev11_audit_risk_ema
            ]
            maximum = max(deficits, default=0.0)
            self._ev11_audit_coefficients = [
                value / max(maximum, self.ev1_eps) for value in deficits
            ]
            self._ev11_reliability = current['reliability']
            upper = self.ev1_ea_target + self.ev1_ea_hysteresis
            lower = max(0.0, self.ev1_ea_target - self.ev1_ea_hysteresis)
            if audit_round < self.ev1_warmup:
                self._ev11_audit_active = False
            elif self._ev11_audit_active:
                self._ev11_audit_active = current['credible_ea'] > lower
            else:
                self._ev11_audit_active = current['credible_ea'] > upper

        self._ev1_fairness_active = self._ev11_audit_active
        current.update({
            'action': action,
            'rolled_back': rolled_back,
            'audit_round': audit_round,
        })
        self._ev11_last_audit = current
        self.last_ev1_stats.update({
            'ev11_audit': dict(current),
            'ev11_audit_active': self._ev11_audit_active,
            'ev11_audit_risk_ema': list(self._ev11_audit_risk_ema),
            'ev11_audit_coefficients': (
                None if self._ev11_audit_coefficients is None
                else list(self._ev11_audit_coefficients)
            ),
            'ev11_reliability': self._ev11_reliability,
            'ev11_trust': self._ev11_trust,
            'ev11_control_strength': self._control_strength(),
            'ev11_safety_floor': dict(self._ev11_safety_floor),
            'audit_scope': self.args.ev11_audit_scope,
        })

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        self._ev11_pre_sync_state = {
            key: value.detach().cpu().clone()
            for key, value in self.global_model.state_dict().items()
        }
        return super()._sync_global_models(
            dataset_size, dataset_total_size, audit_round
        )

    def _after_global_sync(self, audit_round):
        self._update_audit_controller(
            self._audit_global_train_model(), audit_round
        )
        print('[EV1-1 audit] ' + str(self.last_ev1_stats['ev11_audit']))
