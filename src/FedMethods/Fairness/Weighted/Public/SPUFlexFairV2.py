"""SPU-FlexFair v2 with a round-audited worst-site Dice safety floor."""

import copy
import random
import statistics

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from FedMethods.Fairness.Weighted.Public.SPUFlexFair import SPUFlexFairTrainPublic


class SPUFlexFairV2TrainPublic(SPUFlexFairTrainPublic):
    """Optimize site Dice parity without allowing the weakest site to regress."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv2_floor_weight = float(args.spuv2_floor_weight)
        self.spuv2_floor_tolerance = float(args.spuv2_floor_tolerance)
        self.spuv2_floor_warmup = int(args.spuv2_floor_warmup)
        self.spuv2_floor_window = int(args.spuv2_floor_window)
        self.spuv2_fixed_floor = float(args.spuv2_fixed_floor)
        self.spuv2_floor_temperature = float(args.spuv2_floor_temperature)
        self.spuv2_dual_lr = float(args.spuv2_dual_lr)
        self.spuv2_dual_max = float(args.spuv2_dual_max)
        self.spuv2_audit_seed = int(args.spuv2_audit_seed)
        self.spuv2_audit_batch_size = int(args.spuv2_audit_batch_size)
        self.spuv2_audit_repeats = int(args.spuv2_audit_repeats)
        self.spuv2_audit_confidence = float(args.spuv2_audit_confidence)
        self.spuv2_audit_bootstrap_samples = int(
            args.spuv2_audit_bootstrap_samples
        )
        self._spuv2_floor_target = (
            self.spuv2_fixed_floor if self.spuv2_fixed_floor >= 0.0 else None
        )
        self._spuv2_warmup_audits = []
        self._spuv2_audit_count = 0
        self._spuv2_dual = 0.0
        super().__init__(DataList, FedAvgModel, args)

    def _fairness_risk(self, loss_ce, loss_dice):
        # A differentiable Soft Dice surrogate is closer to reported Dice than CE.
        return loss_dice

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        # Do not carry a safety gradient into an incomplete trailing batch.
        self._spuv2_safety_gradient = torch.zeros_like(probe_losses)
        return super()._fairness_penalty_gradient(
            probe_losses, sample_counts, full_batch, epoch
        )

    def _softmin(self, values):
        temperature = max(self.spuv2_floor_temperature, self.spu_eps)
        return -temperature * torch.logsumexp(-values / temperature, dim=0)

    def _extra_fairness_penalty(
            self, raw_risks, shrunk_risks, uncertainty, epoch):
        site_dice_lcb = 1.0 - raw_risks - uncertainty
        smooth_worst_dice_lcb = self._softmin(site_dice_lcb)
        target = self._spuv2_floor_target
        active_floor = (
            None if target is None else target - self.spuv2_floor_tolerance
        )
        if target is None or self._spuv2_dual <= 0.0:
            floor_penalty = raw_risks.new_zeros(())
            self._spuv2_safety_gradient = torch.zeros_like(raw_risks)
        else:
            violation = torch.relu(
                smooth_worst_dice_lcb.new_tensor(active_floor)
                - smooth_worst_dice_lcb
            )
            floor_penalty = (
                self.spuv2_floor_weight * self._spuv2_dual * violation.pow(2)
            )
            self._spuv2_safety_gradient = torch.autograd.grad(
                floor_penalty, raw_risks, retain_graph=True
            )[0].detach()

        weak_site = int(torch.argmin(site_dice_lcb.detach()).cpu())
        self.last_spu_stats.update({
            'v2_risk': 'soft_dice_surrogate',
            'v2_weak_site': weak_site,
            'v2_local_site_dice_lcb': site_dice_lcb.detach().cpu().tolist(),
            'v2_local_worst_dice_lcb': float(
                smooth_worst_dice_lcb.detach().cpu()
            ),
            'v2_floor_target': target,
            'v2_active_floor': active_floor,
            'v2_dual': self._spuv2_dual,
            'v2_floor_penalty': float(floor_penalty.detach().cpu()),
        })
        return floor_penalty

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        safety_gradient = getattr(
            self, '_spuv2_safety_gradient', torch.zeros_like(total_gradient)
        )
        ea_gradient = total_gradient - safety_gradient
        return self._fairness_weight(epoch) * ea_gradient

    def _safety_gradient_coefficient(self, site_index):
        return self._spuv2_safety_gradient[site_index]

    @staticmethod
    def _capture_rng_state():
        state = {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state['cuda'] = torch.cuda.get_rng_state_all()
        return state

    @staticmethod
    def _restore_rng_state(state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.set_rng_state(state['torch'])
        if 'cuda' in state:
            torch.cuda.set_rng_state_all(state['cuda'])

    @staticmethod
    def _seed_audit(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _bootstrap_interval(self, scores, site_index):
        values = np.asarray(scores, dtype=np.float64)
        if values.size == 0:
            return 0.0, 0.0
        if values.size == 1 or self.spuv2_audit_bootstrap_samples <= 0:
            mean = float(values.mean())
            return mean, mean
        generator = np.random.default_rng(
            self.spuv2_audit_seed + 1000003 + site_index
        )
        sample_indices = generator.integers(
            0, values.size,
            size=(self.spuv2_audit_bootstrap_samples, values.size),
        )
        bootstrap_means = values[sample_indices].mean(axis=1)
        alpha = 1.0 - self.spuv2_audit_confidence
        return (
            float(np.quantile(bootstrap_means, alpha)),
            float(np.quantile(bootstrap_means, 1.0 - alpha)),
        )

    def _bootstrap_lcb(self, scores, site_index):
        return self._bootstrap_interval(scores, site_index)[0]

    def _audit_global_soft_dice(self):
        rng_state = self._capture_rng_state()
        was_training = self.global_model.training
        device = next(self.global_model.parameters()).device
        site_stats = []
        try:
            self.global_model.eval()
            with torch.no_grad():
                for site_index, training_loader in enumerate(self.loader_list):
                    dataset = copy.deepcopy(training_loader.dataset)
                    per_image_scores = [[] for _ in range(len(dataset))]
                    for repeat in range(max(1, self.spuv2_audit_repeats)):
                        audit_seed = (
                            self.spuv2_audit_seed + site_index * 1009 + repeat
                        )
                        self._seed_audit(audit_seed)
                        transform = getattr(dataset, 'transform', None)
                        if hasattr(transform, 'set_random_seed'):
                            transform.set_random_seed(audit_seed)
                        audit_loader = DataLoader(
                            dataset,
                            batch_size=max(1, self.spuv2_audit_batch_size),
                            shuffle=False,
                            num_workers=0,
                            pin_memory=(device.type == 'cuda'),
                        )
                        offset = 0
                        for images, masks in audit_loader:
                            images = images.to(device=device, dtype=torch.float32)
                            masks = masks.to(device=device, dtype=torch.float32)
                            predictions = self.global_model(images)
                            predictions = F.interpolate(
                                predictions, size=masks.shape[1:], mode='bilinear',
                                align_corners=True
                            )[:, 0, :, :]
                            probabilities = torch.sigmoid(predictions)
                            intersection = (probabilities * masks).sum(dim=(1, 2))
                            union = (
                                probabilities.sum(dim=(1, 2))
                                + masks.sum(dim=(1, 2))
                            )
                            batch_scores = (
                                2.0 * intersection / (union + 1.0)
                            ).detach().cpu().tolist()
                            for index, score in enumerate(batch_scores):
                                per_image_scores[offset + index].append(score)
                            offset += len(batch_scores)

                    scores = [statistics.fmean(values) for values in per_image_scores]
                    count = len(scores)
                    mean = statistics.fmean(scores) if scores else 0.0
                    variance = statistics.variance(scores) if count > 1 else 0.0
                    lcb, ucb = self._bootstrap_interval(scores, site_index)
                    site_stats.append({
                        'count': count,
                        'mean': mean,
                        'variance': variance,
                        'lcb': lcb,
                        'ucb': ucb,
                        'scores': scores,
                    })
        finally:
            self.global_model.train(was_training)
            self._restore_rng_state(rng_state)
        return site_stats

    def _after_global_sync(self, audit_round):
        site_stats = self._audit_global_soft_dice()
        self._spuv2_last_audit_site_stats = site_stats
        self._spuv2_audit_count += 1
        lcbs = torch.tensor([item['lcb'] for item in site_stats], dtype=torch.float64)
        global_worst_lcb = float(self._softmin(lcbs))

        if self.spuv2_fixed_floor < 0.0 and self._spuv2_floor_target is None:
            self._spuv2_warmup_audits.append(global_worst_lcb)
            if len(self._spuv2_warmup_audits) >= max(1, self.spuv2_floor_warmup):
                window = max(1, self.spuv2_floor_window)
                self._spuv2_floor_target = float(
                    statistics.median(self._spuv2_warmup_audits[-window:])
                )

        target = self._spuv2_floor_target
        floor_active = (
            target is not None
            and self._spuv2_audit_count >= max(1, self.spuv2_floor_warmup)
        )
        if not floor_active:
            residual = 0.0
            violation = 0.0
        else:
            residual = (
                target - self.spuv2_floor_tolerance - global_worst_lcb
            )
            violation = max(0.0, residual)
            self._spuv2_dual = min(
                self.spuv2_dual_max,
                max(0.0, self._spuv2_dual + self.spuv2_dual_lr * residual),
            )

        audit_stats = {
            'v2_audit_round': audit_round,
            'v2_global_site_dice': [item['mean'] for item in site_stats],
            'v2_global_site_dice_lcb': [item['lcb'] for item in site_stats],
            'v2_global_site_dice_ucb': [
                item.get('ucb', item['mean']) for item in site_stats
            ],
            'v2_global_worst_dice_lcb': global_worst_lcb,
            'v2_floor_target': target,
            'v2_floor_frozen': target is not None,
            'v2_floor_active': floor_active,
            'v2_global_residual': residual,
            'v2_global_violation': violation,
            'v2_dual': self._spuv2_dual,
        }
        self.last_spu_stats.update(audit_stats)
        print('[SPU-FlexFair-v2 audit] ' + str(audit_stats))
