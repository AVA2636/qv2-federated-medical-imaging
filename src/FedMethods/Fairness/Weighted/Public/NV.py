"""NV: FlexFair target solved by constrained AFL-style server duals."""

import copy
import math

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset

from FedBasicFunc.Data.DataFundus import read_image
from FedMethods.Fairness.Weighted.Public.EV1 import EV1TrainPublic


class _NVAuditDataset(Dataset):
    """Deterministic view of a fundus client's training samples."""

    def __init__(self, samples):
        self.samples = list(samples)
        self.transform = A.Compose([
            A.Normalize(), A.Resize(352, 352), ToTensorV2(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]
        image = read_image(image_path, cv2.IMREAD_COLOR)
        label = read_image(label_path, cv2.IMREAD_GRAYSCALE)
        if image is None or label is None:
            raise FileNotFoundError(f'Cannot read fundus pair: {image_path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = (label > 0).astype(np.float32)
        pair = self.transform(image=image, mask=label)
        return pair['image'], pair['mask']


class NVTrainPublic(EV1TrainPublic):
    """Keep FlexFair's disparity target and solve it on the server."""

    def __init__(self, DataList, FedAvgModel, args):
        self.nv_dual_eta = float(args.nv_dual_eta)
        self.nv_fairness_priority = float(args.nv_fairness_priority)
        self.nv_audit_ema_decay = float(args.nv_audit_ema_decay)
        self.nv_confidence_z = float(args.nv_confidence_z)
        self.nv_trust_initial = float(args.nv_trust_initial)
        self.nv_trust_min = float(args.nv_trust_min)
        self.nv_trust_max = float(args.nv_trust_max)
        self.nv_trust_grow = float(args.nv_trust_grow)
        self.nv_trust_shrink = float(args.nv_trust_shrink)
        self.nv_overall_tolerance = float(args.nv_overall_tolerance)
        self.nv_worst_tolerance = float(args.nv_worst_tolerance)
        self.nv_max_client_weight = float(args.nv_max_client_weight)
        self.nv_min_weight_ratio = float(args.nv_min_weight_ratio)
        self.nv_warmup_rounds = int(args.nv_warmup_rounds)
        self.nv_deployment_weights = tuple(
            float(value) for value in args.nv_deployment_weights.split(',')
            if value.strip()
        )
        super().__init__(DataList, FedAvgModel, args)
        site_num = len(self.loader_list)
        if len(self.nv_deployment_weights) != site_num:
            raise ValueError(
                'NV deployment weights must match the number of sites'
            )
        total = sum(self.nv_deployment_weights)
        if total <= 0:
            raise ValueError('NV deployment weights must have positive sum')
        self.nv_deployment_weights = tuple(
            value / total for value in self.nv_deployment_weights
        )
        sizes = [len(loader.dataset) for loader in self.loader_list]
        size_total = sum(sizes)
        self._nv_dual = [size / size_total for size in sizes]
        self._nv_risk_ema = [None] * site_num
        self._nv_reliability = 0.0
        self._nv_trust = self.nv_trust_initial
        self._nv_reference = None
        self._nv_pre_sync_state = None
        self._nv_pre_controller = None
        self._nv_last_audit = None
        self._nv_audit_count = 0
        self._nv_audit_loaders = [
            DataLoader(
                _NVAuditDataset(loader.dataset.samples),
                batch_size=loader.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
            )
            for loader in self.loader_list
        ]
        self.args.nv_variant = (
            'flexfair_hard_dice_target_afl_server_dual_constraints_v1'
        )
        self.args.nv_audit_scope = (
            'deterministic_client_train_view_no_official_test_predictions'
        )

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        # NV moves fairness optimization to the server. Clients retain the
        # segmentation task objective so noisy local fairness gradients cannot
        # select the wrong site.
        self._ev1_fairness_active = False
        gradient = torch.zeros_like(probe_losses)
        self.last_ev1_stats.update({
            'fairness_active': False,
            'nv_client_objective': 'segmentation_task_only',
        })
        return probe_losses.new_zeros(()), gradient

    @staticmethod
    def _hard_dice_scores(logits, masks):
        predictions = torch.sigmoid(logits) >= 0.5
        targets = masks >= 0.5
        intersection = (predictions & targets).flatten(1).sum(1).double()
        denominator = (
            predictions.flatten(1).sum(1).double()
            + targets.flatten(1).sum(1).double()
        )
        return (2.0 * intersection + 1.0) / (denominator + 1.0)

    @staticmethod
    def _stats(scores):
        values = torch.tensor(scores, dtype=torch.float64)
        count = int(values.numel())
        mean = float(values.mean()) if count else 0.0
        variance = float(values.var(unbiased=True)) if count > 1 else 0.0
        return {
            'mean': mean,
            'se': math.sqrt(max(variance, 0.0) / max(count, 1)),
            'count': count,
            'fold_means': (
                float(values[0::2].mean()) if count else 0.0,
                float(values[1::2].mean()) if count > 1 else mean,
            ),
        }

    def _audit_global_model(self):
        was_training = self.global_model.training
        self.global_model.eval()
        site_stats = []
        with torch.no_grad():
            for loader in self._nv_audit_loaders:
                scores = []
                for images, masks in loader:
                    images = images.cuda().float()
                    masks = masks.cuda().float()
                    logits = self.global_model(images)
                    logits = F.interpolate(
                        logits, size=masks.shape[1:], mode='bilinear',
                        align_corners=True,
                    )[:, 0, :, :]
                    scores.extend(
                        self._hard_dice_scores(logits, masks).cpu().tolist()
                    )
                site_stats.append(self._stats(scores))
        self.global_model.train(was_training)
        return site_stats

    def _audit_values(self, site_stats):
        means = [stats['mean'] for stats in site_stats]
        overall = sum(
            weight * value for weight, value in zip(
                self.nv_deployment_weights, means
            )
        )
        overall_se = math.sqrt(sum(
            (weight * stats['se']) ** 2
            for weight, stats in zip(
                self.nv_deployment_weights, site_stats
            )
        ))
        worst = min(range(len(means)), key=means.__getitem__)
        ea = max(abs(value - overall) for value in means)
        fold_worst = []
        for fold in range(2):
            fold_worst.append(min(
                range(len(site_stats)),
                key=lambda index: site_stats[index]['fold_means'][fold],
            ))
        fold_agreement = 1.0 if fold_worst[0] == fold_worst[1] else 0.5
        uncertainty = self.nv_confidence_z * (
            site_stats[worst]['se'] + overall_se
        )
        reliability = (
            ea / max(ea + uncertainty, self.ev1_eps) * fold_agreement
        )
        return {
            'overall': overall,
            'overall_se': overall_se,
            'worst': means[worst],
            'worst_se': site_stats[worst]['se'],
            'worst_site': worst,
            'site_dice': means,
            'ea': ea,
            'fold_agreement': fold_agreement,
            'reliability': min(1.0, max(0.0, reliability)),
        }

    def _normalize_with_floor(self, candidate, fedavg):
        scale = 1.0
        for proposed, base in zip(candidate, fedavg):
            floor = self.nv_min_weight_ratio * base
            if proposed < floor and base > proposed:
                scale = min(scale, (base - floor) / (base - proposed))
        guarded = [
            scale * proposed + (1.0 - scale) * base
            for proposed, base in zip(candidate, fedavg)
        ]
        return self._normalize_capped(
            guarded, self.nv_max_client_weight, self.ev1_eps
        )

    def _aggregation_weights(self, dataset_size):
        fedavg = [size / sum(dataset_size) for size in dataset_size]
        if (
                self._nv_audit_count < self.nv_warmup_rounds
                or any(value is None for value in self._nv_risk_ema)):
            return fedavg
        center = sum(
            weight * risk for weight, risk in zip(
                self.nv_deployment_weights, self._nv_risk_ema
            )
        )
        step = self.nv_dual_eta * self._nv_reliability * self._nv_trust
        maximum = max(self._nv_risk_ema)
        raw = [
            weight * math.exp(step * (risk - maximum))
            for weight, risk in zip(self._nv_dual, self._nv_risk_ema)
        ]
        self._nv_dual = self._normalize_capped(
            raw, self.nv_max_client_weight, self.ev1_eps
        )
        priority = self.nv_fairness_priority * self._nv_trust
        candidate = [
            (1.0 - priority) * base + priority * dual
            for base, dual in zip(fedavg, self._nv_dual)
        ]
        weights = self._normalize_with_floor(candidate, fedavg)
        self.last_ev1_stats.update({
            'nv_risk_ema': list(self._nv_risk_ema),
            'nv_risk_center': center,
            'nv_dual': list(self._nv_dual),
            'nv_effective_priority': priority,
            'nv_aggregation_weights': list(weights),
            'nv_trust': self._nv_trust,
            'nv_reliability': self._nv_reliability,
        })
        return weights

    def _capture_controller(self):
        self._nv_pre_controller = {
            'dual': list(self._nv_dual),
            'risk_ema': list(self._nv_risk_ema),
            'reliability': self._nv_reliability,
            'trust': self._nv_trust,
        }

    def _restore_controller(self):
        state = self._nv_pre_controller
        if state is None:
            return
        self._nv_dual = list(state['dual'])
        self._nv_risk_ema = list(state['risk_ema'])
        self._nv_reliability = state['reliability']
        self._nv_trust = state['trust']

    def _sync_global_models(self, dataset_size, dataset_total_size, audit_round):
        self._capture_controller()
        self._nv_pre_sync_state = {
            key: value.detach().cpu().clone()
            for key, value in self.global_model.state_dict().items()
        }
        return super()._sync_global_models(
            dataset_size, dataset_total_size, audit_round
        )

    def _after_global_sync(self, audit_round):
        self._nv_audit_count += 1
        site_stats = self._audit_global_model()
        current = self._audit_values(site_stats)
        in_warmup = self._nv_audit_count <= self.nv_warmup_rounds
        action = 'warmup' if in_warmup else 'initialize'
        rolled_back = False
        if self._nv_reference is not None and not in_warmup:
            reference = self._nv_reference
            z = self.nv_confidence_z
            overall_violation = (
                current['overall'] + z * current['overall_se']
                < reference['overall'] - z * reference['overall_se']
                - self.nv_overall_tolerance
            )
            worst_violation = (
                current['worst'] + z * current['worst_se']
                < reference['worst'] - z * reference['worst_se']
                - self.nv_worst_tolerance
            )
            if overall_violation or worst_violation:
                previous_trust = self._nv_trust
                self._restore_controller()
                self._nv_trust = max(
                    self.nv_trust_min,
                    min(previous_trust, self._nv_trust)
                    * self.nv_trust_shrink,
                )
                if self._nv_pre_sync_state is not None:
                    self.global_model.load_state_dict(self._nv_pre_sync_state)
                    for model in self.sub_model_list:
                        model.load_state_dict(self._nv_pre_sync_state)
                action = 'rollback'
                rolled_back = True
            else:
                self._nv_trust = min(
                    self.nv_trust_max,
                    self._nv_trust * self.nv_trust_grow,
                )
                action = 'accept'
        if not rolled_back:
            decay = self.nv_audit_ema_decay
            risks = [1.0 - stats['mean'] for stats in site_stats]
            self._nv_risk_ema = [
                risk if previous is None else (
                    decay * previous + (1.0 - decay) * risk
                )
                for previous, risk in zip(self._nv_risk_ema, risks)
            ]
            self._nv_reliability = current['reliability']
            self._nv_reference = copy.deepcopy(current)
        current.update({'action': action, 'rolled_back': rolled_back})
        self._nv_last_audit = current
        self.last_ev1_stats.update({
            'nv_audit': dict(current),
            'nv_trust': self._nv_trust,
            'nv_dual': list(self._nv_dual),
            'nv_risk_ema': list(self._nv_risk_ema),
            'nv_audit_count': self._nv_audit_count,
            'nv_warmup': in_warmup,
            'audit_scope': self.args.nv_audit_scope,
        })
        print('[NV audit] ' + str(current))
