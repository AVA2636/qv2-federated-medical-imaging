"""SPU-FlexFair v2-1: fairness-first refinement of the stable v2 method."""

import math

import numpy as np
import torch

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)


class SPUFlexFairV21TrainPublic(SPUFlexFairV2TrainPublic):
    """Prioritize audited Dice fairness while retaining v2 small-sample safety."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv21_gap_target = float(args.spuv21_gap_target)
        self.spuv21_gap_hysteresis = float(args.spuv21_gap_hysteresis)
        self.spuv21_audit_ema_decay = float(args.spuv21_audit_ema_decay)
        self.spuv21_secondary_task_ratio = float(
            args.spuv21_secondary_task_ratio
        )
        self.spuv21_strong_task_ratio = float(
            args.spuv21_strong_task_ratio
        )
        self.spuv21_min_evidence = float(args.spuv21_min_evidence)
        self.spuv21_performance_tolerance = float(
            args.spuv21_performance_tolerance
        )
        self.spuv21_performance_warmup = int(
            args.spuv21_performance_warmup
        )
        self._spuv21_site_dice_ema = [None] * int(args.site_num)
        self._spuv21_ea_ema = None
        self._spuv21_ea_lower_ema = None
        self._spuv21_ea_upper_ema = None
        self._spuv21_fairness_active = False
        self._spuv21_weak_clients = [False] * int(args.site_num)
        self._spuv21_weakness = [0.0] * int(args.site_num)
        self._spuv21_evidence = 0.0
        self._spuv21_overall_warmup = []
        self._spuv21_overall_target = None
        self._spuv21_performance_pressure = 0.0
        super().__init__(DataList, FedAvgModel, args)
        self.args.spuv21_variant = 'v2_fairness_first_performance_second'

    @staticmethod
    def _ema(previous, value, decay):
        return value if previous is None else (
            decay * previous + (1.0 - decay) * value
        )

    @staticmethod
    def _audited_ea(site_dice, site_counts):
        counts = np.asarray(site_counts, dtype=np.float64)
        values = np.asarray(site_dice, dtype=np.float64)
        overall = float(np.dot(values, counts) / max(counts.sum(), 1.0))
        return float(np.max(np.abs(values - overall))), overall

    def _bootstrap_ea_interval(self, site_stats, point_ea):
        sample_lists = [stats.get('scores') for stats in site_stats]
        if (
                self.spuv2_audit_bootstrap_samples <= 0
                or any(not values for values in sample_lists)):
            uncertainty = max(
                max(0.0, stats['ucb'] - stats['lcb'])
                for stats in site_stats
            )
            return (
                max(0.0, point_ea - uncertainty),
                min(1.0, point_ea + uncertainty),
            )

        arrays = [np.asarray(values, dtype=np.float64) for values in sample_lists]
        if any(not np.isfinite(values).all() for values in arrays):
            raise ValueError('v2-1 EA audit contains a non-finite score')
        generator = np.random.default_rng(
            self.spuv2_audit_seed + 2000003 + self._spuv2_audit_count
        )
        bootstrap_means = []
        for values in arrays:
            indices = generator.integers(
                0, values.size,
                size=(self.spuv2_audit_bootstrap_samples, values.size),
            )
            bootstrap_means.append(values[indices].mean(axis=1))
        stacked = np.stack(bootstrap_means, axis=1)
        counts = np.asarray(
            [stats.get('count', len(values))
             for stats, values in zip(site_stats, arrays)],
            dtype=np.float64,
        )
        observed = np.asarray(
            [float(stats['mean']) for stats in site_stats], dtype=np.float64
        )
        observed_overall = float(np.dot(observed, counts) / counts.sum())
        deviations = observed - observed_overall
        active_site = int(np.argmax(np.abs(deviations)))
        direction = 1.0 if deviations[active_site] >= 0.0 else -1.0
        bootstrap_overall = (stacked * counts).sum(axis=1) / counts.sum()
        bootstrap_ea = direction * (
            stacked[:, active_site] - bootstrap_overall
        )
        alpha = 1.0 - self.spuv2_audit_confidence
        return (
            max(0.0, float(np.quantile(bootstrap_ea, alpha))),
            min(1.0, max(
                0.0, float(np.quantile(bootstrap_ea, 1.0 - alpha))
            )),
        )

    def _update_fairness_gate(self, site_stats):
        if len(site_stats) != len(self._spuv21_site_dice_ema):
            raise ValueError('v2-1 EA audit site count does not match site_num')
        means = [float(stats['mean']) for stats in site_stats]
        if not all(math.isfinite(value) for value in means):
            raise ValueError('v2-1 EA audit contains a non-finite site Dice')
        counts = [
            int(stats.get('count', len(loader.dataset)))
            for stats, loader in zip(site_stats, self.loader_list)
        ]
        point_ea, overall = self._audited_ea(means, counts)
        ea_lower, ea_upper = self._bootstrap_ea_interval(
            site_stats, point_ea
        )
        decay = self.spuv21_audit_ema_decay
        for index, stats in enumerate(site_stats):
            self._spuv21_site_dice_ema[index] = self._ema(
                self._spuv21_site_dice_ema[index], stats['mean'], decay
            )
        values = self._spuv21_site_dice_ema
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

        upper = self.spuv21_gap_target + self.spuv21_gap_hysteresis
        lower = max(
            0.0, self.spuv21_gap_target - self.spuv21_gap_hysteresis
        )
        if self._spuv21_fairness_active:
            self._spuv21_fairness_active = (
                self._spuv21_ea_ema > lower
                and self._spuv21_evidence >= self.spuv21_min_evidence
            )
        else:
            self._spuv21_fairness_active = (
                self._spuv21_ea_ema > upper
                and self._spuv21_evidence >= self.spuv21_min_evidence
            )

        _, ema_overall = self._audited_ea(values, counts)
        deficits = [max(0.0, ema_overall - value) for value in values]
        max_deficit = max(deficits)
        credible_threshold = min(
            self.spuv21_gap_hysteresis,
            0.5 * max_deficit,
        )
        self._spuv21_weak_clients = [
            self._spuv21_fairness_active and deficit > credible_threshold
            for deficit in deficits
        ]
        if self._spuv21_fairness_active and not any(
                self._spuv21_weak_clients):
            self._spuv21_weak_clients[
                min(range(len(values)), key=values.__getitem__)
            ] = True
        self._spuv21_weakness = [
            deficit / max(max_deficit, self.spu_eps)
            if is_weak else 0.0
            for deficit, is_weak in zip(
                deficits, self._spuv21_weak_clients
            )
        ]

        if self._spuv21_overall_target is None:
            self._spuv21_overall_warmup.append(overall)
            if len(self._spuv21_overall_warmup) >= max(
                    1, self.spuv21_performance_warmup):
                values_for_target = self._spuv21_overall_warmup[
                    -self.spuv21_performance_warmup:
                ]
                self._spuv21_overall_target = float(
                    np.median(values_for_target)
                )
        elif not self._spuv21_fairness_active:
            self._spuv21_overall_target = max(
                self._spuv21_overall_target, overall
            )
        if self._spuv21_overall_target is None:
            performance_residual = 0.0
        else:
            performance_residual = max(
                0.0,
                self._spuv21_overall_target
                - self.spuv21_performance_tolerance
                - overall,
            )
        self._spuv21_performance_pressure = min(
            1.0,
            performance_residual
            / max(self.spuv21_performance_tolerance, 0.01),
        )
        weakest = min(range(len(values)), key=values.__getitem__)
        self.last_spu_stats.update({
            'v21_fairness_active': self._spuv21_fairness_active,
            'v21_site_dice_ema': list(values),
            'v21_ea': point_ea,
            'v21_ea_ema': self._spuv21_ea_ema,
            'v21_ea_lower_ema': self._spuv21_ea_lower_ema,
            'v21_ea_upper_ema': self._spuv21_ea_upper_ema,
            'v21_ea_interval_width': interval_width,
            'v21_ea_target': self.spuv21_gap_target,
            'v21_evidence': self._spuv21_evidence,
            'v21_weak_client': weakest,
            'v21_weak_clients': list(self._spuv21_weak_clients),
            'v21_weakness': list(self._spuv21_weakness),
            'v21_overall_dice': overall,
            'v21_overall_target': self._spuv21_overall_target,
            'v21_performance_pressure': self._spuv21_performance_pressure,
        })

    def _after_global_sync(self, audit_round):
        super()._after_global_sync(audit_round)
        self._update_fairness_gate(self._spuv2_last_audit_site_stats)
        print('[SPU-FlexFair-v2-1 audit] ' + str({
            key: self.last_spu_stats[key]
            for key in (
                'v21_fairness_active', 'v21_site_dice_ema',
                'v21_ea_ema', 'v21_ea_lower_ema', 'v21_ea_target',
                'v21_evidence', 'v21_weak_clients',
                'v21_overall_dice', 'v21_overall_target',
                'v21_performance_pressure',
            )
        }))

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        safety_gradient = getattr(
            self, '_spuv2_safety_gradient', torch.zeros_like(total_gradient)
        )
        if not self._spuv21_fairness_active:
            ea_gradient = total_gradient - safety_gradient
            return self._fairness_weight(epoch) * ea_gradient

        # The audited EA controller supplies a one-sided descent coefficient
        # to every credible below-overall site. Strong sites are never made
        # worse merely to reduce EA.
        weakness = total_gradient.new_tensor(self._spuv21_weakness)
        return self._fairness_weight(epoch) * weakness

    @staticmethod
    def _tuple_scale(values, scale):
        return tuple(
            None if value is None else value * scale for value in values
        )

    @staticmethod
    def _tuple_add(left, right):
        return tuple(
            None if a is None and b is None else (
                (a if a is not None else 0.0)
                + (b if b is not None else 0.0)
            )
            for a, b in zip(left, right)
        )

    def _project_nonconflicting(self, direction, reference):
        norm = self._dot(reference, reference)
        inner = self._dot(direction, reference)
        if norm > self.spu_eps and inner < 0.0:
            return self._tuple_add(
                direction, self._tuple_scale(reference, -inner / norm)
            )
        return direction

    def _fairness_optimizer_step(
            self, site_index, task_loss, fairness_loss, epoch,
            safety_loss=None):
        if not self._spuv21_fairness_active:
            return super()._fairness_optimizer_step(
                site_index, task_loss, fairness_loss, epoch,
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
        is_weak = (
            site_index < len(self._spuv21_weak_clients)
            and self._spuv21_weak_clients[site_index]
        )

        if primary_norm > self.spu_eps and is_weak:
            if task_norm > self.spu_eps:
                primary = self._tuple_scale(
                    primary, math.sqrt(task_norm / primary_norm)
                )
                secondary = self._project_nonconflicting(
                    task_grads, primary
                )
            else:
                secondary = tuple(None for _ in parameters)
            effective_weight = (
                self._fairness_weight(epoch) * self._spuv21_evidence
            )
            fair_share = 0.5 + 0.5 * (
                effective_weight / (1.0 + effective_weight)
            )
            fair_share = max(
                0.5,
                fair_share
                * (1.0 - 0.5 * self._spuv21_performance_pressure),
            )
            secondary_ratio = self.spuv21_secondary_task_ratio + (
                1.0 - self.spuv21_secondary_task_ratio
            ) * self._spuv21_performance_pressure
            task_ratio = (1.0 - fair_share) * secondary_ratio
            combined = self._tuple_add(
                self._tuple_scale(primary, fair_share),
                self._tuple_scale(secondary, task_ratio),
            )
            projected = self._dot(task_grads, primary) < 0.0
        else:
            # Strong clients keep learning, but more slowly while an audited
            # disparity is active. Unlike v6, they are never frozen.
            fair_share = 0.0
            task_ratio = self.spuv21_strong_task_ratio + (
                1.0 - self.spuv21_strong_task_ratio
            ) * self._spuv21_performance_pressure
            combined = self._tuple_scale(task_grads, task_ratio)
            projected = False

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
            'v21_task_projected', [False] * len(self.sub_model_list)
        )[site_index] = projected
        self.last_spu_stats.setdefault(
            'v21_fair_share', [0.0] * len(self.sub_model_list)
        )[site_index] = fair_share

