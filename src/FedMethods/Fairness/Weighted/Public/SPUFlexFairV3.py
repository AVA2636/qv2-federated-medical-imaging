"""SPU-FlexFair v3 with an adaptive EA fairness multiplier."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV2 import (
    SPUFlexFairV2TrainPublic,
)


class SPUFlexFairV3TrainPublic(SPUFlexFairV2TrainPublic):
    """Adapt EA strength from audited training-site Soft Dice disparity."""

    def __init__(self, DataList, FedAvgModel, args):
        self.spuv3_ea_target_gap = float(args.spuv3_ea_target_gap)
        self.spuv3_ea_hysteresis = float(args.spuv3_ea_hysteresis)
        self.spuv3_ea_dual_lr = float(args.spuv3_ea_dual_lr)
        self.spuv3_ea_min_weight = float(args.spuv3_ea_min_weight)
        self.spuv3_ea_max_weight = float(args.spuv3_ea_max_weight)
        self.spuv3_ea_initial_weight = float(args.spuv3_ea_initial_weight)
        self.spuv3_ea_ema_decay = float(args.spuv3_ea_ema_decay)
        self.spuv3_ea_warmup = int(args.spuv3_ea_warmup)
        self.spuv3_ea_point_signal = float(args.spuv3_ea_point_signal)
        if not 0.0 <= self.spuv3_ea_point_signal <= 1.0:
            raise ValueError('spuv3_ea_point_signal must be in [0, 1]')
        self._spuv3_ea_weight = min(
            self.spuv3_ea_max_weight,
            max(self.spuv3_ea_min_weight, self.spuv3_ea_initial_weight),
        )
        self._spuv3_ea_ema = None
        self._spuv3_ea_lower_ema = None
        self._spuv3_ea_upper_ema = None
        self._spuv3_mgda_round_stats = None
        super().__init__(DataList, FedAvgModel, args)
        self._spuv3_controller_path = (
            Path(self.args.savepath) / self.local_time / 'v3_controller.csv'
        )

    def _fairness_weight(self, epoch):
        """Return the adaptive EA weight after small-sample safeguards."""
        n_eff = self._effective_sample_size()
        sample_factor = n_eff / (
            n_eff + max(self.spu_lambda_kappa, self.spu_eps)
        )
        if self.spu_lambda_warmup <= 0:
            warmup_factor = 1.0
        else:
            warmup_factor = 1.0 - math.exp(
                -(epoch + 1) / self.spu_lambda_warmup
            )
        return self._spuv3_ea_weight * sample_factor * warmup_factor

    def _weighted_fairness_gradient(self, total_gradient, epoch):
        # MGDA normalizes gradient norms. V3 therefore applies EA strength to
        # the MGDA mixing coefficient instead of scaling this gradient.
        safety_gradient = getattr(
            self, '_spuv2_safety_gradient', total_gradient.new_zeros(
                total_gradient.shape
            )
        )
        return total_gradient - safety_gradient

    def _compose_fairness_penalty(
            self, variance_penalty, smooth_worst, extra_penalty):
        # V3 adapts the EA parity objective only. Worst-site protection remains
        # in the separately controlled Dice floor and risk-aware aggregation.
        self.last_spu_stats['v3_fairness_objective'] = 'ea_variance_plus_floor'
        return variance_penalty + extra_penalty

    def _adjust_mgda_task_weight(
            self, coefficient, lower, epoch, site_index):
        effective_weight = max(0.0, self._fairness_weight(epoch))
        activation = 1.0 - math.exp(-effective_weight)
        adjusted = 1.0 - activation * (1.0 - coefficient)
        adjusted = min(1.0, max(lower, adjusted))
        self.last_spu_stats.setdefault(
            'v3_ea_mgda_activation', [0.0] * len(self.sub_model_list)
        )
        self.last_spu_stats['v3_ea_mgda_activation'][site_index] = activation
        return adjusted

    def _record_mgda_task_weight(self, site_index, coefficient, epoch):
        super()._record_mgda_task_weight(site_index, coefficient, epoch)
        if self._spuv3_mgda_round_stats is None:
            site_count = len(self.sub_model_list)
            self._spuv3_mgda_round_stats = {
                'count': [0] * site_count,
                'sum': [0.0] * site_count,
                'min': [1.0] * site_count,
                'max': [0.0] * site_count,
                'task_only': [0] * site_count,
            }
        values = self._spuv3_mgda_round_stats
        values['count'][site_index] += 1
        values['sum'][site_index] += float(coefficient)
        values['min'][site_index] = min(
            values['min'][site_index], float(coefficient)
        )
        values['max'][site_index] = max(
            values['max'][site_index], float(coefficient)
        )
        if coefficient >= 1.0 - self.spu_eps:
            values['task_only'][site_index] += 1

    def _mgda_round_summary(self):
        values = self._spuv3_mgda_round_stats
        if values is None:
            return {
                'mean': [], 'min': [], 'max': [], 'task_only_fraction': []
            }
        means, minimums, maximums, task_only_fractions = [], [], [], []
        for count, total, minimum, maximum, task_only in zip(
                values['count'], values['sum'], values['min'], values['max'],
                values['task_only']):
            if count <= 0:
                means.append(None)
                minimums.append(None)
                maximums.append(None)
                task_only_fractions.append(None)
            else:
                means.append(total / count)
                minimums.append(minimum)
                maximums.append(maximum)
                task_only_fractions.append(task_only / count)
        return {
            'mean': means,
            'min': minimums,
            'max': maximums,
            'task_only_fraction': task_only_fractions,
        }

    @staticmethod
    def _ema(previous, value, decay):
        return value if previous is None else (
            decay * previous + (1.0 - decay) * value
        )

    @staticmethod
    def _audited_ea(site_means, site_counts):
        if len(site_means) != len(site_counts) or not site_means:
            raise ValueError('site means and counts must be non-empty and aligned')
        if any(not math.isfinite(float(mean)) for mean in site_means):
            raise ValueError('audited site Dice contains a non-finite value')
        if any(int(count) <= 0 for count in site_counts):
            raise ValueError('audited site counts must be positive')
        total = sum(site_counts)
        overall = sum(
            mean * count for mean, count in zip(site_means, site_counts)
        ) / total
        return max(abs(mean - overall) for mean in site_means)

    def _bootstrap_ea_interval(self, site_scores):
        arrays = [np.asarray(scores, dtype=np.float64) for scores in site_scores]
        if len(arrays) < 2 or any(values.size == 0 for values in arrays):
            return 0.0, 0.0
        if any(not np.isfinite(values).all() for values in arrays):
            raise ValueError('bootstrap EA scores contain a non-finite value')
        site_counts = [int(values.size) for values in arrays]
        if self.spuv2_audit_bootstrap_samples <= 0:
            means = [float(values.mean()) for values in arrays]
            ea = self._audited_ea(means, site_counts)
            return ea, ea

        generator = np.random.default_rng(
            self.spuv2_audit_seed + 2000003
        )
        bootstrap_means = []
        for values in arrays:
            indices = generator.integers(
                0, values.size,
                size=(self.spuv2_audit_bootstrap_samples, values.size),
            )
            bootstrap_means.append(values[indices].mean(axis=1))
        stacked = np.stack(bootstrap_means, axis=1)
        observed_means = np.asarray(
            [float(values.mean()) for values in arrays], dtype=np.float64
        )
        counts = np.asarray(site_counts, dtype=np.float64)
        observed_overall = float(np.dot(observed_means, counts) / counts.sum())
        observed_deviations = observed_means - observed_overall
        active_site = int(np.argmax(np.abs(observed_deviations)))
        direction = 1.0 if observed_deviations[active_site] >= 0.0 else -1.0
        bootstrap_overall = (stacked * counts).sum(axis=1) / counts.sum()
        # Keep the observed active EA component and direction fixed. Taking a
        # fresh max-absolute deviation per resample would bias the bound upward.
        bootstrap_ea = direction * (
            stacked[:, active_site] - bootstrap_overall
        )
        alpha = 1.0 - self.spuv2_audit_confidence
        return (
            max(0.0, float(np.quantile(bootstrap_ea, alpha))),
            min(
                1.0,
                max(0.0, float(np.quantile(bootstrap_ea, 1.0 - alpha))),
            ),
        )

    def _update_adaptive_ea_weight(
            self, site_dice, site_counts=None, ea_interval=None):
        if len(site_dice) < 2:
            raw_ea = 0.0
        else:
            counts = site_counts or [1] * len(site_dice)
            raw_ea = self._audited_ea(site_dice, counts)

        if ea_interval is None:
            ea_lower = raw_ea
            ea_upper = raw_ea
        else:
            ea_lower, ea_upper = ea_interval
        if not all(math.isfinite(float(value)) for value in (
                raw_ea, ea_lower, ea_upper)):
            raise ValueError('adaptive EA audit contains a non-finite value')
        if ea_lower > ea_upper:
            raise ValueError('adaptive EA lower bound exceeds its upper bound')

        decay = self.spuv3_ea_ema_decay
        self._spuv3_ea_ema = self._ema(
            self._spuv3_ea_ema, raw_ea, decay
        )
        self._spuv3_ea_lower_ema = self._ema(
            self._spuv3_ea_lower_ema, ea_lower, decay
        )
        self._spuv3_ea_upper_ema = self._ema(
            self._spuv3_ea_upper_ema, ea_upper, decay
        )

        lower = max(
            0.0, self.spuv3_ea_target_gap - self.spuv3_ea_hysteresis
        )
        upper = self.spuv3_ea_target_gap + self.spuv3_ea_hysteresis
        if self._spuv2_audit_count < max(1, self.spuv3_ea_warmup):
            residual = 0.0
            signal_source = 'warmup'
        elif self._spuv3_ea_lower_ema > upper:
            residual = self._spuv3_ea_lower_ema - upper
            signal_source = 'confidence_upper_violation'
        elif self._spuv3_ea_upper_ema < lower:
            residual = self._spuv3_ea_upper_ema - lower
            signal_source = 'confidence_lower_violation'
        elif self._spuv3_ea_ema > upper:
            residual = self.spuv3_ea_point_signal * (
                self._spuv3_ea_ema - upper
            )
            signal_source = 'point_upper_partial'
        elif self._spuv3_ea_ema < lower:
            residual = self.spuv3_ea_point_signal * (
                self._spuv3_ea_ema - lower
            )
            signal_source = 'point_lower_partial'
        else:
            residual = 0.0
            signal_source = 'inside_target_band'

        previous = self._spuv3_ea_weight
        self._spuv3_ea_weight = min(
            self.spuv3_ea_max_weight,
            max(
                self.spuv3_ea_min_weight,
                previous + self.spuv3_ea_dual_lr * residual,
            ),
        )
        stats = {
            'v3_train_ea': raw_ea,
            'v3_ea_ema': self._spuv3_ea_ema,
            'v3_ea_lower': ea_lower,
            'v3_ea_upper': ea_upper,
            'v3_ea_lower_ema': self._spuv3_ea_lower_ema,
            'v3_ea_upper_ema': self._spuv3_ea_upper_ema,
            'v3_ea_target_gap': self.spuv3_ea_target_gap,
            'v3_ea_lower_gap': lower,
            'v3_ea_upper_gap': upper,
            'v3_ea_residual': residual,
            'v3_ea_signal_source': signal_source,
            'v3_ea_point_signal': self.spuv3_ea_point_signal,
            'v3_ea_weight_previous': previous,
            'v3_ea_weight': self._spuv3_ea_weight,
        }
        self.last_spu_stats.update(stats)
        return stats

    def _write_controller_record(self, audit_round, stats):
        path = self._spuv3_controller_path
        path.parent.mkdir(parents=True, exist_ok=True)
        activations = self.last_spu_stats.get(
            'v3_ea_mgda_activation', []
        )
        mgda = self._mgda_round_summary()
        has_next_round = audit_round < self.args.epoch
        record = {
            'audit_round': audit_round,
            'site_soft_dice': json.dumps(
                self.last_spu_stats['v2_global_site_dice']
            ),
            'train_ea': stats['v3_train_ea'],
            'ea_lower': stats['v3_ea_lower'],
            'ea_upper': stats['v3_ea_upper'],
            'ea_ema': stats['v3_ea_ema'],
            'ea_lower_ema': stats['v3_ea_lower_ema'],
            'ea_upper_ema': stats['v3_ea_upper_ema'],
            'target_lower': stats['v3_ea_lower_gap'],
            'target_upper': stats['v3_ea_upper_gap'],
            'controller_residual': stats['v3_ea_residual'],
            'signal_source': stats['v3_ea_signal_source'],
            'ea_weight_previous': stats['v3_ea_weight_previous'],
            'ea_weight': stats['v3_ea_weight'],
            'has_next_round': has_next_round,
            'effective_weight_next_round': (
                self._fairness_weight(audit_round) if has_next_round else ''
            ),
            'mgda_activation': json.dumps(activations),
            'mgda_task_weight_mean': json.dumps(mgda['mean']),
            'mgda_task_weight_min': json.dumps(mgda['min']),
            'mgda_task_weight_max': json.dumps(mgda['max']),
            'mgda_task_only_fraction': json.dumps(
                mgda['task_only_fraction']
            ),
            'worst_site_dice_lcb': self.last_spu_stats[
                'v2_global_worst_dice_lcb'
            ],
            'floor_target': self.last_spu_stats['v2_floor_target'],
            'floor_residual': self.last_spu_stats['v2_global_residual'],
            'floor_dual': self.last_spu_stats['v2_dual'],
        }
        write_header = not path.is_file()
        with path.open('a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record))
            if write_header:
                writer.writeheader()
            writer.writerow(record)
        # The recorded MGDA values cover every local update since the previous
        # synchronization, including all epochs when com_round is greater than 1.
        self._spuv3_mgda_round_stats = None

    def _after_global_sync(self, audit_round):
        # V2 performs the single global audit and updates the independent floor
        # dual. V3 reuses those audit values instead of reading the test set.
        super()._after_global_sync(audit_round)
        site_stats = self._spuv2_last_audit_site_stats
        ea_interval = self._bootstrap_ea_interval([
            item.get('scores', [item['mean']]) for item in site_stats
        ])
        stats = self._update_adaptive_ea_weight(
            self.last_spu_stats['v2_global_site_dice'],
            [item['count'] for item in site_stats],
            ea_interval,
        )
        stats['v3_audit_round'] = audit_round
        self._write_controller_record(audit_round, stats)
        print('[SPU-FlexFair-v3 EA] ' + str(stats))
