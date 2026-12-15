"""qV3: statistical-unit-aware, client-count-adaptive qV2.

qV3 uses the same controller across 2D and volumetric segmentation. Each 2D
image is an independent audit unit; datasets exposing complete volume cases
are audited per patient. The controller combines paper-EA deviation with the
site Dice range, retaining qV2's reliable minimum intervention while mapping
the registered weight to a real gradient share.
"""

import math
from pathlib import Path

import torch

from FedMethods.Fairness.Weighted.Public.QV1 import QV1TrainPublic
from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic


class QV3TrainPublic(QV2TrainPublic):
    """Minimize site disparity under Overall/Worst-site Dice constraints."""

    def __init__(self, DataList, FedAvgModel, args):
        self.qv3_weight_scale = float(args.qv3_weight_scale)
        self.qv3_max_fairness_share = float(args.qv3_max_fairness_share)
        self.qv3_client_cap_multiplier = float(
            args.qv3_client_cap_multiplier
        )
        self.qv3_min_ea_target = float(args.qv3_min_ea_target)
        self.qv3_uncertainty_scale = float(args.qv3_uncertainty_scale)
        self.qv3_case_batch_size = int(args.qv3_case_batch_size)
        self.qv3_audit_split = str(args.qv3_audit_split)
        self.qv3_range_mix = float(args.qv3_range_mix)
        super().__init__(DataList, FedAvgModel, args)
        self._qv3_volume_audit = self._has_volume_audit_units()
        self._qv3_train_unit_counts = [
            len(loader.dataset.cases)
            if self._dataset_has_volume_cases(loader.dataset)
            else len(loader.dataset)
            for loader in self.loader_list
        ]
        self._qv3_audit_unit_counts = list(self._qv3_train_unit_counts)
        self._qv3_dynamic_ea_target = self.qv3_min_ea_target
        self.args.qv3_variant = (
            'unit_aware_hybrid_range_paper_ea_client_adaptive_qv2'
        )
        self.args.qv3_objective = (
            'minimize_hybrid_range_and_weighted_ea_subject_to_dice_guards'
        )
        self.args.qv3_audit_scope = (
            'local_independent_unit_train_or_val_audit_no_test_feedback'
        )

    def _control_strength(self):
        """Map the registered weight to a real, bounded gradient share."""
        weight = max(0.0, float(self.args.penalty_weight))
        priority = weight / (weight + self.qv3_weight_scale)
        return min(
            self.qv3_max_fairness_share,
            max(
                0.0,
                self.qv3_max_fairness_share
                * priority * self._ev11_reliability * self._ev11_trust,
            ),
        )

    def _qv1_control_strength(self):
        base = self._control_strength()
        if not self._ev11_audit_active or not any(
                value > self.ev1_eps
                for value in self._qv1_weak_coefficients):
            return base
        reliable_floor = min(
            self.qv3_max_fairness_share,
            self.qv1_min_active_strength * self._ev11_reliability,
        )
        return max(base, reliable_floor)

    @staticmethod
    def _weighted_mean(values, counts, eps):
        total = max(sum(counts), eps)
        return sum(value * count for value, count in zip(values, counts)) / total

    def _audit_values(self, site_stats):
        means = [stats['mean'] for stats in site_stats]
        counts = [int(stats.get('count', 0)) for stats in site_stats]
        if not counts or any(count <= 0 for count in counts):
            raise ValueError('qV3 audit requires at least one case per site')
        total = max(sum(counts), 1)
        weights = [count / total for count in counts]
        overall = sum(weight * mean for weight, mean in zip(weights, means))
        overall_se = math.sqrt(sum(
            (weight * stats['se']) ** 2
            for weight, stats in zip(weights, site_stats)
        ))
        worst_site = min(range(len(means)), key=means.__getitem__)
        best_site = max(range(len(means)), key=means.__getitem__)
        deviations = [value - overall for value in means]
        gap_site = max(range(len(means)), key=lambda index: abs(deviations[index]))
        point_ea = abs(deviations[gap_site])
        # The selected site's mean is part of Overall Dice. Account for that
        # covariance instead of treating the two quantities as independent.
        gap_variance = sum(
            ((1.0 - weight) if index == gap_site else -weight) ** 2
            * stats['se'] ** 2
            for index, (weight, stats) in enumerate(zip(weights, site_stats))
        )
        gap_se = math.sqrt(max(gap_variance, 0.0))
        credible_ea = max(
            0.0, point_ea - self.ev11_confidence_z * gap_se
        )
        site_range = means[best_site] - means[worst_site]
        range_se = math.sqrt(
            site_stats[best_site]['se'] ** 2
            + site_stats[worst_site]['se'] ** 2
        )
        credible_range = max(
            0.0, site_range - self.ev11_confidence_z * range_se
        )
        reliability = credible_ea / max(point_ea, self.ev1_eps)
        return {
            'site_means': means,
            'site_counts': counts,
            'site_weights': weights,
            'overall': overall,
            'overall_se': overall_se,
            'worst': means[worst_site],
            'worst_se': site_stats[worst_site]['se'],
            'best_site': best_site,
            'worst_site': worst_site,
            'gap_site': gap_site,
            'site_deviations': deviations,
            'ea': point_ea,
            'ea_se': gap_se,
            'credible_ea': credible_ea,
            'site_range': site_range,
            'range_se': range_se,
            'credible_range': credible_range,
            'reliability': min(1.0, max(0.0, reliability)),
        }

    def _weighted_rollback_score(self, current, reference):
        base = QV1TrainPublic._weighted_rollback_score(
            self, current, reference
        )
        paper_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        range_delta = (
            current['credible_range'] - reference['credible_range']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        hybrid_delta = (
            (1.0 - self.qv3_range_mix) * paper_delta
            + self.qv3_range_mix * range_delta
        )
        return base - self.qv2_gap_weight * hybrid_delta

    @staticmethod
    def _dataset_has_volume_cases(dataset):
        cases = getattr(dataset, 'cases', None)
        if not cases:
            return False
        first = Path(cases[0])
        return (first / 'image.npy').is_file() and (first / 'mask.npy').is_file()

    def _has_volume_audit_units(self):
        return bool(self.loader_list) and all(
            self._dataset_has_volume_cases(loader.dataset)
            for loader in self.loader_list
        )

    def _volume_audit_cases(self, dataset):
        requested = self.qv3_audit_split
        site = getattr(dataset, 'site', None)
        if requested == 'train' or site is None:
            return list(dataset.cases)
        split_file = Path(self.args.datapath) / str(site) / 'val.txt'
        if requested == 'val' and not split_file.is_file():
            raise FileNotFoundError(f'Missing qV3 audit split: {split_file}')
        if not split_file.is_file():
            return list(dataset.cases)
        case_root = split_file.parent / 'cases'
        names = [line.strip() for line in split_file.read_text(
            encoding='utf-8').splitlines() if line.strip()]
        if not names:
            raise ValueError(f'Empty qV3 audit split: {split_file}')
        return [case_root / name for name in names]

    def _audit_global_train_model(self):
        if not self._qv3_volume_audit:
            return super()._audit_global_train_model()

        from FedBasicFunc.FedTestProstate import _case_dice

        was_training = self.global_model.training
        self.global_model.eval()
        site_stats = []
        try:
            with torch.no_grad():
                for loader in self.loader_list:
                    cases = self._volume_audit_cases(loader.dataset)
                    scores = [
                        _case_dice(
                            self.global_model, case,
                            batch_size=self.qv3_case_batch_size,
                        )
                        for case in cases
                    ]
                    site_stats.append(self._score_stats(scores))
        finally:
            self.global_model.train(was_training)
        # Audit counts describe uncertainty only. Server aggregation must
        # always retain the training-case counts captured at construction.
        self._qv3_audit_unit_counts = [
            stats['count'] for stats in site_stats
        ]
        return site_stats

    def _update_weak_coefficients(self, current):
        means = list(current['site_means'])
        overall = float(current['overall'])
        risks = [max(self.ev1_eps, 1.0 - value) for value in means]
        max_risk = max(risks, default=self.ev1_eps)
        deficits = [max(0.0, overall - value) for value in means]
        max_deficit = max(deficits, default=0.0)
        coefficients, stagnation = [], []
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
        self._qv1_weak_coefficients = coefficients
        self._ev11_audit_coefficients = list(coefficients)

        deviations = [value - overall for value in means]
        max_gap = max((abs(value) for value in deviations), default=0.0)
        paper_coefficients = (
            [0.0] * len(means) if max_gap <= self.ev1_eps else [
                max(-1.0, min(1.0, -value / max_gap))
                for value in deviations
            ]
        )
        site_min, site_max = min(means), max(means)
        site_range = site_max - site_min
        midpoint = 0.5 * (site_max + site_min)
        range_coefficients = (
            [0.0] * len(means) if site_range <= self.ev1_eps else [
                max(-1.0, min(1.0, 2.0 * (midpoint - value) / site_range))
                for value in means
            ]
        )
        mix = self.qv3_range_mix
        self._qv2_gap_coefficients = [
            mix * range_value + (1.0 - mix) * paper_value
            for range_value, paper_value in zip(
                range_coefficients, paper_coefficients
            )
        ]
        self.last_ev1_stats.update({
            'qv1_site_improvement_rate': list(self._qv1_improvement_rate),
            'qv1_success_streak': list(self._qv1_success_streak),
            'qv1_stagnation': stagnation,
            'qv1_weak_coefficients': list(coefficients),
            'qv2_site_deviations': deviations,
            'qv2_gap_coefficients': list(self._qv2_gap_coefficients),
            'qv2_max_site_gap': max_gap,
            'qv3_weighted_overall': overall,
            'qv3_paper_ea_coefficients': paper_coefficients,
            'qv3_range_coefficients': range_coefficients,
            'qv3_site_range': site_range,
            'qv3_range_mix': mix,
        })

    def _adaptive_client_cap(self, client_count):
        return min(
            self.ev1_max_client_weight,
            max(1.0 / client_count,
                self.qv3_client_cap_multiplier / client_count),
        )

    def _aggregation_weights(self, dataset_size):
        counts = (
            self._qv3_train_unit_counts
            if len(self._qv3_train_unit_counts) == len(dataset_size)
            else dataset_size
        )
        total = max(sum(counts), self.ev1_eps)
        fedavg = [count / total for count in counts]
        if not self._ev11_audit_active:
            return fedavg
        raw = []
        for base, weak, gap in zip(
                fedavg, self._qv1_weak_coefficients,
                self._qv2_gap_coefficients):
            factor = (
                1.0
                + self.qv1_max_risk_gain * weak
                + self.qv2_gap_gain * gap
            )
            raw.append(base * max(self.qv2_min_site_factor, factor))
        cap = self._adaptive_client_cap(len(fedavg))
        candidate = self._normalize_capped(raw, cap, self.ev1_eps)
        strength = self._qv1_control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(fedavg, candidate)
        ]
        self.last_ev1_stats.update({
            'qv3_unit_weights': fedavg,
            'qv3_adjusted_weights': candidate,
            'qv3_client_cap': cap,
            'qv3_aggregation_strength': strength,
        })
        return weights

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        """Aggregate by training cases from round one.

        EV1's inherited aggregation warmup uses slice counts directly. That is
        appropriate for its original 2D setting but would silently bypass
        qV3's case-count baseline during the first prostate rounds.
        """
        del dataset_total_size
        self._ev1_aggregation_round += 1
        weights = self._aggregation_weights(dataset_size)
        dominant = max(range(len(weights)), key=weights.__getitem__)
        aggregated = {}
        for key, global_value in global_para.items():
            if not torch.is_floating_point(global_value):
                aggregated[key] = (
                    self.sub_model_list[dominant].state_dict()[key]
                    .detach().clone()
                )
            else:
                aggregated[key] = sum(
                    weight * model.state_dict()[key]
                    for weight, model in zip(weights, self.sub_model_list)
                )
        self.last_ev1_stats.update({
            'aggregation_round': self._ev1_aggregation_round,
            'aggregation_weights': weights,
            'qv3_unit_count_aggregation': True,
        })
        print('[qV3] ' + str(self.last_ev1_stats))
        return aggregated

    def _update_audit_controller(self, site_stats, audit_round):
        current = self._audit_values(site_stats)
        uncertainty = self.ev11_confidence_z * current['ea_se']
        self._qv3_dynamic_ea_target = max(
            self.qv3_min_ea_target,
            self.qv3_uncertainty_scale * uncertainty,
        )
        self.ev1_ea_target = self._qv3_dynamic_ea_target
        super()._update_audit_controller(site_stats, audit_round)
        self.last_ev1_stats.update({
            'qv3_dynamic_ea_target': self._qv3_dynamic_ea_target,
            'qv3_audit_unit_counts': list(self._qv3_audit_unit_counts),
            'qv3_volume_clustered_audit': self._qv3_volume_audit,
        })
