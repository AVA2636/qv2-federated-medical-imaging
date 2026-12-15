"""AV1: qV2 with capability-based volumetric dataset adaptation."""

from pathlib import Path

import torch

from FedMethods.Fairness.Weighted.Public.QV2 import QV2TrainPublic


class AV1TrainPublic(QV2TrainPublic):
    """Keep qV2 unchanged for 2D data and adapt only volumetric units."""

    def __init__(self, DataList, FedAvgModel, args):
        self.av1_case_batch_size = int(args.av1_case_batch_size)
        self.av1_audit_split = str(args.av1_audit_split)
        self.av1_client_cap_multiplier = float(
            args.av1_client_cap_multiplier
        )
        super().__init__(DataList, FedAvgModel, args)
        self._av1_volume_adaptation = self._has_volume_audit_units()
        self._av1_train_case_counts = (
            [len(loader.dataset.cases) for loader in self.loader_list]
            if self._av1_volume_adaptation else []
        )
        self._av1_audit_case_counts = list(self._av1_train_case_counts)
        self.args.av1_variant = 'qv2_with_capability_based_volume_adaptation'
        self.args.av1_objective = self.args.qv2_objective
        self.args.av1_volume_adaptation = self._av1_volume_adaptation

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
        requested = self.av1_audit_split
        site = getattr(dataset, 'site', None)
        if requested == 'train' or site is None:
            return list(dataset.cases)
        split_file = Path(self.args.datapath) / str(site) / 'val.txt'
        if requested == 'val' and not split_file.is_file():
            raise FileNotFoundError(f'Missing AV1 audit split: {split_file}')
        if not split_file.is_file():
            return list(dataset.cases)
        case_root = split_file.parent / 'cases'
        names = [line.strip() for line in split_file.read_text(
            encoding='utf-8').splitlines() if line.strip()]
        if not names:
            raise ValueError(f'Empty AV1 audit split: {split_file}')
        return [case_root / name for name in names]

    def _audit_global_train_model(self):
        if not self._av1_volume_adaptation:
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
                            batch_size=self.av1_case_batch_size,
                        )
                        for case in cases
                    ]
                    site_stats.append(self._score_stats(scores))
        finally:
            self.global_model.train(was_training)
        self._av1_audit_case_counts = [
            stats['count'] for stats in site_stats
        ]
        return site_stats

    def _adaptive_volume_client_cap(self, client_count):
        return min(
            self.ev1_max_client_weight,
            max(1.0 / client_count,
                self.av1_client_cap_multiplier / client_count),
        )

    def _aggregation_weights(self, dataset_size):
        if not self._av1_volume_adaptation:
            return super()._aggregation_weights(dataset_size)

        counts = self._av1_train_case_counts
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
        cap = self._adaptive_volume_client_cap(len(fedavg))
        candidate = self._normalize_capped(raw, cap, self.ev1_eps)
        strength = self._qv1_control_strength()
        weights = [
            (1.0 - strength) * base + strength * fair
            for base, fair in zip(fedavg, candidate)
        ]
        self.last_ev1_stats.update({
            'qv2_fedavg_weights': fedavg,
            'qv2_gap_adjusted_weights': candidate,
            'qv2_aggregation_strength': strength,
            'av1_volume_client_cap': cap,
        })
        return weights

    def _aggregate_global(self, global_para, dataset_size, dataset_total_size):
        if not self._av1_volume_adaptation:
            return super()._aggregate_global(
                global_para, dataset_size, dataset_total_size
            )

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
            'av1_volume_adaptation': True,
            'av1_train_case_counts': list(self._av1_train_case_counts),
            'av1_audit_case_counts': list(self._av1_audit_case_counts),
        })
        print('[AV1] ' + str(self.last_ev1_stats))
        return aggregated
