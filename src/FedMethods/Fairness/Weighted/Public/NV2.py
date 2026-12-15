"""NV2: audited EA intervention with an explicit fairness acceptance guard."""

import copy

import torch

from FedMethods.Fairness.Weighted.Public.EV1 import EV1TrainPublic
from FedMethods.Fairness.Weighted.Public.NV import NVTrainPublic


class NV2TrainPublic(NVTrainPublic):
    def __init__(self, DataList, FedAvgModel, args):
        self.nv2_min_reliability = float(args.nv2_min_reliability)
        self.nv2_ea_tolerance = float(args.nv2_ea_tolerance)
        super().__init__(DataList, FedAvgModel, args)
        self.args.nv_variant = 'audited_ea_gradient_afl_dual_fairness_guard_v2'

    def _audit_values(self, site_stats):
        values = super()._audit_values(site_stats)
        means = values['site_dice']
        values['weighted_ea'] = values['ea']
        values['ea'] = max(means) - min(means)
        max_site = max(range(len(means)), key=means.__getitem__)
        min_site = min(range(len(means)), key=means.__getitem__)
        uncertainty = self.nv_confidence_z * (
            site_stats[max_site]['se'] + site_stats[min_site]['se']
        )
        values['reliability'] = min(1.0, max(
            0.0, values['ea'] / max(values['ea'] + uncertainty, self.ev1_eps)
            * values['fold_agreement'],
        ))
        return values

    def _fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch):
        if (self._nv_audit_count < self.nv_warmup_rounds
                or self._nv_reliability < self.nv2_min_reliability):
            self._ev1_fairness_active = False
            self.last_ev1_stats.update({
                'fairness_active': False,
                'nv2_client_gate': 'insufficient_audit_reliability',
            })
            return probe_losses.new_zeros(()), torch.zeros_like(probe_losses)
        penalty, gradient = EV1TrainPublic._fairness_penalty_gradient(
            self, probe_losses, sample_counts, full_batch, epoch
        )
        self.last_ev1_stats['nv2_client_gate'] = (
            'active' if self._ev1_fairness_active else 'ea_target_met'
        )
        return penalty, gradient

    def _after_global_sync(self, audit_round):
        reference = copy.deepcopy(self._nv_reference)
        super()._after_global_sync(audit_round)
        current = self._nv_last_audit
        if (reference is None or current['rolled_back']
                or self._nv_audit_count <= self.nv_warmup_rounds):
            return
        if current['ea'] <= reference['ea'] + self.nv2_ea_tolerance:
            return
        # The performance guard in NV has already accepted this candidate.
        # Fairness is primary, so reject an EA regression before the next round.
        previous_trust = self._nv_trust
        self._restore_controller()
        self._nv_trust = max(
            self.nv_trust_min,
            min(previous_trust, self._nv_trust) * self.nv_trust_shrink,
        )
        if self._nv_pre_sync_state is not None:
            self.global_model.load_state_dict(self._nv_pre_sync_state)
            for model in self.sub_model_list:
                model.load_state_dict(self._nv_pre_sync_state)
        self._nv_reference = reference
        current.update({'action': 'rollback_ea', 'rolled_back': True})
        self.last_ev1_stats.update({
            'nv_audit': dict(current),
            'nv_trust': self._nv_trust,
            'nv_risk_ema': list(self._nv_risk_ema),
            'nv_dual': list(self._nv_dual),
        })
        print('[NV2 EA guard] ' + str(current))
