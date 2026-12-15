"""qV4-1: confidence-gated paper-EA control across 2D and 3D sites."""

from FedMethods.Fairness.Weighted.Public.QV1 import QV1TrainPublic
from FedMethods.Fairness.Weighted.Public.QV3 import QV3TrainPublic


class QV41TrainPublic(QV3TrainPublic):
    """Minimize case-weighted paper EA under the inherited Dice guards."""

    def __init__(self, DataList, FedAvgModel, args):
        super().__init__(DataList, FedAvgModel, args)
        self.args.qv41_variant = (
            'qv3_unit_aware_confidence_gated_paper_ea_only'
        )
        self.args.qv41_objective = (
            'minimize_case_weighted_paper_ea_subject_to_overall_and_'
            'worst_site_dice_guards'
        )

    def _update_weak_coefficients(self, current):
        # Retain qV3's reliability, progress and statistical-unit logic, then
        # remove its range component from the signed fairness direction.
        super()._update_weak_coefficients(current)
        paper = list(self.last_ev1_stats['qv3_paper_ea_coefficients'])
        self._qv2_gap_coefficients = paper
        self.last_ev1_stats.update({
            'qv2_gap_coefficients': list(paper),
            'qv41_fairness_signal': 'case_weighted_paper_ea_only',
            'qv41_ea_coefficients': list(paper),
            'qv41_range_used_for_control': False,
        })

    def _weighted_rollback_score(self, current, reference):
        # QV1 supplies the Overall/Worst-site utility guards. Fairness rollback
        # uses only the confidence-adjusted paper EA; site range is diagnostic.
        base = QV1TrainPublic._weighted_rollback_score(
            self, current, reference
        )
        ea_delta = (
            current['credible_ea'] - reference['credible_ea']
        ) / max(self.qv1_ea_tolerance, self.ev1_eps)
        return base - self.qv2_gap_weight * ea_delta
