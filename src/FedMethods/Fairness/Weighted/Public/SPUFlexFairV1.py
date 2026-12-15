"""Explicit v1 entry point for the small-sample EA-prioritized FlexFair method.

V1 is the stable first implementation of the method described in
``FS-EAFlex_小样本公平性改进方案.md``.  The algorithmic implementation lives in
``SPUFlexFairTrainPublic``; this class gives it a versioned public name without
changing the established ``spuflexfair`` behavior.
"""

from FedMethods.Fairness.Weighted.Public.SPUFlexFair import (
    SPUFlexFairTrainPublic,
)


class SPUFlexFairV1TrainPublic(SPUFlexFairTrainPublic):
    """Small-sample-prioritized FlexFair v1.

    The inherited implementation provides:
    - pseudo-count risk shrinkage and EMA uncertainty estimates;
    - smooth worst-site EA regularization;
    - sublinear, uncertainty-aware, capped server aggregation;
    - MGDA task/fairness balancing with a small-sample task floor.
    """

    VERSION = "v1"

    def __init__(self, DataList, FedAvgModel, args):
        super().__init__(DataList, FedAvgModel, args)
        self.spu_variant = self.VERSION
        self.last_spu_stats["variant"] = self.VERSION
