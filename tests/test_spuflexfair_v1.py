import sys
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SOURCE_ROOT))

from FedMethods.Fairness.Weighted.Public.SPUFlexFairV1 import (
    SPUFlexFairV1TrainPublic,
)


def test_v1_is_explicitly_versioned():
    algorithm = SPUFlexFairV1TrainPublic.__new__(SPUFlexFairV1TrainPublic)
    algorithm.spu_variant = "v1"
    assert algorithm.VERSION == "v1"

